#![forbid(unsafe_code)]

use std::sync::Arc;

use ethrexdb::{AlignedPage, PAGE_SIZE};

/// Isolated single-test binary guarding against `2x` `Arc<AlignedPage>` heap RSS bloat
/// (caused by `align(4096)` forcing `8,192 B` per `ArcInner<AlignedPage>`) and against
/// `rustc 1.93` / LLVM 21 over-aligned stack-probe `movaps` SIGSEGV regressions.
#[test]
fn aligned_page_no_2x_arc_rss_bloat() {
    assert_eq!(std::mem::size_of::<AlignedPage>(), PAGE_SIZE);
    assert!(std::mem::align_of::<AlignedPage>() <= 16);
    assert!(
        std::mem::size_of::<([usize; 2], AlignedPage)>() <= PAGE_SIZE + 32,
        "ArcInner<AlignedPage> layout padded unexpectedly: {} B",
        std::mem::size_of::<([usize; 2], AlignedPage)>()
    );

    #[cfg(target_os = "linux")]
    {
        fn rss_bytes() -> Option<usize> {
            let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
            let resident_pages: usize = statm.split_whitespace().nth(1)?.parse().ok()?;
            Some(resident_pages * 4096)
        }

        let n_frames = 16_384usize; // 64 MiB logical payload
        let before = rss_bytes().expect("read /proc/self/statm before");
        let mut frames = Vec::with_capacity(n_frames);
        for i in 0..n_frames {
            let mut p = AlignedPage::zeroed();
            p.0[0] = (i & 0xFF) as u8;
            p.0[PAGE_SIZE - 1] = ((i >> 8) & 0xFF) as u8;
            frames.push(Arc::new(p));
        }
        std::hint::black_box(&frames);
        let after = rss_bytes().expect("read /proc/self/statm after");
        let delta = after.saturating_sub(before);
        // Under align(16): ~65 MiB (glibc) / ~80 MiB (jemalloc 5 KiB class).
        // Under align(4096): >= 128 MiB (2.0x bloat!).
        let max_allowed = n_frames * (PAGE_SIZE + 1280); // 84 MiB ceiling
        assert!(
            delta <= max_allowed,
            "Arc<AlignedPage> RSS bloat regression: delta={:.2} MiB > max_allowed={:.2} MiB for 64 MiB logical",
            delta as f64 / (1024.0 * 1024.0),
            max_allowed as f64 / (1024.0 * 1024.0),
        );
        drop(frames);
    }
}
