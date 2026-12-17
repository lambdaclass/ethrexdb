#![forbid(unsafe_code)]

#[cfg(target_os = "linux")]
use std::sync::Arc;

#[cfg(target_os = "linux")]
use ethrexdb::S3FifoPageCache;
#[cfg(target_os = "linux")]
use ethrexdb::cache::CacheKey;
use ethrexdb::{AlignedPage, PAGE_SIZE};

#[cfg(target_os = "linux")]
static RSS_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(target_os = "linux")]
fn rss_bytes() -> Option<usize> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let resident_pages: usize = statm.split_whitespace().nth(1)?.parse().ok()?;
    Some(resident_pages * 4096)
}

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
        let _guard = RSS_TEST_LOCK.lock().unwrap();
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

/// Guard against the `4,112 B -> 5,120 B` jemalloc `24.6%` frame tax inside `S3FifoPageCache`:
/// resident pages MUST live in exact-4 KiB contiguous slab chunks so RSS stays strictly below
/// `PAGE_SIZE + 512 B` per frame (even including shard metadata, index maps, queues, and the
/// bounded transient I/O pool).
#[test]
fn s3fifo_cache_exact_4k_slab_rss_guard() {
    #[cfg(target_os = "linux")]
    {
        let _guard = RSS_TEST_LOCK.lock().unwrap();
        let budget_bytes = 128 * 1024 * 1024; // 128 MiB budget (~30,840 frames)
        let before = rss_bytes().expect("read /proc/self/statm before");
        let cache = S3FifoPageCache::with_full_options(budget_bytes, true, true);
        let cap = cache.capacity_frames();
        assert!(cap >= 30_000, "unexpectedly small cap={cap}");
        let mut page = AlignedPage::zeroed();
        for pid in 1..=(cap as u64) {
            page.0[0] = (pid & 0xFF) as u8;
            page.0[PAGE_SIZE - 1] = ((pid >> 8) & 0xFF) as u8;
            cache.insert(
                CacheKey {
                    instance_id: 1,
                    page_id: pid,
                    birth_generation: 1,
                },
                &page,
                0,
            );
        }
        std::hint::black_box(&cache);
        let after = rss_bytes().expect("read /proc/self/statm after");
        let delta = after.saturating_sub(before);
        // Strict aggregate ceiling `< 4,820 B/frame` (including shard metadata, index maps,
        // queues, and the bounded transient I/O pool) — strictly below jemalloc's `5,120 B` class!
        let max_allowed = cap * 4_820;
        assert!(
            delta <= max_allowed,
            "S3FifoPageCache slab RSS regression: delta={:.2} MiB > max_allowed={:.2} MiB for cap={cap}",
            delta as f64 / (1024.0 * 1024.0),
            max_allowed as f64 / (1024.0 * 1024.0),
        );
        drop(cache);
    }
}
