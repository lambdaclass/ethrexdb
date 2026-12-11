//! Adversarial Linux `IoUringDirectStore` (`O_DIRECT` + buffered) soundness & concurrency stress
//! tests: oversized multi-wave batches (`> queue_depth`), coalesced 64 KiB runs, duplicate &
//! out-of-order page IDs, mixed in-bounds / EOF error isolation, shrink-then-regrow `truncate_len`,
//! and 32-thread concurrent stress hammering both fast per-thread slots and shared overflow workers!

#![cfg(target_os = "linux")]

use std::sync::Arc;

use tempfile::tempdir;

use ethrexdb::sim::SimRng;
use ethrexdb::{AlignedPage, IoError, IoUringDirectStore, PAGE_SIZE, PageId, PageStore, WritePage};

fn fill_pattern_page(pid: PageId, epoch: u64) -> AlignedPage {
    let mut p = AlignedPage::zeroed();
    for (idx, chunk) in p.0.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let v = pid
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(epoch.wrapping_mul(0xbf58_476d_1ce4_e5b9))
            .wrapping_add(idx as u64);
        *chunk = v.to_le_bytes();
    }
    p
}

fn verify_pattern_page(page: &AlignedPage, pid: PageId, epoch: u64) {
    let expected = fill_pattern_page(pid, epoch);
    assert_eq!(
        page.0, expected.0,
        "page {pid} (epoch {epoch}) corrupted during io_uring I/O!"
    );
}

fn run_adversarial_uring_suite(direct_io: bool) {
    let dir = tempdir().unwrap();
    let path = dir
        .path()
        .join(if direct_io { "uring_direct.dat" } else { "uring_buf.dat" });

    // Intentionally small queue_depth = 64 and 2 overflow workers while issuing 320-page batches
    // and 32 concurrent threads!
    let store = match if direct_io {
        IoUringDirectStore::create_new(&path, 64, 2)
    } else {
        IoUringDirectStore::create_new_buffered(&path, 64, 2)
    } {
        Ok(s) => Arc::new(s),
        Err(IoError::DirectIoUnsupported(_)) if direct_io => return, // tmpfs without O_DIRECT
        Err(e) => panic!("failed to open IoUringDirectStore(direct={direct_io}): {e}"),
    };

    let caps = store.capabilities().unwrap();
    assert_eq!(caps.direct_io, direct_io);
    assert_eq!(caps.queue_depth, 64);
    assert!(caps.use_fixed_fd, "expected io_uring register_files active");
    assert!(
        caps.use_coop_taskrun,
        "expected IORING_SETUP_COOP_TASKRUN active on Linux >= 5.19"
    );
    eprintln!(
        "[uring_audit] direct={} qd={} fixed_fd={} fixed_buf={} coop_taskrun={} hugepage_advise={}",
        caps.direct_io,
        caps.queue_depth,
        caps.use_fixed_fd,
        caps.use_fixed_buf,
        caps.use_coop_taskrun,
        caps.use_hugepage_advise
    );

    let total_pages: u64 = 320;
    store.ensure_len(total_pages).unwrap();

    // 1. Oversized 320-page contiguous coalesced write (> queue_depth=64 -> 5 multi-wave chunks!).
    let pages: Vec<AlignedPage> = (0..total_pages)
        .map(|pid| fill_pattern_page(pid, 1))
        .collect();
    let wps: Vec<WritePage<'_>> = pages
        .iter()
        .enumerate()
        .map(|(i, data)| WritePage { id: i as u64, data })
        .collect();
    store.write_pages(&wps).unwrap();
    store.sync_data().unwrap();
    assert!(store.stats().uring_coalesced_pages >= 200);
    if caps.use_fixed_buf {
        assert!(
            store.stats().uring_fixed_sqes > 0,
            "expected ReadFixed/WriteFixed SQEs when registered fixed slab is active"
        );
    }

    // 2. Oversized 320-page coalesced read + duplicate/out-of-order/mixed-EOF batch!
    let all_ids: Vec<PageId> = (0..total_pages).collect();
    let batch = store.read_pages(&all_ids).unwrap();
    assert_eq!(batch.outcomes.len(), total_pages as usize);
    for (i, res) in batch.outcomes.into_iter().enumerate() {
        verify_pattern_page(&res.unwrap(), i as u64, 1);
    }

    // Mixed valid, duplicate, out-of-order, coalesced-crossing-EOF, and way-out-of-bounds IDs!
    let mixed_ids: Vec<PageId> = vec![
        318, 319, 320, 321, // contiguous run crossing EOF boundary!
        5, 5, 5, // duplicates
        200, 199, 198, // descending
        0, 1, 2, 3, // ascending coalesced
        999_999, // far EOF
        150, // single valid after EOF
    ];
    let mixed = store.read_pages(&mixed_ids).unwrap();
    assert_eq!(mixed.outcomes.len(), mixed_ids.len());
    for (&pid, outcome) in mixed_ids.iter().zip(mixed.outcomes) {
        if pid < total_pages {
            verify_pattern_page(&outcome.unwrap(), pid, 1);
        } else {
            assert!(
                matches!(outcome, Err(IoError::UnexpectedEof { page_id, .. }) if page_id == pid),
                "expected UnexpectedEof for pid={pid}, got {outcome:?}"
            );
        }
    }

    // 3. Single-page fast path (tests buffered pread fast path vs O_DIRECT single-page path).
    for pid in [0u64, 1, 63, 64, 319] {
        let one = store.read_pages(&[pid]).unwrap();
        verify_pattern_page(one.outcomes[0].as_ref().unwrap(), pid, 1);
    }

    // 4. Truncate tail down to 128 pages, verify EOF on 128..320, then re-grow to 256 pages at epoch 2!
    store.truncate_len(128).unwrap();
    assert_eq!(store.len_bytes().unwrap(), 128 * PAGE_SIZE as u64);
    let post_trunc = store.read_pages(&[127, 128, 129]).unwrap();
    verify_pattern_page(post_trunc.outcomes[0].as_ref().unwrap(), 127, 1);
    assert!(matches!(
        post_trunc.outcomes[1],
        Err(IoError::UnexpectedEof { page_id: 128, .. })
    ));
    assert!(matches!(
        post_trunc.outcomes[2],
        Err(IoError::UnexpectedEof { page_id: 129, .. })
    ));

    store.ensure_len(256).unwrap();
    let regrow_pages: Vec<AlignedPage> = (128..256u64)
        .map(|pid| fill_pattern_page(pid, 2))
        .collect();
    let regrow_wps: Vec<WritePage<'_>> = regrow_pages
        .iter()
        .enumerate()
        .map(|(i, data)| WritePage {
            id: 128 + i as u64,
            data,
        })
        .collect();
    store.write_pages(&regrow_wps).unwrap();
    store.sync_data().unwrap();
    store.advise_dontneed().unwrap();

    // 5. 32 concurrent threads hammering random + coalesced multi-page reads across all 256 pages!
    let mut handles = Vec::with_capacity(32);
    for tid in 0..32u64 {
        let st = store.clone();
        handles.push(std::thread::spawn(move || {
            let mut rng = SimRng::new(0x0001_0000 + tid);
            for _ in 0..25 {
                let batch_len = 1 + rng.gen_range(96);
                let mut ids = Vec::with_capacity(batch_len);
                let start = rng.gen_range(240) as u64;
                for k in 0..batch_len {
                    if k < 16 {
                        ids.push((start + k as u64) % 256); // coalesced run
                    } else {
                        ids.push(rng.gen_range(256) as u64); // random
                    }
                }
                let res = st.read_pages(&ids).unwrap();
                for (&pid, outcome) in ids.iter().zip(res.outcomes) {
                    let epoch = if pid < 128 { 1 } else { 2 };
                    verify_pattern_page(&outcome.unwrap(), pid, epoch);
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("uring worker thread must not panic");
    }
}

#[test]
fn uring_audit_buffered_multi_wave_coalesced_eof_truncate_and_32t_stress() {
    run_adversarial_uring_suite(false);
}

#[test]
fn uring_audit_o_direct_multi_wave_coalesced_eof_truncate_and_32t_stress() {
    run_adversarial_uring_suite(true);
}

#[test]
fn aligned_page_abi_alignment_no_stack_realign_and_root_encode_all_formats() {
    use ethrexdb::{
        FORMAT_MAJOR, FORMAT_MAJOR_V2, FORMAT_MAJOR_V3, FORMAT_MAJOR_V4, FORMAT_MAJOR_V5, H256,
        PageRef, RootPage,
    };

    // Guard against LLVM 21 / rustc 1.93 x86-64 over-aligned stack-probe `movaps` SIGSEGV AND
    // 2x `ArcInner<AlignedPage>` heap padding bloat: `AlignedPage` stays 16-byte ABI-aligned while
    // `IoUringDirectStore` enforces 4,096-byte `O_DIRECT` alignment on its heap-only `DmaPage` slab.
    assert_eq!(std::mem::size_of::<AlignedPage>(), PAGE_SIZE);
    assert_eq!(std::mem::align_of::<AlignedPage>(), 16);
    assert!(
        std::mem::size_of::<([usize; 2], AlignedPage)>() <= PAGE_SIZE + 32,
        "ArcInner<AlignedPage> layout must not pad to 2x PAGE_SIZE"
    );

    for major in [
        FORMAT_MAJOR,
        FORMAT_MAJOR_V2,
        FORMAT_MAJOR_V3,
        FORMAT_MAJOR_V4,
        FORMAT_MAJOR_V5,
    ] {
        let merkle_root = if major >= FORMAT_MAJOR_V4 {
            PageRef {
                id: 3,
                birth_generation: 1,
            }
        } else {
            PageRef::NULL
        };
        let root = RootPage {
            generation: 1,
            db_uuid: [0x5Au8; 16],
            genesis_hash: H256([0x11u8; 32]),
            block_number: 42,
            block_hash: H256([0x22u8; 32]),
            state_root: H256([0x33u8; 32]),
            physical_root: PageRef {
                id: 2,
                birth_generation: 1,
            },
            free_list_head: PageRef::NULL,
            next_id: 4,
            merkle_root,
        };
        let encoded = root.encode_with_major(major).expect("encode root");
        let (decoded, got_major) = RootPage::decode_with_major(&encoded, 1).expect("decode root");
        assert_eq!(got_major, major);
        assert_eq!(decoded, root);
    }
}
