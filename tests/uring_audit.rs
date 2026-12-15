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
fn uring_streaming_progressive_reap_partial_eof_dups_and_callback_panic_recovery() {
    for direct_io in [false, true] {
        let dir = tempdir().unwrap();
        let path = dir.path().join(if direct_io {
            "stream_direct.dat"
        } else {
            "stream_buf.dat"
        });
        let store = match if direct_io {
            IoUringDirectStore::create_new(&path, 64, 2)
        } else {
            IoUringDirectStore::create_new_buffered(&path, 64, 2)
        } {
            Ok(s) => Arc::new(s),
            Err(IoError::DirectIoUnsupported(_)) if direct_io => continue,
            Err(e) => panic!("failed to open store(direct={direct_io}): {e}"),
        };

        let total_pages: u64 = 160;
        store.ensure_len(total_pages).unwrap();
        let pages: Vec<AlignedPage> = (0..total_pages)
            .map(|pid| fill_pattern_page(pid, 7))
            .collect();
        let wps: Vec<WritePage<'_>> = pages
            .iter()
            .enumerate()
            .map(|(i, data)| WritePage { id: i as u64, data })
            .collect();
        store.write_pages(&wps).unwrap();
        store.sync_data().unwrap();

        // 1. Multi-wave (> queue_depth=64) streaming batch with duplicates, ascending coalesced
        //    runs crossing EOF, descending runs, far EOF, and valid pages after EOF.
        let mut query: Vec<PageId> = (0..120).rev().collect();
        query.extend([158, 159, 160, 161, 42, 42, 42, 999_999, 10, 11, 12, u64::MAX]);
        let mut seen = vec![0usize; query.len()];
        let mut results: Vec<Option<Result<Arc<AlignedPage>, IoError>>> =
            (0..query.len()).map(|_| None).collect();
        store
            .read_pages_streaming(&query, &mut |idx, outcome| {
                seen[idx] += 1;
                results[idx] = Some(outcome);
            })
            .unwrap();
        assert!(
            seen.iter().all(|&c| c == 1),
            "every query index must be delivered exactly once"
        );
        for (&pid, res_opt) in query.iter().zip(results) {
            let res = res_opt.unwrap();
            if pid == u64::MAX {
                assert!(matches!(res, Err(IoError::OffsetOverflow(p)) if p == u64::MAX));
            } else if pid < total_pages {
                verify_pattern_page(&res.unwrap(), pid, 7);
            } else {
                assert!(matches!(
                    res,
                    Err(IoError::UnexpectedEof { page_id, .. }) if page_id == pid
                ));
            }
        }

        // 2. Callback panic mid-batch must retire & drain in-flight kernel DMA safely (no UAF,
        //    no poisoned mutex deadlock) and subsequent reads on the same thread MUST succeed!
        let panic_query: Vec<PageId> = (0..96).rev().collect();
        let store_ref = Arc::clone(&store);
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let mut delivered = 0usize;
            let _ = store_ref.read_pages_streaming(&panic_query, &mut |_idx, _outcome| {
                delivered += 1;
                if delivered == 1 {
                    panic!("intentional streaming callback panic mid-batch");
                }
            });
        }));
        assert!(panic_res.is_err(), "callback panic must propagate");

        // Subsequent streaming and non-streaming reads on the SAME thread must recover cleanly!
        let mut recovered = 0usize;
        store
            .read_pages_streaming(&[0, 15, 31, 63, 159], &mut |idx, outcome| {
                let expected_pid = [0u64, 15, 31, 63, 159][idx];
                verify_pattern_page(&outcome.unwrap(), expected_pid, 7);
                recovered += 1;
            })
            .unwrap();
        assert_eq!(recovered, 5);
    }
}

#[test]
fn uring_o_direct_concurrent_singleflight_coalesces_duplicate_reads_without_deadlock() {
    use std::sync::Barrier;

    let dir = tempdir().unwrap();
    let path = dir.path().join("singleflight_direct.dat");
    let store = match IoUringDirectStore::create_new(&path, 256, 2) {
        Ok(s) => Arc::new(s),
        Err(IoError::DirectIoUnsupported(_)) => return,
        Err(e) => panic!("failed to create O_DIRECT store: {e}"),
    };

    let total_pages: u64 = 128;
    store.ensure_len(total_pages).unwrap();
    let pages: Vec<AlignedPage> = (0..total_pages)
        .map(|pid| fill_pattern_page(pid, 11))
        .collect();
    let wps: Vec<WritePage<'_>> = pages
        .iter()
        .enumerate()
        .map(|(i, data)| WritePage { id: i as u64, data })
        .collect();
    store.write_pages(&wps).unwrap();
    store.sync_data().unwrap();
    store.reset_stats();

    // 16 threads hammer the exact same 64 cold pages in alternating forward/reverse order
    // plus single-page O_DIRECT reads simultaneously across 20 synchronized waves.
    const THREADS: usize = 16;
    const WAVES: usize = 20;
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::with_capacity(THREADS);
    for tid in 0..THREADS {
        let st = Arc::clone(&store);
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let forward: Vec<PageId> = (0..64).collect();
            let reverse: Vec<PageId> = (0..64).rev().collect();
            for wave in 0..WAVES {
                b.wait();
                let ids = if (tid + wave) % 2 == 0 {
                    &forward
                } else {
                    &reverse
                };
                let mut count = 0usize;
                st.read_pages_streaming(ids, &mut |idx, outcome| {
                    verify_pattern_page(&outcome.unwrap(), ids[idx], 11);
                    count += 1;
                })
                .unwrap();
                assert_eq!(count, ids.len());

                // Also test concurrent single-page O_DIRECT coalescing on a shared page.
                b.wait();
                let hot_pid = (wave as u64) % total_pages;
                let single = st.read_pages(&[hot_pid]).unwrap();
                verify_pattern_page(single.outcomes[0].as_ref().unwrap(), hot_pid, 11);
            }
        }));
    }
    for h in handles {
        h.join().expect("singleflight stress thread must not panic");
    }

    let stats = store.stats();
    eprintln!(
        "[uring_singleflight] requested={} completed={} coalesced={}",
        stats.read_pages_requested, stats.read_pages_completed, stats.singleflight_coalesced_reads
    );
    assert!(
        stats.singleflight_coalesced_reads > 0,
        "expected concurrent 16-thread O_DIRECT waves to coalesce in-flight reads"
    );
    assert!(
        stats.read_pages_completed < stats.read_pages_requested,
        "coalescing must eliminate physical NVMe reads ({} completed vs {} requested)",
        stats.read_pages_completed,
        stats.read_pages_requested
    );
}

#[test]
fn uring_reentrant_read_inside_streaming_callback_and_short_stream_admit_fail_closed() {
    use ethrexdb::{
        AccountHash, AccountState, BlockId, Config, Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH,
        FaultInjectingMemoryStore, IoStatsSnapshot, PathUpdate, ReadBatch, RootPage,
        S3FifoPageCache, StateDiff, U256, keccak256,
    };

    // 1. Re-entrant nested store.read_pages(...) called FROM INSIDE read_pages_streaming's
    //    on_page callback on a single-overflow-worker O_DIRECT store with a batch exceeding
    //    queue_depth=64 (so the tail sibling is guaranteed unresolved in Chunk 2 while Chunk 1's
    //    callback executes!) must NEVER deadlock!
    let dir = tempdir().unwrap();
    let path = dir.path().join("reentrant_direct.dat");
    match IoUringDirectStore::create_new(&path, 64, 1) {
        Ok(store) => {
            let store = Arc::new(store);
            store.ensure_len(96).unwrap();
            let pages: Vec<AlignedPage> =
                (0..96u64).map(|pid| fill_pattern_page(pid, 13)).collect();
            let wps: Vec<WritePage<'_>> = pages
                .iter()
                .enumerate()
                .map(|(i, data)| WritePage { id: i as u64, data })
                .collect();
            store.write_pages(&wps).unwrap();
            store.sync_data().unwrap();

            let outer_ids: Vec<PageId> = (0..80).rev().collect();
            let mut outer_seen = 0usize;
            let mut nested_ok = false;
            let st_inner = Arc::clone(&store);
            store
                .read_pages_streaming(&outer_ids, &mut |idx, outcome| {
                    let pid = outer_ids[idx];
                    verify_pattern_page(&outcome.unwrap(), pid, 13);
                    outer_seen += 1;
                    if outer_seen == 1 {
                        // Nested single-page + multi-page reads targeting unresolved Chunk-2
                        // sibling pages of outer_ids!
                        let sibling = outer_ids[outer_ids.len() - 1];
                        let single = st_inner.read_pages(&[sibling]).unwrap();
                        verify_pattern_page(single.outcomes[0].as_ref().unwrap(), sibling, 13);
                        let multi = st_inner.read_pages(&[pid, sibling, 95]).unwrap();
                        verify_pattern_page(multi.outcomes[0].as_ref().unwrap(), pid, 13);
                        verify_pattern_page(multi.outcomes[1].as_ref().unwrap(), sibling, 13);
                        verify_pattern_page(multi.outcomes[2].as_ref().unwrap(), 95, 13);
                        nested_ok = true;
                    }
                })
                .unwrap();
            assert_eq!(outer_seen, outer_ids.len());
            assert!(nested_ok);
        }
        Err(IoError::DirectIoUnsupported(_)) => {}
        Err(e) => panic!("unexpected error creating O_DIRECT store for reentrancy test: {e}"),
    }

    // 2. Short & duplicate streaming PageStore must fail closed with UnexpectedEof in
    //    admit_missing_leaves_cancellable_serial.
    struct ShortStreamingStore {
        inner: Arc<FaultInjectingMemoryStore>,
    }
    impl PageStore for ShortStreamingStore {
        fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
            self.inner.read_pages(ids)
        }
        fn read_pages_streaming(
            &self,
            ids: &[PageId],
            on_page: &mut dyn FnMut(usize, Result<Arc<AlignedPage>, IoError>),
        ) -> Result<(), IoError> {
            let batch = self.inner.read_pages(ids)?;
            // Deliver index 0 twice and omit trailing indices!
            if let Some(first) = batch.outcomes.into_iter().next() {
                if let Ok(ref p) = first {
                    on_page(0, Ok(Arc::clone(p)));
                }
                on_page(0, first);
            }
            Ok(())
        }
        fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError> {
            self.inner.write_pages(pages)
        }
        fn sync_data(&self) -> Result<(), IoError> {
            self.inner.sync_data()
        }
        fn ensure_len(&self, pages: u64) -> Result<(), IoError> {
            self.inner.ensure_len(pages)
        }
        fn len_bytes(&self) -> Result<u64, IoError> {
            self.inner.len_bytes()
        }
        fn instance_id(&self) -> u64 {
            self.inner.instance_id()
        }
        fn stats(&self) -> IoStatsSnapshot {
            self.inner.stats()
        }
        fn reset_stats(&self) {
            self.inner.reset_stats()
        }
    }

    let mem = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"short-stream-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create(
        mem.clone(),
        Config {
            cache_bytes: 0,
            auto_checkpoint: false,
            ..Default::default()
        },
        genesis,
        None,
    )
    .unwrap();
    let b1 = BlockId {
        number: 1,
        hash: keccak256(b"short-stream-b1"),
        state_root: keccak256(b"short-stream-r1"),
    };
    let updates: Vec<PathUpdate> = (0..250u64)
        .map(|i| PathUpdate::FlatAccount {
            account: AccountHash(keccak256(&i.to_le_bytes())),
            state: Some(AccountState {
                nonce: i + 1,
                balance: U256::from_u64(i + 1),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        })
        .collect();
    db.commit_block(StateDiff {
        parent: genesis,
        block: b1,
        state_updates: updates,
        storage_updates: vec![],
        wiped_storages: vec![],
    })
    .unwrap();
    db.checkpoint_through(b1.hash).unwrap();
    let root_batch = mem.read_pages(&[0, 1]).unwrap();
    let r0 = RootPage::decode(root_batch.outcomes[0].as_ref().unwrap(), 0).ok();
    let r1 = RootPage::decode(root_batch.outcomes[1].as_ref().unwrap(), 1).ok();
    let winner = [r0, r1]
        .into_iter()
        .flatten()
        .max_by_key(|r| r.generation)
        .expect("valid durable root page");
    let root = winner.physical_root;
    let next_id = winner.next_id;
    let fresh_cache = S3FifoPageCache::new(1024 * 1024);
    let leaves = ethrexdb::tree::collect_keys_leaves_frontier(
        root,
        next_id,
        &(0..250u64)
            .map(|i| ethrexdb::DbKey::flat_account(AccountHash(keccak256(&i.to_le_bytes()))))
            .collect::<Vec<_>>(),
        mem.as_ref(),
        &fresh_cache,
        None,
    )
    .unwrap()
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    assert!(leaves.len() >= 2);
    fresh_cache.clear();

    let short_store = ShortStreamingStore { inner: mem };
    let res = ethrexdb::tree::admit_missing_leaves_cancellable_serial(
        next_id,
        leaves,
        &short_store,
        &fresh_cache,
        false,
        None,
    );
    assert!(
        matches!(res, Err(ethrexdb::TreeError::Io(IoError::UnexpectedEof { .. }))),
        "short/duplicate streaming store must fail closed with UnexpectedEof, got {res:?}"
    );
}

#[test]
fn streaming_nonblocking_cache_admit_breaks_cross_thread_shard_read_lock_cycle() {
    use ethrexdb::cache::CacheKey;
    use ethrexdb::{
        AccountHash, AccountState, BlockId, Config, Database, DbKey, EMPTY_KECCAK_HASH,
        EMPTY_TRIE_HASH, PathUpdate, RootPage, S3FifoPageCache, StateDiff, U256, keccak256,
    };
    use std::sync::Barrier;

    let dir = tempdir().unwrap();
    let path = dir.path().join("cache_lock_cycle.db");
    let store = match IoUringDirectStore::create_new(&path, 64, 2) {
        Ok(s) => Arc::new(s),
        Err(IoError::DirectIoUnsupported(_)) => return,
        Err(e) => panic!("failed to create O_DIRECT store: {e}"),
    };

    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"cycle-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create(
        store.clone(),
        Config {
            cache_bytes: 4 * 1024 * 1024,
            auto_checkpoint: false,
            ..Default::default()
        },
        genesis,
        None,
    )
    .unwrap();
    let b1 = BlockId {
        number: 1,
        hash: keccak256(b"cycle-b1"),
        state_root: keccak256(b"cycle-r1"),
    };
    let accts: Vec<AccountHash> = (0..600u64)
        .map(|i| AccountHash(keccak256(&i.to_le_bytes())))
        .collect();
    let updates: Vec<PathUpdate> = accts
        .iter()
        .enumerate()
        .map(|(i, &a)| PathUpdate::FlatAccount {
            account: a,
            state: Some(AccountState {
                nonce: i as u64 + 1,
                balance: U256::from_u64(i as u64 + 1),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        })
        .collect();
    db.commit_block(StateDiff {
        parent: genesis,
        block: b1,
        state_updates: updates,
        storage_updates: vec![],
        wiped_storages: vec![],
    })
    .unwrap();
    db.checkpoint_through(b1.hash).unwrap();

    let root_batch = store.read_pages(&[0, 1]).unwrap();
    let winner = [
        RootPage::decode(root_batch.outcomes[0].as_ref().unwrap(), 0).ok(),
        RootPage::decode(root_batch.outcomes[1].as_ref().unwrap(), 1).ok(),
    ]
    .into_iter()
    .flatten()
    .max_by_key(|r| r.generation)
    .expect("valid durable root");

    let keys: Vec<DbKey> = accts.iter().map(|&a| DbKey::flat_account(a)).collect();
    let cache = Arc::new(S3FifoPageCache::new(4 * 1024 * 1024));
    let leaves = ethrexdb::tree::collect_keys_leaves_frontier(
        winner.physical_root,
        winner.next_id,
        &keys,
        store.as_ref(),
        &cache,
        None,
    )
    .unwrap()
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    assert!(leaves.len() >= 8);

    // Pre-populate ONE sentinel page in EVERY shard (by inserting 256 synthetic keys) so Thread B
    // can deterministically hold a shard read lock while invoking `store.read_pages` on cold leaves
    // concurrently streamed by Thread A!
    let sentinel_page = Arc::new(AlignedPage::zeroed());
    let instance_id = store.instance_id();
    let sentinel_keys: Vec<CacheKey> = (0..256u64)
        .map(|k| CacheKey {
            instance_id: instance_id ^ 0xDEAD_BEEF,
            page_id: k,
            birth_generation: 0,
        })
        .collect();
    for &sk in &sentinel_keys {
        cache.insert_arc(sk, Arc::clone(&sentinel_page), 0);
    }

    let leaf_pids: Vec<PageId> = leaves.iter().map(|r| r.id).collect();
    let barrier = Arc::new(Barrier::new(2));
    let st_a = Arc::clone(&store);
    let cache_a = Arc::clone(&cache);
    let b_a = Arc::clone(&barrier);
    let keys_a = keys.clone();

    let t_a = std::thread::spawn(move || {
        for _ in 0..8 {
            b_a.wait();
            let mut found = 0usize;
            let _ = ethrexdb::tree::multi_get_with(
                winner.physical_root,
                winner.next_id,
                &keys_a,
                st_a.as_ref(),
                &cache_a,
                |_pos, res| {
                    if res.unwrap().is_some() {
                        found += 1;
                    }
                },
            );
            assert_eq!(found, keys_a.len());
        }
    });

    let st_b = Arc::clone(&store);
    let cache_b = Arc::clone(&cache);
    let b_b = Arc::clone(&barrier);
    let t_b = std::thread::spawn(move || {
        for round in 0..8usize {
            b_b.wait();
            // Hold a cache shard read lock while issuing direct `store.read_pages` calls on pages
            // concurrently streamed by Thread A (exercises DeferredCacheAdmits non-blocking path).
            for &sk in sentinel_keys.iter().skip((round * 17) % 64).take(64) {
                let _ = cache_b.get_with(sk, |_p| {
                    let pid = leaf_pids[round % leaf_pids.len()];
                    let res = st_b.read_pages(&[pid]).unwrap();
                    assert!(res.outcomes[0].is_ok());
                });
            }
        }
    });

    t_a.join().expect("streaming reader A must not deadlock");
    t_b.join().expect("shard-holding reader B must not deadlock");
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
