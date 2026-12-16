use std::sync::Arc;

use ethrexdb::{
    AccountHash, AccountState, AlignedPage, At, BlockId, Config, Database, EMPTY_TRIE_HASH,
    FaultInjectingMemoryStore, InjectedFault, IoError, PAGE_SIZE, PageStore, PathUpdate,
    PosixFileStore, SlotHash, StateDiff, U256, WritePage, keccak256,
};

#[cfg(target_os = "linux")]
use ethrexdb::IoUringDirectStore;

fn run_backend_logical_suite(store: Arc<dyn PageStore>) {
    // Write 16 identifiable 4 KiB pages, sync, and read back with duplicates,
    // reverse order, and out-of-bounds missing page.
    store.ensure_len(16).unwrap();
    let mut pages = Vec::new();
    for id in 0..16u64 {
        let mut p = AlignedPage::zeroed();
        for chunk in p.0.as_chunks_mut::<8>().0 {
            chunk.copy_from_slice(&id.to_le_bytes());
        }
        pages.push((id, p));
    }
    let wps: Vec<WritePage<'_>> = pages
        .iter()
        .map(|(id, p)| WritePage { id: *id, data: p })
        .collect();
    store.write_pages(&wps).unwrap();
    store.sync_data().unwrap();

    // Reverse order + duplicate + missing page 999
    let query = [15, 3, 7, 3, 0, 999, 12];
    let batch = store.read_pages(&query).unwrap();
    assert_eq!(batch.outcomes.len(), query.len());
    for (&id, outcome) in query.iter().zip(batch.outcomes) {
        if id == 999 {
            assert!(matches!(outcome, Err(IoError::UnexpectedEof { page_id: 999, .. })));
        } else {
            let page = outcome.unwrap();
            assert_eq!(&page.0[..8], &id.to_le_bytes());
            assert_eq!(&page.0[PAGE_SIZE - 8..], &id.to_le_bytes());
        }
    }
}

#[test]
fn logical_io_suite_fault_memory_and_posix() {
    run_backend_logical_suite(Arc::new(FaultInjectingMemoryStore::new()));

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("posix.db");
    let posix = Arc::new(PosixFileStore::create_new(&path).unwrap());
    // Exclusive lock must reject a concurrent second open!
    assert!(matches!(PosixFileStore::open(&path), Err(IoError::FileLocked)));
    run_backend_logical_suite(posix);
}

#[test]
fn buffered_latency_counts_only_point_reads_and_survives_stats_resets() {
    fn check(store: &dyn PageStore) {
        store.ensure_len(2).unwrap();
        assert_eq!(store.buffered_point_reads(), Some((0, 0)));
        store.read_pages(&[0, 1]).unwrap();
        assert_eq!(store.buffered_point_reads(), Some((0, 0)));
        assert!(store.read_pages(&[0]).unwrap().outcomes[0].is_ok());
        let (points, slow) = store.buffered_point_reads().unwrap();
        assert_eq!(points, 1);
        assert!(slow <= 1);
        store.reset_stats();
        assert_eq!(store.buffered_point_reads(), Some((points, slow)));
        store
            .read_pages_streaming(&[5], &mut |_, result| assert!(result.is_err()))
            .unwrap();
        assert_eq!(store.buffered_point_reads(), Some((2, slow + 1)));
    }

    let dir = tempfile::tempdir().unwrap();
    check(&PosixFileStore::create_new(dir.path().join("points.db")).unwrap());
    #[cfg(target_os = "linux")]
    check(&IoUringDirectStore::create_new_buffered(dir.path().join("buffered.db"), 64, 1).unwrap());
}

#[test]
fn per_page_read_error_isolation_preserves_independent_batch_results() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"g"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create(
        store.clone(),
        Config {
            cache_bytes: 0,
            auto_checkpoint: false,
            ..Default::default()
        },
        genesis,
        None,
    )
    .unwrap();

    // Insert enough accounts to span multiple leaf pages (height >= 2).
    let b1 = BlockId {
        number: 1,
        hash: keccak256(b"b1"),
        state_root: keccak256(b"r1"),
    };
    let accts: Vec<AccountHash> = (0..400u64)
        .map(|i| AccountHash(keccak256(&i.to_le_bytes())))
        .collect();
    let updates: Vec<PathUpdate> = accts
        .iter()
        .enumerate()
        .map(|(i, &a)| PathUpdate::FlatAccount {
            account: a,
            state: Some(AccountState {
                nonce: i as u64 + 1,
                balance: U256::from_u64(i as u64 * 10 + 1),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: ethrexdb::EMPTY_KECCAK_HASH,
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
    let stats = db.tree_stats().unwrap();
    assert!(stats.leaf_pages >= 3, "need multiple leaf pages to test isolation");

    // Inject a read error on ONE live leaf page of gen 1 (page_id 2 was retired genesis empty leaf;
    // page_id 3 is the first allocated leaf page in gen 1).
    let fault_page = 3u64;
    store.set_read_fault(fault_page, Some(InjectedFault::IoError("simulated EIO".into())));
    let snap = db.begin_read(At::Head).unwrap();
    let batch = snap.multi_get_accounts(&accts);
    let ok_count = batch.iter().filter(|r| r.is_ok()).count();
    let err_count = batch.iter().filter(|r| r.is_err()).count();
    assert!(ok_count > 0, "independent leaf pages must still succeed");
    assert!(err_count > 0, "keys on faulted leaf page must report error");
}

#[cfg(target_os = "linux")]
#[test]
fn linux_io_uring_direct_256_pages_in_single_enter_and_cross_backend_reopen() {
    // Use a real directory on disk (ext4/xfs on Linux; skip cleanly if O_DIRECT rejected e.g. tmpfs)
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let raw_path = dir.path().join("uring_raw.db");
    let store = match IoUringDirectStore::create_new(&raw_path, 512, 1) {
        Ok(s) => Arc::new(s),
        Err(IoError::DirectIoUnsupported(reason)) => {
            eprintln!("Skipping O_DIRECT test: {reason}");
            return;
        }
        Err(e) => panic!("unexpected error creating IoUringDirectStore: {e}"),
    };

    assert_eq!(store.buffered_point_reads(), None);
    run_backend_logical_suite(store.clone());

    // Populate 300 distinct pages, then read 256 distinct pages in ONE read_pages call
    // and assert 256 independent READ SQEs submitted in exactly 1 io_uring_enter!
    store.ensure_len(300).unwrap();
    let mut pages = Vec::with_capacity(300);
    for id in 0..300u64 {
        let mut p = AlignedPage::zeroed();
        p.0[0..8].copy_from_slice(&id.to_le_bytes());
        p.0[PAGE_SIZE - 8..].copy_from_slice(&(id ^ 0xaa55_aa55).to_le_bytes());
        pages.push((id, p));
    }
    let wps: Vec<WritePage<'_>> = pages
        .iter()
        .map(|(id, p)| WritePage { id: *id, data: p })
        .collect();
    store.write_pages(&wps).unwrap();
    store.sync_data().unwrap();

    store.reset_stats();
    let ids: Vec<u64> = (10..266).rev().collect(); // 256 distinct pages in reverse order!
    let batch = store.read_pages(&ids).unwrap();
    let io_stats = store.stats();
    assert_eq!(batch.outcomes.len(), 256);
    for (&id, outcome) in ids.iter().zip(batch.outcomes) {
        let p = outcome.unwrap();
        assert_eq!(&p.0[0..8], &id.to_le_bytes());
        assert_eq!(&p.0[PAGE_SIZE - 8..], &(id ^ 0xaa55_aa55).to_le_bytes());
    }
    assert_eq!(io_stats.uring_sqes_submitted, 256);
    assert_eq!(
        io_stats.uring_enters, 1,
        "256 cold 4 KiB O_DIRECT reads must submit and wait in 1 io_uring_enter"
    );
    assert_eq!(io_stats.uring_extra_enters, 0);

    // Cross-backend reopen proof: create DB with PosixFileStore, reopen & read with IoUringDirectStore!
    let db_path = dir.path().join("cross_backend.db");
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"cross-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let a = AccountHash(keccak256(b"acct-cross"));
    let s = SlotHash(keccak256(b"slot-cross"));
    let b1 = BlockId {
        number: 1,
        hash: keccak256(b"cross-b1"),
        state_root: keccak256(b"cross-r1"),
    };
    {
        let posix = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let db = Database::create(posix, Config::default(), genesis, None).unwrap();
        db.commit_block(StateDiff {
            parent: genesis,
            block: b1,
            state_updates: vec![PathUpdate::FlatAccount {
                account: a,
                state: Some(AccountState {
                    nonce: 77,
                    balance: U256::from_u64(123_456),
                    ..Default::default()
                }),
            }],
            storage_updates: vec![(
                a,
                vec![PathUpdate::FlatStorage {
                    slot: s,
                    value: Some(U256::from_u64(999_999)),
                }],
            )],
            wiped_storages: vec![],
        })
        .unwrap();
        db.checkpoint_through(b1.hash).unwrap();
    }

    // Reopen exact same image via IoUringDirectStore!
    let uring_store = Arc::new(IoUringDirectStore::open(&db_path, 512, 1).unwrap());
    let db_uring = Database::open(uring_store, Config::default()).unwrap();
    assert_eq!(db_uring.durable_head().block, b1);
    let snap = db_uring.begin_read(At::Head).unwrap();
    assert_eq!(snap.account(a).unwrap().unwrap().nonce, 77);
    assert_eq!(snap.storage(a, s).unwrap(), Some(U256::from_u64(999_999)));
    assert!(db_uring.audit_allocator().is_ok());
}

#[test]
fn posix_concurrent_streams_preserve_indices_errors_and_telemetry() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stream.db");
    let store = Arc::new(PosixFileStore::create_new(&path).unwrap());
    run_backend_logical_suite(store.clone());
    store.reset_stats();

    let mut ids: Vec<_> = (0..127).map(|i| (i * 7) % 16).collect();
    ids.insert(1, 999);
    ids.push(u64::MAX);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for n in [0, 1, 3, 4, ids.len()] {
                    let mut seen = vec![false; n];
                    let caller = std::thread::current().id();
                    store.read_pages_streaming(&ids[..n], &mut |i, result| {
                        assert_eq!(std::thread::current().id(), caller);
                        assert!(!std::mem::replace(&mut seen[i], true));
                        match ids[i] {
                            999 => assert!(matches!(result, Err(IoError::UnexpectedEof { page_id: 999, .. }))),
                            u64::MAX => assert!(matches!(result, Err(IoError::OffsetOverflow(u64::MAX)))),
                            id => assert_eq!(&result.unwrap().0[..8], &id.to_le_bytes()),
                        }
                    }).unwrap();
                    assert!(seen.into_iter().all(|v| v));
                }
            });
        }
    });
    let stats = store.stats();
    assert_eq!(stats.read_calls, 8 * 5);
    assert_eq!(stats.read_pages_requested, 8 * (8 + 129));
    assert_eq!(stats.read_pages_completed, 8 * (6 + 127));
    assert_eq!(stats.read_bytes, stats.read_pages_completed * PAGE_SIZE as u64);
    drop(store);
    PosixFileStore::open(path).unwrap();
}
