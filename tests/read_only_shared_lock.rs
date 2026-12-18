#![forbid(unsafe_code)]

use std::sync::Arc;

use ethrexdb::{
    AccountState, At, BlockId, BranchLimits, CodeSlab, Config, Database, DbError,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexAccountUpdate, H256, IoError, PosixFileStore,
    U256, build_flat_block_update_from_account_updates, keccak256,
};

#[test]
fn read_only_shared_lock_allows_concurrent_readers_blocks_writer_and_branches_zero_write() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("ethrexdb.dat");
    let code_path = dir.path().join("ethrexdb.code");

    let addr = [0x42u8; 20];
    let bytecode = b"\x60\x2a\x60\x00\x52\x60\x20\x60\x00\xf3";
    let code_hash = keccak256(bytecode);

    // 1. Create and populate a v6 database + CodeSlab, then close writer cleanly.
    {
        let store = Arc::new(PosixFileStore::create_new(&db_path).expect("create db"));
        let genesis = BlockId {
            number: 0,
            hash: H256::ZERO,
            state_root: EMPTY_TRIE_HASH,
        };
        let db = Database::create_v6(store, Config::default(), genesis).expect("create_v6");
        let updates = vec![EthrexAccountUpdate {
            address: addr,
            removed: false,
            info: Some(AccountState {
                nonce: 7,
                balance: U256::from_u64(1_000_000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash,
            }),
            removed_storage: false,
            added_storage: vec![(H256([0x01u8; 32]), U256::from_u64(99))],
        }];
        let block1_hash = H256([0x11u8; 32]);
        let flat = build_flat_block_update_from_account_updates(genesis, 1, block1_hash, &updates);
        db.commit_flat_v2(flat).expect("commit block 1");
        db.checkpoint_through(block1_hash).expect("checkpoint block 1");
        db.shutdown().expect("shutdown writer");

        let slab = CodeSlab::open_or_create(&code_path, 4 * 1024 * 1024).expect("create slab");
        slab.put(code_hash, bytecode).expect("put code");
        slab.sync_and_save_index().expect("sync slab");
    }

    let db_before = std::fs::read(&db_path).expect("read db before");
    let code_before = std::fs::read(&code_path).expect("read code before");

    // 2. Open two concurrent read-only readers under LOCK_SH simultaneously.
    let ro_store_1 = Arc::new(
        PosixFileStore::open_read_only_shared_lock(&db_path).expect("open ro1 with LOCK_SH"),
    );
    let ro_store_2 = Arc::new(
        PosixFileStore::open_read_only_shared_lock(&db_path).expect("open ro2 with LOCK_SH"),
    );
    let db1 = Database::open_read_only(ro_store_1, Config::default()).expect("db1 ro");
    let db2 = Database::open_read_only(ro_store_2, Config::default()).expect("db2 ro");
    assert!(db1.is_read_only());
    assert!(db2.is_read_only());

    let slab1 = CodeSlab::open_read_only(&code_path, 4 * 1024 * 1024).expect("slab1 ro");
    let slab2 = CodeSlab::open_read_only(&code_path, 4 * 1024 * 1024).expect("slab2 ro");
    assert!(slab1.is_read_only());
    assert_eq!(slab1.get(code_hash).unwrap().unwrap().as_ref(), bytecode);
    assert_eq!(slab2.get(code_hash).unwrap().unwrap().as_ref(), bytecode);

    // 3. While LOCK_SH readers are open, any exclusive writer MUST fail closed with FileLocked!
    assert!(matches!(
        PosixFileStore::open(&db_path),
        Err(IoError::FileLocked)
    ));
    assert!(matches!(
        CodeSlab::open_or_create(&code_path, 4 * 1024 * 1024),
        Err(DbError::Io(IoError::FileLocked))
    ));

    // 4. Mutating calls on read-only DB / CodeSlab fail closed with PermissionDenied.
    assert!(matches!(
        db1.checkpoint_through(db1.head_block().hash),
        Err(DbError::Io(IoError::Os(e))) if e.kind() == std::io::ErrorKind::PermissionDenied
    ));
    assert!(matches!(
        slab1.put(keccak256(b"\x00"), b"\x00"),
        Err(DbError::Io(IoError::Os(e))) if e.kind() == std::io::ErrorKind::PermissionDenied
    ));

    // 5. Private CoW StateBranch fork works on read-only Database and computes a new real state root!
    let base_root = db1.head_block().state_root;
    let branch = db1
        .begin_branch(At::Head, BranchLimits::default())
        .expect("begin_branch on ro db");
    let fork_updates = vec![EthrexAccountUpdate {
        address: addr,
        removed: false,
        info: Some(AccountState {
            nonce: 8,
            balance: U256::from_u64(5_000_000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash,
        }),
        removed_storage: false,
        added_storage: vec![(H256([0x01u8; 32]), U256::from_u64(777))],
    }];
    let delta = build_flat_block_update_from_account_updates(
        branch.block(),
        2,
        H256([0x22u8; 32]),
        &fork_updates,
    );
    let child = branch.fork().apply(&delta).expect("apply delta on ro branch");
    assert_ne!(child.state_root(), base_root);
    assert_ne!(child.state_root(), EMPTY_TRIE_HASH);

    // Original branch is completely unaffected.
    assert_eq!(branch.state_root(), base_root);

    db1.shutdown().expect("shutdown db1");
    db2.shutdown().expect("shutdown db2");
    drop(child);
    drop(branch);
    drop(db1);
    drop(db2);
    drop(slab1);
    drop(slab2);

    // 6. Verify ZERO bytes changed on disk.
    assert_eq!(db_before, std::fs::read(&db_path).expect("read db after"));
    assert_eq!(
        code_before,
        std::fs::read(&code_path).expect("read code after")
    );

    // 7. Once readers drop, writer acquires LOCK_EX cleanly, and reader then fails closed!
    let writer_store = PosixFileStore::open(&db_path).expect("writer acquires LOCK_EX");
    assert!(matches!(
        PosixFileStore::open_read_only_shared_lock(&db_path),
        Err(IoError::FileLocked)
    ));
    drop(writer_store);
    let _ = EMPTY_KECCAK_HASH;
}


#[test]
fn read_only_db_blocks_v2_session_compaction_and_sidecar_saves() {
    let dir = tempfile::tempdir().unwrap();
    let dat = dir.path().join("ethrexdb.dat");
    {
        let store = Arc::new(PosixFileStore::create_new(&dat).unwrap());
        let db = Database::create_v6(store, Config::default(), BlockId::default()).unwrap();
        db.shutdown().unwrap();
    }
    let ro_store = Arc::new(PosixFileStore::open_read_only_shared_lock(&dat).unwrap());
    let ro = Arc::new(Database::open_read_only(ro_store, Config::default()).unwrap());
    let head = ro.head_block();
    assert!(ro.begin_v2_block_session(head, head.number + 1, H256([0x11; 32])).is_err());
    assert!(ro.begin_v2_block_session_owned(head, head.number + 1, H256([0x12; 32])).is_err());
    assert!(ro.compact_underfilled_pages(50, 1).is_err());
    assert!(ro.save_storage_filter(&dir.path().join("nope.sflt")).is_err());
    assert!(ro.save_leaf_directory(&dir.path().join("nope.lidx")).is_err());
    assert!(!dir.path().join("nope.sflt").exists());
    assert!(!dir.path().join("nope.lidx").exists());
}

#[test]
fn read_only_shared_lock_concurrent_handoff_and_snapshot_outliving_db() {
    use std::sync::mpsc::sync_channel;
    use std::time::Duration;

    let dir = tempfile::tempdir().expect("tempdir");
    let dat = dir.path().join("ethrexdb_handoff.dat");
    let addr = [0x99u8; 20];
    {
        let store = Arc::new(PosixFileStore::create_new(&dat).expect("create db"));
        let genesis = BlockId {
            number: 0,
            hash: H256::ZERO,
            state_root: EMPTY_TRIE_HASH,
        };
        let db = Database::create_v6(store, Config::default(), genesis).expect("create_v6");
        let updates = vec![EthrexAccountUpdate {
            address: addr,
            removed: false,
            info: Some(AccountState {
                nonce: 3,
                balance: U256::from_u64(42_000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
            removed_storage: false,
            added_storage: Vec::new(),
        }];
        let b1 = H256([0x33u8; 32]);
        let flat = build_flat_block_update_from_account_updates(genesis, 1, b1, &updates);
        db.commit_flat_v2(flat).expect("commit block 1");
        db.checkpoint_through(b1).expect("checkpoint block 1");
        db.shutdown().expect("shutdown");
    }

    // Spawn 2 concurrent read-only openers that each capture a `ReadSnapshot` and DROP their
    // `Database` while keeping the `ReadSnapshot` alive; verify `LOCK_SH` remains held until the
    // very last `ReadSnapshot` drops, blocking exclusive writers throughout, and then hands off
    // cleanly to an exclusive writer!
    let wait = Duration::from_secs(10);
    let (r1_ready_tx, r1_ready_rx) = sync_channel::<()>(1);
    let (r2_ready_tx, r2_ready_rx) = sync_channel::<()>(1);
    let (r1_drop_tx, r1_drop_rx) = sync_channel::<()>(1);
    let (r2_drop_tx, r2_drop_rx) = sync_channel::<()>(1);

    let dat1 = dat.clone();
    let t1 = std::thread::spawn(move || {
        let store = Arc::new(PosixFileStore::open_read_only_shared_lock(&dat1).unwrap());
        let db = Database::open_read_only(store, Config::default()).unwrap();
        let snap = db.begin_read(At::Head).unwrap();
        // Drop `Database` BEFORE releasing `ReadSnapshot`: `snap` still holds `Arc<PageStore>` +
        // `Arc<StoreLease>`, so `LOCK_SH` must stay held!
        drop(db);
        let acct = snap.account(ethrexdb::AccountHash(keccak256(&addr))).unwrap();
        assert_eq!(acct.unwrap().nonce, 3);
        let _ = r1_ready_tx.send(());
        r1_drop_rx.recv_timeout(wait).expect("r1 drop signal");
        drop(snap);
    });

    let dat2 = dat.clone();
    let t2 = std::thread::spawn(move || {
        let store = Arc::new(PosixFileStore::open_read_only_shared_lock(&dat2).unwrap());
        let db = Database::open_read_only(store, Config::default()).unwrap();
        let snap = db.begin_read(At::Head).unwrap();
        drop(db);
        let acct = snap.account(ethrexdb::AccountHash(keccak256(&addr))).unwrap();
        assert_eq!(acct.unwrap().nonce, 3);
        let _ = r2_ready_tx.send(());
        r2_drop_rx.recv_timeout(wait).expect("r2 drop signal");
        drop(snap);
    });

    r1_ready_rx.recv_timeout(wait).expect("r1 ready");
    r2_ready_rx.recv_timeout(wait).expect("r2 ready");

    // While BOTH snapshots outlive their dropped Databases, exclusive writer MUST fail closed!
    assert!(matches!(PosixFileStore::open(&dat), Err(IoError::FileLocked)));

    // Drop reader 1's snapshot; reader 2's snapshot STILL holds LOCK_SH -> writer still blocked!
    let _ = r1_drop_tx.send(());
    t1.join().expect("t1 join");
    assert!(matches!(PosixFileStore::open(&dat), Err(IoError::FileLocked)));

    // Drop the last reader's snapshot -> writer MUST now acquire LOCK_EX cleanly!
    let _ = r2_drop_tx.send(());
    t2.join().expect("t2 join");
    let writer = PosixFileStore::open(&dat).expect("writer acquires LOCK_EX after last snapshot");
    assert!(matches!(
        PosixFileStore::open_read_only_shared_lock(&dat),
        Err(IoError::FileLocked)
    ));
    drop(writer);
}
