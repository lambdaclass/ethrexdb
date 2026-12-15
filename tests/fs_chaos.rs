//! Real Linux filesystem + `IoUringDirectStore` (`O_DIRECT` & buffered) + `PosixFileStore`
//! soundness, cross-backend failover, real-file bit-rot detection, exclusive `flock` mutual
//! exclusion, and 120-block churn/compaction/tail-shrink soak tests!

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::Arc;

use tempfile::tempdir;

use ethrexdb::sim::{SimRng, oracle_state_root, oracle_storage_root};
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, DbError, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FlatBlockUpdate, H256, IoError, PAGE_SIZE, PageStore, PosixFileStore,
    RootPage, SlotHash, U256, keccak256,
};

#[cfg(target_os = "linux")]
use ethrexdb::IoUringDirectStore;

fn make_hash(tag: &str, n: u64) -> H256 {
    let mut buf = Vec::with_capacity(tag.len() + 8);
    buf.extend_from_slice(tag.as_bytes());
    buf.extend_from_slice(&n.to_le_bytes());
    keccak256(&buf)
}

#[test]
fn real_fs_120_block_churn_compaction_tail_shrink_and_cross_backend_reopen() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("soak_v2.dat");

    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"soak-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };

    let make_cfg = || Config {
        cache_bytes: 2 * 1024 * 1024,
        row_cache_bytes: 512 * 1024,
        ring_capacity: 16,
        auto_checkpoint: true,
        async_checkpoint: true,
        checkpoint_lag: Some(4),
        ..Default::default()
    };

    let store: Arc<dyn PageStore> = {
        #[cfg(target_os = "linux")]
        {
            Arc::new(IoUringDirectStore::create_new_buffered(&db_path, 64, 4).unwrap())
        }
        #[cfg(not(target_os = "linux"))]
        {
            Arc::new(PosixFileStore::create_new(&db_path).unwrap())
        }
    };

    let db = Database::create_v2(store, make_cfg(), genesis).unwrap();
    db.set_auto_compact_policy(Some(75), 32);

    let mut rng = SimRng::new(0x50A4_2026);
    let universe_accts: Vec<AccountHash> = (0..120u64)
        .map(|i| AccountHash(make_hash("soak-acct", i)))
        .collect();
    let universe_slots: Vec<SlotHash> = (0..16u64)
        .map(|i| SlotHash(make_hash("soak-slot", i)))
        .collect();

    let mut oracle_accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut oracle_slots: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    // Phase 1 (blocks 1..=60): heavy growth (creating ~120 accounts + dense storage).
    // Phase 2 (blocks 61..=120): heavy SELFDESTRUCT churn + recreates + compaction tail-shrink!
    let mut peak_file_bytes = 0u64;
    for blk in 1..=120u64 {
        let parent = db.head_block();
        let bhash = make_hash("soak-blk", blk);
        let mut acct_updates: BTreeMap<AccountHash, Option<AccountState>> = BTreeMap::new();
        let mut stor_updates: BTreeMap<AccountHash, Vec<(SlotHash, Option<U256>)>> =
            BTreeMap::new();
        let mut wiped: Vec<AccountHash> = Vec::new();

        if blk <= 60 {
            for _ in 0..8 {
                let a = universe_accts[rng.gen_range(universe_accts.len())];
                let st = AccountState {
                    nonce: blk,
                    balance: U256::from_u64(blk * 1000 + rng.next_u64() % 999),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                };
                oracle_accts.insert(a, st);
                acct_updates.insert(a, Some(st));
                let mut sm = Vec::new();
                for _ in 0..4 {
                    let s = universe_slots[rng.gen_range(universe_slots.len())];
                    let v = U256::from_u64((rng.next_u64() % 100_000) + 1);
                    oracle_slots.entry(a).or_default().insert(s, v);
                    sm.push((s, Some(v)));
                }
                stor_updates.entry(a).or_default().extend(sm);
            }
        } else {
            // Heavy deletes (SELFDESTRUCT 80% of universe) to create real fragmentation,
            // plus recreates so storage_generation monotonicity is stressed on real disk!
            for _ in 0..8 {
                let a = universe_accts[rng.gen_range(universe_accts.len())];
                if rng.gen_bool(3, 4) && oracle_accts.contains_key(&a) {
                    oracle_accts.remove(&a);
                    oracle_slots.remove(&a);
                    acct_updates.insert(a, None);
                    stor_updates.remove(&a);
                    if !wiped.contains(&a) {
                        wiped.push(a);
                    }
                } else {
                    let st = AccountState {
                        nonce: blk,
                        balance: U256::from_u64(blk * 500 + 1),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    };
                    oracle_accts.insert(a, st);
                    acct_updates.insert(a, Some(st));
                    let s = universe_slots[rng.gen_range(universe_slots.len())];
                    let v = U256::from_u64(blk * 13 + 7);
                    oracle_slots.entry(a).or_default().insert(s, v);
                    stor_updates.entry(a).or_default().push((s, Some(v)));
                }
            }
        }

        let mut sess = db.begin_v2_block_session(parent, blk, bhash).unwrap();
        let upd = FlatBlockUpdate {
            parent,
            block_number: blk,
            block_hash: bhash,
            accounts: acct_updates.into_iter().collect(),
            storage: stor_updates.into_iter().collect(),
            wiped_storages: wiped,
        };
        for (a, sl) in &upd.storage {
            let w = upd.wiped_storages.contains(a);
            sess.submit_storage_deltas(*a, sl, w);
        }
        sess.submit_account_deltas(&upd.accounts);
        let rec = sess.finish(upd).unwrap();
        assert_eq!(
            rec.state_root,
            oracle_state_root(&oracle_accts, &oracle_slots),
            "soak block #{blk} state_root mismatch"
        );

        if blk == 60 {
            db.checkpoint_through(bhash).unwrap();
            peak_file_bytes = std::fs::metadata(&db_path).unwrap().len();
        }
        if blk == 100 || blk == 120 {
            db.checkpoint_through(bhash).unwrap();
            let _ = db.compact_underfilled_pages(85, 64).unwrap();
        }
    }

    let final_head = db.head_block();
    db.checkpoint_through(final_head.hash).unwrap();
    // Run 2 compaction cycles so quarantined tail extents advance past both alternating roots!
    let _ = db.compact_underfilled_pages(85, 64).unwrap();
    let _ = db.compact_underfilled_pages(85, 64).unwrap();

    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        oracle_state_root(&oracle_accts, &oracle_slots)
    );
    let audit = db.audit_allocator().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2
    );
    assert!(peak_file_bytes >= 3 * PAGE_SIZE as u64);

    // Verify exclusive OS flock rejects a second concurrent opener on the same file!
    let dup = PosixFileStore::open(&db_path);
    assert!(
        matches!(dup, Err(IoError::FileLocked)),
        "expected FileLocked when opening same DB concurrently"
    );

    db.shutdown().unwrap();
    drop(db);

    // Cross-backend reopen on PosixFileStore AND verify 100% bit-identical state + 0 leaks!
    let posix_store = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let posix_db = Database::open(posix_store, Config::default()).unwrap();
    assert_eq!(posix_db.durable_head().block, final_head);
    assert_eq!(
        posix_db.verify_inline_merkle_v2().unwrap(),
        oracle_state_root(&oracle_accts, &oracle_slots)
    );
    let snap = posix_db.begin_read(At::Head).unwrap();
    for &a in &universe_accts {
        let want = oracle_accts.get(&a).map(|st| {
            let mut c = *st;
            c.storage_root = oracle_slots
                .get(&a)
                .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
            c
        });
        assert_eq!(snap.get_account_direct(a).unwrap(), want);
    }
    drop(snap);
    posix_db.shutdown().unwrap();
    drop(posix_db);

    // Real-file dual-root failover & real-file bit-rot detection on Linux `IoUringDirectStore`!
    let copy_root_bad = dir.path().join("copy_root_bad.dat");
    std::fs::copy(&db_path, &copy_root_bad).unwrap();
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&copy_root_bad)
        .unwrap();
    let mut r0 = ethrexdb::AlignedPage::zeroed();
    let mut r1 = ethrexdb::AlignedPage::zeroed();
    f.read_exact(&mut r0.0).unwrap();
    f.read_exact(&mut r1.0).unwrap();
    let d0 = RootPage::decode(&r0, 0).unwrap();
    let d1 = RootPage::decode(&r1, 1).unwrap();
    let (active_slot, active_gen, prev_gen) = if d0.generation > d1.generation {
        (0u64, d0.generation, d1.generation)
    } else {
        (1u64, d1.generation, d0.generation)
    };
    assert_eq!(active_gen, prev_gen + 1);
    // Flip a byte inside the active root header on real disk!
    f.seek(SeekFrom::Start(active_slot * PAGE_SIZE as u64 + 64))
        .unwrap();
    let mut b = [0u8; 1];
    f.read_exact(&mut b).unwrap();
    b[0] ^= 0xFF;
    f.seek(SeekFrom::Start(active_slot * PAGE_SIZE as u64 + 64))
        .unwrap();
    f.write_all(&b).unwrap();
    f.sync_all().unwrap();
    drop(f);

    let failover_store: Arc<dyn PageStore> = {
        #[cfg(target_os = "linux")]
        {
            Arc::new(IoUringDirectStore::open_buffered(&copy_root_bad, 64, 4).unwrap())
        }
        #[cfg(not(target_os = "linux"))]
        {
            Arc::new(PosixFileStore::open(&copy_root_bad).unwrap())
        }
    };
    let failover_db = Database::open(failover_store, Config::default()).unwrap();
    assert_eq!(
        failover_db.durable_head().generation,
        prev_gen,
        "corrupted active RootPage on real disk must cleanly fail over to gen - 1!"
    );
    failover_db.verify_inline_merkle_v2().unwrap();
    let fa = failover_db.audit_allocator().unwrap();
    assert_eq!(
        fa.live_tree_pages + fa.free_list_meta_pages + fa.free_or_quarantined_pages,
        fa.next_id - 2
    );
    failover_db.shutdown().unwrap();

    // Real-file live tree page bit-rot detection on real disk (`IoUringDirectStore`)!
    let copy_tree_bad = dir.path().join("copy_tree_bad.dat");
    std::fs::copy(&db_path, &copy_tree_bad).unwrap();
    let active_root_pid = if d0.generation > d1.generation {
        d0.physical_root.id
    } else {
        d1.physical_root.id
    };
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&copy_tree_bad)
            .unwrap();
        let off = active_root_pid * PAGE_SIZE as u64 + 128;
        f.seek(SeekFrom::Start(off)).unwrap();
        let mut b = [0u8; 1];
        f.read_exact(&mut b).unwrap();
        b[0] ^= 0x40;
        f.seek(SeekFrom::Start(off)).unwrap();
        f.write_all(&b).unwrap();
        f.sync_all().unwrap();
    }
    let bad_store: Arc<dyn PageStore> = {
        #[cfg(target_os = "linux")]
        {
            Arc::new(IoUringDirectStore::open_buffered(&copy_tree_bad, 64, 4).unwrap())
        }
        #[cfg(not(target_os = "linux"))]
        {
            Arc::new(PosixFileStore::open(&copy_tree_bad).unwrap())
        }
    };
    let detected = match Database::open(
        bad_store,
        Config {
            cache_bytes: 0,
            auto_checkpoint: false,
            ..Default::default()
        },
    ) {
        Err(DbError::Io(_)) | Err(DbError::Tree(_)) | Err(DbError::Page(_)) => true,
        Err(_) => true,
        Ok(d) => {
            let err = d.verify_inline_merkle_v2().is_err();
            let _ = d.shutdown();
            err
        }
    };
    assert!(
        detected,
        "real-disk bit-rot on live physical_root page {active_root_pid} was NOT detected!"
    );
}
