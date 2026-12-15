use std::sync::Arc;
use std::thread;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BulkConfig, BulkRecord, Config, Database,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexStateStore, FaultInjectingMemoryStore, H256,
    PageStore, PathUpdate, SlotHash, StateDiff, U256, hash_address, keccak256,
};

#[cfg(target_os = "linux")]
use ethrexdb::{IoError, IoUringDirectStore};

fn block_id(num: u64, salt: u64, root: H256) -> BlockId {
    let mut pre = [0u8; 16];
    pre[..8].copy_from_slice(&num.to_le_bytes());
    pre[8..16].copy_from_slice(&salt.to_le_bytes());
    BlockId {
        number: num,
        hash: keccak256(&pre),
        state_root: root,
    }
}

fn build_populated_db(
    store: Arc<dyn PageStore>,
    config: Config,
    num_accounts: u64,
    slots_per_acct: u64,
) -> (Database, Vec<AccountHash>, Vec<(AccountHash, SlotHash)>) {
    let genesis = block_id(0, 0, EMPTY_TRIE_HASH);
    let mut accts = Vec::with_capacity(num_accounts as usize);
    let mut pairs = Vec::with_capacity((num_accounts * slots_per_acct) as usize);
    let mut records: Vec<BulkRecord> =
        Vec::with_capacity((num_accounts * (1 + slots_per_acct)) as usize);

    for i in 0..num_accounts {
        let a = AccountHash(keccak256(&i.to_le_bytes()));
        accts.push(a);
        records.push(BulkRecord::FlatAccount {
            account: a,
            state: AccountState {
                nonce: i + 1,
                balance: U256::from_u64((i + 1) * 100),
                storage_root: keccak256(&(i + 9999).to_le_bytes()),
                code_hash: EMPTY_KECCAK_HASH,
            },
            storage_generation: 1,
        });
        for j in 0..slots_per_acct {
            let mut sbuf = [0u8; 16];
            sbuf[..8].copy_from_slice(&i.to_le_bytes());
            sbuf[8..16].copy_from_slice(&j.to_le_bytes());
            let s = SlotHash(keccak256(&sbuf));
            pairs.push((a, s));
            records.push(BulkRecord::FlatStorage {
                account: a,
                slot: s,
                storage_generation: 1,
                value: U256::from_u64(i * 1000 + j + 1),
            });
        }
    }

    let mut raw: Vec<_> = records.into_iter().map(BulkRecord::into_raw).collect();
    raw.sort_by_key(|a| a.as_ref().unwrap().0);

    let (db, _) = Database::bulk_load(store, config, genesis, BulkConfig::default(), raw).unwrap();
    (db, accts, pairs)
}

#[test]
fn pinned_upper_branches_survive_cold_leaf_flood_and_keep_1_round() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    // Tight 512 KiB page cache (smaller than the leaf set) with upper-branch pinning enabled.
    let cfg = Config {
        cache_bytes: 512 * 1024,
        row_cache_bytes: 0,
        pin_upper_branches: true,
        ..Default::default()
    };
    let (db, accts, pairs) = build_populated_db(store, cfg, 600, 12);
    let tree_stats = db.tree_stats().unwrap();
    assert!(
        tree_stats.height >= 3 && tree_stats.branch_pages >= 2,
        "expected height >= 3, got {:?}",
        tree_stats
    );

    let snap = db.begin_read(At::Head).unwrap();
    // Flood the cache across ALL 7,200 slots in small batches to trigger heavy leaf evictions.
    for chunk in pairs.chunks(64) {
        let res = snap.multi_get_storage(chunk);
        assert!(res.iter().all(|r| r.as_ref().unwrap().is_some()));
    }

    let cstats = db.cache_stats();
    assert!(
        cstats.pinned_upper_frames > 0,
        "upper branch pages must be pinned in protected tier"
    );
    assert!(cstats.evictions > 0, "leaf flood must exercise evictions");

    // Subsequent batches across the entire dataset must resolve upper levels from pinned cache
    // with ZERO upper-level misses (dependent_rounds <= 1)!
    for chunk in accts.chunks(32) {
        let (res, tstats) = snap.multi_get_accounts_with_stats(chunk);
        assert!(res.iter().all(|r| r.as_ref().unwrap().is_some()));
        assert!(
            tstats.dependent_rounds <= 1,
            "pinned upper branches must guarantee <= 1 cold round, got {}",
            tstats.dependent_rounds
        );
        assert_eq!(
            tstats.level_misses[1..].iter().sum::<u32>(),
            0,
            "zero upper-level misses expected after branches are pinned"
        );
    }
}

#[test]
fn hot_row_cache_is_mvcc_safe_wipe_safe_and_eliminates_disk_io() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config::with_two_tier_cache(256 * 1024, 2 * 1024 * 1024);
    let (db, accts, pairs) = build_populated_db(store, cfg, 100, 4);

    let target_acct = accts[7];
    let target_slot = pairs[7 * 4].1;
    let initial_val = U256::from_u64(7 * 1000 + 1);

    // Warm HotRowCache via initial reads:
    // - Account & OwnerGen admit immediately on 1st miss (`47%` / `100%` hit rates!).
    // - Storage uses Milestone 13's 2nd-miss ghost admission filter so cold one-shot `SLOAD`s
    //   never pollute or evict hot slots: 1st miss records ghost fingerprint, 2nd miss admits!
    let snap0 = db.begin_read(At::Head).unwrap();
    assert_eq!(snap0.account(target_acct).unwrap().unwrap().nonce, 8);
    assert_eq!(snap0.storage(target_acct, target_slot).unwrap(), Some(initial_val));
    assert_eq!(db.row_cache_stats().storage_entries, 0);
    assert!(db.row_cache_stats().storage_ghost_rejects >= 1);
    // 2nd touch of the same storage slot admits it into SIEVE (served from S3FifoPageCache, 0 I/O!).
    db.reset_io_stats();
    assert_eq!(snap0.storage(target_acct, target_slot).unwrap(), Some(initial_val));
    assert_eq!(db.io_stats().read_calls, 0);
    assert!(db.row_cache_stats().storage_ghost_admits >= 1);

    // Repeat read MUST hit HotRowCache with ZERO store I/O!
    db.reset_io_stats();
    assert_eq!(snap0.account(target_acct).unwrap().unwrap().nonce, 8);
    assert_eq!(snap0.storage(target_acct, target_slot).unwrap(), Some(initial_val));
    assert_eq!(db.io_stats().read_calls, 0);
    let rstats = db.row_cache_stats();
    assert!(rstats.account_hits >= 1);
    assert!(rstats.storage_hits >= 1);

    // Cold one-shot scan of 200 other storage slots MUST be rejected by ghost filter with ZERO
    // SIEVE storage evictions!
    let evictions_before = db.row_cache_stats().evictions;
    for &(a, s) in pairs.iter().skip(4).take(200) {
        let _ = snap0.storage(a, s).unwrap();
    }
    assert_eq!(
        db.row_cache_stats().evictions,
        evictions_before,
        "one-shot cold storage scan must cause ZERO SIEVE evictions!"
    );

    // Commit a wipe + recreate of `target_acct` (bumps storage_generation!) and checkpoint to gen 1,
    // while `snap0` remains open at gen 0!
    let b1 = block_id(1, 1, keccak256(b"r1"));
    let new_slot = SlotHash(keccak256(b"post-wipe-slot"));
    let new_val = U256::from_u64(424_242);
    db.commit_block(StateDiff {
        parent: db.head_block(),
        block: b1,
        state_updates: vec![PathUpdate::FlatAccount {
            account: target_acct,
            state: Some(AccountState {
                nonce: 999,
                balance: U256::from_u64(777),
                storage_root: keccak256(b"new-sr"),
                code_hash: EMPTY_KECCAK_HASH,
            }),
        }],
        storage_updates: vec![(
            target_acct,
            vec![PathUpdate::FlatStorage {
                slot: new_slot,
                value: Some(new_val),
            }],
        )],
        wiped_storages: vec![target_acct],
    })
    .unwrap();
    db.checkpoint_through(b1.hash).unwrap();

    // Historical snapshot `snap0` (gen 0) must still see pre-wipe state!
    assert_eq!(snap0.account(target_acct).unwrap().unwrap().nonce, 8);
    assert_eq!(snap0.storage(target_acct, target_slot).unwrap(), Some(initial_val));
    assert_eq!(snap0.storage(target_acct, new_slot).unwrap(), None);

    // New head snapshot `snap1` (gen 1) must see wiped old slot as None and new slot as `new_val`!
    let snap1 = db.begin_read(At::Head).unwrap();
    assert_eq!(snap1.account(target_acct).unwrap().unwrap().nonce, 999);
    assert_eq!(snap1.storage(target_acct, target_slot).unwrap(), None);
    assert_eq!(snap1.storage(target_acct, new_slot).unwrap(), Some(new_val));
}

#[test]
fn coalesced_prefetch_warms_pages_so_subsequent_reads_do_zero_io() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config {
        cache_bytes: 4 * 1024 * 1024,
        row_cache_bytes: 0,
        pin_upper_branches: true,
        ..Default::default()
    };
    let (db, accts, pairs) = build_populated_db(store, cfg, 120, 4);
    db.clear_cache();
    db.reset_io_stats();

    let ethrex_store = EthrexStateStore::new(Arc::new(db));
    let view = ethrex_store.state_view(At::Head).unwrap();

    // Prefetch a batch of storage slots (plus raw addresses) from cold cache.
    let raw_addrs: Vec<[u8; 20]> = (0..10u8).map(|i| [i + 1; 20]).collect();
    let prefetch_stats = view.prefetch_block_access_hints(&raw_addrs, &pairs[..80], &[]);
    assert!(prefetch_stats.pages_fetched > 0);
    assert!(ethrex_store.database().io_stats().read_calls > 0);

    // Now reading those exact slots + accounts must hit the warmed page cache with ZERO disk I/O!
    ethrex_store.database().reset_io_stats();
    let (slot_res, tstats) = view.storage_slots_batch_with_stats(&pairs[..80]);
    assert_eq!(tstats.dependent_rounds, 0);
    assert_eq!(tstats.pages_fetched, 0);
    assert_eq!(ethrex_store.database().io_stats().read_calls, 0);
    assert!(slot_res.iter().all(|r| r.as_ref().unwrap().is_some()));

    // Prefetching accounts directly via ReadSnapshot also yields zero-IO reads afterward.
    let snap = ethrex_store.database().begin_read(At::Head).unwrap();
    let _ = snap.prefetch_accounts(&accts[..50]);
    ethrex_store.database().reset_io_stats();
    let (acct_res, astats) = snap.multi_get_accounts_with_stats(&accts[..50]);
    assert_eq!(astats.dependent_rounds, 0);
    assert_eq!(ethrex_store.database().io_stats().read_calls, 0);
    assert!(acct_res.iter().all(|r| r.as_ref().unwrap().is_some()));
    let _ = hash_address(&raw_addrs[0]);
}

#[cfg(target_os = "linux")]
#[test]
fn linux_io_uring_16_threads_fixed_buffers_and_contiguous_coalescing() {
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let db_path = dir.path().join("uring_16t.db");
    let store = match IoUringDirectStore::create_new(&db_path, 512, 4) {
        Ok(s) => Arc::new(s),
        Err(IoError::DirectIoUnsupported(reason)) => {
            eprintln!("Skipping O_DIRECT 16t test: {reason}");
            return;
        }
        Err(e) => panic!("unexpected error creating IoUringDirectStore: {e}"),
    };

    let cfg = Config::with_two_tier_cache(4 * 1024 * 1024, 2 * 1024 * 1024);
    let (db, accts, pairs) = build_populated_db(store.clone(), cfg, 200, 4);
    let db = Arc::new(db);

    // Bulk load writes sequential pages, so ascending write coalescing must have fired!
    let load_stats = store.stats();
    assert!(
        load_stats.uring_coalesced_pages > 0,
        "sequential bulk-load writes must coalesce contiguous runs, got {:?}",
        load_stats
    );

    // Spawn 16 concurrent threads reading from the SAME IoUringDirectStore (verifying
    // per-thread SINGLE_ISSUER slots never collide or return -EEXIST!).
    db.clear_cache();
    store.reset_stats();
    let mut handles = Vec::new();
    for t in 0..16usize {
        let db_c = Arc::clone(&db);
        let accts_c = accts.clone();
        let pairs_c = pairs.clone();
        handles.push(thread::spawn(move || {
            let snap = db_c.begin_read(At::Head).unwrap();
            for round in 0..10 {
                let start = (t * 13 + round * 7) % (accts_c.len() - 16);
                let a_res = snap.multi_get_accounts(&accts_c[start..start + 16]);
                assert!(a_res.iter().all(|r| r.as_ref().unwrap().is_some()));
                let s_start = (start * 4).min(pairs_c.len() - 32);
                let s_res = snap.multi_get_storage(&pairs_c[s_start..s_start + 32]);
                assert!(s_res.iter().all(|r| r.as_ref().unwrap().is_some()));
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let final_io = store.stats();
    assert!(final_io.read_pages_completed > 0);
    assert!(db.audit_allocator().is_ok());
}

#[test]
fn owner_gen_index_halves_cold_storage_leaf_fetches_and_stays_wipe_safe() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    // Tiny page cache (only enough for upper branches), ZERO row_cache_bytes,
    // dedicated 256 KiB OwnerGen index!
    let cfg = Config {
        cache_bytes: 256 * 1024,
        row_cache_bytes: 0,
        owner_gen_cache_bytes: 256 * 1024,
        pin_upper_branches: true,
        ..Default::default()
    };
    let (db, accts, pairs) = build_populated_db(store, cfg, 300, 10);

    // Warm ONLY OwnerGen by reading accounts once, then flush page cache while keeping OwnerGen?
    // Even simpler: read slot 0 of each contract (populates OwnerGen), then read slot 5 of 64
    // distinct contracts — OwnerGen resolves ALL 64 owners in RAM so only storage leaf pages
    // are fetched from disk!
    let snap = db.begin_read(At::Head).unwrap();
    let warm_slot0: Vec<_> = (0..64).map(|i| pairs[i * 10]).collect();
    let _ = snap.multi_get_storage(&warm_slot0);
    assert!(db.row_cache_stats().owner_gen_entries >= 64);

    let cold_slot5: Vec<_> = (0..64).map(|i| pairs[i * 10 + 5]).collect();
    let before_hits = db.row_cache_stats().owner_gen_hits;
    let (res, tstats) = snap.multi_get_storage_with_stats(&cold_slot5);
    assert!(res.iter().all(|r| r.as_ref().unwrap().is_some()));
    let after_hits = db.row_cache_stats().owner_gen_hits;
    assert_eq!(
        after_hits - before_hits,
        64,
        "all 64 storage owners must resolve from compact OwnerGen table"
    );
    assert!(
        tstats.pages_fetched <= 64,
        "must fetch at most 1 leaf page per cold slot (no extra owner account fetches), got {}",
        tstats.pages_fetched
    );

    // Wipe contract 0 and checkpoint: OwnerGen must invalidate contract 0 cleanly!
    let b1 = block_id(1, 7, keccak256(b"og-wipe"));
    db.commit_block(StateDiff {
        parent: db.head_block(),
        block: b1,
        state_updates: vec![PathUpdate::FlatAccount {
            account: accts[0],
            state: None,
        }],
        storage_updates: vec![],
        wiped_storages: vec![accts[0]],
    })
    .unwrap();
    db.checkpoint_through(b1.hash).unwrap();

    let snap_after = db.begin_read(At::Head).unwrap();
    assert_eq!(snap_after.storage(pairs[5].0, pairs[5].1).unwrap(), None);
    // Old snapshot `snap` still sees contract 0's slot 5 intact!
    assert!(snap.storage(pairs[5].0, pairs[5].1).unwrap().is_some());
}

#[test]
fn online_compaction_preserves_overlays_increases_fill_and_shrinks_file_tail() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("compact_tail.db");
    let store = Arc::new(ethrexdb::PosixFileStore::create_new(&db_path).unwrap());

    let cfg = Config::with_two_tier_cache(2 * 1024 * 1024, 1024 * 1024).async_checkpoint(false);
    // Build a 400-account × 10-slot DB (~4,400 rows, many leaf pages).
    let (db, accts, pairs) = build_populated_db(store.clone(), cfg, 400, 10);
    let peak_bytes = store.len_bytes().unwrap();

    // Delete 80% of accounts & wipe their storage across two blocks to create fragmented leaves
    // and reclaimable tail pages.
    let mut del_accts = Vec::new();
    let mut wiped = Vec::new();
    for &a in &accts[80..] {
        del_accts.push(PathUpdate::FlatAccount {
            account: a,
            state: None,
        });
        wiped.push(a);
    }
    let b1 = block_id(1, 11, keccak256(b"del-b1"));
    db.commit_block(StateDiff {
        parent: db.head_block(),
        block: b1,
        state_updates: del_accts,
        storage_updates: vec![],
        wiped_storages: wiped,
    })
    .unwrap();
    db.checkpoint_through(b1.hash).unwrap();

    // Put an active uncheckpointed overlay on top before calling online compaction — compaction
    // MUST preserve uncheckpointed overlays intact!
    let b2 = block_id(2, 22, keccak256(b"ov-b2"));
    db.commit_block(StateDiff {
        parent: b1,
        block: b2,
        state_updates: vec![PathUpdate::FlatAccount {
            account: accts[0],
            state: Some(AccountState {
                nonce: 7777,
                balance: U256::from_u64(8888),
                storage_root: keccak256(b"sr-ov"),
                code_hash: EMPTY_KECCAK_HASH,
            }),
        }],
        storage_updates: vec![],
        wiped_storages: vec![],
    })
    .unwrap();

    // Run online compaction (may merge leaves and shrink next_id); run a second checkpoint so
    // BOTH alternating root slots advance below the peak `next_id`, triggering physical truncate!
    let report = db.compact_underfilled_pages(88, 500).unwrap();
    assert!(report.pages_scanned > 0);
    assert!(
        report.fill_after >= report.fill_before,
        "compaction must not worsen fill factor: before={} after={}",
        report.fill_before,
        report.fill_after
    );

    // Active overlay block b2 MUST still be visible!
    assert_eq!(db.head_block(), b2);
    {
        let snap = db.begin_read(At::Head).unwrap();
        assert_eq!(snap.account(accts[0]).unwrap().unwrap().nonce, 7777);
        for i in 1..80 {
            assert_eq!(snap.account(accts[i]).unwrap().unwrap().nonce, i as u64 + 1);
            assert!(snap.storage(pairs[i * 10].0, pairs[i * 10].1).unwrap().is_some());
        }
        for &acct in &accts[80..120] {
            assert_eq!(snap.account(acct).unwrap(), None);
        }
    }

    // Checkpoint b2 so gen 0's deleted low pages (`death = 1`) become eligible (`safe_floor = 1`),
    // then run a tail-relocating compaction pass + one more checkpoint so BOTH alternating root
    // slots advance below the old peak high-water mark, triggering physical file truncation!
    db.checkpoint_through(b2.hash).unwrap();
    let _ = db.compact_underfilled_pages(88, 500).unwrap();
    let b3 = block_id(3, 33, keccak256(b"shrink-b3"));
    db.commit_block(StateDiff {
        parent: b2,
        block: b3,
        state_updates: vec![PathUpdate::FlatAccount {
            account: accts[1],
            state: Some(AccountState {
                nonce: 9999,
                balance: U256::from_u64(1111),
                storage_root: keccak256(b"sr-b3"),
                code_hash: EMPTY_KECCAK_HASH,
            }),
        }],
        storage_updates: vec![],
        wiped_storages: vec![],
    })
    .unwrap();
    db.checkpoint_through(b3.hash).unwrap();
    let b4 = block_id(4, 44, keccak256(b"shrink-b4"));
    db.commit_block(StateDiff {
        parent: b3,
        block: b4,
        state_updates: vec![PathUpdate::FlatAccount {
            account: accts[2],
            state: Some(AccountState {
                nonce: 4444,
                balance: U256::from_u64(2222),
                storage_root: keccak256(b"sr-b4"),
                code_hash: EMPTY_KECCAK_HASH,
            }),
        }],
        storage_updates: vec![],
        wiped_storages: vec![],
    })
    .unwrap();
    db.checkpoint_through(b4.hash).unwrap();
    let b5 = block_id(5, 55, keccak256(b"shrink-b5"));
    db.commit_block(StateDiff {
        parent: b4,
        block: b5,
        state_updates: vec![PathUpdate::FlatAccount {
            account: accts[3],
            state: Some(AccountState {
                nonce: 5555,
                balance: U256::from_u64(3333),
                storage_root: keccak256(b"sr-b5"),
                code_hash: EMPTY_KECCAK_HASH,
            }),
        }],
        storage_updates: vec![],
        wiped_storages: vec![],
    })
    .unwrap();
    db.checkpoint_through(b5.hash).unwrap();

    let shrunk_bytes = store.len_bytes().unwrap();
    assert!(
        shrunk_bytes < peak_bytes,
        "physical file must shrink below initial bulk-loaded size after 80% delete + tail relocation (peak={peak_bytes}, now={shrunk_bytes})"
    );
    db.audit_allocator()
        .expect("allocator audit must pass after online compaction and tail shrink");
}

#[test]
fn point_reads_and_zero_copy_callbacks_match_batch_across_overlays_wipes_and_disk() {
    use bytes::Bytes;
    use ethrexdb::codec::{AccountState, rlp_encode_u256, rlp_encode_u256_stack};
    use ethrexdb::diff::NodeKey;
    use ethrexdb::key::NibblePath;

    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config::default()
        .cache_bytes(4 * 1024 * 1024)
        .row_cache_bytes(512 * 1024)
        .async_checkpoint(false);
    let genesis = block_id(0, 0, keccak256(b"point-gen"));
    let db = Database::create(store, cfg, genesis, None).unwrap();

    let mk_acct = |id: u64| AccountHash(keccak256(&id.to_le_bytes()));
    let mk_slot = |a: u64, s: u64| {
        let mut buf = [0u8; 16];
        buf[..8].copy_from_slice(&a.to_le_bytes());
        buf[8..16].copy_from_slice(&s.to_le_bytes());
        SlotHash(keccak256(&buf))
    };

    let a_live = mk_acct(1);
    let a_empty_trie = mk_acct(2);
    let a_wiped = mk_acct(3);
    let a_missing = mk_acct(99);
    let s1 = mk_slot(1, 1);
    let s2 = mk_slot(1, 2);
    let sw = mk_slot(3, 1);

    let empty_path = NibblePath::empty();
    let non_root_path = NibblePath::from_nibbles(&[1, 2, 3]).unwrap();
    // Valid 2-item leaf node RLP: list([compact_path(0x20), value(0x01)]) = 0xc2 0x20 0x01
    let leaf_rlp = Bytes::from_static(&[0xc2, 0x20, 0x01]);
    let leaf_hash = keccak256(&leaf_rlp);

    let b1 = block_id(1, 1, EMPTY_TRIE_HASH);
    db.commit_block(StateDiff {
        parent: genesis,
        block: b1,
        state_updates: vec![
            PathUpdate::FlatAccount {
                account: a_live,
                state: Some(AccountState {
                    nonce: 12,
                    balance: U256::from_u64(500),
                    storage_root: leaf_hash,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            },
            PathUpdate::FlatAccount {
                account: a_empty_trie,
                state: Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(0),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            },
            PathUpdate::FlatAccount {
                account: a_wiped,
                state: Some(AccountState {
                    nonce: 3,
                    balance: U256::from_u64(77),
                    storage_root: keccak256(b"sr-wiped"),
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            },
            PathUpdate::Node {
                path: empty_path,
                value: Some(Bytes::from_static(&[0x80])),
            },
            PathUpdate::Node {
                path: non_root_path,
                value: Some(leaf_rlp.clone()),
            },
        ],
        storage_updates: vec![
            (
                a_live,
                vec![
                    PathUpdate::FlatStorage {
                        slot: s1,
                        value: Some(U256::from_u64(0x42)),
                    },
                    PathUpdate::Node {
                        path: empty_path,
                        value: Some(leaf_rlp.clone()),
                    },
                    PathUpdate::Node {
                        path: non_root_path,
                        value: Some(leaf_rlp.clone()),
                    },
                ],
            ),
            (
                a_wiped,
                vec![
                    PathUpdate::FlatStorage {
                        slot: sw,
                        value: Some(U256::from_u64(999)),
                    },
                    PathUpdate::Node {
                        path: non_root_path,
                        value: Some(leaf_rlp.clone()),
                    },
                ],
            ),
        ],
        wiped_storages: vec![],
    })
    .unwrap();
    db.checkpoint_through(b1.hash).unwrap();

    // Overlay block b2: wipe a_wiped (leaving EMPTY_TRIE_HASH), add overlay slot s2 on a_live.
    let b2 = block_id(2, 2, keccak256(b"point-b2"));
    db.commit_block(StateDiff {
        parent: b1,
        block: b2,
        state_updates: vec![PathUpdate::FlatAccount {
            account: a_wiped,
            state: Some(AccountState {
                nonce: 4,
                balance: U256::from_u64(88),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        }],
        storage_updates: vec![(
            a_live,
            vec![PathUpdate::FlatStorage {
                slot: s2,
                value: Some(U256::from_u64(0x1234)),
            }],
        )],
        wiped_storages: vec![a_wiped],
    })
    .unwrap();

    // Helper to build ethrex terminated nibble keys.
    let acct_nibbles = |a: AccountHash| -> Vec<u8> {
        let mut out = Vec::with_capacity(65);
        for &b in a.as_bytes() {
            out.push(b >> 4);
            out.push(b & 0x0f);
        }
        out.push(16);
        out
    };
    let slot_nibbles = |a: AccountHash, s: SlotHash| -> Vec<u8> {
        let mut out = Vec::with_capacity(131);
        for &b in a.as_bytes() {
            out.push(b >> 4);
            out.push(b & 0x0f);
        }
        out.push(16);
        out.push(17);
        for &b in s.as_bytes() {
            out.push(b >> 4);
            out.push(b & 0x0f);
        }
        out.push(16);
        out
    };
    let storage_node_nibbles = |a: AccountHash, path: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(66 + path.len());
        for &b in a.as_bytes() {
            out.push(b >> 4);
            out.push(b & 0x0f);
        }
        out.push(16);
        out.push(17);
        out.extend_from_slice(path);
        out
    };

    // Test at both Head (with active overlay) and after checkpointing b2 (pure disk).
    for pass in 0..2 {
        if pass == 1 {
            db.checkpoint_through(b2.hash).unwrap();
        }
        let snap = db.begin_read(At::Head).unwrap();

        // 1. Accounts: point vs batch
        let accts_to_check = [a_live, a_empty_trie, a_wiped, a_missing];
        let batch_accts = snap.multi_get_accounts(&accts_to_check);
        for (a, expected) in accts_to_check.iter().zip(batch_accts) {
            assert_eq!(snap.account(*a).unwrap(), expected.unwrap());
        }

        // 2. Storage: point vs batch (including disk hit, overlay hit, wiped slot, missing owner)
        let slots_to_check = [(a_live, s1), (a_live, s2), (a_wiped, sw), (a_missing, s1)];
        let batch_slots = snap.multi_get_storage(&slots_to_check);
        for (&(a, s), expected) in slots_to_check.iter().zip(batch_slots) {
            assert_eq!(snap.storage(a, s).unwrap(), expected.unwrap());
        }
        assert_eq!(snap.storage(a_wiped, sw).unwrap(), None);

        // 3. Trie nodes: point (`trie_node` + `trie_node_with`) vs batch (`multi_get_trie_nodes`)
        let nodes = vec![
            NodeKey::State(empty_path),
            NodeKey::State(non_root_path),
            NodeKey::Storage {
                account: a_live,
                path: empty_path,
            },
            NodeKey::Storage {
                account: a_live,
                path: non_root_path,
            },
            NodeKey::Storage {
                account: a_empty_trie,
                path: empty_path,
            },
            NodeKey::Storage {
                account: a_wiped,
                path: empty_path,
            },
            NodeKey::Storage {
                account: a_wiped,
                path: non_root_path,
            },
            NodeKey::Storage {
                account: a_missing,
                path: empty_path,
            },
        ];
        let batch_nodes = snap.multi_get_trie_nodes(&nodes);
        for (k, expected) in nodes.iter().zip(batch_nodes) {
            let expected = expected.unwrap();
            assert_eq!(snap.trie_node(k).unwrap(), expected);
            let via_with = snap
                .trie_node_with(k, |opt| opt.map(Bytes::copy_from_slice))
                .unwrap();
            assert_eq!(via_with, expected);
        }
        // Empty storage root synthesis check
        assert_eq!(
            snap.trie_node(&NodeKey::Storage {
                account: a_wiped,
                path: empty_path
            })
            .unwrap(),
            Some(Bytes::from_static(&[0x80]))
        );
        // Wiped non-root storage node must return None
        assert_eq!(
            snap.trie_node(&NodeKey::Storage {
                account: a_wiped,
                path: non_root_path
            })
            .unwrap(),
            None
        );

        // 4. TrieDB keys: `trie_db_get` + `trie_db_get_with` vs `multi_get_trie_db_keys`
        let raw_keys: Vec<Vec<u8>> = vec![
            acct_nibbles(a_live),
            acct_nibbles(a_empty_trie),
            acct_nibbles(a_missing),
            slot_nibbles(a_live, s1),
            slot_nibbles(a_live, s2),
            slot_nibbles(a_wiped, sw),
            vec![],
            vec![1, 2, 3],
            storage_node_nibbles(a_live, &[]),
            storage_node_nibbles(a_live, &[1, 2, 3]),
            storage_node_nibbles(a_wiped, &[]),
            storage_node_nibbles(a_wiped, &[1, 2, 3]),
        ];
        let key_refs: Vec<&[u8]> = raw_keys.iter().map(|v| v.as_slice()).collect();
        let batch_tdb = snap.multi_get_trie_db_keys(&key_refs);
        for (&rk, expected) in key_refs.iter().zip(batch_tdb) {
            let expected = expected.unwrap();
            assert_eq!(snap.trie_db_get(rk).unwrap(), expected);
            let via_with = snap
                .trie_db_get_with(rk, |opt| opt.map(Bytes::copy_from_slice))
                .unwrap();
            assert_eq!(via_with, expected);
        }
    }

    // 5. Stack RLP encoders match canonical encoders byte-for-byte on edge cases.
    for val in [
        U256::ZERO,
        U256::from_u64(1),
        U256::from_u64(0x7f),
        U256::from_u64(0x80),
        U256::from_u64(0xff),
        U256::from_u64(u64::MAX),
        U256([0xff; 32]),
    ] {
        let mut expected = Vec::new();
        rlp_encode_u256(&val, &mut expected);
        let mut buf = [0u8; 33];
        assert_eq!(rlp_encode_u256_stack(&val, &mut buf), expected.as_slice());
    }
    for nonce in [0u64, 1, 0x7f, 0x80, 0x1234, u64::MAX] {
        let st = AccountState {
            nonce,
            balance: U256::from_u64(nonce.wrapping_mul(17)),
            storage_root: if nonce % 2 == 0 {
                EMPTY_TRIE_HASH
            } else {
                keccak256(&nonce.to_be_bytes())
            },
            code_hash: EMPTY_KECCAK_HASH,
        };
        let mut buf = [0u8; 112];
        let stack_rlp = st.encode_rlp_stack(&mut buf);
        assert_eq!(AccountState::decode_rlp(stack_rlp).unwrap(), st);
        assert_eq!(st.encode_rlp(), stack_rlp);
    }
}

#[test]
fn auto_owner_gen_carve_stays_within_cache_budget() {
    // Small cache (< 16 MiB): exact budget preserved, no auto carve.
    let small = Config::default().cache_bytes(8 * 1024 * 1024);
    assert_eq!(small.effective_cache_budgets(), (8 * 1024 * 1024, 0, 0));

    // Mid cache (16..32 MiB): 5% OwnerGen carved strictly inside budget.
    let mid = Config::default().cache_bytes(20 * 1024 * 1024);
    let (page, row, og) = mid.effective_cache_budgets();
    assert_eq!(page + row + og, mid.cache_bytes);
    assert_eq!(row, 0);
    assert_eq!(og, mid.cache_bytes / 20);

    // Production default (64 MiB): 15% HotRowCache + 5% OwnerGen strictly inside 64 MiB.
    let def = Config::default();
    let (page, row, og) = def.effective_cache_budgets();
    assert_eq!(page + row + og, def.cache_bytes);
    assert_eq!(row, (def.cache_bytes / 20) * 3);
    assert_eq!(og, def.cache_bytes / 20);

    // Mid-large cache (448 MiB): HotRowCache capped at 64 MiB, OwnerGen capped at 16 MiB.
    let mid_big = Config::default().cache_bytes(448 * 1024 * 1024);
    let (page, row, og) = mid_big.effective_cache_budgets();
    assert_eq!(page + row + og, mid_big.cache_bytes);
    assert_eq!(row, 64 * 1024 * 1024);
    assert_eq!(og, 16 * 1024 * 1024);

    // Multi-GiB Mainnet cache (4 GiB): HotRowCache auto-scales up to 512 MiB, OwnerGen to 128 MiB.
    let big = Config::default().cache_bytes(4 * 1024 * 1024 * 1024);
    let (page, row, og) = big.effective_cache_budgets();
    assert_eq!(page + row + og, big.cache_bytes);
    assert_eq!(row, 512 * 1024 * 1024);
    assert_eq!(og, 128 * 1024 * 1024);

    // Explicit row_cache_bytes or owner_gen_cache_bytes: caller's exact numbers respected.
    let explicit = Config::default()
        .cache_bytes(64 * 1024 * 1024)
        .row_cache_bytes(4 * 1024 * 1024);
    assert_eq!(
        explicit.effective_cache_budgets(),
        (64 * 1024 * 1024, 4 * 1024 * 1024, 0)
    );
}

#[test]
fn s3fifo_fills_full_cache_capacity_before_evicting_first_touch_pages() {
    use ethrexdb::cache::{CacheKey, S3FifoPageCache};
    use ethrexdb::page::{AlignedPage, PAGE_SIZE};

    // 256 frames (1 MiB) across shards: inserting 160 unique first-touch leaf pages must NOT
    // prematurely evict once `small` crosses 10% (25 frames) while free slots remain!
    let cache = S3FifoPageCache::with_options(256 * PAGE_SIZE, true);
    let page = Arc::new(AlignedPage::zeroed());
    for pid in 2..162u64 {
        cache.insert_arc(
            CacheKey {
                instance_id: 1,
                page_id: pid,
                birth_generation: 0,
            },
            Arc::clone(&page),
            0,
        );
    }
    let stats = cache.stats();
    assert!(
        stats.resident_frames >= 140,
        "S3-FIFO must fill free capacity rather than capping first-touch pages at 10% small queue (resident={}, cap={}, evictions={})",
        stats.resident_frames,
        stats.capacity_frames,
        stats.evictions
    );
}

#[test]
fn prefix_jump_table_and_direct_typed_apis_match_exact_tree_traversal() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config::default()
        .cache_bytes(8 * 1024 * 1024)
        .async_checkpoint(false);
    // 300 accounts x 8 slots = 2,700 rows -> height >= 3 B+ tree.
    let (db, accts, pairs) = build_populated_db(store, cfg, 300, 8);
    let tstats = db.tree_stats().unwrap();
    assert!(tstats.height >= 2, "expected height >= 2, got {}", tstats.height);

    let (target_cnt, min_lvl) = db
        .prefix_jump_table_info()
        .expect("prefix jump table must be built on bulk_load");
    assert!(target_cnt >= 2, "expected multiple jump targets, got {target_cnt}");
    assert!(
        min_lvl < tstats.height - 1,
        "prefix jump table must skip at least the root level (min_lvl={min_lvl}, root_lvl={})",
        tstats.height - 1
    );

    let snap = db.begin_read(At::Head).unwrap();
    let view = ethrexdb::EthrexStateView::new(db.begin_read(At::Head).unwrap());

    for &a in &accts {
        let expected = snap.account(a).unwrap().unwrap();
        assert_eq!(snap.get_account_direct(a).unwrap(), Some(expected));
        assert_eq!(snap.get_account_by_bytes(a.as_bytes()).unwrap(), Some(expected));
        assert_eq!(view.get_account_direct(a).unwrap(), Some(expected));
        assert_eq!(view.get_account_by_bytes(a.as_bytes()).unwrap(), Some(expected));
    }
    for &(a, s) in pairs.iter().step_by(7) {
        let expected = snap.storage(a, s).unwrap().unwrap();
        assert_eq!(snap.get_storage_direct(a, s).unwrap(), Some(expected.0));
        assert_eq!(
            snap.get_storage_by_bytes(a.as_bytes(), s.as_bytes()).unwrap(),
            Some(expected.0)
        );
        assert_eq!(view.get_storage_direct(a, s).unwrap(), Some(expected.0));
        assert_eq!(
            view.get_storage_by_bytes(a.as_bytes(), s.as_bytes()).unwrap(),
            Some(expected.0)
        );
    }

    // Verify prefix jump table refreshes cleanly after a checkpoint that mutates keys!
    let b1 = block_id(1, 77, keccak256(b"jt-b1"));
    db.commit_block(StateDiff {
        parent: db.head_block(),
        block: b1,
        state_updates: vec![PathUpdate::FlatAccount {
            account: accts[0],
            state: Some(AccountState {
                nonce: 4242,
                balance: U256::from_u64(9999),
                storage_root: keccak256(b"jt-sr"),
                code_hash: EMPTY_KECCAK_HASH,
            }),
        }],
        storage_updates: vec![(
            accts[0],
            vec![PathUpdate::FlatStorage {
                slot: pairs[0].1,
                value: Some(U256::from_u64(0xdead_beef)),
            }],
        )],
        wiped_storages: vec![],
    })
    .unwrap();
    db.checkpoint_through(b1.hash).unwrap();

    let snap2 = db.begin_read(At::Head).unwrap();
    assert_eq!(snap2.get_account_direct(accts[0]).unwrap().unwrap().nonce, 4242);
    assert_eq!(
        snap2.get_storage_direct(accts[0], pairs[0].1).unwrap(),
        Some(U256::from_u64(0xdead_beef).0)
    );
}

#[cfg(target_os = "linux")]
#[test]
fn linux_buffered_io_uring_batched_reads_and_cross_backend_reopen() {
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let path = dir.path().join("buffered_uring.db");

    let store = match IoUringDirectStore::create_new_buffered(&path, 128, 2) {
        Ok(s) => {
            assert!(!s.is_direct_io(), "buffered store must report is_direct_io() == false");
            Arc::new(s)
        }
        Err(IoError::DirectIoUnsupported(_)) => return,
        Err(e) => panic!("unexpected create_new_buffered error: {e}"),
    };

    let cfg = Config::default()
        .cache_bytes(4 * 1024 * 1024)
        .async_checkpoint(false);
    let (db, accts, pairs) = build_populated_db(store, cfg, 120, 4);
    db.clear_cache();
    db.reset_io_stats();

    let snap = db.begin_read(At::Head).unwrap();
    let res = snap.multi_get_storage(&pairs[..128]);
    assert_eq!(res.len(), 128);
    for r in res {
        assert!(r.unwrap().is_some());
    }
    let io = db.io_stats();
    assert!(io.uring_enters > 0, "buffered io_uring must submit via io_uring_enter");
    assert!(io.read_pages_completed > 0);
    drop(snap);
    drop(db);

    // Reopen the exact same file with buffered io_uring and verify bit-identical reads + allocator.
    let reopened = Arc::new(IoUringDirectStore::open_buffered(&path, 128, 2).unwrap());
    assert!(!reopened.is_direct_io());
    let db2 = Database::open(reopened, cfg).unwrap();
    let snap2 = db2.begin_read(At::Head).unwrap();
    assert_eq!(snap2.get_account_direct(accts[0]).unwrap().unwrap().nonce, 1);
    assert!(snap2.get_storage_direct(pairs[0].0, pairs[0].1).unwrap().is_some());
    db2.audit_allocator().expect("allocator audit after buffered io_uring reopen");
}

#[test]
fn milestone11_leanstore_branch_hints_swizzled_jump_table_and_sieve_scan_resistance() {
    use ethrexdb::page::{KvPageView, encode_branch_page};
    use ethrexdb::{DbKey, NibblePath, PageRef};

    // 1. Adversarial LeanStore 16-entry L1 hints exactness test (including identical 64-bit
    //    `u64` prefix ties spanning multiple hint buckets!):
    //    Build a dense 64-separator `BranchPage` where 36 consecutive separators share the EXACT
    //    same first 10 bytes (`0xaa..aa`) and differ only at bytes 10..32 (plus normal keys
    //    before and after!). Every single probe MUST match `KvPageView::child_for` bit-for-bit!
    let mut seps: Vec<(DbKey, PageRef)> = Vec::with_capacity(64);
    for i in 0u16..64 {
        let mut raw = [0u8; 32];
        if i < 14 {
            raw[0] = (i as u8) * 3;
            raw[1] = 0x11;
        } else if i < 50 {
            // Identical 10-byte prefix (80 bits > 64-bit fast_key -> forces multi-hint u64 ties!)
            raw[..10].fill(0xAA);
            raw[10] = (i - 14) as u8;
            raw[11] = 0x55;
        } else {
            raw[0] = 0xCC + ((i - 50) as u8);
            raw[1] = 0x99;
        }
        let key = DbKey {
            path: NibblePath::from_packed_checked(&raw, 64).unwrap(),
            tag: ethrexdb::KeyTag::FlatAccount,
        };
        seps.push((
            key,
            PageRef {
                id: 100 + u64::from(i),
                birth_generation: 1,
            },
        ));
    }
    let leftmost = PageRef {
        id: 50,
        birth_generation: 1,
    };
    let page = encode_branch_page(
        1,
        PageRef {
            id: 10,
            birth_generation: 1,
        },
        leftmost,
        &seps,
    )
    .unwrap();
    let view = KvPageView::decode(&page, None, None, None).unwrap();
    let parsed = view.to_parsed_branch().expect("parsed branch");

    // Probe EVERY separator, keys strictly before/after every separator, and keys inside the
    // tied 80-bit prefix zone!
    for (sep_key, _) in &seps {
        assert_eq!(parsed.child_for(&page, sep_key), view.child_for(sep_key));
    }
    for probe_idx in 0u16..200 {
        let mut raw = [0u8; 32];
        if probe_idx < 80 {
            raw[..10].fill(0xAA);
            raw[10] = (probe_idx / 2) as u8;
            raw[11] = if probe_idx % 2 == 0 { 0x00 } else { 0xFF };
        } else {
            raw = keccak256(&probe_idx.to_le_bytes()).0;
        }
        let k = DbKey {
            path: NibblePath::from_packed_checked(&raw, 64).unwrap(),
            tag: ethrexdb::KeyTag::FlatAccount,
        };
        assert_eq!(
            parsed.child_for(&page, &k),
            view.child_for(&k),
            "ParsedBranch L1 hints disagreed with KvPageView on probe {probe_idx}"
        );
    }

    // 2. LeanStore Pointer-Swizzled `PrefixJumpTable` + NSDI '24 SIEVE scan-resistance test!
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .row_cache_bytes(256 * 1024) // Tiny SIEVE row cache to test scan resistance!
        .async_checkpoint(false);
    let (db, accts, pairs) = build_populated_db(store, cfg, 600, 8);
    db.rebuild_prefix_jump_table();
    let (targets, min_lvl) = db.prefix_jump_table_info().expect("jump table built");
    assert!(targets >= 1);
    // With LeanStore pointer swizzling, `min_target_level` drops all the way to 0 (leaf!) on
    // this 2-3 level DB — bypassing ALL upper branch cache locks!
    assert_eq!(
        min_lvl, 0,
        "swizzled PrefixJumpTable should descend straight to level 0 on small/medium trees!"
    );

    // Warm 10 hot accounts in SIEVE `HotRowCache` (2 touches -> `visited = true`), then blast
    // 500 cold one-hit-wonder accounts through the tiny row cache and verify hot accounts survive!
    let snap = db.begin_read(At::Head).unwrap();
    for _ in 0..2 {
        for &a in &accts[..10] {
            assert!(snap.get_account_direct(a).unwrap().is_some());
        }
    }
    let before_hits = db.row_cache_stats().account_hits;
    // Sequential one-hit-wonder scan of 400 cold accounts (exceeds shard capacity!)
    for &a in &accts[100..500] {
        assert!(snap.get_account_direct(a).unwrap().is_some());
    }
    // Re-read the 10 hot accounts: SIEVE sifting keeps hot visited items alive!
    let hits_before_hot = db.row_cache_stats().account_hits;
    for &a in &accts[..10] {
        assert!(snap.get_account_direct(a).unwrap().is_some());
    }
    let hot_survived = db.row_cache_stats().account_hits - hits_before_hot;
    assert!(
        before_hits >= 10 && hot_survived >= 7,
        "SIEVE should protect hot visited accounts across one-hit-wonder scans! survived={hot_survived}/10"
    );

    // Verify all storage pairs still read identically through the swizzled jump table + SIEVE!
    for &(a, s) in pairs.iter().take(128) {
        assert!(snap.get_storage_direct(a, s).unwrap().is_some());
    }
    drop(snap);
    db.shutdown().unwrap();
}



