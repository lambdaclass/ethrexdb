#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::Arc;

use ethrexdb::leaf_dir::{RetireUpdate, RetiredLeafSet, default_lidx_path};
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BulkConfig, BulkFlatAccount, Config, Database,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, H256,
    LeafDirIdentity, LeafDirectory, PageRef, PageStore, PosixFileStore, SlotHash, U256, keccak256,
};

fn h256_from_seed(tag: u8, id: u64) -> H256 {
    let mut buf = [0u8; 9];
    buf[0] = tag;
    buf[1..9].copy_from_slice(&id.to_be_bytes());
    keccak256(&buf)
}

fn acct(id: u64) -> AccountHash {
    AccountHash(h256_from_seed(1, id))
}

fn slot(id: u64) -> SlotHash {
    SlotHash(h256_from_seed(2, id))
}

fn acct_state(nonce: u64, balance: u64) -> AccountState {
    AccountState {
        nonce,
        balance: U256::from_u64(balance),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    }
}

fn make_cold_config() -> Config {
    Config {
        cache_bytes: 0,
        row_cache_bytes: 0,
        owner_gen_cache_bytes: 0,
        hot_subtree_cache_bytes: 0,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    }
}

fn make_warm_config() -> Config {
    Config {
        cache_bytes: 8 * 1024 * 1024,
        row_cache_bytes: 0,
        owner_gen_cache_bytes: 0,
        hot_subtree_cache_bytes: 0,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    }
}

#[allow(clippy::type_complexity)]
fn build_test_dataset() -> (
    Vec<BulkFlatAccount>,
    AccountHash,
    Vec<AccountHash>,
    Vec<(AccountHash, SlotHash)>,
    HashMap<AccountHash, AccountState>,
    HashMap<(AccountHash, SlotHash), U256>,
) {
    let mut records: Vec<BulkFlatAccount> = Vec::new();
    let mut oracle_accts: HashMap<AccountHash, AccountState> = HashMap::new();
    let mut oracle_slots: HashMap<(AccountHash, SlotHash), U256> = HashMap::new();

    // 1. 400 EOA & small single-leaf contract accounts across all buckets
    let mut all_accts = Vec::new();
    let mut all_slot_queries = Vec::new();
    for i in 0..400u64 {
        let a = acct(i);
        let st = acct_state(i + 1, (i + 1) * 100);
        let mut slots = Vec::new();
        if i % 4 == 0 {
            for s_idx in 0..4u64 {
                let s = slot(i * 100 + s_idx);
                let v = U256::from_u64(i * 1000 + s_idx + 1);
                slots.push((s, v));
                oracle_slots.insert((a, s), v);
                all_slot_queries.push((a, s));
            }
        }
        oracle_accts.insert(a, st);
        all_accts.push(a);
        records.push((a, st, slots));
    }

    // 2. One mega-contract with 1,200 slots spanning ~25+ L0 leaves!
    let mega = acct(999_999);
    let mega_st = acct_state(42, 777_777);
    let mut mega_slots = Vec::with_capacity(1_200);
    for s_idx in 0..1_200u64 {
        let s = slot(10_000_000 + s_idx);
        let v = U256::from_u64(500_000 + s_idx);
        mega_slots.push((s, v));
        oracle_slots.insert((mega, s), v);
        if s_idx % 12 == 0 {
            all_slot_queries.push((mega, s));
        }
    }
    oracle_accts.insert(mega, mega_st);
    all_accts.push(mega);
    records.push((mega, mega_st, mega_slots));

    // 3. Add absent interior + boundary accounts and absent mega/single contract slots
    for i in 10_000..10_100u64 {
        all_accts.push(acct(i));
    }
    // Boundary edge hashes: all-zero, all-0xff, and exact bucket edges
    all_accts.push(AccountHash(H256([0x00; 32])));
    all_accts.push(AccountHash(H256([0xff; 32])));
    all_accts.push(AccountHash(H256([0x80; 32])));

    // Absent mega-contract slots (interior + boundary 0x00.. and 0xff..)
    for s_idx in 20_000_000..20_000_060u64 {
        all_slot_queries.push((mega, slot(s_idx)));
    }
    all_slot_queries.push((mega, SlotHash(H256([0x00; 32]))));
    all_slot_queries.push((mega, SlotHash(H256([0xff; 32]))));
    // Absent slots on small contracts + missing accounts
    for i in 0..20u64 {
        all_slot_queries.push((acct(i * 4), slot(99_000_000 + i)));
        all_slot_queries.push((acct(50_000 + i), slot(99_100_000 + i)));
    }

    (
        records,
        mega,
        all_accts,
        all_slot_queries,
        oracle_accts,
        oracle_slots,
    )
}

fn verify_snapshot_matches_baseline(
    db: &Database,
    all_accts: &[AccountHash],
    all_slots: &[(AccountHash, SlotHash)],
    oracle_accts: &HashMap<AccountHash, AccountState>,
    oracle_slots: &HashMap<(AccountHash, SlotHash), U256>,
) {
    let snap = db.begin_read(At::Head).unwrap();

    // 1. Single account + get_account_direct
    for &a in all_accts {
        let got = snap.account(a).unwrap();
        let got_direct = snap.get_account_direct(a).unwrap();
        assert_eq!(got, got_direct);
        match oracle_accts.get(&a) {
            Some(exp) => {
                let g = got.expect("expected existing account");
                assert_eq!(g.nonce, exp.nonce);
                assert_eq!(g.balance, exp.balance);
                assert_eq!(g.code_hash, exp.code_hash);
            }
            None => assert!(got.is_none(), "unexpected account {a:?}"),
        }
    }

    // 2. Single storage + get_storage_direct (exercises point_get_pair_with_jump_and_lidx!)
    for &(a, s) in all_slots {
        let got = snap.storage(a, s).unwrap();
        let got_direct = snap.get_storage_direct(a, s).unwrap();
        assert_eq!(got.map(|v| v.0), got_direct);
        let exp = oracle_slots.get(&(a, s)).copied();
        assert_eq!(got, exp, "storage mismatch for ({a:?}, {s:?})");
    }

    // 3. multi_get_accounts
    let batch_accts = snap.multi_get_accounts(all_accts);
    assert_eq!(batch_accts.len(), all_accts.len());
    for (&a, res) in all_accts.iter().zip(batch_accts) {
        let got = res.unwrap();
        match oracle_accts.get(&a) {
            Some(exp) => {
                let g = got.expect("multi_get_accounts missing existing account");
                assert_eq!(g.nonce, exp.nonce);
                assert_eq!(g.balance, exp.balance);
            }
            None => assert!(got.is_none()),
        }
    }

    // 4. multi_get_storage
    let batch_slots = snap.multi_get_storage(all_slots);
    assert_eq!(batch_slots.len(), all_slots.len());
    for (&(a, s), res) in all_slots.iter().zip(batch_slots) {
        assert_eq!(res.unwrap(), oracle_slots.get(&(a, s)).copied());
    }

    // 5. multi_get_mixed_direct
    let (mixed_a, mixed_s) = snap.multi_get_mixed_direct(all_accts, all_slots);
    assert_eq!(mixed_a.len(), all_accts.len());
    assert_eq!(mixed_s.len(), all_slots.len());
    for (&a, res) in all_accts.iter().zip(mixed_a) {
        let got = res.unwrap();
        assert_eq!(got.is_some(), oracle_accts.contains_key(&a));
    }
    for (&(a, s), res) in all_slots.iter().zip(mixed_s) {
        assert_eq!(res.unwrap(), oracle_slots.get(&(a, s)).map(|v| v.0));
    }
}

#[test]
fn lidx_exact_equivalence_and_1hop_io_reduction_across_formats() {
    let (records, _mega, all_accts, all_slots, oracle_accts, oracle_slots) = build_test_dataset();

    for &fmt in &[2u16, 3, 5, 6] {
        let store: Arc<dyn PageStore> = Arc::new(FaultInjectingMemoryStore::new());
        let block_hash = h256_from_seed(99, fmt as u64);
        let (db, _bulk_stats, _root) = match fmt {
            2 => Database::bulk_load_v2(
                Arc::clone(&store),
                make_cold_config(),
                1,
                block_hash,
                BulkConfig::default(),
                records.clone(),
            )
            .unwrap(),
            3 => Database::bulk_load_v3(
                Arc::clone(&store),
                make_cold_config(),
                1,
                block_hash,
                BulkConfig::default(),
                records.clone(),
            )
            .unwrap(),
            5 => Database::bulk_load_v5(
                Arc::clone(&store),
                make_cold_config(),
                1,
                block_hash,
                BulkConfig::default(),
                records.clone(),
            )
            .unwrap(),
            6 => Database::bulk_load_v6(
                Arc::clone(&store),
                make_cold_config(),
                1,
                block_hash,
                BulkConfig::default(),
                records.clone(),
            )
            .unwrap(),
            _ => unreachable!(),
        };

        // Measure baseline cold reads WITHOUT .lidx
        store.reset_stats();
        let snap_no_lidx = db.begin_read(At::Head).unwrap();
        let (_, base_mixed_s, base_stats) =
            snap_no_lidx.multi_get_mixed_direct_with_stats(&all_accts[..64], &all_slots[..64]);
        let base_reads = store.stats().read_pages_completed;
        assert_eq!(base_mixed_s.len(), 64);

        // Build .lidx and verify ZERO L0 leaves were read during build!
        store.reset_stats();
        let lidx_stats = db.build_leaf_directory().unwrap();
        let build_reads = store.stats().read_pages_completed;
        assert!(
            lidx_stats.leaf_count > 10,
            "fmt=v{fmt} should have many leaves, got {}",
            lidx_stats.leaf_count
        );
        assert!(
            lidx_stats.multi_owners >= 1,
            "fmt=v{fmt} must index the mega-contract in multi_owners"
        );
        assert!(
            build_reads < lidx_stats.leaf_count,
            "fmt=v{fmt} build must read ONLY upper/L1 branches (read {build_reads} vs {} leaves)",
            lidx_stats.leaf_count
        );

        // Measure cold reads WITH .lidx — must read strictly fewer pages than baseline!
        store.reset_stats();
        let snap_with_lidx = db.begin_read(At::Head).unwrap();
        let (_, lidx_mixed_s, lidx_trav_stats) =
            snap_with_lidx.multi_get_mixed_direct_with_stats(&all_accts[..64], &all_slots[..64]);
        let lidx_reads = store.stats().read_pages_completed;
        assert_eq!(lidx_mixed_s.len(), 64);
        assert!(
            lidx_reads < base_reads,
            "fmt=v{fmt} .lidx must cut cold NVMe page reads (with_lidx={lidx_reads} vs base={base_reads}, trav_rounds={} vs {})",
            lidx_trav_stats.dependent_rounds,
            base_stats.dependent_rounds,
        );

        // Full equivalence across ALL accounts, ALL slots, ALL APIs (cold cache_bytes=0)
        verify_snapshot_matches_baseline(&db, &all_accts, &all_slots, &oracle_accts, &oracle_slots);

        let after_stats = db.leaf_directory_stats().unwrap();
        assert!(after_stats.hits > 0, "fmt=v{fmt} must record lidx hits");
        assert!(
            after_stats.disk_reads > 0,
            "fmt=v{fmt} must record lidx disk reads"
        );
        drop(snap_no_lidx);
        drop(snap_with_lidx);
        db.shutdown().unwrap();
        drop(db);

        // Reopen with warm page cache and verify again (hits S3FifoPageCache via exact PageRef!)
        let db_warm = Database::open(Arc::clone(&store), make_warm_config()).unwrap();
        db_warm.build_leaf_directory().unwrap();
        verify_snapshot_matches_baseline(
            &db_warm,
            &all_accts,
            &all_slots,
            &oracle_accts,
            &oracle_slots,
        );
        // Second pass hits S3FifoPageCache 100%!
        store.reset_stats();
        verify_snapshot_matches_baseline(
            &db_warm,
            &all_accts,
            &all_slots,
            &oracle_accts,
            &oracle_slots,
        );
        assert_eq!(
            store.stats().read_pages_completed,
            0,
            "fmt=v{fmt} warm second pass must hit S3FifoPageCache with 0 disk reads"
        );
        db_warm.shutdown().unwrap();
    }
}

#[test]
fn lidx_post_checkpoint_mutations_splits_merges_wipes_recreates() {
    let (records, mega, mut all_accts, mut all_slots, mut oracle_accts, mut oracle_slots) =
        build_test_dataset();

    let store: Arc<dyn PageStore> = Arc::new(FaultInjectingMemoryStore::new());
    let (db, _, _) = Database::bulk_load_v6(
        Arc::clone(&store),
        make_warm_config(),
        1,
        h256_from_seed(55, 1),
        BulkConfig::default(),
        records,
    )
    .unwrap();

    db.build_leaf_directory().unwrap();
    let initial_oracle_accts = oracle_accts.clone();
    let initial_oracle_slots = oracle_slots.clone();
    // Pin an MVCC snapshot BEFORE any mutations/checkpoints!
    let pinned_snap = db.begin_read(At::Head).unwrap();

    let mut parent = db.durable_head().block;
    let small_wiped = acct(0); // small contract with 4 slots

    for step in 2..=16u64 {
        let mut accounts_delta = Vec::new();
        let mut storage_delta = Vec::new();
        let mut wiped = Vec::new();

        // 1. Insert 25 brand-new accounts each checkpoint (forces leaf splits!)
        for k in 0..25u64 {
            let new_a = acct(500_000 + step * 100 + k);
            let st = acct_state(step, step * 10 + k);
            accounts_delta.push((new_a, Some(st)));
            oracle_accts.insert(new_a, st);
            all_accts.push(new_a);
        }

        // 2. Update 10 existing accounts
        for k in 0..10u64 {
            let a = acct(10 + k);
            let st = acct_state(step * 5 + k, step * 1000 + k);
            accounts_delta.push((a, Some(st)));
            oracle_accts.insert(a, st);
        }

        // 3. Delete 5 existing accounts (forces merges / shrinks!)
        for k in 0..5u64 {
            let del_a = acct(200 + (step - 2) * 5 + k);
            accounts_delta.push((del_a, None));
            oracle_accts.remove(&del_a);
            oracle_slots.retain(|&(a, _), _| a != del_a);
        }

        // 4. Mutate mega-contract: insert 40 new slots, update 10, delete 10
        let mut mega_changes = Vec::new();
        for k in 0..40u64 {
            let s = slot(80_000_000 + step * 100 + k);
            let v = U256::from_u64(step * 10_000 + k + 1);
            mega_changes.push((s, Some(v)));
            oracle_slots.insert((mega, s), v);
            all_slots.push((mega, s));
        }
        for k in 0..10u64 {
            let s = slot(10_000_000 + k * 7);
            let v = U256::from_u64(step * 777 + k + 1);
            mega_changes.push((s, Some(v)));
            oracle_slots.insert((mega, s), v);
        }
        for k in 0..10u64 {
            let s = slot(10_000_000 + 500 + (step - 2) * 10 + k);
            mega_changes.push((s, None));
            oracle_slots.remove(&(mega, s));
            all_slots.push((mega, s));
        }
        storage_delta.push((mega, mega_changes));

        // 5. Step 7: SELFDESTRUCT + recreate small contract (storage_generation bump!)
        if step == 7 {
            wiped.push(small_wiped);
            oracle_slots.retain(|&(a, _), _| a != small_wiped);
            let new_st = acct_state(999, 12345);
            accounts_delta.push((small_wiped, Some(new_st)));
            oracle_accts.insert(small_wiped, new_st);
            let fresh_s = slot(77_777_777);
            let fresh_v = U256::from_u64(424242);
            storage_delta.push((small_wiped, vec![(fresh_s, Some(fresh_v))]));
            oracle_slots.insert((small_wiped, fresh_s), fresh_v);
            all_slots.push((small_wiped, fresh_s));
        }

        // 6. Step 12: SELFDESTRUCT + recreate the ENTIRE mega-contract!
        if step == 12 {
            wiped.push(mega);
            oracle_slots.retain(|&(a, _), _| a != mega);
            let new_st = acct_state(1, 555);
            accounts_delta.push((mega, Some(new_st)));
            oracle_accts.insert(mega, new_st);
            let fresh_s = slot(88_888_888);
            let fresh_v = U256::from_u64(987654);
            storage_delta.retain(|(a, _)| *a != mega);
            storage_delta.push((mega, vec![(fresh_s, Some(fresh_v))]));
            oracle_slots.insert((mega, fresh_s), fresh_v);
            all_slots.push((mega, fresh_s));
        }

        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: step,
                block_hash: h256_from_seed(55, step),
                accounts: accounts_delta,
                storage: storage_delta,
                wiped_storages: wiped,
            })
            .unwrap();
        parent = rec.visible.block;

        // Verify with overlay live BEFORE checkpoint
        verify_snapshot_matches_baseline(&db, &all_accts, &all_slots, &oracle_accts, &oracle_slots);

        // Flush checkpoint (retires mutated physical_root pages into lidx_retired!)
        db.checkpoint_through(rec.visible.block.hash).unwrap();

        let lstats = db.leaf_directory_stats().expect("lidx remains attached");
        assert!(
            lstats.retired_leaves > 0,
            "step {step} must track retired physical pages"
        );

        // Verify strictly durable disk reads WITH retired leaves!
        verify_snapshot_matches_baseline(&db, &all_accts, &all_slots, &oracle_accts, &oracle_slots);
    }

    // Verify pinned MVCC snapshot from before ALL 15 checkpoints STILL sees exact initial state!
    for (&a, exp) in &initial_oracle_accts {
        let got = pinned_snap.account(a).unwrap().unwrap();
        assert_eq!(got.nonce, exp.nonce);
        assert_eq!(got.balance, exp.balance);
    }
    for (&(a, s), &exp) in &initial_oracle_slots {
        assert_eq!(pinned_snap.storage(a, s).unwrap(), Some(exp));
    }
    drop(pinned_snap);
    db.shutdown().unwrap();
}

#[test]
fn lidx_non_base_birth_generation_leaves() {
    let (records, mega, all_accts, all_slots, mut oracle_accts, mut oracle_slots) =
        build_test_dataset();
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("mixed_gen.db");
    let lidx_path = default_lidx_path(&db_path);

    let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let (db, _, _) = Database::bulk_load_v6(
        Arc::clone(&store),
        make_warm_config(),
        1,
        h256_from_seed(77, 1),
        BulkConfig::default(),
        records,
    )
    .unwrap();

    // Run 4 checkpoints touching a small subset of leaves -> mixed birth_generations (1, 2, 3, 4, 5)!
    let mut parent = db.durable_head().block;
    for step in 2..=5u64 {
        let a = acct(step * 3);
        let st = acct_state(step * 100, step * 500);
        oracle_accts.insert(a, st);
        let s = slot(10_000_000 + step * 50);
        let v = U256::from_u64(step * 9999);
        oracle_slots.insert((mega, s), v);
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: step,
                block_hash: h256_from_seed(77, step),
                accounts: vec![(a, Some(st))],
                storage: vec![(mega, vec![(s, Some(v))])],
                wiped_storages: vec![],
            })
            .unwrap();
        parent = rec.visible.block;
        db.checkpoint_through(rec.visible.block.hash).unwrap();
    }

    // Build .lidx on the mixed-generation DB -> must populate birth_gen_overrides!
    let stats = db.build_leaf_directory().unwrap();
    assert!(
        stats.birth_gen_overrides > 0,
        "mixed-generation DB must have non-base birth_gen_overrides"
    );
    assert!(db.save_leaf_directory(&lidx_path).unwrap());
    db.shutdown().unwrap();
    drop(db);
    drop(store);

    // Reopen fresh with cold cache & auto-loaded .lidx -> verifies overrides survive round-trip!
    let store2: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db2 = Database::open(store2, make_cold_config()).unwrap();
    let loaded = db2
        .leaf_directory_stats()
        .expect("mixed-gen .lidx must auto-load");
    assert_eq!(loaded.birth_gen_overrides, stats.birth_gen_overrides);
    assert_eq!(loaded.leaf_count, stats.leaf_count);
    verify_snapshot_matches_baseline(&db2, &all_accts, &all_slots, &oracle_accts, &oracle_slots);
    db2.shutdown().unwrap();
}

#[test]
fn lidx_adversarial_48bit_prefix_collisions() {
    let mut records: Vec<BulkFlatAccount> = Vec::new();
    let mut oracle_accts = HashMap::new();
    let mut oracle_slots = HashMap::new();
    let mut query_accts = Vec::new();
    let mut query_slots = Vec::new();

    // 250 accounts sharing the EXACT SAME first 6 bytes (48-bit key_mid32 collision across many leaves!)
    let shared_prefix = [0x42u8, 0x13, 0x37, 0xaa, 0xbb, 0xcc];
    for i in 0..250u64 {
        let mut h = [0u8; 32];
        h[..6].copy_from_slice(&shared_prefix);
        h[6..14].copy_from_slice(&(i * 2).to_be_bytes());
        let a = AccountHash(H256(h));
        let st = acct_state(i + 1, i * 10);
        oracle_accts.insert(a, st);
        query_accts.push(a);

        // Also query odd numbers right between present accounts!
        let mut h_absent = h;
        h_absent[6..14].copy_from_slice(&(i * 2 + 1).to_be_bytes());
        query_accts.push(AccountHash(H256(h_absent)));

        // Give account 100 a mega-contract with 250 slots sharing the EXACT SAME first 4 bytes!
        let mut slots = Vec::new();
        if i == 100 {
            for s_idx in 0..250u64 {
                let mut sh = [0u8; 32];
                sh[..4].copy_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
                sh[4..12].copy_from_slice(&(s_idx * 2).to_be_bytes());
                let s = SlotHash(H256(sh));
                let v = U256::from_u64(s_idx + 1);
                slots.push((s, v));
                oracle_slots.insert((a, s), v);
                query_slots.push((a, s));

                let mut sh_abs = sh;
                sh_abs[4..12].copy_from_slice(&(s_idx * 2 + 1).to_be_bytes());
                query_slots.push((a, SlotHash(H256(sh_abs))));
            }
        }
        records.push((a, st, slots));
    }

    let store: Arc<dyn PageStore> = Arc::new(FaultInjectingMemoryStore::new());
    let (db, _, _) = Database::bulk_load_v6(
        store,
        make_cold_config(),
        1,
        h256_from_seed(88, 1),
        BulkConfig::default(),
        records,
    )
    .unwrap();
    db.build_leaf_directory().unwrap();

    verify_snapshot_matches_baseline(&db, &query_accts, &query_slots, &oracle_accts, &oracle_slots);
    db.shutdown().unwrap();
}

#[test]
fn lidx_reorg_rollback_preserves_and_compaction_detaches() {
    let (records, mega, all_accts, all_slots, mut oracle_accts, mut oracle_slots) =
        build_test_dataset();
    let store: Arc<dyn PageStore> = Arc::new(FaultInjectingMemoryStore::new());
    let (db, _, _) = Database::bulk_load_v6(
        store,
        make_warm_config(),
        1,
        h256_from_seed(66, 1),
        BulkConfig::default(),
        records,
    )
    .unwrap();
    db.build_leaf_directory().unwrap();

    let base_accts = oracle_accts.clone();
    let base_slots = oracle_slots.clone();
    let mut parent = db.durable_head().block;

    // Commit 3 uncheckpointed overlays
    for b in 2..=4u64 {
        let a = acct(b);
        let st = acct_state(b * 1000, b * 2000);
        oracle_accts.insert(a, st);
        let s = slot(10_000_000 + b);
        let v = U256::from_u64(b * 333);
        oracle_slots.insert((mega, s), v);
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: b,
                block_hash: h256_from_seed(66, b),
                accounts: vec![(a, Some(st))],
                storage: vec![(mega, vec![(s, Some(v))])],
                wiped_storages: vec![],
            })
            .unwrap();
        parent = rec.visible.block;
    }
    verify_snapshot_matches_baseline(&db, &all_accts, &all_slots, &oracle_accts, &oracle_slots);

    // Roll back all 3 overlays -> .lidx MUST stay attached and valid!
    db.rollback(3).unwrap();
    assert!(
        db.leaf_directory_stats().is_some(),
        "rollback must keep .lidx attached"
    );
    verify_snapshot_matches_baseline(&db, &all_accts, &all_slots, &base_accts, &base_slots);

    // Delete 800 mega-contract slots & checkpoint to create genuinely underfilled pages, then
    // rebuild .lidx and run online compaction -> .lidx MUST detach cleanly!
    let mut del_slots = Vec::new();
    let mut post_del_slots = base_slots.clone();
    for s_idx in 0..800u64 {
        let s = slot(10_000_000 + s_idx);
        del_slots.push((s, None));
        post_del_slots.remove(&(mega, s));
    }
    let rec_del = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: db.durable_head().block,
            block_number: 2,
            block_hash: h256_from_seed(66, 99),
            accounts: vec![],
            storage: vec![(mega, del_slots)],
            wiped_storages: vec![],
        })
        .unwrap();
    db.checkpoint_through(rec_del.visible.block.hash).unwrap();
    db.build_leaf_directory().unwrap();
    assert!(db.leaf_directory_stats().is_some());

    let rep = db.compact_underfilled_pages(99, 64).unwrap();
    assert!(rep.pages_merged > 0, "expected compaction to merge underfilled pages");
    assert!(
        db.leaf_directory_stats().is_none(),
        "compaction must cleanly detach .lidx"
    );
    verify_snapshot_matches_baseline(&db, &all_accts, &all_slots, &base_accts, &post_del_slots);
    db.shutdown().unwrap();

    // Unit test RetiredLeafSet cap detachment
    let set = RetiredLeafSet::empty();
    let upd = set.advance(&[2, 3, 4, 5], 100, 3);
    assert!(
        matches!(upd, RetireUpdate::CapExceeded),
        "exceeding max_retired cap must return CapExceeded"
    );
    let upd_ok = set.advance(&[2, 3, 10_000], 100, 3);
    let RetireUpdate::Updated(next) = upd_ok else {
        panic!("expected Updated");
    };
    assert_eq!(next.len(), 2);
    assert!(next.contains(2));
    assert!(next.contains(3));
    assert!(!next.contains(4));
    assert!(!next.contains(10_000));
    assert!(matches!(
        next.advance(&[2, 3, 200], 100, 3),
        RetireUpdate::Unchanged
    ));
}

#[test]
fn lidx_sidecar_roundtrip_bitrot_mismatch_autoload_and_tiny_trees() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("state.db");
    let lidx_path = default_lidx_path(&db_path);

    let (records, _mega, all_accts, all_slots, oracle_accts, oracle_slots) = build_test_dataset();
    let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let (db, _, _) = Database::bulk_load_v6(
        store,
        make_cold_config(),
        1,
        h256_from_seed(33, 1),
        BulkConfig::default(),
        records,
    )
    .unwrap();
    db.shutdown().unwrap();
    drop(db);

    // Build strictly read-only via PosixFileStore::open_read_only (exact CLI path!)
    let ro_store = PosixFileStore::open_read_only(&db_path).unwrap();
    let (built_dir, fmt, blk_num) = LeafDirectory::build_from_store_readonly(&ro_store).unwrap();
    assert_eq!(fmt, 6);
    assert_eq!(blk_num, 1);
    built_dir.save_to_path(&lidx_path).unwrap();
    let orig_bytes = std::fs::read(&lidx_path).unwrap();

    // Verify read-only verification passes
    let verified = LeafDirectory::verify_from_store_readonly(&lidx_path, &ro_store)
        .unwrap()
        .expect("fresh .lidx must verify");
    assert_eq!(verified.0.leaf_count(), built_dir.leaf_count());

    // 1. Auto-load on Database::open
    let store2: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db2 = Database::open(store2, make_cold_config()).unwrap();
    assert!(
        db2.leaf_directory_stats().is_some(),
        "<db>.lidx must auto-load on Database::open"
    );
    verify_snapshot_matches_baseline(&db2, &all_accts, &all_slots, &oracle_accts, &oracle_slots);

    // 2. Wrong UUID / root / gen / state_root / block_hash / next_id rejections (including
    //    divergent snapshot copy with identical db_uuid + gen + physical_root!)
    let id = built_dir.identity();
    let bad_ids = [
        LeafDirIdentity {
            db_uuid: [0xAAu8; 16],
            ..id
        },
        LeafDirIdentity {
            physical_root: PageRef {
                id: id.physical_root.id + 1,
                birth_generation: id.physical_root.birth_generation,
            },
            ..id
        },
        LeafDirIdentity {
            snapshot_gen: id.snapshot_gen + 1,
            ..id
        },
        LeafDirIdentity {
            state_root: h256_from_seed(200, 1),
            ..id
        },
        LeafDirIdentity {
            block_hash: h256_from_seed(201, 1),
            ..id
        },
        LeafDirIdentity {
            next_id: id.next_id + 1,
            ..id
        },
    ];
    for bad_id in bad_ids {
        assert!(
            LeafDirectory::load_from_path(&lidx_path, bad_id)
                .unwrap()
                .is_none(),
            "mismatched identity {bad_id:?} must be rejected"
        );
    }

    // 3. Bitrot (header, body, trailer), truncation, and trailing garbage rejections
    let bad_path = dir.path().join("bad.lidx");
    for &flip_pos in &[0usize, 20, 110, orig_bytes.len() / 2, orig_bytes.len() - 1] {
        let mut corrupted = orig_bytes.clone();
        corrupted[flip_pos] ^= 0x01;
        std::fs::write(&bad_path, &corrupted).unwrap();
        assert!(
            LeafDirectory::load_from_path(&bad_path, id)
                .unwrap()
                .is_none(),
            "bit flip at offset {flip_pos} must be rejected"
        );
    }
    std::fs::write(&bad_path, &orig_bytes[..orig_bytes.len() - 1]).unwrap();
    assert!(
        LeafDirectory::load_from_path(&bad_path, id)
            .unwrap()
            .is_none(),
        "truncated .lidx must be rejected"
    );
    let mut with_extra = orig_bytes.clone();
    with_extra.push(0);
    std::fs::write(&bad_path, &with_extra).unwrap();
    assert!(
        LeafDirectory::load_from_path(&bad_path, id)
            .unwrap()
            .is_none(),
        "trailing garbage in .lidx must be rejected"
    );

    // 4. Advance DB by a checkpoint -> save_leaf_directory must refuse stale save (Ok(false)),
    //    and stale <db>.lidx must be silently ignored on reopen!
    let parent = db2.durable_head().block;
    let rec = db2
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: 2,
            block_hash: h256_from_seed(33, 2),
            accounts: vec![(acct(1), Some(acct_state(999, 888)))],
            storage: vec![],
            wiped_storages: vec![],
        })
        .unwrap();
    db2.checkpoint_through(rec.visible.block.hash).unwrap();
    assert!(
        !db2.save_leaf_directory(&dir.path().join("stale_attempt.lidx"))
            .unwrap(),
        "save_leaf_directory must return Ok(false) once durable head advances past snapshot_gen"
    );
    db2.shutdown().unwrap();
    drop(db2);

    let store3: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db3 = Database::open(store3, make_cold_config()).unwrap();
    assert!(
        db3.leaf_directory_stats().is_none(),
        "stale .lidx after checkpoint must be ignored cleanly on reopen"
    );
    assert_eq!(
        db3.begin_read(At::Head)
            .unwrap()
            .account(acct(1))
            .unwrap()
            .unwrap()
            .nonce,
        999
    );
    db3.shutdown().unwrap();

    // 5. Tiny H=1 (single leaf v2 DB) and empty (0-account v6 DB) edge cases
    let tiny_store: Arc<dyn PageStore> = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId::default();
    let tiny_db = Database::create_v2(tiny_store, make_cold_config(), genesis).unwrap();
    let rec = tiny_db
        .commit_flat_v2(FlatBlockUpdate {
            parent: tiny_db.durable_head().block,
            block_number: 1,
            block_hash: h256_from_seed(11, 1),
            accounts: vec![(acct(7), Some(acct_state(3, 50)))],
            storage: vec![],
            wiped_storages: vec![],
        })
        .unwrap();
    tiny_db.checkpoint_through(rec.visible.block.hash).unwrap();
    let tiny_stats = tiny_db.build_leaf_directory().unwrap();
    assert_eq!(tiny_stats.leaf_count, 1);
    let tsnap = tiny_db.begin_read(At::Head).unwrap();
    assert_eq!(tsnap.account(acct(7)).unwrap().unwrap().nonce, 3);
    assert!(tsnap.account(acct(8)).unwrap().is_none());
    tiny_db.shutdown().unwrap();

    let empty_store: Arc<dyn PageStore> = Arc::new(FaultInjectingMemoryStore::new());
    let empty_db = Database::create_v6(empty_store, make_cold_config(), genesis).unwrap();
    let empty_stats = empty_db.build_leaf_directory().unwrap();
    assert_eq!(empty_stats.leaf_count, 0);
    assert!(
        empty_db
            .begin_read(At::Head)
            .unwrap()
            .account(acct(1))
            .unwrap()
            .is_none()
    );
    empty_db.shutdown().unwrap();
}

#[test]
fn lidx_deep_h4_tree_and_cli_env_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("deep_h4.db");
    let custom_lidx = dir.path().join("custom.lidx");

    // 10,000 slots in ONE mega-contract -> ~180-220 L0 leaves in ONE FanOut bucket ->
    // forces FanOut(L3) -> BranchV3(L2) -> BranchV3(L1) -> DataV5(L0) (height 4)!
    let mega = acct(424_242);
    let mega_st = acct_state(7, 999);
    let mut mega_slots = Vec::with_capacity(10_000);
    let mut sample_slots = Vec::new();
    let mut oracle_slots = HashMap::new();
    for s_idx in 0..10_000u64 {
        let s = slot(30_000_000 + s_idx);
        let v = U256::from_u64(s_idx + 1);
        mega_slots.push((s, v));
        if s_idx % 50 == 0 {
            sample_slots.push((mega, s));
            oracle_slots.insert((mega, s), v);
        }
    }
    // Also add 200 absent slots on the mega-contract
    for s_idx in 40_000_000..40_000_200u64 {
        sample_slots.push((mega, slot(s_idx)));
    }

    let mut records: Vec<BulkFlatAccount> = vec![(mega, mega_st, mega_slots)];
    let mut oracle_accts = HashMap::new();
    oracle_accts.insert(mega, mega_st);
    let mut sample_accts = vec![mega];
    for i in 0..120u64 {
        let a = acct(700_000 + i);
        let st = acct_state(i + 1, i * 10);
        records.push((a, st, vec![]));
        oracle_accts.insert(a, st);
        sample_accts.push(a);
    }

    let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let (db, _, _) = Database::bulk_load_v6(
        store,
        make_cold_config(),
        1,
        h256_from_seed(44, 1),
        BulkConfig {
            target_leaf_fill: 0.25,
            target_branch_fill: 0.25,
            ..Default::default()
        },
        records,
    )
    .unwrap();
    let (_, tree_stats) = db.audit_allocator_and_stats().unwrap();
    assert!(
        tree_stats.height >= 4,
        "expected H >= 4 tree for 10K-slot mega-contract, got H={}",
        tree_stats.height
    );
    db.shutdown().unwrap();
    drop(db);

    // Build .lidx strictly read-only from L2 -> L1 (zero L0 reads!)
    let ro = PosixFileStore::open_read_only(&db_path).unwrap();
    let (built, fmt, _) = LeafDirectory::build_from_store_readonly(&ro).unwrap();
    let build_reads = ro.stats().read_pages_completed;
    assert_eq!(fmt, 6);
    assert!(
        build_reads < built.leaf_count(),
        "H=4 build must read only upper/L1 pages ({build_reads} < {} leaves)",
        built.leaf_count()
    );
    built.save_to_path(&custom_lidx).unwrap();

    // Open DB and attach via load_leaf_directory (cold cache -> 1-hop reads!)
    let store2: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db2 = Database::open(Arc::clone(&store2), make_cold_config()).unwrap();
    assert!(db2.leaf_directory_stats().is_none());

    // Cold baseline single SLOAD on mega-contract without .lidx: reads FanOut + L2 + L1 + L0 (>= 3 pages)
    store2.reset_stats();
    let snap_base = db2.begin_read(At::Head).unwrap();
    let v_base = snap_base.storage(mega, sample_slots[50].1).unwrap();
    let base_single_reads = store2.stats().read_pages_completed;
    drop(snap_base);

    // Attach .lidx -> cold single SLOAD (Account + Storage pair!) reads at most 2 pages (1 acct leaf + 1 slot leaf)!
    let loaded = db2
        .load_leaf_directory(&custom_lidx)
        .unwrap()
        .expect("custom.lidx must load");
    assert_eq!(loaded.multi_owners, 1);

    store2.reset_stats();
    let snap_lidx = db2.begin_read(At::Head).unwrap();
    let v_lidx = snap_lidx.storage(mega, sample_slots[50].1).unwrap();
    let lidx_single_reads = store2.stats().read_pages_completed;
    assert_eq!(v_lidx, v_base);
    assert!(
        lidx_single_reads <= 2 && lidx_single_reads < base_single_reads,
        "1-hop .lidx cold SLOAD must read <= 2 pages (got {lidx_single_reads} vs baseline {base_single_reads})"
    );
    drop(snap_lidx);

    verify_snapshot_matches_baseline(&db2, &sample_accts, &sample_slots, &oracle_accts, &oracle_slots);
    db2.shutdown().unwrap();
}

#[test]
fn lidx_m57b_v6_session_drain_and_prefetch_bit_identical() {
    let (records, mega, _all_accts, _all_slots, _, _) = build_test_dataset();

    let mk_cfg = || Config {
        cache_bytes: 8 * 1024 * 1024,
        row_cache_bytes: 0,
        owner_gen_cache_bytes: 0,
        hot_subtree_cache_bytes: 0,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    };

    let store_base: Arc<dyn PageStore> = Arc::new(FaultInjectingMemoryStore::new());
    let store_lidx: Arc<dyn PageStore> = Arc::new(FaultInjectingMemoryStore::new());
    let b1_hash = h256_from_seed(123, 1);

    let (db_base, _, root_base) = Database::bulk_load_v6(
        Arc::clone(&store_base),
        mk_cfg(),
        1,
        b1_hash,
        BulkConfig {
            target_leaf_fill: 0.5,
            target_branch_fill: 0.5,
            ..Default::default()
        },
        records.clone(),
    )
    .unwrap();
    let (db_lidx, _, root_lidx) = Database::bulk_load_v6(
        Arc::clone(&store_lidx),
        mk_cfg(),
        1,
        b1_hash,
        BulkConfig {
            target_leaf_fill: 0.5,
            target_branch_fill: 0.5,
            ..Default::default()
        },
        records,
    )
    .unwrap();
    assert_eq!(root_base, root_lidx);

    // Attach `.lidx` ONLY to `db_lidx` (and keep it attached across checkpoints & sessions!).
    db_lidx.build_leaf_directory().unwrap();

    // Run 6 consecutive Format v6 `V2BlockCommitSession` blocks (exercising `V2PrefetchActor`,
    // `early_coloc`, `v6_coloc_phys_keys`, `parallel_prefetch_mixed_ranges_v2`, `scan_range_*`,
    // `load_colocated_*_leaf_bundle`, `parent_accounts_batch_with_pool`, and post-checkpoint
    // retired leaves!).
    let mut parent_base = db_base.durable_head().block;
    let mut parent_lidx = db_lidx.durable_head().block;
    for blk in 2..=7u64 {
        let bhash = h256_from_seed(123, blk);
        let mut acct_updates = Vec::new();
        let mut stor_updates = Vec::new();
        for k in 0..12u64 {
            let a = acct(blk * 10 + k);
            acct_updates.push((a, Some(acct_state(blk * 100 + k, blk * 500 + k))));
        }
        // New account + deleted account + small contract mutation + mega-contract mutations
        let new_a = acct(600_000 + blk);
        acct_updates.push((new_a, Some(acct_state(1, 777))));
        let small_c = acct(((blk - 2) * 4) % 100);
        stor_updates.push((
            small_c,
            vec![
                (slot(90_000 + blk), Some(U256::from_u64(blk * 17))),
                (slot(((blk - 2) * 4) % 100 * 100), None),
            ],
        ));
        let mut mega_muts = Vec::new();
        for k in 0..15u64 {
            mega_muts.push((
                slot(10_000_000 + blk * 30 + k),
                Some(U256::from_u64(blk * 10_000 + k + 1)),
            ));
            mega_muts.push((slot(70_000_000 + blk * 30 + k), Some(U256::from_u64(k + 9))));
        }
        stor_updates.push((mega, mega_muts));

        let update = FlatBlockUpdate {
            parent: parent_base,
            block_number: blk,
            block_hash: bhash,
            accounts: acct_updates.clone(),
            storage: stor_updates.clone(),
            wiped_storages: if blk == 5 { vec![acct(4)] } else { vec![] },
        };
        let mut update_lidx = update.clone();
        update_lidx.parent = parent_lidx;

        let mut sess_base = db_base
            .begin_v2_block_session(parent_base, blk, bhash)
            .unwrap();
        let mut sess_lidx = db_lidx
            .begin_v2_block_session(parent_lidx, blk, bhash)
            .unwrap();

        // Trigger speculative prefetching + contract updates on both sessions!
        let touched: Vec<AccountHash> = acct_updates.iter().map(|(a, _)| *a).collect();
        sess_base.prefetch_touched(&touched);
        sess_lidx.prefetch_touched(&touched);
        for (c, delta) in &stor_updates {
            let pairs: Vec<(AccountHash, SlotHash)> = delta.iter().map(|(s, _)| (*c, *s)).collect();
            sess_base.prefetch_mutated_storage_leaves(&pairs);
            sess_lidx.prefetch_mutated_storage_leaves(&pairs);
        }

        let rec_base = sess_base.finish(update).unwrap();
        let rec_lidx = sess_lidx.finish(update_lidx).unwrap();
        assert_eq!(
            rec_base.visible.block.state_root,
            rec_lidx.visible.block.state_root,
            "block {blk} state_root mismatch between baseline and .lidx session!"
        );
        parent_base = rec_base.visible.block;
        parent_lidx = rec_lidx.visible.block;

        // Checkpoint every 2 blocks so subsequent sessions exercise retired leaves in `drain`!
        if blk % 2 == 1 {
            db_base.checkpoint_through(parent_base.hash).unwrap();
            db_lidx.checkpoint_through(parent_lidx.hash).unwrap();
            let v_base = db_base.verify_inline_merkle_v2().unwrap();
            let v_lidx = db_lidx.verify_inline_merkle_v2().unwrap();
            assert_eq!(v_base, v_lidx);
            assert_eq!(v_lidx, parent_lidx.state_root);
        }
    }

    let lstats = db_lidx
        .leaf_directory_stats()
        .expect("lidx remains attached across sessions & checkpoints");
    assert!(lstats.hits > 0, "lidx must record hits during sessions");
    assert!(
        lstats.retired_leaves > 0,
        "lidx must track retired leaves across checkpoints"
    );

    db_base.shutdown().unwrap();
    db_lidx.shutdown().unwrap();
}
