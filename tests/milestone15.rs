#![forbid(unsafe_code)]

//! Milestone 15 regression & soundness tests (zero on-disk format changes to v1–v4):
//!
//! 1. **256-Subtree Parallel `.sflt` Builder** (`build_storage_filter` on Format v2, v3, AND v4):
//!    0% false negatives across all accounts/slots, exact `covered_slots`, sidecar `.sflt` save +
//!    strict CRC32C reload!
//! 2. **Budget-Aware Auto Top-K `.sflt` Builder** (`build_storage_filter_auto`):
//!    - Skewed mega-contract histogram where naive `MegaContractsOnly` (`min_contract_slots = 256`)
//!      would saturate below `4 bpk`: `build_storage_filter_auto(budget, 10.0)` selects the largest
//!      top-K contracts fitting at `>= 10.0 bpk` (`< 2%` FPR!), stays within `budget`, and has 0
//!      false negatives on BOTH covered mega-contracts and uncovered smaller contracts!
//!    - Generous budget: automatically promotes to `AllStorage` mode (`all_storage_mode == true`)
//!      covering 100% of contracts with zero `covered_owners` overhead.
//! 3. **`.sflt` `0 -> X` `SSTORE` Low-Priority Leaf Prefetch (`V2BlockCommitSession`)**:
//!    Proves that on a cold Format v4 DB with `.sflt` enabled, `0 -> X` `SSTORE` leaves skipped
//!    during `exec` are asynchronously warmed into `S3FifoPageCache` via `prefetch_jobs` before
//!    `finish()`, eliminating the `exec -> drain` leaf-warming shift while preserving bit-identical
//!    Yellow Paper `state_root`s!

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use ethrexdb::sim::oracle_state_root;
use ethrexdb::{
    AccountHash, AccountState, At, BulkConfig, BulkError, BulkFlatAccount, Config, Database,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, PageStore,
    SlotHash, U256, keccak256,
};

fn make_acct(i: u64) -> AccountHash {
    AccountHash(keccak256(&i.to_le_bytes()))
}

fn make_slot(acct_i: u64, slot_j: u64) -> SlotHash {
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&acct_i.to_le_bytes());
    buf[8..16].copy_from_slice(&slot_j.to_le_bytes());
    SlotHash(keccak256(&buf))
}

#[test]
fn milestone15_parallel_256_subtree_sflt_builder_v4_v3_v2_zero_false_negatives() {
    let dir = tempfile::tempdir().unwrap();

    // Build 320 accounts spread across all 256 FanOut buckets with 20 slots each = 6,400 slots.
    let mut bulk_accounts: Vec<BulkFlatAccount> = Vec::with_capacity(320);
    let mut expected_present: Vec<(AccountHash, SlotHash, U256)> = Vec::with_capacity(6_400);
    for i in 0..320u64 {
        let a = make_acct(i);
        let mut slots = Vec::with_capacity(20);
        for j in 0..20u64 {
            let s = make_slot(i, j);
            let v = U256::from_u64(i * 10_000 + j + 1);
            slots.push((s, v));
            expected_present.push((a, s, v));
        }
        bulk_accounts.push((
            a,
            AccountState {
                nonce: i + 1,
                balance: U256::from_u64(1_000_000 + i),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }
    bulk_accounts.sort_unstable_by_key(|a| a.0);

    // Verify parallel `.sflt` builder on Format v4 (256-way FanOutPage + dual tree), Format v3
    // (256-way FanOutPage), AND Format v2 (B+ Branch root with boundary-spanning runs!).
    for format_label in ["v4", "v3", "v2"] {
        let store = Arc::new(FaultInjectingMemoryStore::new());
        let cfg = Config {
            cache_bytes: 512 * 1024,
            row_cache_bytes: 0,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        };
        let iter = bulk_accounts
            .clone()
            .into_iter()
            .map(Ok::<BulkFlatAccount, BulkError>);
        let (db, _, _) = match format_label {
            "v4" => Database::bulk_load_v4_streaming(
                store.clone(),
                cfg,
                1,
                keccak256(b"m15-v4-b1"),
                BulkConfig::default(),
                iter,
            )
            .unwrap(),
            "v3" => Database::bulk_load_v3_streaming(
                store.clone(),
                cfg,
                1,
                keccak256(b"m15-v3-b1"),
                BulkConfig::default(),
                iter,
            )
            .unwrap(),
            "v2" => Database::bulk_load_v2_streaming(
                store.clone(),
                cfg,
                1,
                keccak256(b"m15-v2-b1"),
                BulkConfig::default(),
                iter,
            )
            .unwrap(),
            _ => unreachable!(),
        };

        // 1. AllStorage parallel build
        let stats = db.build_storage_filter(64 * 1024, 0).unwrap();
        assert!(stats.all_storage_mode, "{format_label}: expected AllStorage");
        assert_eq!(
            stats.covered_slots, 6_400,
            "{format_label}: exact covered_slots mismatch"
        );
        assert!(
            stats.bits_per_key() >= 10.0,
            "{format_label}: expected >= 10 bpk, got {:.2}",
            stats.bits_per_key()
        );

        // Save & reload sidecar strictly bound to (db_uuid, generation, physical_root, crc32c)!
        let sflt_path = dir.path().join(format!("m15_{format_label}.sflt"));
        assert!(db.save_storage_filter(&sflt_path).unwrap());
        db.clear_storage_filter();
        let reloaded = db.load_storage_filter(&sflt_path).unwrap().unwrap();
        assert_eq!(reloaded.covered_slots, 6_400);

        // 0% false negatives across ALL 6,400 present slots!
        let snap = db.begin_read(At::Head).unwrap();
        for &(a, s, v) in &expected_present {
            assert_eq!(
                snap.get_storage_direct(a, s).unwrap(),
                Some(v.0),
                "{format_label}: FALSE NEGATIVE on present slot!"
            );
        }
        // High rejection rate on 2,000 absent slots!
        let mut absent_found = 0usize;
        for i in 0..200u64 {
            let a = make_acct(i);
            for j in 10_000..10_010u64 {
                assert_eq!(snap.get_storage_direct(a, make_slot(i, j)).unwrap(), None);
                absent_found += 1;
            }
        }
        let st_after = db.storage_filter_stats().unwrap();
        assert_eq!(absent_found, 2_000);
        assert!(
            st_after.rejects >= 1_900,
            "{format_label}: expected >= 95% absent rejection, got {}/2000",
            st_after.rejects
        );
        drop(snap);

        // 2. MegaContractsOnly parallel build (`min_contract_slots = 20`)
        let mstats = db.build_storage_filter(64 * 1024, 20).unwrap();
        assert!(!mstats.all_storage_mode);
        assert_eq!(mstats.covered_contracts, 320);
        assert_eq!(mstats.covered_slots, 6_400);
        db.shutdown().unwrap();
    }
}

#[test]
fn milestone15_build_storage_filter_auto_prevents_mainnet_bloom_saturation() {
    let store = Arc::new(FaultInjectingMemoryStore::new());

    // Construct a skewed Mainnet-like storage histogram:
    // - 3 mega-contracts: 1,500 slots each = 4,500 slots
    // - 10 medium contracts: 400 slots each = 4,000 slots
    // - 80 small contracts: 40 slots each = 3,200 slots
    // Total = 11,700 slots across 93 contracts.
    let mut bulk_accounts: Vec<BulkFlatAccount> = Vec::new();
    let mut mega_accts = Vec::new();
    let mut small_accts = Vec::new();
    let mut all_present = Vec::new();

    for i in 0..93u64 {
        let a = make_acct(50_000 + i);
        let slot_cnt = if i < 3 {
            mega_accts.push(a);
            1_500u64
        } else if i < 13 {
            400u64
        } else {
            small_accts.push(a);
            40u64
        };
        let mut slots = Vec::with_capacity(slot_cnt as usize);
        for j in 0..slot_cnt {
            let s = make_slot(50_000 + i, j);
            let v = U256::from_u64(i * 100_000 + j + 1);
            slots.push((s, v));
            all_present.push((a, s, v));
        }
        bulk_accounts.push((
            a,
            AccountState {
                nonce: i + 1,
                balance: U256::from_u64(999 + i),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }
    bulk_accounts.sort_unstable_by_key(|a| a.0);

    let (db, _, _) = Database::bulk_load_v4_streaming(
        store,
        Config {
            cache_bytes: 512 * 1024,
            row_cache_bytes: 0,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
        1,
        keccak256(b"m15-auto-b1"),
        BulkConfig::default(),
        bulk_accounts
            .into_iter()
            .map(Ok::<BulkFlatAccount, BulkError>),
    )
    .unwrap();

    // Case A: Tight budget = 8 KiB (`65,536 bits`).
    // At 10.0 bpk, capacity is ~6,553 slots (< 11,700 total slots!).
    // Naive `min_contract_slots = 40` would cram all 11,700 slots into 8 KiB = 5.6 bpk (higher FPR),
    // whereas `build_storage_filter_auto(8 KiB, 10.0)` MUST pick the largest top-K contracts
    // (including all 3 mega-contracts!), stay <= 8 KiB, and maintain >= 10.0 bpk!
    let tight_budget = 8 * 1024;
    let tight = db.build_storage_filter_auto(tight_budget, 10.0).unwrap();
    assert!(!tight.all_storage_mode, "tight 8 KiB budget must select top-K mode");
    assert!(
        tight.bits_per_key() >= 10.0,
        "auto builder MUST NOT saturate below 10.0 bpk, got {:.2}",
        tight.bits_per_key()
    );
    assert!(
        tight.covered_contracts >= 3,
        "must cover at least the 3 mega-contracts, got {}",
        tight.covered_contracts
    );
    assert!(
        tight.covered_slots >= 4_500 && tight.covered_slots <= 6_600,
        "expected ~4,500..6,500 top-K slots, got {}",
        tight.covered_slots
    );

    // Verify 0% false negatives across ALL 11,700 slots (covered mega-contracts AND uncovered small)!
    let snap = db.begin_read(At::Head).unwrap();
    for &(a, s, v) in &all_present {
        assert_eq!(
            snap.get_storage_direct(a, s).unwrap(),
            Some(v.0),
            "FALSE NEGATIVE in auto top-K filter!"
        );
    }
    // Verify high rejection rate (> 97%) on absent probes inside the 3 covered mega-contracts!
    db.storage_filter_stats(); // smoke
    let mut absent_checks = 0u64;
    for (idx, &a) in mega_accts.iter().enumerate() {
        for j in 90_000..90_400u64 {
            assert_eq!(
                snap.get_storage_direct(a, make_slot(50_000 + idx as u64, j))
                    .unwrap(),
                None
            );
            absent_checks += 1;
        }
    }
    let st_tight = db.storage_filter_stats().unwrap();
    assert!(
        st_tight.rejects >= (absent_checks * 95) / 100,
        "expected >= 95% absent rejection on mega-contracts at >=10 bpk, got {}/{}",
        st_tight.rejects,
        absent_checks
    );
    drop(snap);

    // Case B: Generous budget = 64 KiB (`524,288 bits` -> capacity 52k slots >> 11,700 total).
    // `build_storage_filter_auto` MUST auto-promote to `AllStorage` covering 100% of all 11,700 slots!
    let generous = db.build_storage_filter_auto(64 * 1024, 10.0).unwrap();
    assert!(
        generous.all_storage_mode,
        "generous budget must auto-promote to AllStorage mode"
    );
    assert_eq!(generous.covered_slots, 11_700);
    assert!(generous.bits_per_key() >= 10.0);

    db.shutdown().unwrap();
}

#[test]
fn milestone15_sflt_mutated_storage_leaf_prefetch_warms_cold_writes_during_exec() {
    let store = Arc::new(FaultInjectingMemoryStore::new());

    // Build a Format v4 DB with 200 contracts x 15 existing slots = 3,000 slots across many leaves.
    let mut bulk_accounts: Vec<BulkFlatAccount> = Vec::with_capacity(200);
    let mut oracle_accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut oracle_stors: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    for i in 0..200u64 {
        let a = make_acct(900_000 + i);
        let st = AccountState {
            nonce: i + 1,
            balance: U256::from_u64(50_000 + i),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let mut slots = Vec::with_capacity(15);
        let mut smap = BTreeMap::new();
        for j in 0..15u64 {
            let s = make_slot(900_000 + i, j);
            let v = U256::from_u64(i * 1000 + j + 1);
            slots.push((s, v));
            smap.insert(s, v);
        }
        oracle_accts.insert(a, st);
        oracle_stors.insert(a, smap);
        bulk_accounts.push((a, st, slots));
    }
    bulk_accounts.sort_unstable_by_key(|a| a.0);

    let (db, _, _) = Database::bulk_load_v4_streaming(
        store.clone(),
        Config {
            cache_bytes: 4 * 1024 * 1024,
            row_cache_bytes: 0,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
        1,
        keccak256(b"m15-pf-b1"),
        BulkConfig::default(),
        bulk_accounts
            .into_iter()
            .map(Ok::<BulkFlatAccount, BulkError>),
    )
    .unwrap();
    db.shutdown().unwrap();
    drop(db);

    // Reopen completely COLD (empty S3FifoPageCache!) and attach `.sflt`!
    let db = Database::open(
        store.clone(),
        Config {
            cache_bytes: 4 * 1024 * 1024,
            row_cache_bytes: 0,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
    )
    .unwrap();
    let fstats = db.build_storage_filter_auto(64 * 1024, 10.0).unwrap();
    assert_eq!(fstats.covered_slots, 3_000);

    // A randomly seeded Bloom filter can pass an absent key. Inspect a copy of
    // this exact filter to select definite negatives without warming DB pages.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cold-writes.sflt");
    assert!(db.save_storage_filter(&path).unwrap());
    let active = db.durable_head().generation & 1;
    let page = ethrexdb::AlignedPage(store.copy_stable_page(active).unwrap());
    let root = ethrexdb::RootPage::decode(&page, active).unwrap();
    let filter = ethrexdb::StorageSlotFilter::load_from_file_bound(
        &path,
        root.db_uuid,
        root.generation,
        root.physical_root,
        Some(root.state_root),
    )
    .unwrap()
    .unwrap();

    // Prepare 24 brand-new `0 -> X` SSTORE writes across 24 distinct contracts!
    let mut new_slot_pairs = Vec::new();
    let mut acct_updates = Vec::new();
    let mut stor_updates = Vec::new();
    for i in 0..24u64 {
        let a = make_acct(900_000 + i * 7);
        let new_slot = (99_999..100_031)
            .map(|j| make_slot(900_000 + i * 7, j))
            .find(|&slot| !filter.may_contain_quiet(a, slot))
            .expect("expected a definite negative for each contract");
        let new_val = U256::from_u64(777_777 + i);
        let mut st = oracle_accts[&a];
        st.nonce += 1;
        oracle_accts.insert(a, st);
        oracle_stors.entry(a).or_default().insert(new_slot, new_val);
        new_slot_pairs.push((a, new_slot));
        acct_updates.push((a, Some(st)));
        stor_updates.push((a, vec![(new_slot, Some(new_val))]));
    }

    // During `exec`: implicit `SLOAD` on each `0 -> X` slot is rejected by `.sflt` with 0 NVMe I/O!
    let snap = db.begin_read(At::Head).unwrap();
    let reads_before_sload = store.stats().read_pages_completed;
    for &(a, s) in &new_slot_pairs {
        assert_eq!(snap.get_storage_direct(a, s).unwrap(), None);
    }
    let reads_after_sload = store.stats().read_pages_completed;
    assert_eq!(
        db.storage_filter_stats().unwrap().rejects - fstats.rejects,
        new_slot_pairs.len() as u64
    );
    assert_eq!(
        reads_after_sload, reads_before_sload,
        ".sflt should reject cold 0 -> X SLOADs with 0 NVMe page reads!"
    );
    drop(snap);

    // Now start `V2BlockCommitSession` and call `prefetch_mutated_storage_leaves` during `exec`!
    let parent = db.head_block();
    let b2_hash = keccak256(b"m15-pf-b2");
    let mut sess = db.begin_v2_block_session(parent, 2, b2_hash).unwrap();
    sess.prefetch_mutated_storage_leaves(&new_slot_pairs);
    // Give the low-priority `prefetch_jobs` worker a brief window (simulating EVM exec time)
    // to warm the `physical_root` `FlatStorage` leaves into `S3FifoPageCache`!
    std::thread::sleep(Duration::from_millis(30));
    let reads_after_prefetch = store.stats().read_pages_completed;
    assert!(
        reads_after_prefetch > reads_after_sload,
        "prefetch_mutated_storage_leaves must warm physical_root leaves into S3FifoPageCache during exec!"
    );

    let rec = sess
        .finish(FlatBlockUpdate {
            parent,
            block_number: 2,
            block_hash: b2_hash,
            accounts: acct_updates,
            storage: stor_updates,
            wiped_storages: vec![],
        })
        .unwrap();
    assert_eq!(
        rec.state_root,
        oracle_state_root(&oracle_accts, &oracle_stors),
        "Format v4 state_root must match Yellow Paper oracle bit-for-bit!"
    );
    db.checkpoint_through(b2_hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), rec.state_root);
    db.audit_allocator().unwrap();
    db.shutdown().unwrap();
}
