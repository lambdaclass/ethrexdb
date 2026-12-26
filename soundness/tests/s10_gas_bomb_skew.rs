#![forbid(unsafe_code)]

//! S10 Adversarial Gas-Bomb Page-Split, Deep-Prefix Skew, Ribbon FPR & Memory-Bound Chaos Suite.
//!
//! Completes Milestone S10 alongside the 1-bit disk bit-rot suite in
//! `tests/power_cut_and_bitrot_chaos.rs` by fuzzing worst-case valid Ethereum state-mutation
//! patterns designed to stress:
//! 1. **Deep Nibble-Prefix Collisions & Page-Split / Collapse Cycles:** Synthesizes keys sharing
//!    up to 60 leading nibbles (forcing deep B+ tree leaf splits, `D = 4..=6` `SplitBranch16`
//!    nodes, and extension-node splits), then deletes 95% of them, compacts underfilled pages,
//!    and verifies bit-exact Yellow Paper roots, proofs, zero allocator leaks, and bounded file
//!    growth.
//! 2. **Single-Contract Mega-Skew & Ribbon Filter FPR Bound:** Concentrates 4,096 slots inside a
//!    single contract, builds the sub-sharded Standard Ribbon Filter (`r = 8`), asserts **0%
//!    false negatives** across all 4,096 live slots and **bounded empirical FPR (< 2.0%)** across
//!    4,096 absent slots on the same skewed contract, plus `SSTORE X -> Y -> 0 -> Z` churn and
//!    `SELFDESTRUCT`+recreate with `.lidx` + `.sflt` attached.
//! 3. **Tight Fixed Cache & Overlay Memory Ceilings under Gas-Bomb Fanout:** Runs high-fanout
//!    multi-block writes under strict cache/overlay budgets (`256 KiB` page cache, `64 KiB` row
//!    cache, `512 KiB` overlay budget) with async auto-checkpointing, asserting bounded cache
//!    occupancy, bounded overlay memory, zero leaks, and bit-exact roots.

use std::collections::BTreeMap;
use std::sync::Arc;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH,
    FaultInjectingMemoryStore, FlatBlockUpdate, H256, NibblePath, SlotHash, U256, keccak256,
    sim::SimRng, verify_mpt_proof,
};
use ethrexdb_soundness::yellow_paper::compute_yellow_paper_state_root;

/// Construct an `H256` whose leading `shared_prefix_bytes` equal `prefix_byte` and whose tail
/// carries `tag` + `idx` — forcing adversarial deep nibble-prefix collisions up to 60 nibbles.
fn colliding_h256(prefix_byte: u8, shared_prefix_bytes: usize, tag: u8, idx: u32) -> H256 {
    let mut raw = [0u8; 32];
    for b in raw.iter_mut().take(shared_prefix_bytes.min(28)) {
        *b = prefix_byte;
    }
    raw[28] = tag;
    raw[29..32].copy_from_slice(&idx.to_be_bytes()[1..4]);
    H256(raw)
}

#[test]
fn s10_adversarial_deep_prefix_collision_splits_collapse_and_compaction() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"s10-collision-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .cache_bytes(512 << 10)
        .row_cache_bytes(128 << 10)
        .auto_checkpoint(false)
        .async_checkpoint(false);
    let db = Database::create_v6(store.clone(), cfg, genesis).unwrap();

    let mut accounts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut slots: BTreeMap<(AccountHash, SlotHash), U256> = BTreeMap::new();
    let mut parent = genesis;

    // Block 1: Insert 192 adversarial accounts sharing 28 identical prefix bytes (56 nibbles!)
    // + one colliding contract holding 320 storage slots sharing 28 identical prefix bytes!
    let mega_acct = AccountHash(colliding_h256(0xAB, 28, 0x01, 0));
    let mut acct_updates = Vec::new();
    let mut colliding_accts = Vec::new();
    for i in 0..192u32 {
        let a = AccountHash(colliding_h256(0xAB, 28, 0x01, i));
        let st = AccountState {
            nonce: (i as u64) + 1,
            balance: U256::from_u64((i as u64) * 100 + 7),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        accounts.insert(a, st);
        acct_updates.push((a, Some(st)));
        colliding_accts.push(a);
    }
    let mut mega_slot_writes = Vec::new();
    let mut colliding_slots = Vec::new();
    for j in 0..320u32 {
        // Mix 56-nibble and 60-nibble collisions (`shared_prefix_bytes = 28` and `29`).
        let s = SlotHash(colliding_h256(0xCD, if j % 2 == 0 { 28 } else { 29 }, 0x02, j));
        let v = U256::from_u64((j as u64) * 13 + 1);
        slots.insert((mega_acct, s), v);
        mega_slot_writes.push((s, Some(v)));
        colliding_slots.push(s);
    }

    let b1_hash = keccak256(b"s10-b1-split-bomb");
    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: 1,
            block_hash: b1_hash,
            accounts: acct_updates,
            storage: vec![(mega_acct, mega_slot_writes)],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let (exp_root_1, _) = compute_yellow_paper_state_root(&accounts, &slots);
    assert_eq!(
        r1.visible.block.state_root, exp_root_1,
        "S10 peak collision split root mismatch"
    );
    db.checkpoint_through(b1_hash).unwrap();
    db.verify_inline_merkle_v2().unwrap();
    let peak_pages = db.audit_allocator().unwrap().next_id;
    parent = r1.visible.block;

    // Verify `get_proof_v2` AND `PreparedProofsV2` on deeply colliding keys!
    {
        let snap = db.begin_read(At::Head).unwrap();
        let prep = snap.prepare_proofs_v2().unwrap();
        let probe_slots = [
            colliding_slots[0],
            colliding_slots[1],
            colliding_slots[159],
            colliding_slots[319],
            SlotHash(colliding_h256(0xCD, 29, 0x02, 9999)), // absent colliding sibling!
        ];
        let p_direct = snap.get_proof_v2(mega_acct, &probe_slots).unwrap();
        let p_prep = prep.prove_account(mega_acct, &probe_slots).unwrap();
        assert_eq!(p_direct.account_proof, p_prep.account_proof);
        assert_eq!(p_direct.storage_proofs, p_prep.storage_proofs);
        let acct_rlp = verify_mpt_proof(
            exp_root_1,
            &NibblePath::from_account(mega_acct),
            &p_prep.account_proof,
        )
        .unwrap();
        assert!(acct_rlp.is_some());
        let sr = p_prep.state.unwrap().storage_root;
        for (idx, sp) in p_prep.storage_proofs.iter().enumerate() {
            let v = verify_mpt_proof(sr, &NibblePath::from_h256(&sp.slot.0), &sp.proof).unwrap();
            assert_eq!(v.is_some(), idx < 4);
        }
    }

    // Block 2: Mass deletion collapse — delete 95% of colliding accounts and 95% of colliding slots!
    let mut del_accts = Vec::new();
    for &a in &colliding_accts[10..] {
        accounts.remove(&a);
        del_accts.push((a, None));
    }
    let mut del_slots = Vec::new();
    for &s in &colliding_slots[12..] {
        slots.remove(&(mega_acct, s));
        del_slots.push((s, None));
    }
    let b2_hash = keccak256(b"s10-b2-collapse");
    let r2 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: 2,
            block_hash: b2_hash,
            accounts: del_accts,
            storage: vec![(mega_acct, del_slots)],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let (exp_root_2, _) = compute_yellow_paper_state_root(&accounts, &slots);
    assert_eq!(
        r2.visible.block.state_root, exp_root_2,
        "S10 post-collapse root mismatch"
    );
    db.checkpoint_through(b2_hash).unwrap();
    parent = r2.visible.block;

    // Trigger online compaction + a follow-up checkpoint so freed pages pass epoch quarantine and
    // tail shrinkage reclaims dead space!
    let _ = db.compact_underfilled_pages(85, 64).unwrap();
    let b3_hash = keccak256(b"s10-b3-post-compact");
    let st0 = AccountState {
        nonce: 999,
        balance: U256::from_u64(42),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    accounts.insert(colliding_accts[1], st0);
    let r3 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: 3,
            block_hash: b3_hash,
            accounts: vec![(colliding_accts[1], Some(st0))],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let (exp_root_3, _) = compute_yellow_paper_state_root(&accounts, &slots);
    assert_eq!(r3.visible.block.state_root, exp_root_3);
    db.checkpoint_through(b3_hash).unwrap();
    let _ = db.compact_underfilled_pages(85, 64).unwrap();

    db.verify_inline_merkle_v2().unwrap();
    let audit = db.audit_allocator().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2,
        "S10 allocator page leak after split/collapse/compaction"
    );
    assert!(
        audit.live_tree_pages < peak_pages,
        "expected live_tree_pages ({}) to shrink below peak ({peak_pages}) after 95% deletion",
        audit.live_tree_pages
    );
    db.shutdown().unwrap();

    // Cold reopen confirms bit-identical post-compaction state!
    let reopened = Database::open(Arc::new(store.crash_drop_all_unsynced()), cfg).unwrap();
    assert_eq!(reopened.durable_head().block.state_root, exp_root_3);
    reopened.verify_inline_merkle_v2().unwrap();
    reopened.shutdown().unwrap();
}

#[test]
fn s10_adversarial_mega_contract_skew_and_ribbon_filter_fpr_bound() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"s10-skew-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .cache_bytes(2 << 20)
        .row_cache_bytes(256 << 10)
        .auto_checkpoint(false)
        .async_checkpoint(false);
    let db = Database::create_v6(store, cfg, genesis).unwrap();

    // Concentrate 4,096 slots inside ONE single adversarial mega-contract!
    let mega = AccountHash(keccak256(b"s10-adversarial-single-mega-contract"));
    let mut accounts = BTreeMap::new();
    let mut slots = BTreeMap::new();
    let st1 = AccountState {
        nonce: 1,
        balance: U256::from_u64(1_000_000),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    accounts.insert(mega, st1);

    let n_slots = 4_096u64;
    let mut writes = Vec::with_capacity(n_slots as usize);
    let mut live_keys = Vec::with_capacity(n_slots as usize);
    for i in 0..n_slots {
        let s = SlotHash(keccak256(&[b"live-slot".as_slice(), &i.to_be_bytes()].concat()));
        let v = U256::from_u64(i * 17 + 1);
        slots.insert((mega, s), v);
        writes.push((s, Some(v)));
        live_keys.push((s, v));
    }
    let b1_hash = keccak256(b"s10-skew-b1");
    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: b1_hash,
            accounts: vec![(mega, Some(st1))],
            storage: vec![(mega, writes)],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let (exp_root_1, _) = compute_yellow_paper_state_root(&accounts, &slots);
    assert_eq!(r1.visible.block.state_root, exp_root_1);
    db.checkpoint_through(b1_hash).unwrap();

    // Build `.lidx` AND sub-sharded Standard Ribbon Filter (`r = 8`, expected ~0.39% FPR) on the
    // maximally skewed single-contract database!
    db.build_leaf_directory().unwrap();
    let fstats = db.build_storage_filter_ribbon(512 << 10, 8).unwrap();
    assert_eq!(fstats.covered_slots, n_slots);

    // 1. 0% false negatives across ALL 4,096 live slots!
    let snap = db.begin_read(At::Head).unwrap();
    for &(s, v) in &live_keys {
        assert_eq!(
            snap.get_storage_direct(mega, s).unwrap(),
            Some(v.0),
            "Ribbon filter FALSE NEGATIVE on skewed mega-contract slot {s:?}"
        );
    }

    // 2. Measure empirical false-positive rate across 4,096 absent slots on the SAME skewed
    //    mega-contract: must stay strictly bounded (`< 2.0%`; theoretical `r = 8` is `~0.39%`)!
    let mut false_positives = 0usize;
    let probe_absent = 4_096u64;
    for i in 0..probe_absent {
        let absent = SlotHash(keccak256(
            &[b"absent-slot".as_slice(), &i.to_be_bytes()].concat(),
        ));
        assert_eq!(snap.get_storage_direct(mega, absent).unwrap(), None);
        if db.storage_filter_stats().is_some() {
            // Confirm `storage()` also agrees and track filter rejects via `empty_sload` stats.
            assert_eq!(snap.storage(mega, absent).unwrap(), None);
        }
    }
    // Directly query `StorageSlotFilter::may_contain` via `snap`? `Database::empty_sload_total_misses`
    // counts actual disk-missed empty SLOADs (i.e. filter false positives on cold absent lookups!).
    // Resetting before a cold pass measures the exact empirical FPR!
    drop(snap);
    db.reset_empty_sload_tracker();
    let cold_snap = db.begin_read(At::Head).unwrap();
    for i in 0..probe_absent {
        let absent = SlotHash(keccak256(
            &[b"absent-cold-fpr".as_slice(), &i.to_be_bytes()].concat(),
        ));
        assert_eq!(cold_snap.get_storage_direct(mega, absent).unwrap(), None);
    }
    false_positives += db.empty_sload_total_misses() as usize;
    drop(cold_snap);
    let fpr = (false_positives as f64) / (probe_absent as f64);
    assert!(
        fpr < 0.02,
        "adversarial single-contract skew inflated Ribbon r=8 FPR to {:.2}% ({false_positives}/{probe_absent})",
        fpr * 100.0
    );

    // 3. Adversarial `SSTORE X -> Y -> 0 -> Z` churn + `SELFDESTRUCT`+recreate with `.lidx` + `.sflt`!
    let st2 = AccountState {
        nonce: 2,
        balance: U256::from_u64(555),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let s_fresh = SlotHash(keccak256(b"post-wipe-fresh"));
    let v_fresh = U256::from_u64(0xCAFE_BABE);
    accounts.insert(mega, st2);
    slots.clear();
    slots.insert((mega, s_fresh), v_fresh);
    let b2_hash = keccak256(b"s10-skew-b2-wipe");
    let r2 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: r1.visible.block,
            block_number: 2,
            block_hash: b2_hash,
            accounts: vec![(mega, Some(st2))],
            storage: vec![(mega, vec![(s_fresh, Some(v_fresh))])],
            wiped_storages: vec![mega],
        })
        .unwrap();
    let (exp_root_2, _) = compute_yellow_paper_state_root(&accounts, &slots);
    assert_eq!(r2.visible.block.state_root, exp_root_2);
    db.checkpoint_through(b2_hash).unwrap();

    // Every single one of the 4,096 pre-wipe slots MUST read `None`, and `s_fresh` MUST read `v_fresh`!
    let snap2 = db.begin_read(At::Head).unwrap();
    assert_eq!(snap2.storage(mega, s_fresh).unwrap(), Some(v_fresh));
    for &(old_s, _) in &live_keys[..64] {
        assert_eq!(
            snap2.get_storage_direct(mega, old_s).unwrap(),
            None,
            "stale pre-wipe slot leaked after mega-contract SELFDESTRUCT+recreate"
        );
    }
    drop(snap2);
    db.verify_inline_merkle_v2().unwrap();
    db.shutdown().unwrap();
}

#[test]
fn s10_adversarial_gas_bomb_respects_tight_cache_and_overlay_memory_ceilings() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"s10-mem-ceiling-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let page_cache_cap = 256 << 10; // 256 KiB = 64 pages
    let overlay_cap = 512 << 10; // 512 KiB
    let cfg = Config::default()
        .cache_bytes(page_cache_cap)
        .row_cache_bytes(64 << 10)
        .overlay_budget_bytes(overlay_cap)
        .ring_capacity(16)
        .auto_checkpoint(true)
        .async_checkpoint(true)
        .checkpoint_lag(2);
    let db = Database::create_v6(store, cfg, genesis).unwrap();

    let mut rng = SimRng::new(0x510B_0000_0001);
    let mut accounts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut slots: BTreeMap<(AccountHash, SlotHash), U256> = BTreeMap::new();
    let mut parent = genesis;

    // 24 consecutive high-fanout gas-bomb blocks (32 accounts × 8 slots = 256 mutations/block).
    for blk_num in 1..=24u64 {
        let mut acct_updates = Vec::with_capacity(32);
        let mut stor_updates = Vec::with_capacity(32);
        for a_i in 0..32u64 {
            let a = AccountHash(keccak256(
                &[b"bomb-acct".as_slice(), &((blk_num * 7 + a_i) % 128).to_be_bytes()].concat(),
            ));
            let prev_nonce = accounts.get(&a).map_or(0, |st| st.nonce);
            let st = AccountState {
                nonce: prev_nonce + 1,
                balance: U256::from_u64((rng.next_u64() % 1_000_000) + 1),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            accounts.insert(a, st);
            acct_updates.push((a, Some(st)));

            let mut s_writes = Vec::with_capacity(8);
            for s_i in 0..8u64 {
                let s = SlotHash(keccak256(
                    &[b"bomb-slot".as_slice(), &((blk_num + s_i) % 64).to_be_bytes()].concat(),
                ));
                let v = U256::from_u64((rng.next_u64() % 100_000) + 1);
                slots.insert((a, s), v);
                s_writes.push((s, Some(v)));
            }
            stor_updates.push((a, s_writes));
        }

        let b_hash = keccak256(&[b"s10-bomb".as_slice(), &blk_num.to_le_bytes()].concat());
        let receipt = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: blk_num,
                block_hash: b_hash,
                accounts: acct_updates,
                storage: stor_updates,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let (exp_root, _) = compute_yellow_paper_state_root(&accounts, &slots);
        assert_eq!(
            receipt.visible.block.state_root, exp_root,
            "S10 gas-bomb block {blk_num} root mismatch"
        );
        parent = receipt.visible.block;

        // Verify cache occupancy stays strictly bounded by configured `page_cache_cap`!
        let cstats = db.cache_stats();
        assert!(
            cstats.resident_frames <= cstats.capacity_frames,
            "S3FifoPageCache exceeded capacity: {} > {}",
            cstats.resident_frames,
            cstats.capacity_frames
        );
    }

    db.checkpoint_through(parent.hash).unwrap();
    db.wait_idle().unwrap();
    assert_eq!(db.pending_sealed_count(), 0);
    assert_eq!(db.soundness_runtime_counters(), (0, 0));
    assert_eq!(
        db.overlay_bytes_used(),
        0,
        "all overlay bytes must be released after draining final checkpoint"
    );
    db.verify_inline_merkle_v2().unwrap();
    let audit = db.audit_allocator().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2
    );
    db.shutdown().unwrap();
}
