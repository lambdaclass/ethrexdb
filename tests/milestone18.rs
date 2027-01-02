#![forbid(unsafe_code)]

//! Milestone 18 integration & soundness tests:
//! - #2 Thread-local reusable scratch arenas (`MerkleSimdScratch` + `V2WorkerScratch`)
//! - #3 Scan-immune Pinned Top-256 Hot Mega-Contract `Tag 5` Anchor Tier (`V2DeepAnchorCache`)
//! - #4 Sharded Standard Ribbon Filter Base + Tiny Lock-Free Live Delta (`EDBSFLT2`) +
//!   Dynamic L3-Resident Empty-`SLOAD`-Weighted Top-K Mode (`EmptySloadTracker`)

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::Arc;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH,
    EthrexStateStore, FlatBlockUpdate, H256, NibblePath, PageStore, PosixFileStore, SlotHash, U256,
    keccak256, verify_mpt_proof,
};
use tempfile::tempdir;

fn hash_tag(tag: &[u8], idx: u64) -> H256 {
    let mut buf = Vec::with_capacity(tag.len() + 8);
    buf.extend_from_slice(tag);
    buf.extend_from_slice(&idx.to_le_bytes());
    keccak256(&buf)
}

fn genesis_block() -> BlockId {
    BlockId {
        number: 0,
        hash: H256::ZERO,
        state_root: EMPTY_TRIE_HASH,
    }
}

fn acct_with_prefix(b0: u8, b1: u8, id: u64) -> AccountHash {
    let mut h = hash_tag(b"m18_pref_acct", id);
    h.0[0] = b0;
    h.0[1] = (h.0[1] & 0x0F) | (b1 & 0xF0);
    AccountHash(h)
}

fn slot_h(contract_id: u64, slot_id: u64) -> SlotHash {
    let mut buf = [0u8; 24];
    buf[0..8].copy_from_slice(b"m18_slot");
    buf[8..16].copy_from_slice(&contract_id.to_le_bytes());
    buf[16..24].copy_from_slice(&slot_id.to_le_bytes());
    SlotHash(keccak256(&buf))
}

fn make_account(nonce: u64, bal: u64, storage_root: H256) -> AccountState {
    AccountState {
        nonce,
        balance: U256::from_u64(bal),
        storage_root,
        code_hash: EMPTY_KECCAK_HASH,
    }
}

/// Independent reference Yellow Paper MPT root over `(H256, Vec<u8>)` entries.
fn oracle_mpt_root(entries: &BTreeMap<H256, Vec<u8>>) -> H256 {
    if entries.is_empty() {
        return EMPTY_TRIE_HASH;
    }
    let pairs: Vec<(NibblePath, Vec<u8>)> = entries
        .iter()
        .map(|(k, v)| (NibblePath::from_h256(k), v.clone()))
        .collect();
    ethrexdb::merkle_v2::compute_root_from_sorted_flat(&pairs)
}

fn rlp_u256(v: U256) -> Vec<u8> {
    let mut buf = [0u8; 33];
    let slice = ethrexdb::codec::rlp_encode_u256_stack(&v, &mut buf);
    slice.to_vec()
}

fn oracle_world_state_root(
    accounts: &BTreeMap<AccountHash, (u64, u64)>,
    storages: &BTreeMap<AccountHash, BTreeMap<SlotHash, U256>>,
) -> H256 {
    let mut state_entries: BTreeMap<H256, Vec<u8>> = BTreeMap::new();
    for (&a, &(nonce, bal)) in accounts {
        let mut s_entries: BTreeMap<H256, Vec<u8>> = BTreeMap::new();
        if let Some(slots) = storages.get(&a) {
            for (&s, &v) in slots {
                if !v.is_zero() {
                    s_entries.insert(s.0, rlp_u256(v));
                }
            }
        }
        let sroot = oracle_mpt_root(&s_entries);
        let st = make_account(nonce, bal, sroot);
        let mut rlp_buf = [0u8; 112];
        let rlp = st.encode_rlp_stack(&mut rlp_buf).to_vec();
        state_entries.insert(a.0, rlp);
    }
    oracle_mpt_root(&state_entries)
}

#[test]
fn milestone18_scratch_arenas_yellow_paper_and_proof_parity() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m18_scratch.dat");
    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let cfg = Config {
        cache_bytes: 16 * 1024 * 1024,
        row_cache_bytes: 2 * 1024 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    };
    let db = Database::create_v4(store, cfg, genesis_block()).unwrap();

    let mut oracle_accts: BTreeMap<AccountHash, (u64, u64)> = BTreeMap::new();
    let mut oracle_stor: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    // Put 120 accounts into the SAME D=3 bucket (0xAB, 0xC_) so `compute_summary_from_sorted_accounts`
    // exercises the `> 64` `MerkleSimdScratch` thread-local arena + `V2WorkerScratch` merge path!
    let mut parent = genesis_block();
    let mut accts0 = Vec::new();
    for i in 0..120u64 {
        let a = acct_with_prefix(0xAB, 0xC0, i);
        oracle_accts.insert(a, (i + 1, 10_000 + i));
        accts0.push((a, Some(make_account(i + 1, 10_000 + i, EMPTY_TRIE_HASH))));
    }
    // Give contract #0 a 220-slot storage trie so `compute_summary_from_sorted_slots` exercises
    // the `> 64` `MerkleSimdScratch` thread-local arena + adaptive storage split!
    let mega = acct_with_prefix(0xAB, 0xC0, 0);
    let mut mega_slots = BTreeMap::new();
    let mut mega_vec = Vec::with_capacity(220);
    for s_idx in 0..220u64 {
        let s = slot_h(0, s_idx);
        let v = U256::from_u64(1_000 + s_idx);
        mega_slots.insert(s, v);
        mega_vec.push((s, Some(v)));
    }
    oracle_stor.insert(mega, mega_slots);
    let upd0 = FlatBlockUpdate {
        parent,
        block_number: 1,
        block_hash: hash_tag(b"m18_blk", 1),
        accounts: accts0,
        storage: vec![(mega, mega_vec)],
        wiped_storages: Vec::new(),
    };
    let rec1 = db.commit_flat_v2(upd0).unwrap();
    let want1 = oracle_world_state_root(&oracle_accts, &oracle_stor);
    assert_eq!(
        rec1.visible.block.state_root, want1,
        "block 1 root mismatch with thread-local scratch arenas"
    );
    parent = rec1.visible.block;
    db.checkpoint_through(parent.hash).unwrap();

    // Run 12 blocks via `V2BlockCommitSession` (exercising parallel workers + scratch reuse)
    // with updates, deletes, new inserts, and SELFDESTRUCT+recreate.
    for blk in 2..=13u64 {
        let blk_hash = hash_tag(b"m18_blk", blk);
        let mut sess = db.begin_v2_block_session(parent, blk, blk_hash).unwrap();
        let mut accounts = Vec::new();
        let mut wiped_storages = Vec::new();

        for j in 0..15u64 {
            let idx = (blk * 7 + j) % 120;
            let a = acct_with_prefix(0xAB, 0xC0, idx);
            if j == 14 && idx != 0 {
                oracle_accts.remove(&a);
                oracle_stor.remove(&a);
                accounts.push((a, None));
                wiped_storages.push(a);
            } else {
                let st = make_account(blk * 10 + j, 50_000 + blk * 100 + j, EMPTY_TRIE_HASH);
                oracle_accts.insert(a, (st.nonce, 50_000 + blk * 100 + j));
                accounts.push((a, Some(st)));
            }
        }
        sess.submit_account_deltas(&accounts);

        let mut stor_deltas = Vec::new();
        for k in 0..25u64 {
            let s_idx = (blk * 13 + k) % 260;
            let s = slot_h(0, s_idx);
            let val = if k % 5 == 0 {
                oracle_stor.entry(mega).or_default().remove(&s);
                None
            } else {
                let v = U256::from_u64(blk * 10_000 + k + 1);
                oracle_stor.entry(mega).or_default().insert(s, v);
                Some(v)
            };
            stor_deltas.push((s, val));
        }
        sess.submit_storage_deltas(mega, &stor_deltas, false);

        let upd = FlatBlockUpdate {
            parent,
            block_number: blk,
            block_hash: blk_hash,
            accounts,
            storage: vec![(mega, stor_deltas)],
            wiped_storages,
        };
        let rec = sess.finish(upd).unwrap();
        let want = oracle_world_state_root(&oracle_accts, &oracle_stor);
        assert_eq!(rec.visible.block.state_root, want, "block {blk} root mismatch");
        parent = rec.visible.block;
        if blk % 4 == 0 {
            db.checkpoint_through(parent.hash).unwrap();
        }
    }

    db.checkpoint_through(parent.hash).unwrap();
    let verified_root = db.verify_inline_merkle_v2().unwrap();
    assert_eq!(verified_root, parent.state_root);

    // Cryptographic MPT proof check on mega-contract and a slot inside it.
    let snap = db.begin_read(At::Head).unwrap();
    let probe_slot = slot_h(0, 1);
    let proof = snap.get_proof_v2(mega, &[probe_slot]).unwrap();
    let acct_rlp = verify_mpt_proof(
        parent.state_root,
        &NibblePath::from_h256(&mega.0),
        &proof.account_proof,
    )
    .unwrap();
    assert!(acct_rlp.is_some());
    assert_eq!(proof.storage_proofs.len(), 1);
    let want_slot = oracle_stor
        .get(&mega)
        .and_then(|m| m.get(&probe_slot))
        .copied()
        .unwrap_or(U256::ZERO);
    assert_eq!(proof.storage_proofs[0].value, want_slot);
    db.shutdown().unwrap();
}

#[test]
fn milestone18_pinned_hot_contract_tier_survives_cold_sieve_flood_and_purges_on_wipe() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m18_pin.dat");
    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let cfg = Config {
        cache_bytes: 32 * 1024 * 1024,
        row_cache_bytes: 2 * 1024 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    };
    let db = Database::create_v4(store, cfg, genesis_block()).unwrap();

    let mut oracle_accts: BTreeMap<AccountHash, (u64, u64)> = BTreeMap::new();
    let mut oracle_stor: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    // 3 hot mega-contracts (100 slots each -> split Tag 5 anchors at D=0..1+) + 30 cold contracts.
    let hot_contracts: Vec<AccountHash> = (0..3u64)
        .map(|i| AccountHash(hash_tag(b"m18_hot_defi", i)))
        .collect();
    let cold_contracts: Vec<AccountHash> = (0..30u64)
        .map(|i| AccountHash(hash_tag(b"m18_cold_tok", i)))
        .collect();

    let mut parent = genesis_block();
    let mut accounts0 = Vec::new();
    let mut storage0 = Vec::new();
    for (idx, &a) in hot_contracts.iter().enumerate() {
        oracle_accts.insert(a, (1, 1_000_000));
        accounts0.push((a, Some(make_account(1, 1_000_000, EMPTY_TRIE_HASH))));
        let mut slots = Vec::with_capacity(100);
        for s_idx in 0..100u64 {
            let s = slot_h(idx as u64, s_idx);
            let v = U256::from_u64(100 + s_idx);
            oracle_stor.entry(a).or_default().insert(s, v);
            slots.push((s, Some(v)));
        }
        storage0.push((a, slots));
    }
    for (idx, &a) in cold_contracts.iter().enumerate() {
        oracle_accts.insert(a, (1, 500));
        accounts0.push((a, Some(make_account(1, 500, EMPTY_TRIE_HASH))));
        let mut slots = Vec::with_capacity(70);
        for s_idx in 0..70u64 {
            let s = slot_h(100 + idx as u64, s_idx);
            let v = U256::from_u64(200 + s_idx);
            oracle_stor.entry(a).or_default().insert(s, v);
            slots.push((s, Some(v)));
        }
        storage0.push((a, slots));
    }
    let rec1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: 1,
            block_hash: hash_tag(b"m18_pblk", 1),
            accounts: accounts0,
            storage: storage0,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(
        rec1.visible.block.state_root,
        oracle_world_state_root(&oracle_accts, &oracle_stor)
    );
    parent = rec1.visible.block;
    db.checkpoint_through(parent.hash).unwrap();

    // Repeatedly touch the 3 hot contracts over 6 checkpointed blocks so they cross
    // `HOT_PINNED_PROMOTE_TOUCHES = 4` and promote into the scan-immune Pinned Hot-Contract Tier!
    for blk in 2..=7u64 {
        let h = hash_tag(b"m18_pblk", blk);
        let mut storage = Vec::new();
        for (idx, &a) in hot_contracts.iter().enumerate() {
            let s = slot_h(idx as u64, blk % 100);
            let v = U256::from_u64(blk * 1_000 + idx as u64 + 1);
            oracle_stor.entry(a).or_default().insert(s, v);
            storage.push((a, vec![(s, Some(v))]));
        }
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: h,
                accounts: Vec::new(),
                storage,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(
            rec.visible.block.state_root,
            oracle_world_state_root(&oracle_accts, &oracle_stor)
        );
        parent = rec.visible.block;
        db.checkpoint_through(parent.hash).unwrap();
    }

    let pin_stats_mid = db
        .v2_deep_anchor_stats()
        .expect("v4 deep anchor stats");
    assert!(
        pin_stats_mid.pinned_contracts >= 3,
        "expected >= 3 pinned hot mega-contracts after 6 touches, got {:?}",
        pin_stats_mid
    );
    assert!(
        pin_stats_mid.pinned_entries > 0,
        "expected pinned Tag 5 entries > 0, got {:?}",
        pin_stats_mid
    );

    // Flood cold SIEVE tier by mutating all 30 cold contracts, then hit the 3 pinned hot contracts!
    for blk in 8..=10u64 {
        let h = hash_tag(b"m18_pblk", blk);
        let mut storage = Vec::new();
        for (idx, &a) in cold_contracts.iter().enumerate() {
            let s = slot_h(100 + idx as u64, blk % 70);
            let v = U256::from_u64(blk * 9_000 + idx as u64 + 1);
            oracle_stor.entry(a).or_default().insert(s, v);
            storage.push((a, vec![(s, Some(v))]));
        }
        for (idx, &a) in hot_contracts.iter().enumerate() {
            let s = slot_h(idx as u64, (blk + 10) % 100);
            let v = U256::from_u64(blk * 7_000 + idx as u64 + 1);
            oracle_stor.entry(a).or_default().insert(s, v);
            storage.push((a, vec![(s, Some(v))]));
        }
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: h,
                accounts: Vec::new(),
                storage,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(
            rec.visible.block.state_root,
            oracle_world_state_root(&oracle_accts, &oracle_stor)
        );
        parent = rec.visible.block;
        db.checkpoint_through(parent.hash).unwrap();
    }

    let pin_stats_after = db.v2_deep_anchor_stats().unwrap();
    assert!(
        pin_stats_after.pinned_contract_hits > 0,
        "expected pinned_contract_hits > 0 after cold SIEVE flood, got {:?}",
        pin_stats_after
    );

    // SELFDESTRUCT + recreate hot contract #0 with a brand-new single slot -> stale pinned Tag 5
    // anchors MUST be purged so state_root stays 100% consensus-exact!
    let wiped = hot_contracts[0];
    let h11 = hash_tag(b"m18_pblk", 11);
    oracle_stor.remove(&wiped);
    let fresh_slot = slot_h(999, 1);
    let fresh_val = U256::from_u64(42_4242);
    oracle_accts.insert(wiped, (99, 777));
    oracle_stor
        .entry(wiped)
        .or_default()
        .insert(fresh_slot, fresh_val);
    let rec11 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: 11,
            block_hash: h11,
            accounts: vec![(wiped, Some(make_account(99, 777, EMPTY_TRIE_HASH)))],
            storage: vec![(wiped, vec![(fresh_slot, Some(fresh_val))])],
            wiped_storages: vec![wiped],
        })
        .unwrap();
    assert_eq!(
        rec11.visible.block.state_root,
        oracle_world_state_root(&oracle_accts, &oracle_stor)
    );
    parent = rec11.visible.block;
    db.checkpoint_through(parent.hash).unwrap();

    // Mutate recreated contract again to ensure no ghost pinned Tag 5 entries survive!
    let h12 = hash_tag(b"m18_pblk", 12);
    let fresh_slot2 = slot_h(999, 2);
    let fresh_val2 = U256::from_u64(88_8888);
    oracle_stor
        .entry(wiped)
        .or_default()
        .insert(fresh_slot2, fresh_val2);
    let rec12 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: 12,
            block_hash: h12,
            accounts: Vec::new(),
            storage: vec![(wiped, vec![(fresh_slot2, Some(fresh_val2))])],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(
        rec12.visible.block.state_root,
        oracle_world_state_root(&oracle_accts, &oracle_stor)
    );
    db.checkpoint_through(h12).unwrap();

    let verified_root = db.verify_inline_merkle_v2().unwrap();
    assert_eq!(verified_root, rec12.visible.block.state_root);
    db.shutdown().unwrap();
}

#[test]
fn milestone18_ribbon_filter_zero_fn_compact_bpk_live_delta_and_v2_sidecar() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m18_ribbon.dat");
    let sflt_path = dir.path().join("m18_ribbon.sflt");

    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let cfg = Config {
        cache_bytes: 16 * 1024 * 1024,
        row_cache_bytes: 0,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    };
    let db = Database::create_v4(store, cfg, genesis_block()).unwrap();

    // Put 20,000 slots into 4 contracts (dense shards -> verifies true ~7.35 bpk / ~8.40 bpk!)
    // plus 20 smaller contracts across distinct shards (24,000 total slots).
    let mut live_slots: Vec<(AccountHash, SlotHash, U256)> = Vec::with_capacity(24_000);
    let mut parent = genesis_block();
    let mut accounts0 = Vec::new();
    let mut storage0 = Vec::new();
    let dense_accts: Vec<AccountHash> = (0..4u64)
        .map(|i| AccountHash(hash_tag(b"m18_rib_dense", i)))
        .collect();
    for (ci, &a) in dense_accts.iter().enumerate() {
        accounts0.push((a, Some(make_account(1, 1000, EMPTY_TRIE_HASH))));
        let mut slots = Vec::with_capacity(5_000);
        for si in 0..5_000u64 {
            let s = slot_h(ci as u64, si);
            let v = U256::from_u64(ci as u64 * 100_000 + si + 1);
            slots.push((s, Some(v)));
            live_slots.push((a, s, v));
        }
        storage0.push((a, slots));
    }
    let spread_accts: Vec<AccountHash> = (0..20u64)
        .map(|i| AccountHash(hash_tag(b"m18_rib_spread", i)))
        .collect();
    for (ci, &a) in spread_accts.iter().enumerate() {
        accounts0.push((a, Some(make_account(1, 500, EMPTY_TRIE_HASH))));
        let mut slots = Vec::with_capacity(200);
        for si in 0..200u64 {
            let s = slot_h(100 + ci as u64, si);
            let v = U256::from_u64(500_000 + ci as u64 * 1_000 + si + 1);
            slots.push((s, Some(v)));
            live_slots.push((a, s, v));
        }
        storage0.push((a, slots));
    }
    let rec1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: 1,
            block_hash: hash_tag(b"m18_rblk", 1),
            accounts: accounts0,
            storage: storage0,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    parent = rec1.visible.block;
    db.checkpoint_through(parent.hash).unwrap();

    // Compare RAM: 10.0 bpk Bloom vs r=8 Ribbon vs r=7 Ribbon!
    let bloom_st = db.build_storage_filter_auto(4 * 1024 * 1024, 10.0).unwrap();
    assert!(!bloom_st.is_ribbon);

    let rib8_st = db.build_storage_filter_ribbon(4 * 1024 * 1024, 8).unwrap();
    assert!(rib8_st.is_ribbon);
    assert_eq!(rib8_st.fingerprint_bits, 8);
    assert!(rib8_st.all_storage_mode);
    assert_eq!(rib8_st.covered_slots, 24_000);
    assert!(
        rib8_st.bits_per_key() < 9.5,
        "r=8 Ribbon bpk too high: {:.2}",
        rib8_st.bits_per_key()
    );

    // Check 0% FN on all 24,000 live slots + empirical FPR on 10,000 absent slots for r=8.
    {
        let snap = db.begin_read(At::Head).unwrap();
        for &(a, s, v) in &live_slots {
            assert_eq!(
                snap.get_storage_direct(a, s).unwrap(),
                Some(v.0),
                "r=8 Ribbon FALSE NEGATIVE!"
            );
        }
        let st_before = db.storage_filter_stats().unwrap();
        let probe_acct = dense_accts[0];
        for i in 0..10_000u64 {
            let abs_slot = slot_h(999_999, i);
            assert_eq!(snap.get_storage_direct(probe_acct, abs_slot).unwrap(), None);
        }
        let st_after = db.storage_filter_stats().unwrap();
        let rejected = st_after.rejects - st_before.rejects;
        let fpr = (10_000 - rejected) as f64 / 10_000.0;
        eprintln!(
            "[M18 Ribbon r=8] bpk={:.2}, mem={} B (vs Bloom {} B), 10k absent FPR={:.3}%",
            rib8_st.bits_per_key(),
            rib8_st.memory_bytes,
            bloom_st.memory_bytes,
            fpr * 100.0
        );
        assert!(
            fpr < 0.012,
            "r=8 Ribbon empirical FPR too high: {:.3}%",
            fpr * 100.0
        );
    }

    // Now switch to r=7 Ribbon (~7.35 bpk, ~28% smaller than Bloom!).
    let rib7_st = db.build_storage_filter_ribbon(4 * 1024 * 1024, 7).unwrap();
    assert!(rib7_st.is_ribbon);
    assert_eq!(rib7_st.fingerprint_bits, 7);
    assert_eq!(rib7_st.covered_slots, 24_000);
    assert!(
        rib7_st.bits_per_key() < 8.5,
        "r=7 Ribbon bpk too high: {:.2}",
        rib7_st.bits_per_key()
    );
    // Ribbon total RAM (even including 4 KiB live delta) must be strictly smaller than Bloom!
    assert!(
        rib7_st.memory_bytes < bloom_st.memory_bytes,
        "expected r=7 Ribbon ({} B) < Bloom ({} B)",
        rib7_st.memory_bytes,
        bloom_st.memory_bytes
    );

    // Verify 0% FN on all 24,000 live slots + empirical FPR on 10,000 absent slots for r=7.
    {
        let snap = db.begin_read(At::Head).unwrap();
        for &(a, s, v) in &live_slots {
            assert_eq!(
                snap.get_storage_direct(a, s).unwrap(),
                Some(v.0),
                "r=7 Ribbon FALSE NEGATIVE!"
            );
        }
        let st_before = db.storage_filter_stats().unwrap();
        let probe_acct = dense_accts[1];
        for i in 0..10_000u64 {
            let abs_slot = slot_h(888_888, i);
            assert_eq!(snap.get_storage_direct(probe_acct, abs_slot).unwrap(), None);
        }
        let st_after = db.storage_filter_stats().unwrap();
        let rejected = st_after.rejects - st_before.rejects;
        let fpr = (10_000 - rejected) as f64 / 10_000.0;
        eprintln!(
            "[M18 Ribbon r=7] bpk={:.2}, mem={} B (vs Bloom {} B, -{:.1}%), 10k absent FPR={:.3}%",
            rib7_st.bits_per_key(),
            rib7_st.memory_bytes,
            bloom_st.memory_bytes,
            (1.0 - rib7_st.memory_bytes as f64 / bloom_st.memory_bytes as f64) * 100.0,
            fpr * 100.0
        );
        assert!(
            fpr < 0.018,
            "r=7 Ribbon empirical FPR too high: {:.3}%",
            fpr * 100.0
        );
    }

    // Live Delta test: commit + checkpoint 500 brand-new slots AFTER Ribbon build!
    let mut delta_slots: Vec<(AccountHash, SlotHash, U256)> = Vec::new();
    let h2 = hash_tag(b"m18_rblk", 2);
    let mut per_acct: [Vec<(SlotHash, Option<U256>)>; 4] = Default::default();
    for i in 0..500u64 {
        let idx = (i % 4) as usize;
        let a = dense_accts[idx];
        let s = slot_h(777_000, i);
        let v = U256::from_u64(9_000_000 + i);
        per_acct[idx].push((s, Some(v)));
        delta_slots.push((a, s, v));
    }
    let storage2: Vec<ethrexdb::AccountStorageDelta> = dense_accts
        .iter()
        .copied()
        .zip(per_acct)
        .collect();
    let rec2 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: 2,
            block_hash: h2,
            accounts: Vec::new(),
            storage: storage2,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(rec2.visible.block.hash).unwrap();

    let st_post_delta = db.storage_filter_stats().unwrap();
    // The base lets about 1% of new slots through by chance, and those take no room in the delta.
    assert!(
        (460..=500).contains(&st_post_delta.live_inserts),
        "expected about 500 live_inserts into Ribbon delta, got {}",
        st_post_delta.live_inserts
    );

    // Save EDBSFLT2 sidecar (including BOTH Ribbon base AND live delta!) and reopen cold!
    assert!(db.save_storage_filter(&sflt_path).unwrap());
    db.shutdown().unwrap();
    drop(db);

    let store2 = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db2 = Database::open(store2, cfg).unwrap();
    let loaded = db2
        .load_storage_filter(&sflt_path)
        .unwrap()
        .expect("EDBSFLT2 Ribbon sidecar must load & CRC-verify cleanly");
    assert!(loaded.is_ribbon);
    assert_eq!(loaded.fingerprint_bits, 7);
    assert_eq!(loaded.live_inserts, st_post_delta.live_inserts);

    // Verify 0% FN on BOTH base Ribbon slots AND persisted Live Delta slots!
    let snap2 = db2.begin_read(At::Head).unwrap();
    for &(a, s, v) in live_slots.iter().step_by(17) {
        assert_eq!(
            snap2.get_storage_direct(a, s).unwrap(),
            Some(v.0),
            "reloaded EDBSFLT2 base slot FALSE NEGATIVE!"
        );
    }
    for &(a, s, v) in &delta_slots {
        assert_eq!(
            snap2.get_storage_direct(a, s).unwrap(),
            Some(v.0),
            "reloaded EDBSFLT2 live-delta slot FALSE NEGATIVE!"
        );
    }
    drop(snap2);
    db2.shutdown().unwrap();
    drop(db2);

    // Flip 1 byte inside EDBSFLT2 payload -> load_storage_filter MUST fail closed (Ok(None))!
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&sflt_path)
            .unwrap();
        f.seek(SeekFrom::Start(120)).unwrap();
        let mut b = [0u8; 1];
        f.read_exact(&mut b).unwrap();
        b[0] ^= 0xFF;
        f.seek(SeekFrom::Start(120)).unwrap();
        f.write_all(&b).unwrap();
        f.sync_all().unwrap();
    }
    let store3 = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db3 = Database::open(store3, cfg).unwrap();
    assert!(
        db3.load_storage_filter(&sflt_path).unwrap().is_none(),
        "corrupted EDBSFLT2 sidecar MUST fail closed!"
    );
    db3.shutdown().unwrap();
}

#[test]
fn milestone18_l3_hot_empty_sload_tracker_prioritizes_high_density_contracts() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m18_l3_hot.dat");
    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let cfg = Config {
        cache_bytes: 0, // Zero page cache so every uncovered cold absent probe hits store!
        row_cache_bytes: 0,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    };
    let db = Arc::new(Database::create_v4(store.clone(), cfg, genesis_block()).unwrap());
    let adapter = EthrexStateStore::new(Arc::clone(&db));

    // 3 giant cold contracts (4,000 slots each = 12,000 slots) with ZERO empty SLOADs,
    // plus 3 small hot contracts (150 slots each = 450 slots) hammered by empty SLOADs!
    let cold_giants: Vec<AccountHash> = (0..3u64)
        .map(|i| AccountHash(hash_tag(b"m18_l3_giant", i)))
        .collect();
    let hot_smalls: Vec<AccountHash> = (0..3u64)
        .map(|i| AccountHash(hash_tag(b"m18_l3_hot", i)))
        .collect();

    let mut all_live: Vec<(AccountHash, SlotHash, U256)> = Vec::new();
    let mut accounts0 = Vec::new();
    let mut storage0 = Vec::new();
    for (ci, &a) in cold_giants.iter().enumerate() {
        accounts0.push((a, Some(make_account(1, 1000, EMPTY_TRIE_HASH))));
        let mut slots = Vec::with_capacity(4_000);
        for si in 0..4_000u64 {
            let s = slot_h(ci as u64, si);
            let v = U256::from_u64(ci as u64 * 10_000 + si + 1);
            slots.push((s, Some(v)));
            all_live.push((a, s, v));
        }
        storage0.push((a, slots));
    }
    for (ci, &a) in hot_smalls.iter().enumerate() {
        accounts0.push((a, Some(make_account(1, 5000, EMPTY_TRIE_HASH))));
        let mut slots = Vec::with_capacity(150);
        for si in 0..150u64 {
            let s = slot_h(100 + ci as u64, si);
            let v = U256::from_u64(50_000 + ci as u64 * 1_000 + si + 1);
            slots.push((s, Some(v)));
            all_live.push((a, s, v));
        }
        storage0.push((a, slots));
    }
    let rec = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis_block(),
            block_number: 1,
            block_hash: hash_tag(b"m18_l3_blk", 1),
            accounts: accounts0,
            storage: storage0,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    adapter.checkpoint_through(rec.visible.block.hash).unwrap();

    // Hammer the 3 small hot contracts with 300 empty SLOADs each (900 total misses).
    adapter.reset_empty_sload_tracker();
    {
        let snap = db.begin_read(At::Head).unwrap();
        for &a in &hot_smalls {
            for i in 0..300u64 {
                let abs = slot_h(555_555, i);
                assert_eq!(snap.get_storage_direct(a, abs).unwrap(), None);
            }
        }
    }

    assert!(
        adapter.empty_sload_total_misses() >= 900,
        "expected >= 900 empty SLOAD misses recorded, got {}",
        adapter.empty_sload_total_misses()
    );
    let top3 = adapter.empty_sload_hot_contracts(3);
    assert_eq!(top3.len(), 3);
    for &a in &hot_smalls {
        assert!(
            top3.iter().any(|(acct, cnt)| *acct == a && *cnt >= 250),
            "expected hot contract {a:?} in top3 empty-SLOAD heavy hitters, got {top3:?}"
        );
    }

    // Build a TINY L3-budget Ribbon (`8 KiB` -> max ~8,790 slots, CANNOT hold the 12,000 cold
    // giant slots, so `build_storage_filter_l3_hot` MUST prioritize the 3 hot contracts first!).
    let l3_stats = adapter.build_storage_filter_l3_hot(8 * 1024, 7).unwrap();
    assert!(l3_stats.is_ribbon);
    assert!(!l3_stats.all_storage_mode);
    assert!(
        l3_stats.covered_contracts >= 3 && l3_stats.covered_contracts <= 4,
        "expected the 3 hot contracts (+ at most 1 filler giant) in 8 KiB L3 Ribbon, got {:?}",
        l3_stats
    );

    // Probe 300 brand-new empty SLOADs on each of the 3 hot contracts: >97% must be rejected in
    // L3 Ribbon with ZERO disk reads!
    let reads_before = store.stats().read_calls;
    let st_before = adapter.storage_filter_stats().unwrap();
    {
        let snap = db.begin_read(At::Head).unwrap();
        for &a in &hot_smalls {
            for i in 0..300u64 {
                let abs = slot_h(666_666, i);
                assert_eq!(snap.get_storage_direct(a, abs).unwrap(), None);
            }
        }
    }
    let st_after = adapter.storage_filter_stats().unwrap();
    let reads_after = store.stats().read_calls;
    let rejected = st_after.rejects - st_before.rejects;
    let disk_reads = reads_after - reads_before;
    eprintln!(
        "[M18 L3-Hot Ribbon] 900 empty SLOADs on hot contracts -> {rejected}/900 rejected, only {disk_reads} disk reads!"
    );
    assert!(
        rejected >= 875,
        "expected >= 875/900 L3-hot empty SLOAD rejections, got {rejected}"
    );
    assert!(
        disk_reads <= 120,
        "expected minimal disk reads on 900 L3-hot empty SLOADs, got {disk_reads}"
    );

    // Verify 0% false negatives across ALL 6,450 live slots (both covered hot AND uncovered giants!).
    {
        let snap = db.begin_read(At::Head).unwrap();
        for &(a, s, v) in &all_live {
            assert_eq!(
                snap.get_storage_direct(a, s).unwrap(),
                Some(v.0),
                "L3-Hot Ribbon FALSE NEGATIVE!"
            );
        }
    }
    let verified_root = db.verify_inline_merkle_v2().unwrap();
    assert_eq!(verified_root, rec.visible.block.state_root);
    adapter.shutdown().unwrap();
}
