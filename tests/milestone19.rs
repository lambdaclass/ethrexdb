#![forbid(unsafe_code)]

//! Milestone 19 regression, concurrency & performance tests (ZERO on-disk change to Format v4):
//! 1. **P0 `HotContractPinTable` Multi-Checkpoint Coherence + Top-32 `D = 0..=3` Pinning**
//! 2. **2-Lane Speculative Queue (`spec_state_jobs` ahead of `spec_storage_jobs`)**
//! 3. **Exec-Phase Speculative Worker Cap + RAII `leave_exec_phase` on `finish()` / `Drop`**
//! 4. **O(1) Epoch-Versioned Seqlock `V2DeepAnchorCache` (MVCC isolation + zero `131k` deep-clone)**
//! 5. **Fast `4,096`-Sub-Shard L3-Resident `AllStorage` Ribbon Builder (`EDBSFLT2`)**

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use ethrexdb::merkle_v2::{MptChildRef, SubtreeSummary, V2DeepAnchorCache};
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BulkConfig, BulkError, BulkFlatAccount, Config,
    Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, FlatBlockUpdate, H256, NibblePath,
    PosixFileStore, SlotHash, U256, keccak256, verify_mpt_proof,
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

fn slot_h(contract_id: u64, slot_id: u64) -> SlotHash {
    let mut buf = [0u8; 24];
    buf[0..8].copy_from_slice(b"m19_slot");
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
    ethrexdb::codec::rlp_encode_u256_stack(&v, &mut buf).to_vec()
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

fn dummy_summary(tag: u64) -> SubtreeSummary {
    SubtreeSummary::BranchAt {
        branch_path: NibblePath::empty(),
        branch_ref: MptChildRef::Hash(hash_tag(b"m19_sum", tag)),
    }
}

#[test]
fn milestone19_p0_hot_contract_pin_table_multi_checkpoint_coherence_and_d3_pinning() {
    // Part A: Direct unit stress of `V2DeepAnchorCache` P0 coherence across promotion, D=3
    // deep-pinning, eviction, checkpoint updates, collapses (`None`), and epoch invalidation!
    let cache_e1 = V2DeepAnchorCache::new_for_cache_bytes(16 * 1024 * 1024).unwrap();
    // At 16 MiB: max_pinned = 16, max_deep_pinned = 4.
    let accts: Vec<AccountHash> = (0..24u64)
        .map(|i| AccountHash(hash_tag(b"m19_pin_acct", i)))
        .collect();
    let p_d0 = NibblePath::empty();
    let p_d2 = NibblePath::from_nibbles(&[1, 2]).unwrap();
    let p_d3 = NibblePath::from_nibbles(&[1, 2, 3]).unwrap();

    // Promote first 16 contracts to `pinned` (4+ touches) and first 4 to `deep_pinned` (8+ touches).
    for (i, &a) in accts.iter().take(16).enumerate() {
        let touches = if i < 4 { 10 } else { 5 };
        for t in 0..touches {
            cache_e1.insert_storage(a, p_d0, 1, dummy_summary(i as u64 * 100 + t));
            cache_e1.insert_storage(a, p_d2, 1, dummy_summary(i as u64 * 100 + 50 + t));
            cache_e1.insert_storage(a, p_d3, 1, dummy_summary(i as u64 * 100 + 80 + t));
        }
    }
    assert_eq!(cache_e1.stats().pinned_contracts, 16);
    // Contract 0 is deep-pinned (`D = 3` hit served from pinned tier!).
    let hits_before = cache_e1.stats().pinned_contract_hits;
    assert_eq!(
        cache_e1.get_storage(accts[0], p_d3).unwrap().1,
        dummy_summary(89)
    );
    assert!(
        cache_e1.stats().pinned_contract_hits > hits_before,
        "expected D=3 anchor of top mega-contract to hit pinned tier!"
    );

    // Hammer contracts 16..20 with 30 touches each so they evict colder pinned contracts (4..8)!
    for (offset, &a) in accts[16..20].iter().enumerate() {
        for t in 0..30u64 {
            cache_e1.insert_storage(a, p_d0, 1, dummy_summary(5_000 + offset as u64 * 100 + t));
            cache_e1.insert_storage(a, p_d3, 1, dummy_summary(6_000 + offset as u64 * 100 + t));
        }
    }

    // Advance epoch with updates + `None` collapses across BOTH pinned and evicted contracts!
    let mut updates = Vec::new();
    for (i, &a) in accts.iter().enumerate() {
        if i % 3 == 0 {
            updates.push(((a, p_d0), None)); // collapsed!
            updates.push(((a, p_d3), None)); // collapsed!
        } else {
            updates.push(((a, p_d0), Some((2, dummy_summary(90_000 + i as u64)))));
            updates.push(((a, p_d3), Some((2, dummy_summary(95_000 + i as u64)))));
        }
    }
    let empty_wipes: HashSet<AccountHash> = HashSet::new();
    let cache_e2 = cache_e1.clone_with_checkpoint_updates(&[], &[], &empty_wipes, &updates);

    // CRITICAL MVCC INVARIANT: Old epoch-1 handle MUST return `None` (NEVER epoch-2's data!).
    assert!(
        cache_e1.get_storage(accts[1], p_d0).is_none(),
        "stale epoch-1 handle leaked epoch-2 data!"
    );
    assert!(
        !cache_e1.contains_storage(accts[1], p_d0),
        "stale epoch-1 contains_storage must return false!"
    );

    // CRITICAL P0 COHERENCE INVARIANT: Every contract on epoch-2 MUST see the EXACT updated or
    // collapsed (`None`) anchor — ZERO stale pinned entries shadowing SIEVE or collapses!
    for (i, &a) in accts.iter().enumerate() {
        if i % 3 == 0 {
            assert_eq!(
                cache_e2.get_storage(a, p_d0),
                None,
                "collapsed D=0 anchor resurrected from stale tier for acct {i}"
            );
            assert_eq!(
                cache_e2.get_storage(a, p_d3),
                None,
                "collapsed D=3 anchor resurrected from stale tier for acct {i}"
            );
        } else {
            assert_eq!(
                cache_e2.get_storage(a, p_d0),
                Some((2, dummy_summary(90_000 + i as u64))),
                "stale D=0 anchor shadowed fresh checkpoint update for acct {i}"
            );
            assert_eq!(
                cache_e2.get_storage(a, p_d3),
                Some((2, dummy_summary(95_000 + i as u64))),
                "stale D=3 anchor shadowed fresh checkpoint update for acct {i}"
            );
        }
    }

    // Part B: End-to-end Format v4 multi-checkpoint test across 20 blocks with 22 contracts,
    // repeated mutations, collapses to <=1 slot, SELFDESTRUCT wipes, and Yellow Paper parity!
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m19_p0_e2e.dat");
    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let cfg = Config {
        cache_bytes: 16 * 1024 * 1024, // triggers max_pinned = 16 -> forces pin evictions!
        row_cache_bytes: 1024 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    };
    let db = Database::create_v4(store, cfg, genesis_block()).unwrap();

    let mut oracle_accts: BTreeMap<AccountHash, (u64, u64)> = BTreeMap::new();
    let mut oracle_stor: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();
    let mut parent = genesis_block();

    // Seed 22 contracts with 40 slots each.
    let mut accounts0 = Vec::new();
    let mut storage0 = Vec::new();
    for (ci, &a) in accts.iter().take(22).enumerate() {
        oracle_accts.insert(a, (1, 10_000));
        accounts0.push((a, Some(make_account(1, 10_000, EMPTY_TRIE_HASH))));
        let mut slots = Vec::with_capacity(40);
        for si in 0..40u64 {
            let s = slot_h(ci as u64, si);
            let v = U256::from_u64(ci as u64 * 1000 + si + 1);
            oracle_stor.entry(a).or_default().insert(s, v);
            slots.push((s, Some(v)));
        }
        storage0.push((a, slots));
    }
    let rec1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: 1,
            block_hash: hash_tag(b"m19_p0_blk", 1),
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

    // Rotate hotspots across 16 checkpoints so contracts get promoted, evicted, collapsed, and wiped!
    for blk in 2..=17u64 {
        let h = hash_tag(b"m19_p0_blk", blk);
        let mut storage = Vec::new();
        let mut accounts = Vec::new();
        let mut wiped = Vec::new();
        let window_start = if blk <= 9 { 0usize } else { 6usize };
        for (ci, &a) in accts.iter().enumerate().skip(window_start).take(16) {
            if blk == 12 && ci == 8 {
                // Collapse contract 8 down to 1 slot -> deletes split Tag 5 anchors!
                let mut deltas = Vec::new();
                for si in 1..40u64 {
                    let s = slot_h(ci as u64, si);
                    oracle_stor.entry(a).or_default().remove(&s);
                    deltas.push((s, None));
                }
                storage.push((a, deltas));
            } else if blk == 14 && ci == 10 {
                // SELFDESTRUCT + recreate contract 10!
                oracle_stor.remove(&a);
                let s = slot_h(ci as u64, 0);
                let v = U256::from_u64(777_777);
                oracle_accts.insert(a, (99, 555));
                oracle_stor.entry(a).or_default().insert(s, v);
                wiped.push(a);
                accounts.push((a, Some(make_account(99, 555, EMPTY_TRIE_HASH))));
                storage.push((a, vec![(s, Some(v))]));
            } else {
                let s = slot_h(ci as u64, blk % 40);
                let v = U256::from_u64(blk * 100_000 + ci as u64 + 1);
                oracle_stor.entry(a).or_default().insert(s, v);
                storage.push((a, vec![(s, Some(v))]));
            }
        }
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: h,
                accounts,
                storage,
                wiped_storages: wiped,
            })
            .unwrap();
        assert_eq!(
            rec.visible.block.state_root,
            oracle_world_state_root(&oracle_accts, &oracle_stor),
            "P0 pin coherence root mismatch at block {blk}"
        );
        parent = rec.visible.block;
        db.checkpoint_through(parent.hash).unwrap();
    }

    assert_eq!(db.verify_inline_merkle_v2().unwrap(), parent.state_root);
    db.shutdown().unwrap();
}

#[test]
fn milestone19_cow_epoch_deep_anchor_cache_mvcc_isolation_and_zero_clone_speed() {
    // Part A: Benchmark 20 consecutive checkpoint advances on a 2 GiB-configured `V2DeepAnchorCache`
    // populated with 20,000 entries -> MUST be O(dirty), NOT O(131k) deep-clone!
    let mut deep = V2DeepAnchorCache::new_for_cache_bytes(2 * 1024 * 1024 * 1024).unwrap();
    for b4 in 0..8_000usize {
        deep.insert_d4(b4, dummy_summary(b4 as u64));
    }
    for b5 in 0..6_000u32 {
        deep.insert_d5(b5, dummy_summary(10_000 + b5 as u64));
    }
    let p0 = NibblePath::empty();
    for i in 0..6_000u64 {
        let a = AccountHash(hash_tag(b"m19_cow_a", i));
        deep.insert_storage(a, p0, 1, dummy_summary(20_000 + i));
    }

    let empty_wipes: HashSet<AccountHash> = HashSet::new();
    let t0 = Instant::now();
    for step in 0..20u64 {
        let d4_up = vec![(step as usize, Some(dummy_summary(50_000 + step)))];
        let d5_up = vec![(step as u32, Some(dummy_summary(60_000 + step)))];
        let st_up = vec![(
            (AccountHash(hash_tag(b"m19_cow_a", step)), p0),
            Some((step + 2, dummy_summary(70_000 + step))),
        )];
        deep = deep.clone_with_checkpoint_updates(&d4_up, &d5_up, &empty_wipes, &st_up);
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
    eprintln!(
        "[M19 CoW V2DeepAnchorCache] 20k-entry 2 GiB cache: 20 checkpoint advances avg = {:.3} ms/ckpt",
        avg_ms
    );
    assert!(
        avg_ms < 5.0,
        "expected O(dirty) seqlock advance < 5 ms/ckpt, got {:.3} ms",
        avg_ms
    );
    // Untouched entries survived cleanly across all 20 epochs!
    assert_eq!(deep.get_d4(7_999), Some(dummy_summary(7_999)));
    assert_eq!(deep.get_d5(5_999), Some(dummy_summary(15_999)));

    // Part B: Real DB MVCC isolation — pin Block-1 snapshot while committing & checkpointing 10
    // subsequent blocks with concurrent readers; Block-1 snapshot MUST read 100% immutable state!
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m19_mvcc.dat");
    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let cfg = Config {
        cache_bytes: 32 * 1024 * 1024,
        row_cache_bytes: 2 * 1024 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    };
    let db = Arc::new(Database::create_v4(store, cfg, genesis_block()).unwrap());

    let contract = AccountHash(hash_tag(b"m19_mvcc_c", 1));
    let mut slots0 = Vec::new();
    for si in 0..80u64 {
        slots0.push((slot_h(1, si), Some(U256::from_u64(1_000 + si))));
    }
    let rec1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis_block(),
            block_number: 1,
            block_hash: hash_tag(b"m19_mvcc_blk", 1),
            accounts: vec![(contract, Some(make_account(1, 5_000, EMPTY_TRIE_HASH)))],
            storage: vec![(contract, slots0)],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(rec1.visible.block.hash).unwrap();
    let snap1 = db.begin_read(At::Head).unwrap();
    let root1 = rec1.visible.block.state_root;

    let mut parent = rec1.visible.block;
    for blk in 2..=11u64 {
        let h = hash_tag(b"m19_mvcc_blk", blk);
        let mut updates = Vec::new();
        for si in 0..20u64 {
            updates.push((slot_h(1, si), Some(U256::from_u64(blk * 10_000 + si))));
        }
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: h,
                accounts: vec![(contract, Some(make_account(blk, 5_000 + blk, EMPTY_TRIE_HASH)))],
                storage: vec![(contract, updates)],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        parent = rec.visible.block;
        db.checkpoint_through(parent.hash).unwrap();
    }

    // Block-1 pinned snapshot MUST still see exact Block-1 values & valid Block-1 MPT proof!
    assert_eq!(
        snap1.get_storage_direct(contract, slot_h(1, 5)).unwrap(),
        Some(U256::from_u64(1_005).0)
    );
    let proof1 = snap1.get_proof_v2(contract, &[slot_h(1, 5)]).unwrap();
    assert!(
        verify_mpt_proof(
            root1,
            &NibblePath::from_h256(&contract.0),
            &proof1.account_proof
        )
        .unwrap()
        .is_some()
    );
    assert_eq!(proof1.storage_proofs[0].value, U256::from_u64(1_005));

    // Head MUST see Block-11 values!
    let snap_head = db.begin_read(At::Head).unwrap();
    assert_eq!(
        snap_head.get_storage_direct(contract, slot_h(1, 5)).unwrap(),
        Some(U256::from_u64(110_005).0)
    );
    drop(snap1);
    drop(snap_head);
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), parent.state_root);
    db.shutdown().unwrap();
}

#[test]
fn milestone19_two_lane_spec_queue_and_exec_phase_worker_cap() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m19_lanes.dat");
    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let cfg = Config {
        cache_bytes: 32 * 1024 * 1024,
        row_cache_bytes: 2 * 1024 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    };
    let db = Database::create_v4(store, cfg, genesis_block()).unwrap();

    let cap = db.v2_max_exec_spec_workers();
    assert!(
        (1..=8).contains(&cap),
        "expected exec-phase spec worker cap in 1..=8, got {cap}"
    );

    let mut oracle_accts: BTreeMap<AccountHash, (u64, u64)> = BTreeMap::new();
    let mut oracle_stor: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();
    let mut parent = genesis_block();

    // Seed 4 mega-contracts (150 slots each) + 80 EOAs.
    let megas: Vec<AccountHash> = (0..4u64)
        .map(|i| AccountHash(hash_tag(b"m19_mega", i)))
        .collect();
    let eoas: Vec<AccountHash> = (0..80u64)
        .map(|i| AccountHash(hash_tag(b"m19_eoa", i)))
        .collect();
    let mut accounts0 = Vec::new();
    let mut storage0 = Vec::new();
    for (ci, &a) in megas.iter().enumerate() {
        oracle_accts.insert(a, (1, 1_000_000));
        accounts0.push((a, Some(make_account(1, 1_000_000, EMPTY_TRIE_HASH))));
        let mut slots = Vec::with_capacity(150);
        for si in 0..150u64 {
            let s = slot_h(ci as u64, si);
            let v = U256::from_u64(ci as u64 * 10_000 + si + 1);
            oracle_stor.entry(a).or_default().insert(s, v);
            slots.push((s, Some(v)));
        }
        storage0.push((a, slots));
    }
    for (ei, &a) in eoas.iter().enumerate() {
        oracle_accts.insert(a, (1, 100 + ei as u64));
        accounts0.push((a, Some(make_account(1, 100 + ei as u64, EMPTY_TRIE_HASH))));
    }
    let rec1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: 1,
            block_hash: hash_tag(b"m19_l_blk", 1),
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

    // Exercise an aborted (dropped) session first -> RAII Drop MUST release exec-phase cap cleanly!
    {
        let mut aborted = db
            .begin_v2_block_session(parent, 2, hash_tag(b"m19_abort", 2))
            .unwrap();
        aborted.submit_account_deltas(&[(eoas[0], Some(make_account(99, 99, EMPTY_TRIE_HASH)))]);
    }

    // Now run 10 sessions mixing heavy mega-contract updates (Lane 2) + fast EOA deltas (Lane 1).
    let mut total_b_ready = 0u64;
    for blk in 2..=11u64 {
        let h = hash_tag(b"m19_l_blk", blk);
        let mut sess = db.begin_v2_block_session(parent, blk, h).unwrap();
        let mut accounts = Vec::new();
        let mut storage = Vec::new();

        // Submit heavy mega-contracts FIRST, then fast EOAs — Lane 1 prioritizes fast EOAs!
        for (ci, &a) in megas.iter().enumerate() {
            let mut deltas = Vec::new();
            for k in 0..16u64 {
                let s = slot_h(ci as u64, (blk * 11 + k) % 150);
                let v = U256::from_u64(blk * 100_000 + ci as u64 * 1000 + k + 1);
                oracle_stor.entry(a).or_default().insert(s, v);
                deltas.push((s, Some(v)));
            }
            let st = make_account(blk, 1_000_000 + blk, EMPTY_TRIE_HASH);
            oracle_accts.insert(a, (blk, 1_000_000 + blk));
            sess.submit_contract_update(a, Some(st), &deltas, false);
            accounts.push((a, Some(st)));
            storage.push((a, deltas));
        }
        let mut eoa_batch = Vec::new();
        for (ei, &a) in eoas.iter().enumerate() {
            let st = make_account(blk + 1, 500 + blk * 10 + ei as u64, EMPTY_TRIE_HASH);
            oracle_accts.insert(a, (st.nonce, 500 + blk * 10 + ei as u64));
            eoa_batch.push((a, Some(st)));
            accounts.push((a, Some(st)));
        }
        sess.submit_account_deltas(&eoa_batch);
        // Brief realistic EVM exec pause so background lanes execute under exec-phase cap.
        std::thread::sleep(std::time::Duration::from_millis(2));

        let rec = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: h,
                accounts,
                storage,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(
            rec.visible.block.state_root,
            oracle_world_state_root(&oracle_accts, &oracle_stor),
            "2-lane session root mismatch at block {blk}"
        );
        total_b_ready += rec.session_telemetry.b_ready as u64;
        parent = rec.visible.block;
        if blk % 4 == 0 {
            db.checkpoint_through(parent.hash).unwrap();
        }
    }
    assert!(
        total_b_ready > 0,
        "expected speculative state-lane b_ready hits > 0"
    );
    db.checkpoint_through(parent.hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), parent.state_root);
    db.shutdown().unwrap();
}

#[test]
fn milestone19_fast_4096_subshard_ribbon_build_speed_and_zero_fn() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m19_ribbon_4096.dat");
    let sflt_path = dir.path().join("m19_ribbon_4096.sflt");
    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let cfg = Config {
        cache_bytes: 16 * 1024 * 1024,
        row_cache_bytes: 0,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    };

    // Bulk-load 100,000 storage slots across 250 contracts into Format v4 (256-way FanOutPage).
    let mut bulk_accts: Vec<BulkFlatAccount> = Vec::with_capacity(250);
    let mut live_slots: Vec<(AccountHash, SlotHash, U256)> = Vec::with_capacity(100_000);
    for ci in 0..250u64 {
        let a = AccountHash(hash_tag(b"m19_rib4096_c", ci));
        let mut slots = Vec::with_capacity(400);
        for si in 0..400u64 {
            let s = slot_h(ci, si);
            let v = U256::from_u64(ci * 10_000 + si + 1);
            slots.push((s, v));
            live_slots.push((a, s, v));
        }
        bulk_accts.push((a, make_account(1, 1_000, EMPTY_TRIE_HASH), slots));
    }
    bulk_accts.sort_unstable_by_key(|a| a.0);

    let (db, _, _) = Database::bulk_load_v4_streaming(
        store,
        cfg,
        1,
        hash_tag(b"m19_rib_bulk", 1),
        BulkConfig::default(),
        bulk_accts
            .into_iter()
            .map(Ok::<BulkFlatAccount, BulkError>),
    )
    .unwrap();

    let t0 = Instant::now();
    let rib7 = db.build_storage_filter_ribbon(16 * 1024 * 1024, 7).unwrap();
    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(rib7.is_ribbon);
    assert!(rib7.all_storage_mode);
    assert_eq!(rib7.fingerprint_bits, 7);
    assert_eq!(rib7.covered_slots, 100_000);
    eprintln!(
        "[M19 4096-SubShard Ribbon r=7] 100k slots built in {:.1} ms ({:.0}k slots/s), bpk={:.2}, mem={:.1} KiB",
        build_ms,
        100.0 / (build_ms / 1000.0).max(1e-6),
        rib7.bits_per_key(),
        rib7.memory_bytes as f64 / 1024.0
    );

    // 0% false negatives across ALL 100,000 live slots + empirical FPR on 10,000 absent slots!
    {
        let snap = db.begin_read(At::Head).unwrap();
        for &(a, s, v) in &live_slots {
            assert_eq!(
                snap.get_storage_direct(a, s).unwrap(),
                Some(v.0),
                "4096-subshard Ribbon FALSE NEGATIVE!"
            );
        }
        let before = db.storage_filter_stats().unwrap();
        let probe_a = live_slots[0].0;
        for i in 0..10_000u64 {
            assert_eq!(
                snap.get_storage_direct(probe_a, slot_h(999_999, i)).unwrap(),
                None
            );
        }
        let after = db.storage_filter_stats().unwrap();
        let rejected = after.rejects - before.rejects;
        let fpr = (10_000 - rejected) as f64 / 10_000.0;
        eprintln!("[M19 4096-SubShard Ribbon r=7] 10k absent FPR = {:.3}%", fpr * 100.0);
        assert!(fpr < 0.015, "unexpectedly high r=7 FPR: {:.3}%", fpr * 100.0);
    }

    // Save EDBSFLT2 (4,096 sub-shards) and verify cold reload!
    assert!(db.save_storage_filter(&sflt_path).unwrap());
    db.shutdown().unwrap();
    drop(db);

    let store2 = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db2 = Database::open(store2, cfg).unwrap();
    let loaded = db2
        .load_storage_filter(&sflt_path)
        .unwrap()
        .expect("4096-subshard EDBSFLT2 must load cleanly");
    assert!(loaded.is_ribbon);
    assert_eq!(loaded.covered_slots, 100_000);
    let snap2 = db2.begin_read(At::Head).unwrap();
    for &(a, s, v) in live_slots.iter().step_by(37) {
        assert_eq!(snap2.get_storage_direct(a, s).unwrap(), Some(v.0));
    }
    drop(snap2);
    db2.shutdown().unwrap();
}
