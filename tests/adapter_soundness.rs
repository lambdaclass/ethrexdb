//! Adversarial parity & soundness suite for the exact `ethrex` integration surface
//! ([`EthrexStateStore`], [`EthrexStateView`], [`EthrexAccountUpdate`], parallel-sharded
//! batch lookups `> 16` keys, `prefetch_block_access_hints`, `apply_account_updates_v2`,
//! `get_proof_v2`, reorgs, `SELFDESTRUCT`+recreate, `U256::ZERO` slot deletion, and reopen).

use std::collections::BTreeMap;

use tempfile::tempdir;

use ethrexdb::codec::rlp_encode_u256;
use ethrexdb::sim::{SimRng, oracle_state_root, oracle_storage_root};
use ethrexdb::{
    AccountHash, AccountState, Address, At, BlockId, Config, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH,
    EthrexAccountUpdate, EthrexStateStore, H256, NibblePath, SlotHash, U256, hash_address,
    hash_slot, keccak256, verify_mpt_proof,
};

fn raw_addr(i: u64) -> Address {
    let h = keccak256(&i.to_le_bytes());
    let mut a = [0u8; 20];
    a.copy_from_slice(&h.as_bytes()[12..32]);
    a
}

fn raw_slot(i: u64) -> H256 {
    keccak256(&(0x5107_0000 + i).to_le_bytes())
}

#[derive(Clone)]
struct OracleWorld {
    block: BlockId,
    accounts: BTreeMap<AccountHash, AccountState>,
    storages: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>>,
}

#[test]
fn ethrex_adapter_v2_adversarial_parity_parallel_batches_reorgs_wipes_proofs_and_reopen() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("adapter_soundness_v2.dat");

    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"adapter-soundness-genesis"),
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

    let store = EthrexStateStore::create_v2_buffered_path(&db_path, make_cfg(), genesis).unwrap();
    assert!(store.is_format_v2());
    store.set_auto_compact_policy(Some(75), 16);

    let addrs: Vec<Address> = (0..48u64).map(raw_addr).collect();
    let slots: Vec<H256> = (0..24u64).map(raw_slot).collect();
    let mut rng = SimRng::new(0xAD49_7E42);

    let mut history: Vec<OracleWorld> = vec![OracleWorld {
        block: genesis,
        accounts: BTreeMap::new(),
        storages: BTreeMap::new(),
    }];
    let mut salt = 1u64;

    for step in 1..=35u64 {
        // Every 8th step, exercise multi-block reorg + competing fork via `EthrexStateStore::rollback`!
        if step % 8 == 0 && history.len() > 2 {
            let dur_hash = store.database().durable_head().block.hash;
            if let Some(dur_idx) = history.iter().position(|w| w.block.hash == dur_hash)
                && dur_idx + 1 < history.len()
            {
                let depth = (history.len() - 1 - dur_idx).min(2);
                if store.rollback(depth).is_ok() {
                    history.truncate(history.len() - depth);
                }
            }
        }

        let parent = history.last().unwrap().clone();
        let mut next_accts = parent.accounts.clone();
        let mut next_stors = parent.storages.clone();
        let next_num = parent.block.number + 1;
        salt += 1;
        let mut bpre = [0u8; 16];
        bpre[..8].copy_from_slice(&next_num.to_le_bytes());
        bpre[8..16].copy_from_slice(&salt.to_le_bytes());
        let bhash = keccak256(&bpre);

        // Build realistic `EthrexAccountUpdate` batch covering:
        // - pure removals (`removed = true`)
        // - same-block SELFDESTRUCT + recreate with non-empty code_hash (`removed_storage = true`)
        // - `U256::ZERO` explicit slot deletion normalization
        // - storage-only updates (`info = None` preserving existing nonce/balance/code_hash)
        let mut updates: Vec<EthrexAccountUpdate> = Vec::new();
        let mut picked = std::collections::HashSet::new();
        for _ in 0..10 {
            let a_raw = addrs[rng.gen_range(addrs.len())];
            if !picked.insert(a_raw) {
                continue;
            }
            let a_hash = hash_address(&a_raw);
            match rng.gen_range(6) {
                0 if next_accts.contains_key(&a_hash) => {
                    next_accts.remove(&a_hash);
                    next_stors.remove(&a_hash);
                    updates.push(EthrexAccountUpdate::removed(a_raw));
                }
                1 => {
                    // Same-block wipe + recreate with non-empty code_hash!
                    let code_hash = keccak256(&step.to_le_bytes());
                    let st = AccountState {
                        nonce: step,
                        balance: U256::from_u64(step * 10_000 + 7),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash,
                    };
                    let s0_raw = slots[rng.gen_range(slots.len())];
                    let s1_raw = slots[rng.gen_range(slots.len())];
                    let v0 = U256::from_u64(step * 31 + 1);
                    let mut smap = BTreeMap::new();
                    let mut added = vec![(s0_raw, v0)];
                    smap.insert(hash_slot(s0_raw.as_bytes()), v0);
                    if s1_raw != s0_raw {
                        // Also push an explicit `U256::ZERO` delete on a fresh slot (must stay absent!)
                        added.push((s1_raw, U256::ZERO));
                    }
                    next_accts.insert(a_hash, st);
                    next_stors.insert(a_hash, smap);
                    updates.push(EthrexAccountUpdate {
                        address: a_raw,
                        removed: false,
                        info: Some(st),
                        added_storage: added,
                        removed_storage: true,
                    });
                }
                2 if next_accts.contains_key(&a_hash) => {
                    // Storage-only update (`info = None`, must preserve parent nonce/balance/code_hash!)
                    let s_raw = slots[rng.gen_range(slots.len())];
                    let s_hash = hash_slot(s_raw.as_bytes());
                    let val = if rng.gen_bool(1, 3) {
                        next_stors.entry(a_hash).or_default().remove(&s_hash);
                        U256::ZERO
                    } else {
                        let v = U256::from_u64((rng.next_u64() % 500_000) + 1);
                        next_stors.entry(a_hash).or_default().insert(s_hash, v);
                        v
                    };
                    if next_stors.get(&a_hash).is_some_and(BTreeMap::is_empty) {
                        next_stors.remove(&a_hash);
                    }
                    updates.push(EthrexAccountUpdate {
                        address: a_raw,
                        removed: false,
                        info: None,
                        added_storage: vec![(s_raw, val)],
                        removed_storage: false,
                    });
                }
                _ => {
                    let prev_nonce = next_accts.get(&a_hash).map_or(0, |r| r.nonce);
                    let st = AccountState {
                        nonce: prev_nonce + 1,
                        balance: U256::from_u64((rng.next_u64() % 999_999) + 1),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    };
                    next_accts.insert(a_hash, st);
                    let mut added = Vec::new();
                    let entry = next_stors.entry(a_hash).or_default();
                    for _ in 0..3 {
                        let s_raw = slots[rng.gen_range(slots.len())];
                        let s_hash = hash_slot(s_raw.as_bytes());
                        if rng.gen_bool(1, 3) {
                            entry.remove(&s_hash);
                            added.push((s_raw, U256::ZERO));
                        } else {
                            let v = U256::from_u64((rng.next_u64() % 999_999) + 1);
                            entry.insert(s_hash, v);
                            added.push((s_raw, v));
                        }
                    }
                    if entry.is_empty() {
                        next_stors.remove(&a_hash);
                    }
                    updates.push(EthrexAccountUpdate {
                        address: a_raw,
                        removed: false,
                        info: Some(st),
                        added_storage: added,
                        removed_storage: false,
                    });
                }
            }
        }

        // Exercise pre-block warmer `prefetch_block_access_hints` on the parent view!
        let parent_view = store.state_view(At::Head).unwrap();
        let hint_slots: Vec<(AccountHash, SlotHash)> = updates
            .iter()
            .flat_map(|u| {
                let ah = hash_address(&u.address);
                u.added_storage
                    .iter()
                    .map(move |(s, _)| (ah, hash_slot(s.as_bytes())))
            })
            .collect();
        let _ = parent_view.prefetch_block_access_hints(&addrs[..24], &hint_slots, &[]);
        drop(parent_view);

        let rec = store
            .apply_account_updates_v2(parent.block, next_num, bhash, &updates)
            .unwrap();
        let exp_root = oracle_state_root(&next_accts, &next_stors);
        assert_eq!(
            rec.state_root, exp_root,
            "adapter step {step} state_root mismatch!"
        );
        history.push(OracleWorld {
            block: rec.visible.block,
            accounts: next_accts,
            storages: next_stors,
        });

        // Every 5th step, verify parallel-sharded batches (`> 16` keys, WITH duplicates & missing
        // accounts!), single lookups, AND Yellow Paper `get_proof_v2` on `EthrexStateView`!
        if step % 5 == 0 {
            let cur = history.last().unwrap();
            let view = store.state_view(At::Head).unwrap();
            assert_eq!(view.state_root(), exp_root);
            assert!(view.flatkeyvalue_computed());

            // 60-address batch (48 universe + 12 duplicates/uncreated -> triggers 4-thread sharding!)
            let mut batch_addrs = addrs.clone();
            batch_addrs.extend_from_slice(&addrs[..8]);
            batch_addrs.push(raw_addr(999_001));
            batch_addrs.push(raw_addr(999_002));
            let batch_accts = view.account_states_batch(&batch_addrs);
            assert_eq!(batch_accts.len(), batch_addrs.len());
            for (addr, got_res) in batch_addrs.iter().zip(batch_accts) {
                let ah = hash_address(addr);
                let want = cur.accounts.get(&ah).map(|st| {
                    let mut c = *st;
                    c.storage_root = cur
                        .storages
                        .get(&ah)
                        .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
                    c
                });
                let got = got_res.unwrap();
                assert_eq!(got, want, "parallel account_states_batch mismatch");
                assert_eq!(view.account_state(addr).unwrap(), want);
                assert_eq!(view.get_account_by_bytes(ah.as_bytes()).unwrap(), want);
            }

            // 80-slot parallel-sharded storage batch (`> 16` keys, mixed present/absent/wiped)!
            let mut batch_slots = Vec::with_capacity(80);
            for a_raw in addrs.iter().take(20) {
                let ah = hash_address(a_raw);
                for s_raw in slots.iter().take(4) {
                    batch_slots.push((ah, hash_slot(s_raw.as_bytes())));
                }
            }
            let got_slots = view.storage_slots_batch(&batch_slots);
            assert_eq!(got_slots.len(), batch_slots.len());
            for (&(ah, sh), got_res) in batch_slots.iter().zip(got_slots) {
                let want = cur
                    .storages
                    .get(&ah)
                    .and_then(|m| m.get(&sh).copied())
                    .filter(|v| !v.is_zero());
                assert_eq!(got_res.unwrap(), want, "parallel storage_slots_batch mismatch");
                assert_eq!(
                    view.get_storage_by_bytes(ah.as_bytes(), sh.as_bytes()).unwrap(),
                    want.map(|u| u.0)
                );
            }

            // Verify Yellow Paper `get_proof_v2` (both existing and non-existent address/slots)!
            for a_raw in [addrs[0], addrs[5], raw_addr(999_001)] {
                let proof = view.get_proof_v2(&a_raw, &slots[..3]).unwrap();
                let ah = hash_address(&a_raw);
                let verified_a = verify_mpt_proof(
                    exp_root,
                    &NibblePath::from_h256(&ah.0),
                    &proof.account_proof,
                )
                .unwrap();
                let exp_rlp = cur.accounts.get(&ah).map(|st| {
                    let mut c = *st;
                    c.storage_root = cur
                        .storages
                        .get(&ah)
                        .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
                    c.encode_rlp()
                });
                assert_eq!(verified_a, exp_rlp);
                let sroot = proof.state.map_or(EMPTY_TRIE_HASH, |s| s.storage_root);
                for sp in &proof.storage_proofs {
                    let verified_s =
                        verify_mpt_proof(sroot, &NibblePath::from_h256(&sp.slot.0), &sp.proof)
                            .unwrap();
                    let exp_s = cur
                        .storages
                        .get(&ah)
                        .and_then(|m| m.get(&sp.slot).copied())
                        .filter(|v| !v.is_zero())
                        .map(|v| {
                            let mut rlp = Vec::new();
                            rlp_encode_u256(&v, &mut rlp);
                            rlp
                        });
                    assert_eq!(verified_s, exp_s);
                }
            }
        }
    }

    // Checkpoint, verify streaming inline-Merkle, shutdown, reopen via `open_buffered_path`, and re-verify!
    let final_world = history.last().unwrap().clone();
    store.checkpoint_through(final_world.block.hash).unwrap();
    store.wait_idle().unwrap();
    assert_eq!(
        store.verify_inline_merkle_v2().unwrap(),
        final_world.block.state_root
    );
    store.shutdown().unwrap();
    drop(store);

    let reopened = EthrexStateStore::open_buffered_path(&db_path, make_cfg()).unwrap();
    assert_eq!(
        reopened.verify_inline_merkle_v2().unwrap(),
        final_world.block.state_root
    );
    let view = reopened.state_view(At::Head).unwrap();
    assert_eq!(view.block(), final_world.block);
    for a_raw in &addrs {
        let ah = hash_address(a_raw);
        let want = final_world.accounts.get(&ah).map(|st| {
            let mut c = *st;
            c.storage_root = final_world
                .storages
                .get(&ah)
                .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
            c
        });
        assert_eq!(view.account_state(a_raw).unwrap(), want);
    }
    drop(view);
    reopened.shutdown().unwrap();
}
