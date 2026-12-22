#![forbid(unsafe_code)]

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BranchError, BranchLimits, Config, Database, DbError,
    EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, NibblePath, SlotHash, U256,
    keccak256,
    merkle_v2::{compute_root_from_sorted_accounts, compute_root_from_sorted_slots},
    verify_mpt_proof,
};
use std::sync::Arc;

fn config() -> Config {
    Config::default()
        .cache_bytes(8 << 20)
        .row_cache_bytes(1 << 20)
        .hot_subtree_cache_bytes_strict(1 << 20)
        .auto_checkpoint(false)
        .async_checkpoint(false)
}

fn genesis() -> BlockId {
    BlockId {
        state_root: EMPTY_TRIE_HASH,
        ..Default::default()
    }
}

fn database() -> Database {
    Database::create_v6(
        Arc::new(FaultInjectingMemoryStore::new()),
        config(),
        genesis(),
    )
    .unwrap()
}

fn owner() -> AccountHash {
    AccountHash(keccak256(b"contract"))
}

fn slot(i: u64) -> SlotHash {
    SlotHash(keccak256(&i.to_be_bytes()))
}

fn delta(parent: BlockId, tag: u64, start: u64, count: u64) -> FlatBlockUpdate {
    FlatBlockUpdate {
        parent,
        block_number: parent.number + 1,
        block_hash: keccak256(&tag.to_le_bytes()),
        accounts: vec![(
            owner(),
            Some(AccountState {
                nonce: tag,
                ..Default::default()
            }),
        )],
        storage: vec![(
            owner(),
            (start..start + count)
                .map(|i| (slot(i), Some(U256::from_u64(tag + i))))
                .collect(),
        )],
        wiped_storages: vec![],
    }
}

#[test]
fn parallel_siblings_match_full_rebuild_without_publishing() {
    let db = database();
    let before = db.io_stats();
    let durable = db.durable_head();
    let base = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
    let shared = base.apply(&delta(base.block(), 1, 0, 512)).unwrap();
    let forks: Vec<_> = std::thread::scope(|scope| {
        let jobs: Vec<_> = (2..=5)
            .map(|tag| {
                let fork = shared.fork();
                scope.spawn(move || {
                    let mut change = delta(fork.block(), tag, 8, 1);
                    change.block_number = 1; // Continue the same payload.
                    fork.apply(&change).unwrap()
                })
            })
            .collect();
        jobs.into_iter().map(|job| job.join().unwrap()).collect()
    });
    for (tag, child) in (2..=5).zip(forks) {
        assert_eq!(child.depth(), 2);
        assert_eq!(
            child.snapshot().storage(owner(), slot(8)).unwrap(),
            Some(U256::from_u64(tag + 8))
        );
        let mut slots: Vec<_> = (0..512)
            .map(|i| {
                (
                    NibblePath::from_h256(&slot(i).0),
                    U256::from_u64(i + if i == 8 { tag } else { 1 }),
                )
            })
            .collect();
        slots.sort_unstable_by_key(|s| s.0);
        let account = AccountState {
            nonce: tag,
            storage_root: compute_root_from_sorted_slots(&slots),
            ..Default::default()
        };
        assert_eq!(
            child.state_root(),
            compute_root_from_sorted_accounts(&[(NibblePath::from_account(owner()), account)])
        );
        let proof = child
            .snapshot()
            .get_proof_v6(owner(), &[slot(8), slot(999)])
            .unwrap();
        assert_eq!(
            verify_mpt_proof(
                child.state_root(),
                &NibblePath::from_account(owner()),
                &proof.account_proof
            )
            .unwrap(),
            Some(account.encode_rlp())
        );
        assert_eq!(proof.storage_proofs.len(), 2);
        for sp in proof.storage_proofs {
            let expected = (sp.slot == slot(8)).then(|| vec![(tag + 8) as u8]);
            assert_eq!(
                verify_mpt_proof(
                    account.storage_root,
                    &NibblePath::from_h256(&sp.slot.0),
                    &sp.proof
                )
                .unwrap(),
                expected
            );
        }
        assert!(db.begin_read(At::BlockHash(child.block().hash)).is_err());
    }
    assert_eq!(
        shared.snapshot().storage(owner(), slot(8)).unwrap(),
        Some(U256::from_u64(9))
    );
    assert_eq!(base.snapshot().account(owner()).unwrap(), None);
    assert_eq!(db.head_block(), genesis());
    assert_eq!(db.active_overlay_count(), 0);
    assert_eq!(db.durable_head(), durable);
    assert_eq!(db.io_stats().write_calls, before.write_calls);
    assert_eq!(db.io_stats().sync_calls, before.sync_calls);
}

#[test]
fn historical_prefix_survives_reorg_and_disk_replacement() {
    let db = database();
    let a = db
        .commit_flat_v2(delta(genesis(), 1, 0, 200))
        .unwrap()
        .visible
        .block;
    db.checkpoint_through(a.hash).unwrap();
    let b = db
        .commit_flat_v2(delta(a, 2, 200, 2))
        .unwrap()
        .visible
        .block;
    db.commit_flat_v2(delta(b, 3, 202, 1)).unwrap();
    let old = db
        .begin_branch(At::BlockHash(b.hash), BranchLimits::default())
        .unwrap();
    let change = delta(b, 4, 0, 1);
    let fork = old.apply(&change).unwrap();
    assert_eq!(fork.snapshot().storage(owner(), slot(202)).unwrap(), None);
    assert_eq!(db.rollback(1).unwrap(), b);
    let canonical = db.commit_flat_v2(change.clone()).unwrap().visible.block;
    assert_eq!(fork.block(), canonical);
    db.checkpoint_through(canonical.hash).unwrap();
    for i in 5..10 {
        let mut wipe = delta(db.head_block(), i, 800, 100);
        wipe.wiped_storages.push(owner());
        let next = db.commit_flat_v2(wipe).unwrap().visible.block;
        db.checkpoint_through(next.hash).unwrap();
    }
    db.clear_cache();
    assert_eq!(old.apply(&change).unwrap().block(), canonical);
    assert_eq!(
        fork.snapshot().storage(owner(), slot(30)).unwrap(),
        Some(U256::from_u64(31))
    );
    assert_eq!(
        db.begin_read(At::Head)
            .unwrap()
            .storage(owner(), slot(30))
            .unwrap(),
        None
    );
    db.audit_allocator().unwrap();
}

#[test]
fn invalid_parents_heights_and_budget_fail_without_mutation() {
    let db = database();
    let change = delta(genesis(), 1, 0, 1);
    let base = db
        .begin_branch(
            At::Head,
            BranchLimits {
                max_depth: 1,
                ..Default::default()
            },
        )
        .unwrap();
    let child = base.apply(&change).unwrap();
    assert!(matches!(
        child.apply(&change),
        Err(BranchError::Database(DbError::ParentMismatch { .. }))
    ));
    assert!(matches!(
        child.apply(&delta(child.block(), 2, 1, 1)),
        Err(BranchError::DepthLimit { .. })
    ));
    let mut wrong = change.clone();
    wrong.parent.state_root = keccak256(b"wrong");
    assert!(matches!(
        base.apply(&wrong),
        Err(BranchError::Database(DbError::ParentMismatch { .. }))
    ));
    wrong.parent = genesis();
    wrong.block_number = 0;
    assert!(matches!(
        base.apply(&wrong),
        Err(BranchError::InvalidHeight { .. })
    ));
    let limited = db
        .begin_branch(
            At::Head,
            BranchLimits {
                max_overlay_bytes: child.estimated_overlay_bytes(),
                ..Default::default()
            },
        )
        .unwrap();
    let exact = limited.apply(&change).unwrap();
    assert!(matches!(
        exact.apply(&delta(exact.block(), 2, 4, 2)),
        Err(BranchError::OverlayLimit { .. })
    ));
    assert_eq!(exact.block(), child.block());
    assert_eq!(base.estimated_overlay_bytes(), 0);
    assert_eq!(db.head_block(), genesis());
}

#[test]
fn wipes_deletion_and_recreation_match_commits_across_formats() {
    for create in [
        Database::create_v2,
        Database::create_v3,
        Database::create_v4,
        Database::create_v5,
        Database::create_v6,
    ] {
        let db = create(
            Arc::new(FaultInjectingMemoryStore::new()),
            config(),
            genesis(),
        )
        .unwrap();
        let first = db
            .commit_flat_v2(delta(genesis(), 1, 0, 500))
            .unwrap()
            .visible
            .block;
        db.checkpoint_through(first.hash).unwrap();
        let original = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
        let mut branch = original.fork();
        for tag in 2..8 {
            let mut next = delta(branch.block(), tag, 0, 1);
            match tag {
                2 => next.storage[0].1[0].1 = Some(U256::ZERO),
                3 => next.wiped_storages.push(owner()),
                4 => {
                    next.accounts[0].1 = None;
                    next.storage.clear();
                }
                5 => next.storage = vec![(owner(), vec![(slot(501), Some(U256::from_u64(7)))])],
                6 => next.storage.clear(),
                _ => next.storage[0].1[0].1 = None,
            }
            branch = branch.apply(&next).unwrap();
            let regular = db.commit_flat_v2(next).unwrap();
            assert_eq!(branch.block(), regular.visible.block);
            db.checkpoint_through(regular.visible.block.hash).unwrap();
            assert_eq!(branch.state_root(), db.verify_inline_merkle_v2().unwrap());
            let canonical = db.begin_read(At::Head).unwrap();
            assert_eq!(
                branch.snapshot().account(owner()).unwrap(),
                canonical.account(owner()).unwrap()
            );
            for i in [0, 1, 499, 501] {
                let value = branch.snapshot().storage(owner(), slot(i)).unwrap();
                assert_eq!(value, canonical.storage(owner(), slot(i)).unwrap());
                if tag >= 3 && (i == 1 || i == 499) {
                    assert_eq!(value, None);
                }
            }
        }
        assert_eq!(
            original.snapshot().storage(owner(), slot(499)).unwrap(),
            Some(U256::from_u64(500))
        );
    }
}

#[test]
fn same_payload_delete_recreate_matches_a_single_combined_delta() {
    let db = database();
    let first = db
        .commit_flat_v2(delta(genesis(), 1, 0, 100))
        .unwrap()
        .visible
        .block;
    db.checkpoint_through(first.hash).unwrap();
    let base = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
    let mut wipe = delta(first, 2, 100, 500);
    wipe.wiped_storages.push(owner());
    let partial = base.apply(&wipe).unwrap();
    let mut delete = delta(partial.block(), 3, 0, 0);
    delete.block_number = 2;
    delete.accounts[0].1 = None;
    delete.storage.clear();
    let deleted = partial.apply(&delete).unwrap();
    assert_eq!(deleted.state_root(), EMPTY_TRIE_HASH);
    let mut recreate = delta(deleted.block(), 4, 700, 10);
    recreate.block_number = 2;
    let candidate = deleted.apply(&recreate).unwrap();
    let mut combined = delta(first, 4, 700, 10);
    combined.wiped_storages.push(owner());
    assert_eq!(
        candidate.block(),
        db.commit_flat_v2(combined).unwrap().visible.block
    );
    assert_eq!(
        candidate.snapshot().storage(owner(), slot(50)).unwrap(),
        None
    );
    assert_eq!(
        candidate.snapshot().storage(owner(), slot(105)).unwrap(),
        None
    );
    assert_eq!(
        candidate.snapshot().storage(owner(), slot(709)).unwrap(),
        Some(U256::from_u64(713))
    );
}

#[test]
fn hot_storage_bucket_auth_and_deep_anchors_stay_isolated_across_siblings() {
    let db = database();
    let deep_owner = AccountHash(keccak256(b"deep-contract"));

    // Durable base: `owner()` has 12 slots (unsplit durable bucket eligible for M53/M53b
    // `StorageBucketAuth`), while `deep_owner` has 512 slots (split tree exercising
    // `V2DeepAnchorCache`).
    let mut seed = delta(genesis(), 1, 0, 12);
    seed.accounts.push((
        deep_owner,
        Some(AccountState {
            nonce: 1,
            ..Default::default()
        }),
    ));
    seed.storage.push((
        deep_owner,
        (0..512u64)
            .map(|i| (slot(i), Some(U256::from_u64(10_000 + i))))
            .collect(),
    ));
    let head = db.commit_flat_v2(seed).unwrap().visible.block;
    db.checkpoint_through(head.hash).unwrap();
    db.clear_cache();

    let expected_root = |owner_nonce: u64,
                         owner_slots: &[(u64, u64)],
                         deep_nonce: u64,
                         deep_override: Option<(u64, u64)>| {
        let mut o_slots: Vec<_> = owner_slots
            .iter()
            .map(|&(idx, val)| (NibblePath::from_h256(&slot(idx).0), U256::from_u64(val)))
            .collect();
        o_slots.sort_unstable_by_key(|s| s.0);
        let o_acct = AccountState {
            nonce: owner_nonce,
            storage_root: compute_root_from_sorted_slots(&o_slots),
            ..Default::default()
        };

        let mut d_slots: Vec<_> = (0..512u64)
            .map(|i| {
                let val = match deep_override {
                    Some((k, v)) if k == i => v,
                    _ => 10_000 + i,
                };
                (NibblePath::from_h256(&slot(i).0), U256::from_u64(val))
            })
            .collect();
        d_slots.sort_unstable_by_key(|s| s.0);
        let d_acct = AccountState {
            nonce: deep_nonce,
            storage_root: compute_root_from_sorted_slots(&d_slots),
            ..Default::default()
        };

        let mut accts = vec![
            (NibblePath::from_account(owner()), o_acct),
            (NibblePath::from_account(deep_owner), d_acct),
        ];
        accts.sort_unstable_by_key(|a| a.0);
        compute_root_from_sorted_accounts(&accts)
    };

    let base_slots: Vec<(u64, u64)> = (0..12u64).map(|i| (i, 1 + i)).collect();
    assert_eq!(head.state_root, expected_root(1, &base_slots, 1, None));

    let base = db.begin_branch(At::Head, BranchLimits::default()).unwrap();

    // Sibling 1 (1st touch): admits durable base slots into `HotStorageBucketCache` (`auth: None`)
    // and warms `V2DeepAnchorCache` for `deep_owner`.
    let mut u1 = delta(head, 10, 0, 1);
    u1.storage[0].1 = vec![(slot(0), Some(U256::from_u64(901)))];
    u1.accounts.push((
        deep_owner,
        Some(AccountState {
            nonce: 10,
            ..Default::default()
        }),
    ));
    u1.storage
        .push((deep_owner, vec![(slot(5), Some(U256::from_u64(55_001)))]));
    let s1 = base.fork().apply(&u1).unwrap();

    // Sibling 2 (2nd touch): hits `HotStorageBucketCache` and lazily promotes `StorageBucketAuth`
    // strictly from durable base slots (never including Sibling 1's `slot(0) = 901`).
    let mut u2 = delta(head, 20, 1, 1);
    u2.storage[0].1 = vec![(slot(1), Some(U256::from_u64(902))), (slot(2), None)];
    let s2 = base.fork().apply(&u2).unwrap();

    // Sibling 3 (3rd touch): hits promoted `StorageBucketAuth` on the O(dirty) fast path.
    let mut u3 = delta(head, 30, 3, 1);
    u3.storage[0].1 = vec![(slot(3), Some(U256::from_u64(903)))];
    u3.accounts.push((
        deep_owner,
        Some(AccountState {
            nonce: 30,
            ..Default::default()
        }),
    ));
    u3.storage
        .push((deep_owner, vec![(slot(5), Some(U256::from_u64(55_003)))]));
    let s3 = base.fork().apply(&u3).unwrap();

    // Sibling 4: wipes `owner()` and writes only `slot(999)` — must not pollute shared caches.
    let mut u4 = delta(head, 40, 999, 1);
    u4.storage[0].1 = vec![(slot(999), Some(U256::from_u64(777)))];
    u4.wiped_storages.push(owner());
    let s4 = base.fork().apply(&u4).unwrap();

    // Sibling 5: extends Sibling 2 (depth = 2) on top of private overlay + cached `StorageBucketAuth`.
    let mut u5 = delta(s2.block(), 50, 4, 1);
    u5.block_number = s2.block().number;
    u5.storage[0].1 = vec![(slot(4), Some(U256::from_u64(905)))];
    let s5 = s2.fork().apply(&u5).unwrap();

    let hot_stats = db.hot_subtree_cache_stats();
    assert!(
        hot_stats.fast_hits >= 2,
        "expected StorageBucketAuth fast hits across siblings, got {hot_stats:?}"
    );
    assert_eq!(db.warm_low_miss_streak(), 0);

    // Verify exact independent roots for every sibling (zero cross-branch cache leakage).
    let mut s1_slots = base_slots.clone();
    s1_slots[0].1 = 901;
    assert_eq!(
        s1.state_root(),
        expected_root(10, &s1_slots, 10, Some((5, 55_001)))
    );

    let s2_slots: Vec<(u64, u64)> = base_slots
        .iter()
        .copied()
        .filter(|&(idx, _)| idx != 2)
        .map(|(idx, val)| (idx, if idx == 1 { 902 } else { val }))
        .collect();
    assert_eq!(s2.state_root(), expected_root(20, &s2_slots, 1, None));

    let mut s3_slots = base_slots.clone();
    s3_slots[3].1 = 903;
    assert_eq!(
        s3.state_root(),
        expected_root(30, &s3_slots, 30, Some((5, 55_003)))
    );

    assert_eq!(s4.state_root(), expected_root(40, &[(999, 777)], 1, None));

    let s5_slots: Vec<(u64, u64)> = s2_slots
        .iter()
        .copied()
        .map(|(idx, val)| (idx, if idx == 4 { 905 } else { val }))
        .collect();
    assert_eq!(s5.state_root(), expected_root(50, &s5_slots, 1, None));

    // Canonical head must remain completely untouched and subsequent canonical commits must match.
    assert_eq!(db.head_block(), head);
    assert_eq!(
        db.begin_read(At::Head)
            .unwrap()
            .storage(owner(), slot(0))
            .unwrap(),
        Some(U256::from_u64(1))
    );
    let mut canonical_next = delta(head, 60, 6, 1);
    canonical_next.storage[0].1 = vec![(slot(6), Some(U256::from_u64(906)))];
    let committed = db.commit_flat_v2(canonical_next).unwrap().visible.block;
    let mut canon_slots = base_slots;
    canon_slots[6].1 = 906;
    assert_eq!(
        committed.state_root,
        expected_root(60, &canon_slots, 1, None)
    );
    db.checkpoint_through(committed.hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), committed.state_root);
}

#[test]
fn hot_state_bucket_cache_and_lidx_stay_isolated_across_siblings() {
    // 10 accounts sharing D=3 state prefix `0x123` (eligible for M56 `HotStateBucketCache`
    // `StateBucketAuth`), plus a guard account in a higher prefix so the `0x123` bucket is
    // strictly contained on a single leaf.
    let bucket_accts: Vec<AccountHash> = (0u8..10)
        .map(|i| {
            let mut raw = keccak256(&[0xA5, i]).0;
            raw[0] = 0x12;
            raw[1] = 0x30 | i;
            AccountHash(ethrexdb::H256(raw))
        })
        .collect();
    let extra_acct = {
        let mut raw = keccak256(b"extra-in-0x123").0;
        raw[0] = 0x12;
        raw[1] = 0x3B;
        AccountHash(ethrexdb::H256(raw))
    };
    let guard_acct = {
        let mut raw = keccak256(b"high-guard-acct").0;
        raw[0] = 0xFE;
        AccountHash(ethrexdb::H256(raw))
    };
    let contract = {
        let mut raw = keccak256(b"v6-contract-0x456").0;
        raw[0] = 0x45;
        raw[1] = 0x60;
        AccountHash(ethrexdb::H256(raw))
    };

    let build_expected_root =
        |acct_overrides: &[(AccountHash, Option<u64>)], slot_overrides: &[(u64, Option<u64>)]| {
            let mut slots: Vec<(NibblePath, U256)> = Vec::new();
            for i in 0..12u64 {
                let mut val = Some(100 + i);
                for &(idx, ov) in slot_overrides {
                    if idx == i {
                        val = ov;
                    }
                }
                if let Some(v) = val {
                    slots.push((NibblePath::from_h256(&slot(i).0), U256::from_u64(v)));
                }
            }
            for &(idx, ov) in slot_overrides {
                if idx >= 12
                    && let Some(v) = ov
                {
                    slots.push((NibblePath::from_h256(&slot(idx).0), U256::from_u64(v)));
                }
            }
            slots.sort_unstable_by_key(|s| s.0);
            let contract_storage_root = compute_root_from_sorted_slots(&slots);

            let mut accts: Vec<(NibblePath, AccountState)> = Vec::new();
            for (i, &a) in bucket_accts.iter().enumerate() {
                let mut nonce = Some(10 + i as u64);
                for &(oa, ov) in acct_overrides {
                    if oa == a {
                        nonce = ov;
                    }
                }
                if let Some(n) = nonce {
                    accts.push((
                        NibblePath::from_account(a),
                        AccountState {
                            nonce: n,
                            ..Default::default()
                        },
                    ));
                }
            }
            let mut contract_nonce = Some(10u64);
            for &(oa, ov) in acct_overrides {
                if oa == contract {
                    contract_nonce = ov;
                }
            }
            if let Some(n) = contract_nonce {
                accts.push((
                    NibblePath::from_account(contract),
                    AccountState {
                        nonce: n,
                        storage_root: contract_storage_root,
                        ..Default::default()
                    },
                ));
            }
            for &(oa, ov) in acct_overrides {
                if oa == extra_acct
                    && let Some(n) = ov
                {
                    accts.push((
                        NibblePath::from_account(oa),
                        AccountState {
                            nonce: n,
                            ..Default::default()
                        },
                    ));
                }
            }
            accts.push((
                NibblePath::from_account(guard_acct),
                AccountState {
                    nonce: 1,
                    ..Default::default()
                },
            ));
            accts.sort_unstable_by_key(|a| a.0);
            compute_root_from_sorted_accounts(&accts)
        };

    let seed_update = || {
        let mut accounts: Vec<(AccountHash, Option<AccountState>)> = bucket_accts
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                (
                    a,
                    Some(AccountState {
                        nonce: 10 + i as u64,
                        ..Default::default()
                    }),
                )
            })
            .collect();
        accounts.push((
            contract,
            Some(AccountState {
                nonce: 10,
                ..Default::default()
            }),
        ));
        accounts.push((
            guard_acct,
            Some(AccountState {
                nonce: 1,
                ..Default::default()
            }),
        ));
        FlatBlockUpdate {
            parent: genesis(),
            block_number: 1,
            block_hash: keccak256(b"v6-lidx-seed"),
            accounts,
            storage: vec![(
                contract,
                (0..12u64)
                    .map(|i| (slot(i), Some(U256::from_u64(100 + i))))
                    .collect(),
            )],
            wiped_storages: vec![],
        }
    };

    // Exercise Format v6 + 1-hop `.lidx` both with M56 `HotStateBucketCache` &
    // `HotStorageBucketCache` enabled and with a 0 B hot cache (cold `.lidx` path):
    for hot_bytes in [1 << 20, 0usize] {
        let cfg = Config::default()
            .cache_bytes(8 << 20)
            .row_cache_bytes(1 << 20)
            .hot_subtree_cache_bytes_strict(hot_bytes)
            .auto_checkpoint(false)
            .async_checkpoint(false);
        let store = Arc::new(FaultInjectingMemoryStore::new());
        let db = Database::create_v6(store, cfg, genesis()).unwrap();
        let head = db.commit_flat_v2(seed_update()).unwrap().visible.block;
        db.checkpoint_through(head.hash).unwrap();
        assert_eq!(head.state_root, build_expected_root(&[], &[]));

        let lidx_stats = db.build_leaf_directory().unwrap();
        assert!(lidx_stats.leaf_count >= 1);
        assert!(db.leaf_directory_stats().is_some());
        db.clear_cache();

        let base = db.begin_branch(At::Head, BranchLimits::default()).unwrap();

        // Sibling 1: modifies bucket_accts[1] and contract slot(0).
        let u1 = FlatBlockUpdate {
            parent: head,
            block_number: 2,
            block_hash: keccak256(b"v6-lidx-sib-1"),
            accounts: vec![
                (
                    bucket_accts[1],
                    Some(AccountState {
                        nonce: 101,
                        ..Default::default()
                    }),
                ),
                (
                    contract,
                    Some(AccountState {
                        nonce: 10,
                        ..Default::default()
                    }),
                ),
            ],
            storage: vec![(contract, vec![(slot(0), Some(U256::from_u64(701)))])],
            wiped_storages: vec![],
        };
        let s1 = base.fork().apply(&u1).unwrap();

        // Sibling 2: deletes bucket_accts[2] and updates contract slot(1) & deletes slot(2).
        let u2 = FlatBlockUpdate {
            parent: head,
            block_number: 2,
            block_hash: keccak256(b"v6-lidx-sib-2"),
            accounts: vec![
                (bucket_accts[2], None),
                (
                    contract,
                    Some(AccountState {
                        nonce: 20,
                        ..Default::default()
                    }),
                ),
            ],
            storage: vec![(
                contract,
                vec![(slot(1), Some(U256::from_u64(702))), (slot(2), None)],
            )],
            wiped_storages: vec![],
        };
        let s2 = base.fork().apply(&u2).unwrap();

        // Sibling 3: inserts brand-new `extra_acct` inside the same `0x123` bucket + edits slot(3).
        let u3 = FlatBlockUpdate {
            parent: head,
            block_number: 2,
            block_hash: keccak256(b"v6-lidx-sib-3"),
            accounts: vec![
                (
                    extra_acct,
                    Some(AccountState {
                        nonce: 303,
                        ..Default::default()
                    }),
                ),
                (
                    contract,
                    Some(AccountState {
                        nonce: 30,
                        ..Default::default()
                    }),
                ),
            ],
            storage: vec![(contract, vec![(slot(3), Some(U256::from_u64(703)))])],
            wiped_storages: vec![],
        };
        let s3 = base.fork().apply(&u3).unwrap();

        // Sibling 4: depth-2 continuation on Sibling 2 (edits bucket_accts[4] and contract slot(4)).
        let u4 = FlatBlockUpdate {
            parent: s2.block(),
            block_number: 2,
            block_hash: keccak256(b"v6-lidx-sib-4"),
            accounts: vec![
                (
                    bucket_accts[4],
                    Some(AccountState {
                        nonce: 404,
                        ..Default::default()
                    }),
                ),
                (
                    contract,
                    Some(AccountState {
                        nonce: 21,
                        ..Default::default()
                    }),
                ),
            ],
            storage: vec![(contract, vec![(slot(4), Some(U256::from_u64(704)))])],
            wiped_storages: vec![],
        };
        let s4 = s2.fork().apply(&u4).unwrap();

        let st_stats = db.hot_state_cache_stats();
        let stor_stats = db.hot_subtree_cache_stats();
        if hot_bytes > 0 {
            assert!(
                st_stats.fast_hits >= 2,
                "expected HotStateBucketCache StateBucketAuth fast hits on v6, got {st_stats:?}"
            );
            assert!(
                stor_stats.fast_hits >= 2,
                "expected HotStorageBucketCache fast hits on v6, got {stor_stats:?}"
            );
        }

        // Verify bit-identical roots for every sibling (zero cross-branch leakage).
        assert_eq!(
            s1.state_root(),
            build_expected_root(&[(bucket_accts[1], Some(101))], &[(0, Some(701))])
        );
        assert_eq!(
            s2.state_root(),
            build_expected_root(
                &[(bucket_accts[2], None), (contract, Some(20))],
                &[(1, Some(702)), (2, None)],
            )
        );
        assert_eq!(
            s3.state_root(),
            build_expected_root(
                &[(extra_acct, Some(303)), (contract, Some(30))],
                &[(3, Some(703))],
            )
        );
        assert_eq!(
            s4.state_root(),
            build_expected_root(
                &[
                    (bucket_accts[2], None),
                    (bucket_accts[4], Some(404)),
                    (contract, Some(21)),
                ],
                &[(1, Some(702)), (2, None), (4, Some(704))],
            )
        );

        // Verify independent reads & MPT proofs on isolated siblings with `.lidx` active.
        assert_eq!(s1.snapshot().account(extra_acct).unwrap(), None);
        assert_eq!(s2.snapshot().account(bucket_accts[2]).unwrap(), None);
        assert_eq!(
            s3.snapshot()
                .account(bucket_accts[2])
                .unwrap()
                .unwrap()
                .nonce,
            12
        );
        assert_eq!(
            s4.snapshot().storage(contract, slot(4)).unwrap(),
            Some(U256::from_u64(704))
        );
        assert_eq!(
            s1.snapshot().storage(contract, slot(4)).unwrap(),
            Some(U256::from_u64(104))
        );
        let proof = s4
            .snapshot()
            .get_proof_v6(contract, &[slot(1), slot(2), slot(4)])
            .unwrap();
        let s4_contract = s4.snapshot().account(contract).unwrap().unwrap();
        assert_eq!(
            verify_mpt_proof(
                s4.state_root(),
                &NibblePath::from_account(contract),
                &proof.account_proof,
            )
            .unwrap(),
            Some(s4_contract.encode_rlp())
        );

        // Canonical DB must remain untouched, and a canonical commit + checkpoint must pass full
        // Format v6 verification while earlier branch handles remain readable!
        assert_eq!(db.head_block(), head);
        let canon = db.commit_flat_v2(u1).unwrap().visible.block;
        assert_eq!(canon.state_root, s1.state_root());
        db.checkpoint_through(canon.hash).unwrap();
        assert_eq!(db.verify_inline_merkle_v2().unwrap(), canon.state_root);
        assert_eq!(
            s2.snapshot().storage(contract, slot(0)).unwrap(),
            Some(U256::from_u64(100))
        );
    }
}

#[test]
fn legacy_database_rejects_branch_setup() {
    let db = Database::create(
        Arc::new(FaultInjectingMemoryStore::new()),
        config(),
        genesis(),
        None,
    )
    .unwrap();
    assert!(matches!(
        db.begin_branch(At::Head, BranchLimits::default()),
        Err(DbError::Page(
            ethrexdb::PageError::UnsupportedVersion { .. }
        ))
    ));
}

#[test]
fn state_branch_cursor_and_parallel_executor_match_immutable_and_canonical_bit_for_bit() {
    let empty_code_hash = keccak256(&[]);
    let db = database();
    // Seed 240 accounts across many distinct D=3 state buckets on both durable disk and an
    // unsealed ring overlay so `collect_l3_overrides` starts non-empty.
    let seed_accounts: Vec<(AccountHash, Option<AccountState>)> = (0u64..120)
        .map(|i| {
            let h = AccountHash(keccak256(&i.to_be_bytes()));
            (
                h,
                Some(AccountState {
                    nonce: i,
                    balance: U256::from_u64(i + 1),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: empty_code_hash,
                }),
            )
        })
        .collect();
    let b1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis(),
            block_number: 1,
            block_hash: keccak256(b"b1"),
            accounts: seed_accounts,
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap()
        .visible
        .block;
    db.checkpoint_through(b1.hash).unwrap();

    // Unsealed canonical overlay on top of durable head (exercises initial L3 collection).
    let b2_accounts: Vec<(AccountHash, Option<AccountState>)> = (120u64..200)
        .map(|i| {
            let h = AccountHash(keccak256(&i.to_be_bytes()));
            (
                h,
                Some(AccountState {
                    nonce: i,
                    balance: U256::from_u64(i * 10),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: empty_code_hash,
                }),
            )
        })
        .collect();
    let b2 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: b1,
            block_number: 2,
            block_hash: keccak256(b"b2"),
            accounts: b2_accounts,
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap()
        .visible
        .block;

    let limits = BranchLimits {
        max_depth: 16,
        max_overlay_bytes: 64 * 1024 * 1024,
    };
    let mut imm = db.begin_branch(At::Head, limits).unwrap();
    let mut seq_cursor = db
        .begin_branch(At::Head, limits)
        .unwrap()
        .into_cursor()
        .unwrap();
    let mut par_cursor = db
        .begin_branch(At::Head, limits)
        .unwrap()
        .into_cursor()
        .unwrap();
    let executor = ethrexdb::BranchExecutor::new(4, 8);

    // Build 5 sequential steps: wide 300-account fanout (Shanghai DoS style), overwrites,
    // explicit empty-account deletions (`SubtreeSummary::Empty` tombstones), storage + wipe,
    // and failed parent mismatch (must leave cursor unchanged).
    let wide_create: Vec<(AccountHash, Option<AccountState>)> = (1000u64..1300)
        .map(|i| {
            let h = AccountHash(keccak256(&i.to_be_bytes()));
            (
                h,
                Some(AccountState {
                    nonce: 0,
                    balance: U256::ZERO,
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: empty_code_hash,
                }),
            )
        })
        .collect();
    let wide_delete: Vec<(AccountHash, Option<AccountState>)> = (1000u64..1200)
        .map(|i| (AccountHash(keccak256(&i.to_be_bytes())), None))
        .collect();
    let contract_h = AccountHash(keccak256(b"cursor-contract"));
    type StorageUpdates = Vec<(AccountHash, Vec<(ethrexdb::SlotHash, Option<U256>)>)>;
    type Step = (
        Vec<(AccountHash, Option<AccountState>)>,
        StorageUpdates,
        Vec<AccountHash>,
    );
    let steps: Vec<Step> = vec![
        (wide_create, Vec::new(), Vec::new()),
        (
            vec![(
                contract_h,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(42),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: empty_code_hash,
                }),
            )],
            vec![(contract_h, vec![(slot(1), Some(U256::from_u64(99)))])],
            Vec::new(),
        ),
        (wide_delete, Vec::new(), Vec::new()),
        (
            vec![(
                contract_h,
                Some(AccountState {
                    nonce: 2,
                    balance: U256::from_u64(100),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: empty_code_hash,
                }),
            )],
            vec![(contract_h, vec![(slot(2), Some(U256::from_u64(777)))])],
            vec![contract_h],
        ),
        (
            vec![(AccountHash(keccak256(&120u64.to_be_bytes())), None)],
            Vec::new(),
            Vec::new(),
        ),
    ];

    for (idx, (accounts, storage, wiped_storages)) in steps.into_iter().enumerate() {
        let upd = FlatBlockUpdate {
            parent: imm.block(),
            block_number: 3,
            block_hash: ethrexdb::H256::ZERO,
            accounts,
            storage,
            wiped_storages,
        };
        imm = imm.apply(&upd).unwrap();
        let seq_root = seq_cursor.apply(&upd).unwrap();
        let par_root = par_cursor
            .apply_with_executor(&upd, Some(&executor))
            .unwrap();
        assert_eq!(
            seq_root,
            imm.state_root(),
            "seq cursor root mismatch at step {idx}"
        );
        assert_eq!(
            par_root,
            imm.state_root(),
            "par cursor root mismatch at step {idx}"
        );
        assert_eq!(seq_cursor.block(), imm.block());
        assert_eq!(par_cursor.block(), imm.block());
    }

    // Failed application must leave cursor state & l3_overrides completely intact.
    let bad_upd = FlatBlockUpdate {
        parent: b1,
        block_number: 3,
        block_hash: ethrexdb::H256::ZERO,
        accounts: vec![(contract_h, None)],
        storage: Vec::new(),
        wiped_storages: Vec::new(),
    };
    assert!(
        par_cursor
            .apply_with_executor(&bad_upd, Some(&executor))
            .is_err()
    );
    assert_eq!(par_cursor.state_root(), imm.state_root());
    // Follow-up valid application still matches immutable branch bit-for-bit.
    let final_upd = FlatBlockUpdate {
        parent: imm.block(),
        block_number: 3,
        block_hash: ethrexdb::H256::ZERO,
        accounts: vec![(
            AccountHash(keccak256(b"post-err")),
            Some(AccountState {
                nonce: 9,
                balance: U256::from_u64(9),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: empty_code_hash,
            }),
        )],
        storage: Vec::new(),
        wiped_storages: Vec::new(),
    };
    imm = imm.apply(&final_upd).unwrap();
    let par_after = par_cursor
        .apply_with_executor(&final_upd, Some(&executor))
        .unwrap();
    assert_eq!(par_after, imm.state_root());
    // Canonical head must remain completely untouched at b2.
    assert_eq!(db.head_block(), b2);
}
