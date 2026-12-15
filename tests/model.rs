use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use ethrexdb::diff::{encode_mpt_branch_rlp, encode_mpt_leaf_rlp};
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, EMPTY_TRIE_HASH,
    FaultInjectingMemoryStore, H256, NibblePath, NodeKey, PathUpdate, SlotHash, StateDiff, U256,
    keccak256,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[derive(Clone, Default)]
struct ModelState {
    accounts: BTreeMap<AccountHash, AccountState>,
    storage: BTreeMap<(AccountHash, SlotHash), U256>,
}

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

fn acct_hash(i: u64) -> AccountHash {
    AccountHash(keccak256(&i.to_le_bytes()))
}

fn slot_hash(i: u64) -> SlotHash {
    SlotHash(keccak256(&(i.wrapping_add(0x5555_0000)).to_le_bytes()))
}

#[test]
fn differential_model_multi_block_splits_merges_rollbacks_and_checkpoints() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = block_id(0, 0, EMPTY_TRIE_HASH);
    let cfg = Config {
        cache_bytes: 128 * 1024,
        ring_capacity: 16,
        overlay_budget_bytes: 64 * 1024 * 1024,
        auto_checkpoint: false,
        ..Default::default()
    };
    let db = Database::create(store.clone(), cfg, genesis, None).unwrap();

    let mut rng = StdRng::seed_from_u64(0xdead_beef_cafe_0001);
    let mut history: Vec<(BlockId, ModelState)> = vec![(genesis, ModelState::default())];
    let mut salt = 1u64;

    let acct_pool: Vec<AccountHash> = (0..60).map(acct_hash).collect();
    let slot_pool: Vec<SlotHash> = (0..25).map(slot_hash).collect();

    for step in 0..45 {
        let (parent_id, mut next_model) = history.last().unwrap().clone();
        let new_num = parent_id.number + 1;
        salt += 1;

        let mut state_updates = Vec::new();
        let mut storage_updates: Vec<(AccountHash, Vec<PathUpdate>)> = Vec::new();
        let mut wiped_storages = Vec::new();

        // Randomly mutate accounts, slots, deletes, and wipes
        for _ in 0..12 {
            let a = acct_pool[rng.gen_range(0..acct_pool.len())];
            let op = rng.gen_range(0..10);
            if op == 0 {
                // Delete account + its storage (and discard any pre-delete staged writes in this block)
                next_model.accounts.remove(&a);
                next_model.storage.retain(|(owner, _), _| *owner != a);
                storage_updates.retain(|(owner, _)| *owner != a);
                state_updates.push(PathUpdate::FlatAccount {
                    account: a,
                    state: None,
                });
            } else {
                let st = AccountState {
                    nonce: rng.gen_range(0..1000),
                    balance: U256::from_u64(rng.gen_range(0..1_000_000)),
                    storage_root: if rng.gen_bool(0.5) {
                        H256([((step + 1) & 0xff) as u8; 32])
                    } else {
                        EMPTY_TRIE_HASH
                    },
                    code_hash: ethrexdb::EMPTY_KECCAK_HASH,
                };
                if op == 1 {
                    // Wipe owner storage (discarding pre-wipe staged writes in this block) then write post-wipe slots
                    wiped_storages.push(a);
                    next_model.storage.retain(|(owner, _), _| *owner != a);
                    storage_updates.retain(|(owner, _)| *owner != a);
                }
                next_model.accounts.insert(a, st);
                state_updates.push(PathUpdate::FlatAccount {
                    account: a,
                    state: Some(st),
                });

                let mut supds = Vec::new();
                for _ in 0..6 {
                    let s = slot_pool[rng.gen_range(0..slot_pool.len())];
                    if rng.gen_bool(0.25) {
                        // Zero value deletes slot
                        next_model.storage.remove(&(a, s));
                        supds.push(PathUpdate::FlatStorage {
                            slot: s,
                            value: Some(U256::ZERO),
                        });
                    } else {
                        let val = U256::from_u64(rng.gen_range(1..1_000_000_000));
                        next_model.storage.insert((a, s), val);
                        supds.push(PathUpdate::FlatStorage {
                            slot: s,
                            value: Some(val),
                        });
                    }
                }
                storage_updates.push((a, supds));
            }
        }

        let new_root = keccak256(&salt.to_le_bytes());
        let new_id = block_id(new_num, salt, new_root);
        let diff = StateDiff {
            parent: parent_id,
            block: new_id,
            state_updates,
            storage_updates,
            wiped_storages,
        };
        db.commit_block(diff.clone()).unwrap();
        // Idempotent retry of tip must succeed
        db.commit_block(diff).unwrap();
        history.push((new_id, next_model));

        // Periodically checkpoint, rollback, and fork!
        if step % 9 == 4 {
            let target_idx = history.len() - 2;
            db.checkpoint_through(history[target_idx].0.hash).unwrap();
            let audit = db.audit_allocator().unwrap();
            assert_eq!(
                audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
                audit.next_id - 2
            );
        } else if step % 9 == 7 && db.active_overlay_count() >= 2 {
            let depth = 2.min(db.active_overlay_count());
            // Keep a snapshot BEFORE rollback to verify MVCC isolation!
            let pre_rb_block = history.last().unwrap().0;
            let pre_rb_model = history.last().unwrap().1.clone();
            let pre_rb_snap = db.begin_read(At::BlockHash(pre_rb_block.hash)).unwrap();

            let rolled_head = db.rollback(depth).unwrap();
            for _ in 0..depth {
                history.pop();
            }
            assert_eq!(rolled_head, history.last().unwrap().0);

            // Existing snapshot of rolled-back block must STILL read its exact model!
            verify_snapshot(&pre_rb_snap, &pre_rb_model, &acct_pool, &slot_pool);
        }

        // Verify current head snapshot matches model completely (point AND batch reads!)
        let head_snap = db.begin_read(At::Head).unwrap();
        let (expected_id, expected_model) = history.last().unwrap();
        assert_eq!(head_snap.block(), *expected_id);
        verify_snapshot(&head_snap, expected_model, &acct_pool, &slot_pool);
    }

    // Final checkpoint + delete EVERY remaining account to force merge cascades & root collapse!
    let (parent_id, _) = history.last().unwrap().clone();
    let wipe_all_id = block_id(parent_id.number + 1, 99999, EMPTY_TRIE_HASH);
    let delete_all: Vec<PathUpdate> = acct_pool
        .iter()
        .map(|&a| PathUpdate::FlatAccount {
            account: a,
            state: None,
        })
        .collect();
    db.commit_block(StateDiff {
        parent: parent_id,
        block: wipe_all_id,
        state_updates: delete_all,
        storage_updates: Vec::new(),
        wiped_storages: Vec::new(),
    })
    .unwrap();
    db.checkpoint_through(wipe_all_id.hash).unwrap();

    let stats = db.tree_stats().unwrap();
    assert_eq!(stats.height, 1, "tree must collapse back to single level-0 page");
    assert_eq!(stats.total_entries, 0);
    let audit = db.audit_allocator().unwrap();
    assert_eq!(audit.live_tree_pages, 1);
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2
    );
}

fn verify_snapshot(
    snap: &ethrexdb::ReadSnapshot,
    model: &ModelState,
    acct_pool: &[AccountHash],
    slot_pool: &[SlotHash],
) {
    // Batched accounts check (including duplicates)
    let mut query_accts = acct_pool.to_vec();
    query_accts.push(acct_pool[0]);
    let batch_accts = snap.multi_get_accounts(&query_accts);
    for (a, res) in query_accts.iter().zip(batch_accts) {
        assert_eq!(res.unwrap(), model.accounts.get(a).copied());
    }

    // Batched storage check across multiple owners & misses
    let mut storage_queries = Vec::new();
    for &a in acct_pool.iter().take(20) {
        for &s in slot_pool.iter().take(10) {
            storage_queries.push((a, s));
        }
    }
    let batch_slots = snap.multi_get_storage(&storage_queries);
    for ((a, s), res) in storage_queries.iter().zip(batch_slots) {
        assert_eq!(
            res.unwrap(),
            model.storage.get(&(*a, *s)).copied(),
            "mismatch for account={a:?} slot={s:?}"
        );
    }
}

#[test]
fn wipes_recreate_equal_roots_and_obsolete_mpt_node_cleanup() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = block_id(0, 0, EMPTY_TRIE_HASH);
    let db = Database::create(
        store,
        Config {
            auto_checkpoint: false,
            ..Default::default()
        },
        genesis,
        None,
    )
    .unwrap();

    let owner = acct_hash(1);
    let slot_x = slot_hash(10);
    let slot_y = slot_hash(20);

    // Block 1: create owner with slots x=100, y=200 + storage MPT branch with 2 leaf nodes
    let leaf_x = encode_mpt_leaf_rlp(&[1, 2, 3], &[0x64]);
    let leaf_y = encode_mpt_leaf_rlp(&[4, 5, 6], &[0xc8]);
    let mut children: [Option<&[u8]>; 16] = [None; 16];
    let long_leaf_x = encode_mpt_leaf_rlp(&[1; 40], &[0x64; 20]);
    let long_leaf_y = encode_mpt_leaf_rlp(&[2; 40], &[0xc8; 20]);
    children[0] = Some(&long_leaf_x);
    children[1] = Some(&long_leaf_y);
    let branch_rlp = encode_mpt_branch_rlp(&children);
    let storage_root_b1 = keccak256(&branch_rlp);

    let acct_b1 = AccountState {
        nonce: 1,
        balance: U256::from_u64(500),
        storage_root: storage_root_b1,
        code_hash: ethrexdb::EMPTY_KECCAK_HASH,
    };
    let b1 = block_id(1, 1, keccak256(b"b1"));
    db.commit_block(StateDiff {
        parent: genesis,
        block: b1,
        state_updates: vec![PathUpdate::FlatAccount {
            account: owner,
            state: Some(acct_b1),
        }],
        storage_updates: vec![(
            owner,
            vec![
                PathUpdate::FlatStorage {
                    slot: slot_x,
                    value: Some(U256::from_u64(100)),
                },
                PathUpdate::FlatStorage {
                    slot: slot_y,
                    value: Some(U256::from_u64(200)),
                },
                PathUpdate::Node {
                    path: NibblePath::empty(),
                    value: Some(branch_rlp.clone()),
                },
                PathUpdate::Node {
                    path: NibblePath::from_nibbles(&[0]).unwrap(),
                    value: Some(long_leaf_x.clone()),
                },
                PathUpdate::Node {
                    path: NibblePath::from_nibbles(&[1]).unwrap(),
                    value: Some(long_leaf_y.clone()),
                },
            ],
        )],
        wiped_storages: vec![],
    })
    .unwrap();
    let snap_b1 = db.begin_read(At::BlockHash(b1.hash)).unwrap();
    assert_eq!(snap_b1.storage(owner, slot_x).unwrap(), Some(U256::from_u64(100)));
    assert_eq!(snap_b1.storage(owner, slot_y).unwrap(), Some(U256::from_u64(200)));
    assert_eq!(
        snap_b1
            .trie_node(&NodeKey::Storage {
                account: owner,
                path: NibblePath::from_nibbles(&[1]).unwrap(),
            })
            .unwrap(),
        Some(long_leaf_y.clone())
    );

    // Block 2: wipe owner and rewrite ONLY slot x=999 with collapsed single-leaf storage trie!
    let collapsed_root_rlp = encode_mpt_leaf_rlp(&[0; 40], &[0x99; 20]);
    let storage_root_b2 = keccak256(&collapsed_root_rlp);
    let acct_b2 = AccountState {
        nonce: 2,
        balance: U256::from_u64(500),
        storage_root: storage_root_b2,
        code_hash: ethrexdb::EMPTY_KECCAK_HASH,
    };
    let b2 = block_id(2, 2, keccak256(b"b2"));
    db.commit_block(StateDiff {
        parent: b1,
        block: b2,
        state_updates: vec![PathUpdate::FlatAccount {
            account: owner,
            state: Some(acct_b2),
        }],
        storage_updates: vec![(
            owner,
            vec![
                PathUpdate::FlatStorage {
                    slot: slot_x,
                    value: Some(U256::from_u64(999)),
                },
                PathUpdate::Node {
                    path: NibblePath::empty(),
                    value: Some(collapsed_root_rlp.clone()),
                },
            ],
        )],
        wiped_storages: vec![owner],
    })
    .unwrap();

    // Check BEFORE checkpoint (overlay barrier + post-wipe write survival)
    let snap_b2 = db.begin_read(At::Head).unwrap();
    assert_eq!(snap_b2.storage(owner, slot_x).unwrap(), Some(U256::from_u64(999)));
    assert_eq!(snap_b2.storage(owner, slot_y).unwrap(), None);
    assert_eq!(
        snap_b2
            .trie_node(&NodeKey::Storage {
                account: owner,
                path: NibblePath::from_nibbles(&[1]).unwrap(),
            })
            .unwrap(),
        None,
        "obsolete storage node path must be unreachable after wipe"
    );

    // Old snapshot MUST still read original x=100, y=200 and old branch/leaf nodes!
    assert_eq!(snap_b1.storage(owner, slot_x).unwrap(), Some(U256::from_u64(100)));
    assert_eq!(snap_b1.storage(owner, slot_y).unwrap(), Some(U256::from_u64(200)));

    // Checkpoint through b2 -> physical range deletion removes y and old nodes from disk!
    db.checkpoint_through(b2.hash).unwrap();
    let snap_b2_disk = db.begin_read(At::Head).unwrap();
    assert_eq!(snap_b2_disk.storage(owner, slot_x).unwrap(), Some(U256::from_u64(999)));
    assert_eq!(snap_b2_disk.storage(owner, slot_y).unwrap(), None);
    assert_eq!(
        snap_b2_disk
            .trie_node(&NodeKey::Storage {
                account: owner,
                path: NibblePath::from_nibbles(&[1]).unwrap(),
            })
            .unwrap(),
        None
    );

    // Block 3: empty block sharing identical state_root with b2 (distinct BlockHash!)
    let b3 = BlockId {
        number: 3,
        hash: keccak256(b"b3-empty"),
        state_root: b2.state_root,
    };
    db.commit_block(StateDiff {
        parent: b2,
        block: b3,
        state_updates: vec![],
        storage_updates: vec![],
        wiped_storages: vec![],
    })
    .unwrap();
    // At::StateRoot selects newest active occurrence (b3)
    assert_eq!(
        db.begin_read(At::StateRoot(b2.state_root)).unwrap().block(),
        b3
    );
    // At::BlockHash selects exact block (b2)
    assert_eq!(db.begin_read(At::BlockHash(b2.hash)).unwrap().block(), b2);

    // Live account with EMPTY_TRIE_HASH synthesizes [0x80] on storage-root-node lookup
    let empty_acct = acct_hash(99);
    let b4 = block_id(4, 4, keccak256(b"b4"));
    db.commit_block(StateDiff {
        parent: b3,
        block: b4,
        state_updates: vec![PathUpdate::FlatAccount {
            account: empty_acct,
            state: Some(AccountState::default()),
        }],
        storage_updates: vec![],
        wiped_storages: vec![],
    })
    .unwrap();
    let s4 = db.begin_read(At::Head).unwrap();
    assert_eq!(
        s4.trie_node(&NodeKey::Storage {
            account: empty_acct,
            path: NibblePath::empty(),
        })
        .unwrap(),
        Some(Bytes::from_static(&[0x80]))
    );
    // Missing owner has NO storage namespace
    assert_eq!(
        s4.trie_node(&NodeKey::Storage {
            account: acct_hash(999),
            path: NibblePath::empty(),
        })
        .unwrap(),
        None
    );

    // TrieDB boundary returns canonical full AccountState RLP for terminated account keys
    let mut term_key = NibblePath::from_account(empty_acct).to_nibbles();
    term_key.push(16);
    assert_eq!(
        s4.trie_db_get(&term_key).unwrap().unwrap().as_ref(),
        AccountState::default().encode_rlp().as_slice()
    );
    let _ = (leaf_x, leaf_y);
}

#[test]
fn mvcc_reader_protects_pages_across_two_root_flips_then_allows_reuse() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = block_id(0, 0, EMPTY_TRIE_HASH);
    let db = Database::create(
        store,
        Config {
            cache_bytes: 64 * 1024,
            ring_capacity: 8,
            overlay_budget_bytes: 16 * 1024 * 1024,
            auto_checkpoint: false,
            ..Default::default()
        },
        genesis,
        None,
    )
    .unwrap();

    let a = acct_hash(1);
    let s = slot_hash(1);
    let mut parent = genesis;

    // Commit & checkpoint gen 1 (value = 10)
    let b1 = block_id(1, 1, keccak256(b"g1"));
    db.commit_block(StateDiff {
        parent,
        block: b1,
        state_updates: vec![PathUpdate::FlatAccount {
            account: a,
            state: Some(AccountState {
                nonce: 1,
                ..Default::default()
            }),
        }],
        storage_updates: vec![(
            a,
            vec![PathUpdate::FlatStorage {
                slot: s,
                value: Some(U256::from_u64(10)),
            }],
        )],
        wiped_storages: vec![],
    })
    .unwrap();
    db.checkpoint_through(b1.hash).unwrap();
    parent = b1;

    // Hold MVCC reader pinned at gen 1!
    let pinned_reader = db.begin_read(At::Head).unwrap();
    assert_eq!(pinned_reader.disk_generation(), 1);
    assert_eq!(pinned_reader.storage(a, s).unwrap(), Some(U256::from_u64(10)));

    // Advance 5 more checkpoints (flipping both root slots multiple times!) while reader is pinned
    for i in 2..=6u64 {
        let b = block_id(i, i, keccak256(&i.to_le_bytes()));
        db.commit_block(StateDiff {
            parent,
            block: b,
            state_updates: vec![PathUpdate::FlatAccount {
                account: a,
                state: Some(AccountState {
                    nonce: i,
                    ..Default::default()
                }),
            }],
            storage_updates: vec![(
                a,
                vec![PathUpdate::FlatStorage {
                    slot: s,
                    value: Some(U256::from_u64(i * 10)),
                }],
            )],
            wiped_storages: vec![],
        })
        .unwrap();
        db.checkpoint_through(b.hash).unwrap();
        parent = b;
    }

    // Clear cache and re-read from pinned_reader: gen-1 pages MUST still be intact on disk!
    db.clear_cache();
    assert_eq!(pinned_reader.storage(a, s).unwrap(), Some(U256::from_u64(10)));
    assert_eq!(pinned_reader.account(a).unwrap().unwrap().nonce, 1);

    let reused_while_pinned = db.allocator_reused_pages();
    // Release pinned reader -> subsequent checkpoints can now reclaim & reuse old pages!
    drop(pinned_reader);

    for i in 7..=11u64 {
        let b = block_id(i, i, keccak256(&i.to_le_bytes()));
        db.commit_block(StateDiff {
            parent,
            block: b,
            state_updates: vec![PathUpdate::FlatAccount {
                account: a,
                state: Some(AccountState {
                    nonce: i,
                    ..Default::default()
                }),
            }],
            storage_updates: vec![(
                a,
                vec![PathUpdate::FlatStorage {
                    slot: s,
                    value: Some(U256::from_u64(i * 10)),
                }],
            )],
            wiped_storages: vec![],
        })
        .unwrap();
        db.checkpoint_through(b.hash).unwrap();
        parent = b;
    }

    assert!(
        db.allocator_reused_pages() > reused_while_pinned,
        "allocator must reclaim and reuse retired pages once old MVCC reader is dropped"
    );
    let audit = db.audit_allocator().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2
    );
}

#[test]
fn same_block_delete_recreate_and_competing_forks_same_height() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = block_id(0, 0, EMPTY_TRIE_HASH);
    let db = Database::create(
        store,
        Config {
            auto_checkpoint: false,
            ..Default::default()
        },
        genesis,
        None,
    )
    .unwrap();

    let a = acct_hash(77);
    let s1 = slot_hash(1);
    let s2 = slot_hash(2);

    // Block 1: create account with s1=10, s2=20
    let b1 = block_id(1, 1, keccak256(b"f1"));
    db.commit_block(StateDiff {
        parent: genesis,
        block: b1,
        state_updates: vec![PathUpdate::FlatAccount {
            account: a,
            state: Some(AccountState {
                nonce: 1,
                ..Default::default()
            }),
        }],
        storage_updates: vec![(
            a,
            vec![
                PathUpdate::FlatStorage {
                    slot: s1,
                    value: Some(U256::from_u64(10)),
                },
                PathUpdate::FlatStorage {
                    slot: s2,
                    value: Some(U256::from_u64(20)),
                },
            ],
        )],
        wiped_storages: vec![],
    })
    .unwrap();
    db.checkpoint_through(b1.hash).unwrap();

    // Block 2A: same-block delete + recreate of `a`, writing ONLY s1=99 (s2 must vanish!)
    let b2a = block_id(2, 10, keccak256(b"f2a"));
    db.commit_block(StateDiff {
        parent: b1,
        block: b2a,
        state_updates: vec![
            PathUpdate::FlatAccount {
                account: a,
                state: None,
            },
            PathUpdate::FlatAccount {
                account: a,
                state: Some(AccountState {
                    nonce: 0,
                    balance: U256::from_u64(5),
                    ..Default::default()
                }),
            },
        ],
        storage_updates: vec![(
            a,
            vec![PathUpdate::FlatStorage {
                slot: s1,
                value: Some(U256::from_u64(99)),
            }],
        )],
        wiped_storages: vec![],
    })
    .unwrap();

    let snap_2a = db.begin_read(At::BlockHash(b2a.hash)).unwrap();
    assert_eq!(snap_2a.storage(a, s1).unwrap(), Some(U256::from_u64(99)));
    assert_eq!(snap_2a.storage(a, s2).unwrap(), None);

    // Roll back Block 2A in O(1) and build competing fork Block 2B at the EXACT same height (2)!
    assert_eq!(db.rollback(1).unwrap(), b1);
    let b2b = block_id(2, 20, keccak256(b"f2b"));
    db.commit_block(StateDiff {
        parent: b1,
        block: b2b,
        state_updates: vec![PathUpdate::FlatAccount {
            account: a,
            state: Some(AccountState {
                nonce: 2,
                ..Default::default()
            }),
        }],
        storage_updates: vec![(
            a,
            vec![PathUpdate::FlatStorage {
                slot: s2,
                value: Some(U256::from_u64(777)),
            }],
        )],
        wiped_storages: vec![a],
    })
    .unwrap();

    let snap_2b = db.begin_read(At::Head).unwrap();
    assert_eq!(snap_2b.storage(a, s1).unwrap(), None);
    assert_eq!(snap_2b.storage(a, s2).unwrap(), Some(U256::from_u64(777)));
    // Snapshot from abandoned fork 2A must STILL see its exact state (s1=99, s2=None)!
    assert_eq!(snap_2a.storage(a, s1).unwrap(), Some(U256::from_u64(99)));
    assert_eq!(snap_2a.storage(a, s2).unwrap(), None);
}
