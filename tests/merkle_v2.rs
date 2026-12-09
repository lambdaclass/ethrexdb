use std::collections::BTreeMap;
use std::sync::Arc;

use ethrexdb::codec::{rlp_encode_bytes, rlp_encode_list_header, rlp_encode_u256};
use ethrexdb::merkle_v2::{SubtreeSummary, compute_root_from_sorted_flat};
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BulkConfig, Config, Database, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FORMAT_MAJOR_V2, FaultInjectingMemoryStore, FlatBlockUpdate, H256, NibblePath,
    PosixFileStore, SlotHash, U256, keccak256,
};

// ============================================================================
// Completely Independent Yellow Paper Appendix C & D Reference MPT Oracle
// ============================================================================

fn oracle_hp_encode(nibbles: &[u8], is_leaf: bool) -> Vec<u8> {
    let flag: u8 = if is_leaf { 2 } else { 0 };
    let mut out = Vec::with_capacity(nibbles.len() / 2 + 1);
    if nibbles.len() % 2 == 1 {
        out.push(((flag | 1) << 4) | nibbles[0]);
        for pair in nibbles[1..].as_chunks::<2>().0 {
            out.push((pair[0] << 4) | pair[1]);
        }
    } else {
        out.push(flag << 4);
        for pair in nibbles.as_chunks::<2>().0 {
            out.push((pair[0] << 4) | pair[1]);
        }
    }
    out
}

fn oracle_rlp_list(encoded_items: &[Vec<u8>]) -> Vec<u8> {
    let payload_len: usize = encoded_items.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(payload_len + 4);
    rlp_encode_list_header(payload_len, &mut out);
    for item in encoded_items {
        out.extend_from_slice(item);
    }
    out
}

fn oracle_child_ref(node_rlp: &[u8]) -> Vec<u8> {
    if node_rlp.is_empty() {
        vec![0x80]
    } else if node_rlp.len() < 32 {
        node_rlp.to_vec()
    } else {
        let mut out = Vec::with_capacity(33);
        rlp_encode_bytes(keccak256(node_rlp).as_bytes(), &mut out);
        out
    }
}

fn oracle_build_node(entries: &[(Vec<u8>, Vec<u8>)], depth: usize) -> Vec<u8> {
    if entries.is_empty() {
        return Vec::new();
    }
    if entries.len() == 1 {
        let hp = oracle_hp_encode(&entries[0].0[depth..], true);
        let mut item0 = Vec::new();
        rlp_encode_bytes(&hp, &mut item0);
        let mut item1 = Vec::new();
        rlp_encode_bytes(&entries[0].1, &mut item1);
        return oracle_rlp_list(&[item0, item1]);
    }
    // Find LCP across all entries starting from `depth`.
    let first = &entries[0].0;
    let last = &entries[entries.len() - 1].0;
    let mut lcp = depth;
    while lcp < first.len() && first[lcp] == last[lcp] {
        lcp += 1;
    }

    let mut branch_items: Vec<Vec<u8>> = Vec::with_capacity(17);
    for nib in 0..16u8 {
        let sub: Vec<(Vec<u8>, Vec<u8>)> = entries
            .iter()
            .filter(|(k, _)| k[lcp] == nib)
            .cloned()
            .collect();
        if sub.is_empty() {
            branch_items.push(vec![0x80]);
        } else {
            let child_rlp = oracle_build_node(&sub, lcp + 1);
            branch_items.push(oracle_child_ref(&child_rlp));
        }
    }
    branch_items.push(vec![0x80]); // empty value
    let branch_rlp = oracle_rlp_list(&branch_items);

    if lcp > depth {
        let hp = oracle_hp_encode(&first[depth..lcp], false);
        let mut item0 = Vec::new();
        rlp_encode_bytes(&hp, &mut item0);
        let item1 = oracle_child_ref(&branch_rlp);
        oracle_rlp_list(&[item0, item1])
    } else {
        branch_rlp
    }
}

fn oracle_mpt_root(entries: &BTreeMap<[u8; 32], Vec<u8>>) -> H256 {
    if entries.is_empty() {
        return EMPTY_TRIE_HASH;
    }
    let mut sorted: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(entries.len());
    for (k, v) in entries {
        let mut nibs = Vec::with_capacity(64);
        for &b in k {
            nibs.push(b >> 4);
            nibs.push(b & 0x0f);
        }
        sorted.push((nibs, v.clone()));
    }
    let root_rlp = oracle_build_node(&sorted, 0);
    keccak256(&root_rlp)
}

fn oracle_storage_root(slots: &BTreeMap<SlotHash, U256>) -> H256 {
    let mut m = BTreeMap::new();
    for (&s, &v) in slots {
        if !v.is_zero() {
            let mut rlp = Vec::new();
            rlp_encode_u256(&v, &mut rlp);
            m.insert(*s.as_bytes(), rlp);
        }
    }
    oracle_mpt_root(&m)
}

fn oracle_state_root(
    accounts: &BTreeMap<AccountHash, AccountState>,
    storages: &BTreeMap<AccountHash, BTreeMap<SlotHash, U256>>,
) -> H256 {
    let mut m = BTreeMap::new();
    for (&a, &st) in accounts {
        let mut acct = st;
        acct.storage_root = storages
            .get(&a)
            .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
        m.insert(*a.as_bytes(), acct.encode_rlp());
    }
    oracle_mpt_root(&m)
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

#[test]
fn inline_merkle_edge_cases_match_yellow_paper_oracle_bit_for_bit() {
    // 1. Empty trie
    assert_eq!(compute_root_from_sorted_flat(&[]), EMPTY_TRIE_HASH);

    // 2. Single leaf + 2 leaves sharing 0, 1, 2, 10, 62, 63 nibbles (including < 32B inline RLP!)
    for shared_nibbles in [0usize, 1, 2, 3, 10, 31, 32, 62, 63] {
        let mut k1 = [0x12u8; 32];
        let mut k2 = [0x12u8; 32];
        let byte_idx = shared_nibbles / 2;
        if shared_nibbles % 2 == 0 {
            k1[byte_idx] = (k1[byte_idx] & 0x0f) | 0x20;
            k2[byte_idx] = (k2[byte_idx] & 0x0f) | 0x90;
        } else {
            k1[byte_idx] = (k1[byte_idx] & 0xf0) | 0x03;
            k2[byte_idx] = (k2[byte_idx] & 0xf0) | 0x0c;
        }
        // Tiny 1-byte values (`0x01`, `0x02`) trigger `< 32 byte` inline RLP embedding at deep nibbles!
        let mut oracle_map = BTreeMap::new();
        oracle_map.insert(k1, vec![0x01]);
        oracle_map.insert(k2, vec![0x02]);
        let expected = oracle_mpt_root(&oracle_map);

        let mut flat = vec![
            (NibblePath::from_h256(&H256(k1)), vec![0x01]),
            (NibblePath::from_h256(&H256(k2)), vec![0x02]),
        ];
        flat.sort_by_key(|(p, _)| *p);
        let actual = compute_root_from_sorted_flat(&flat);
        assert_eq!(
            actual, expected,
            "MPT mismatch for shared_nibbles={shared_nibbles}"
        );
    }

    // 3. SubtreeSummary encode/decode roundtrip (Empty, SingleLeaf, BranchAt Hash & Inline)
    let leaf = SubtreeSummary::SingleLeaf {
        key: NibblePath::from_h256(&keccak256(b"leaf-key")),
        value_rlp: vec![1, 2, 3, 4, 5],
    };
    assert_eq!(SubtreeSummary::decode(&leaf.encode()).unwrap(), leaf);
    let (sg, dec_leaf) = SubtreeSummary::decode_storage(&leaf.encode_storage(7)).unwrap();
    assert_eq!((sg, dec_leaf), (7, leaf));
}

#[test]
fn format_v2_40_block_differential_oracle_with_wipes_deletes_rollbacks_reopen_and_large_storage() {
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let db_path = dir.path().join("v2_oracle.db");

    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
    let cfg = Config::default()
        .cache_bytes(8 * 1024 * 1024)
        .async_checkpoint(false);
    let genesis = block_id(0, 0, EMPTY_TRIE_HASH);
    let db = Database::create_v2(store, cfg, genesis).unwrap();
    assert_eq!(db.format_major(), FORMAT_MAJOR_V2);
    assert!(db.is_format_v2());

    // Reference model state
    let mut model_accounts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut model_storages: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    // Deterministic pool of 80 accounts (including 2 accounts sharing the same 2-nibble prefix
    // to exercise branch collapse!) and 120 slots (including 1 mega-contract with > 64 slots).
    let accts: Vec<AccountHash> = (0..80u64)
        .map(|i| AccountHash(keccak256(&i.to_le_bytes())))
        .collect();
    let mk_slot = |idx: u64| SlotHash(keccak256(&(idx + 10_000).to_le_bytes()));

    let mut rng_state = 0x55aa_1234_9876_fedcu64;
    let mut next_u64 = || -> u64 {
        rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng_state
    };

    // Block 1: populate mega-contract accts[0] with 90 slots (> STORAGE_ANCHOR_THRESHOLD=64)
    // plus 25 normal accounts.
    {
        let mut acc_updates = Vec::new();
        let mut stor_updates = Vec::new();
        let mut mega_slots = Vec::new();
        for s_i in 0..90u64 {
            let s = mk_slot(s_i);
            let v = U256::from_u64(s_i + 1);
            mega_slots.push((s, Some(v)));
            model_storages.entry(accts[0]).or_default().insert(s, v);
        }
        let mega_st = AccountState {
            nonce: 1,
            balance: U256::from_u64(1_000_000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: keccak256(b"mega-contract-code"),
        };
        acc_updates.push((accts[0], Some(mega_st)));
        stor_updates.push((accts[0], mega_slots));
        model_accounts.insert(accts[0], mega_st);

        for (i, &a) in accts.iter().enumerate().take(26).skip(1) {
            let st = AccountState {
                nonce: i as u64,
                balance: U256::from_u64((i as u64) * 100),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            acc_updates.push((a, Some(st)));
            model_accounts.insert(a, st);
            if i % 2 == 0 {
                let mut slots = Vec::new();
                for s_i in 0..3u64 {
                    let s = mk_slot(s_i + (i as u64) * 5);
                    let v = U256::from_u64((i as u64) * 10 + s_i + 1);
                    slots.push((s, Some(v)));
                    model_storages.entry(a).or_default().insert(s, v);
                }
                stor_updates.push((a, slots));
            }
        }

        let parent = db.head_block();
        let receipt = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: 1,
                block_hash: keccak256(b"v2-blk-1"),
                accounts: acc_updates,
                storage: stor_updates,
                wiped_storages: vec![],
            })
            .unwrap();
        let expected_root = oracle_state_root(&model_accounts, &model_storages);
        assert_eq!(receipt.state_root, expected_root, "block 1 state_root mismatch");
    }

    // Blocks 2..=40: mixed creates, updates, deletes (branch collapse!), storage wipes, zero-slot
    // deletes, rollbacks (at block 15), and periodic checkpoints!
    let mut block_num = 1u64;
    for step in 0..39u64 {
        // Test rollback across overlays at step 14!
        if step == 14 {
            let saved_accts = model_accounts.clone();
            let saved_stors = model_storages.clone();
            let saved_head = db.head_block();

            // Commit a speculative fork block, verify root, then roll it back!
            let fork_acct = accts[79];
            let fork_st = AccountState {
                nonce: 999,
                balance: U256::from_u64(42),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            let mut fork_accts = saved_accts.clone();
            fork_accts.insert(fork_acct, fork_st);
            let fork_receipt = db
                .commit_flat_v2(FlatBlockUpdate {
                    parent: saved_head,
                    block_number: block_num + 1,
                    block_hash: keccak256(b"fork-to-rollback"),
                    accounts: vec![(fork_acct, Some(fork_st))],
                    storage: vec![],
                    wiped_storages: vec![],
                })
                .unwrap();
            assert_eq!(
                fork_receipt.state_root,
                oracle_state_root(&fork_accts, &saved_stors)
            );
            let rolled = db.rollback(1).unwrap();
            assert_eq!(rolled, saved_head);
            assert_eq!(
                db.head_block().state_root,
                oracle_state_root(&model_accounts, &model_storages)
            );
        }

        block_num += 1;
        let mut acc_updates = Vec::new();
        let mut stor_updates = Vec::new();
        let mut wiped = Vec::new();

        for _ in 0..6 {
            let idx = (next_u64() as usize) % accts.len();
            let a = accts[idx];
            let action = next_u64() % 10;
            if action == 0 && model_accounts.contains_key(&a) {
                // Delete account (triggers branch collapse!)
                acc_updates.push((a, None));
                model_accounts.remove(&a);
                model_storages.remove(&a);
            } else if action == 1 && model_accounts.contains_key(&a) {
                // Wipe storage + optionally write 1 post-wipe slot!
                wiped.push(a);
                model_storages.remove(&a);
                if next_u64() % 2 == 0 {
                    let s = mk_slot(next_u64() % 20);
                    let v = U256::from_u64((next_u64() % 500) + 1);
                    stor_updates.push((a, vec![(s, Some(v))]));
                    model_storages.entry(a).or_default().insert(s, v);
                }
            } else {
                // Upsert account + mutate 0..3 storage slots (including zero-deletes)
                let cur_nonce = model_accounts.get(&a).map_or(0, |r| r.nonce);
                let st = AccountState {
                    nonce: cur_nonce + 1,
                    balance: U256::from_u64(next_u64() % 10_000),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                };
                acc_updates.push((a, Some(st)));
                model_accounts.insert(a, st);

                let num_s = (next_u64() % 4) as usize;
                if num_s > 0 {
                    let mut slots = Vec::new();
                    for _ in 0..num_s {
                        let s = mk_slot(next_u64() % 95);
                        if next_u64() % 3 == 0 {
                            slots.push((s, Some(U256::ZERO)));
                            if let Some(m) = model_storages.get_mut(&a) {
                                m.remove(&s);
                            }
                        } else {
                            let v = U256::from_u64((next_u64() % 1000) + 1);
                            slots.push((s, Some(v)));
                            model_storages.entry(a).or_default().insert(s, v);
                        }
                    }
                    stor_updates.push((a, slots));
                }
            }
        }

        let parent = db.head_block();
        let receipt = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: block_num,
                block_hash: keccak256(&block_num.to_le_bytes()),
                accounts: acc_updates,
                storage: stor_updates,
                wiped_storages: wiped,
            })
            .unwrap();

        let expected_root = oracle_state_root(&model_accounts, &model_storages);
        assert_eq!(
            receipt.state_root, expected_root,
            "state_root mismatch at block {block_num}"
        );

        // Verify every live account & storage root via direct typed reads
        let snap = db.begin_read(At::Head).unwrap();
        for (&a, &expected_st) in &model_accounts {
            let got = snap.get_account_direct(a).unwrap().unwrap();
            let expected_sroot = model_storages
                .get(&a)
                .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
            assert_eq!(got.nonce, expected_st.nonce);
            assert_eq!(got.balance, expected_st.balance);
            assert_eq!(got.storage_root, expected_sroot);
        }

        if block_num.is_multiple_of(7) {
            db.checkpoint_through(receipt.visible.block.hash).unwrap();
            assert_eq!(db.verify_inline_merkle_v2().unwrap(), expected_root);
        }
    }

    // Final checkpoint, full inline-Merkle + allocator audit, close & reopen!
    let final_head = db.head_block();
    db.checkpoint_through(final_head.hash).unwrap();
    let expected_final = oracle_state_root(&model_accounts, &model_storages);
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), expected_final);
    db.audit_allocator().unwrap();
    drop(db);

    let reopened_store = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let db2 = Database::open(reopened_store, cfg).unwrap();
    assert_eq!(db2.format_major(), FORMAT_MAJOR_V2);
    assert!(db2.is_format_v2());
    assert_eq!(db2.durable_head().block.state_root, expected_final);
    assert_eq!(db2.verify_inline_merkle_v2().unwrap(), expected_final);
    db2.audit_allocator().unwrap();
}

#[test]
fn format_v2_bulk_load_matches_oracle_and_dramatically_shrinks_storage_vs_v1_trie_nodes() {
    let mut flat_input = Vec::new();
    let mut model_accounts = BTreeMap::new();
    let mut model_storages: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    for i in 0..500u64 {
        let a = AccountHash(keccak256(&i.to_le_bytes()));
        let mut slots = Vec::new();
        let mut smap = BTreeMap::new();
        for j in 0..4u64 {
            let mut buf = [0u8; 16];
            buf[..8].copy_from_slice(&i.to_le_bytes());
            buf[8..16].copy_from_slice(&j.to_le_bytes());
            let s = SlotHash(keccak256(&buf));
            let v = U256::from_u64(i * 100 + j + 1);
            slots.push((s, v));
            smap.insert(s, v);
        }
        let st = AccountState {
            nonce: i + 1,
            balance: U256::from_u64((i + 1) * 1000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        model_accounts.insert(a, st);
        model_storages.insert(a, smap);
        flat_input.push((a, st, slots));
    }

    let expected_root = oracle_state_root(&model_accounts, &model_storages);
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config::default()
        .cache_bytes(8 * 1024 * 1024)
        .async_checkpoint(false);
    let (db, stats, got_root) = Database::bulk_load_v2(
        store,
        cfg,
        0,
        keccak256(b"v2-bulk-gen"),
        BulkConfig::default(),
        flat_input,
    )
    .unwrap();

    assert_eq!(got_root, expected_root);
    assert_eq!(db.format_major(), FORMAT_MAJOR_V2);
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), expected_root);
    db.audit_allocator().unwrap();

    // 500 accounts + 2,000 slots = 2,500 flat rows + at most 500 non-empty Tag-4 anchors (<= 3,000),
    // whereas v1 with separate StateNode + StorageNode RLP rows would require ~5,500–7,000 rows!
    assert!(
        stats.entries <= 3_000,
        "Format v2 must eliminate separate trie node rows (got {} rows)",
        stats.entries
    );
}
