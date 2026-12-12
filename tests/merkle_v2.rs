use std::collections::BTreeMap;
use std::sync::Arc;

use ethrexdb::codec::{rlp_encode_bytes, rlp_encode_list_header, rlp_encode_u256};
use ethrexdb::merkle_v2::{SubtreeSummary, compute_root_from_sorted_flat};
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BulkConfig, BulkError, BulkFlatAccount, Config,
    Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, FORMAT_MAJOR_V2, FaultInjectingMemoryStore,
    FlatBlockUpdate, H256, NibblePath, PosixFileStore, ProofError, SlotHash, U256, keccak256,
    verify_mpt_proof,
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
        key: ethrexdb::CompactPath::from_h256(&keccak256(b"leaf-key")),
        value_rlp: ethrexdb::merkle_v2::SmallRlp::from_slice(&[1, 2, 3, 4, 5]),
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

fn account_with_prefix_abc(idx: u32) -> AccountHash {
    let mut b = [0u8; 32];
    b[0] = 0xab;
    b[1] = 0xc0 | ((idx >> 12) as u8 & 0x0f);
    b[2] = ((idx >> 4) & 0xff) as u8;
    b[3] = ((idx & 0x0f) as u8) << 4;
    b[28..32].copy_from_slice(&idx.to_be_bytes());
    AccountHash(H256(b))
}

#[test]
fn format_v2_adaptive_split_state_buckets_and_mega_contract_incremental_updates() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("adaptive_v2.db");
    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());

    let mut model_accounts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut model_storages: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();
    let mut flat_input: Vec<BulkFlatAccount> = Vec::new();

    // 1. Create 220 accounts ALL sharing the SAME 3-nibble prefix `0xabc` (> 128 triggers
    //    adaptive Tag 4 `SplitBranchAt` at D=3 -> D=4!).
    for i in 0..220u32 {
        let a = account_with_prefix_abc(i);
        let st = AccountState {
            nonce: i as u64 + 1,
            balance: U256::from_u64((i as u64 + 1) * 500),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        model_accounts.insert(a, st);
        flat_input.push((a, st, Vec::new()));
    }

    // 2. Create a mega-contract with 260 storage slots (> 64 triggers adaptive Tag 5
    //    `SplitBranchAt` at D=0 -> D=1!).
    let mega = AccountHash(H256([0x11u8; 32]));
    let mut mega_slots_vec = Vec::new();
    let mut mega_slots_map = BTreeMap::new();
    for s_idx in 0..260u64 {
        let s = SlotHash(keccak256(&format!("mega-slot-{s_idx}").into_bytes()));
        let v = U256::from_u64(s_idx * 77 + 1);
        mega_slots_vec.push((s, v));
        mega_slots_map.insert(s, v);
    }
    let mega_st = AccountState {
        nonce: 9,
        balance: U256::from_u64(999_999),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: keccak256(b"mega-contract-code"),
    };
    model_accounts.insert(mega, mega_st);
    model_storages.insert(mega, mega_slots_map);
    flat_input.push((mega, mega_st, mega_slots_vec));

    // Sort strictly ascending by AccountHash and stream through `bulk_load_v2_streaming`!
    flat_input.sort_unstable_by_key(|(a, _, _)| *a);
    let expected_root0 = oracle_state_root(&model_accounts, &model_storages);
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false);
    let (db, _stats, got_root0) = Database::bulk_load_v2_streaming(
        store,
        cfg,
        0,
        keccak256(b"adaptive-gen"),
        BulkConfig::default(),
        flat_input.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(got_root0, expected_root0);
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), expected_root0);

    // Block 1: Mutate ONLY 1 slot on the 260-slot mega-contract + 1 account in the 220-account
    // `0xabc` bucket! Must hit adaptive `SplitBranchAt` paths and match Yellow Paper oracle!
    let target_slot = SlotHash(keccak256(b"mega-slot-42"));
    let new_slot_val = U256::from_u64(0xdead_beef);
    model_storages
        .get_mut(&mega)
        .unwrap()
        .insert(target_slot, new_slot_val);
    let target_abc = account_with_prefix_abc(77);
    model_accounts.get_mut(&target_abc).unwrap().nonce = 7777;

    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 1,
            block_hash: keccak256(b"adaptive-b1"),
            accounts: vec![(target_abc, Some(*model_accounts.get(&target_abc).unwrap()))],
            storage: vec![(mega, vec![(target_slot, Some(new_slot_val))])],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let exp1 = oracle_state_root(&model_accounts, &model_storages);
    assert_eq!(r1.state_root, exp1);
    assert_eq!(
        r1.updated_storage_roots[0].1,
        oracle_storage_root(model_storages.get(&mega).unwrap())
    );

    // Block 2 (uncheckpointed overlay on top of Block 1!): add 5 new slots to mega-contract
    // and delete 219 of the 220 `0xabc` accounts so the split `0xabc` bucket collapses to 1 leaf!
    let mut del_accts = Vec::new();
    for i in 1..220u32 {
        let a = account_with_prefix_abc(i);
        model_accounts.remove(&a);
        del_accts.push((a, None));
    }
    let mut extra_slots = Vec::new();
    for k in 0..5u64 {
        let s = SlotHash(keccak256(&format!("mega-new-{k}").into_bytes()));
        let v = U256::from_u64(k + 9000);
        model_storages.get_mut(&mega).unwrap().insert(s, v);
        extra_slots.push((s, Some(v)));
    }
    let r2 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: r1.visible.block,
            block_number: 2,
            block_hash: keccak256(b"adaptive-b2"),
            accounts: del_accts,
            storage: vec![(mega, extra_slots)],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let exp2 = oracle_state_root(&model_accounts, &model_storages);
    assert_eq!(r2.state_root, exp2);

    // Checkpoint Block 2, verify full inline-Merkle + allocator, then Block 3 deletes ALL 265
    // mega-contract slots down to 1 slot (collapsing `SplitBranchAt` storage root!).
    db.checkpoint_through(r2.visible.block.hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), exp2);

    let survivor_slot = SlotHash(keccak256(b"mega-slot-0"));
    let mut mega_deletes = Vec::new();
    for &s in model_storages.get(&mega).unwrap().keys() {
        if s != survivor_slot {
            mega_deletes.push((s, None));
        }
    }
    model_storages
        .get_mut(&mega)
        .unwrap()
        .retain(|&s, _| s == survivor_slot);

    let r3 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: r2.visible.block,
            block_number: 3,
            block_hash: keccak256(b"adaptive-b3"),
            accounts: Vec::new(),
            storage: vec![(mega, mega_deletes)],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let exp3 = oracle_state_root(&model_accounts, &model_storages);
    assert_eq!(r3.state_root, exp3);
    db.checkpoint_through(r3.visible.block.hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), exp3);
    db.audit_allocator().unwrap();
}

#[test]
fn format_v2_on_demand_yellow_paper_proofs_inclusion_exclusion_and_tamper_rejection() {
    // 1. Empty Format v2 trie proof.
    let empty_store = Arc::new(FaultInjectingMemoryStore::new());
    let empty_db = Database::create_v2(
        empty_store,
        Config::default().async_checkpoint(false),
        BlockId {
            number: 0,
            hash: keccak256(b"empty-proof-gen"),
            state_root: EMPTY_TRIE_HASH,
        },
    )
    .unwrap();
    let empty_snap = empty_db.begin_read(At::Head).unwrap();
    let empty_acct = AccountHash(keccak256(b"missing-empty"));
    let empty_proof = empty_snap.get_proof_v2(empty_acct, &[]).unwrap();
    assert!(empty_proof.state.is_none());
    assert!(empty_proof.account_proof.is_empty());
    assert_eq!(
        verify_mpt_proof(
            empty_snap.state_root(),
            &NibblePath::from_account(empty_acct),
            &empty_proof.account_proof,
        )
        .unwrap(),
        None
    );

    // 2. Single-account trie: inclusion + exclusion proof.
    let single_acct = AccountHash(keccak256(b"solo-acct"));
    let solo_state = AccountState {
        nonce: 7,
        balance: U256::from_u64(42),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let r1 = empty_db
        .commit_flat_v2(FlatBlockUpdate {
            parent: empty_db.head_block(),
            block_number: 1,
            block_hash: keccak256(b"solo-b1"),
            accounts: vec![(single_acct, Some(solo_state))],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let solo_snap = empty_db.begin_read(At::Head).unwrap();
    let p_inc = solo_snap.get_proof_v2(single_acct, &[]).unwrap();
    assert_eq!(
        verify_mpt_proof(
            r1.state_root,
            &NibblePath::from_account(single_acct),
            &p_inc.account_proof,
        )
        .unwrap(),
        Some(solo_state.encode_rlp())
    );
    let absent_solo = AccountHash(keccak256(b"solo-absent"));
    let p_exc = solo_snap.get_proof_v2(absent_solo, &[]).unwrap();
    assert_eq!(
        verify_mpt_proof(
            r1.state_root,
            &NibblePath::from_account(absent_solo),
            &p_exc.account_proof,
        )
        .unwrap(),
        None
    );

    // 3. Rich multi-account DB with both normal buckets & dense SplitBranchAt bucket + inline &
    //    large storage slots + uncheckpointed overlay mutations!
    let mut flat_input: Vec<BulkFlatAccount> = Vec::new();
    let mut present_accts = Vec::new();
    for i in 0..300u64 {
        let a = if i < 150 {
            account_with_prefix_abc(i as u32)
        } else {
            AccountHash(keccak256(&format!("proof-acct-{i}").into_bytes()))
        };
        let mut slots = Vec::new();
        if i % 5 == 0 {
            // Mix tiny inline RLP values (1..5) and full 32-byte values!
            for j in 0..8u64 {
                let s = SlotHash(keccak256(&format!("p-slot-{i}-{j}").into_bytes()));
                let v = if j % 2 == 0 {
                    U256::from_u64(j + 1)
                } else {
                    U256::from_be_bytes(keccak256(&format!("big-val-{i}-{j}").into_bytes()).0)
                };
                slots.push((s, v));
            }
        }
        let st = AccountState {
            nonce: i + 1,
            balance: U256::from_u64((i + 1) * 100),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        present_accts.push((a, slots.clone()));
        flat_input.push((a, st, slots));
    }

    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false);
    let (db, _, root0) = Database::bulk_load_v2(
        store,
        cfg,
        0,
        keccak256(b"proof-bulk-gen"),
        BulkConfig::default(),
        flat_input,
    )
    .unwrap();

    // Add an uncheckpointed overlay block mutating one account + one slot to verify overlay proofs!
    let mut_acct = present_accts[0].0;
    let mut_slot = present_accts[0].1[0].0;
    let new_val = U256::from_u64(0xCAFE_BABE);
    let r_ov = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 1,
            block_hash: keccak256(b"proof-ov-b1"),
            accounts: vec![(
                mut_acct,
                Some(AccountState {
                    nonce: 999,
                    balance: U256::from_u64(888_888),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: vec![(mut_acct, vec![(mut_slot, Some(new_val))])],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_ne!(r_ov.state_root, root0);

    let snap = db.begin_read(At::Head).unwrap();
    let head_root = snap.state_root();
    assert_eq!(head_root, r_ov.state_root);

    // Verify inclusion proofs for 25 accounts (covering both `0xabc` split bucket and normal buckets)
    // plus inclusion AND exclusion proofs for storage slots!
    let missing_slot = SlotHash(keccak256(b"definitely-missing-slot"));
    for (idx, (a, slots)) in present_accts.iter().step_by(12).enumerate() {
        let mut query_slots: Vec<SlotHash> = slots.iter().map(|(s, _)| *s).collect();
        query_slots.push(missing_slot);

        let proof = snap.get_proof_v2(*a, &query_slots).unwrap();
        let st = proof.state.expect("present account must have Some(state)");
        let verified_acct = verify_mpt_proof(
            head_root,
            &NibblePath::from_account(*a),
            &proof.account_proof,
        )
        .unwrap_or_else(|e| panic!("account proof failed for idx {idx}: {e}"));
        assert_eq!(verified_acct, Some(st.encode_rlp()));

        for sp in &proof.storage_proofs {
            let verified_slot = verify_mpt_proof(
                st.storage_root,
                &NibblePath::from_h256(&sp.slot.0),
                &sp.proof,
            )
            .unwrap_or_else(|e| panic!("storage proof failed for idx {idx}: {e}"));
            if sp.slot == missing_slot {
                assert_eq!(sp.value, U256::ZERO);
                assert_eq!(verified_slot, None);
            } else {
                assert_ne!(sp.value, U256::ZERO);
                let mut expected_rlp = Vec::new();
                rlp_encode_u256(&sp.value, &mut expected_rlp);
                assert_eq!(verified_slot, Some(expected_rlp));
            }
        }
    }

    // Verify cryptographic non-existence proofs for absent accounts:
    // (a) inside the densely populated `0xabc` bucket,
    // (b) in empty buckets across diverse prefixes!
    let absent_accounts = [
        account_with_prefix_abc(999_999),
        AccountHash(H256([0xffu8; 32])),
        AccountHash(H256([0x00u8; 32])),
        AccountHash(keccak256(b"never-existed-1")),
        AccountHash(keccak256(b"never-existed-2")),
    ];
    for absent in absent_accounts {
        let proof = snap.get_proof_v2(absent, &[missing_slot]).unwrap();
        assert!(proof.state.is_none());
        let verified = verify_mpt_proof(
            head_root,
            &NibblePath::from_account(absent),
            &proof.account_proof,
        )
        .unwrap();
        assert_eq!(verified, None);
        assert!(proof.storage_proofs[0].proof.is_empty());
    }

    // Tamper detection: flipping 1 bit in the root proof node MUST return `ProofError::HashMismatch`!
    let mut tampered = snap.get_proof_v2(mut_acct, &[]).unwrap().account_proof;
    assert!(!tampered.is_empty());
    let last_byte = tampered[0].len() - 1;
    tampered[0][last_byte] ^= 0x01;
    let err = verify_mpt_proof(head_root, &NibblePath::from_account(mut_acct), &tampered)
        .expect_err("tampered proof must be rejected");
    assert!(matches!(err, ProofError::HashMismatch { step: 0, .. }));
}

#[test]
fn format_v2_background_auto_compaction_reclaims_deleted_pages() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("auto_compact_v2.db");
    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());

    let mut flat_input = Vec::new();
    let mut model_accounts = BTreeMap::new();
    let mut model_storages: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();
    let mut all_accts = Vec::new();
    for i in 0..800u64 {
        let a = AccountHash(keccak256(&format!("compact-acct-{i}").into_bytes()));
        let mut slots = Vec::new();
        let mut smap = BTreeMap::new();
        for j in 0..4u64 {
            let s = SlotHash(keccak256(&format!("compact-slot-{i}-{j}").into_bytes()));
            let v = U256::from_u64(i * 10 + j + 1);
            slots.push((s, v));
            smap.insert(s, v);
        }
        let st = AccountState {
            nonce: i + 1,
            balance: U256::from_u64((i + 1) * 10),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        all_accts.push(a);
        model_accounts.insert(a, st);
        model_storages.insert(a, smap);
        flat_input.push((a, st, slots));
    }

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(0);
    let (db, _, _) = Database::bulk_load_v2(
        store,
        cfg,
        0,
        keccak256(b"auto-compact-gen"),
        BulkConfig::default(),
        flat_input,
    )
    .unwrap();

    // Enable automatic background compaction whenever fill factor drops below 70%.
    db.set_auto_compact_policy(Some(70), 512);

    // Delete 85% of accounts to fragment leaf pages, then commit & checkpoint!
    let mut deletes = Vec::new();
    for &a in &all_accts[..680] {
        model_accounts.remove(&a);
        model_storages.remove(&a);
        deletes.push((a, None));
    }
    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 1,
            block_hash: keccak256(b"auto-compact-b1"),
            accounts: deletes,
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(r1.visible.block.hash).unwrap();

    // Wait up to 3s for the background worker's idle auto-compaction pass to complete.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while db.total_checkpoints() < 2 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    let stats_after = db.tree_stats().unwrap();
    assert!(
        stats_after.avg_fill_factor >= 0.55,
        "auto-compaction must keep post-deletion fill factor healthy (got {:.2}%)",
        stats_after.avg_fill_factor * 100.0
    );
    let exp_root = oracle_state_root(&model_accounts, &model_storages);
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), exp_root);
    db.audit_allocator().unwrap();
    db.shutdown().unwrap();
}

#[test]
fn format_v2_concurrent_16_thread_readers_proofs_and_async_writer_stress() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("concurrent_v2.db");
    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());

    let mut flat_input = Vec::new();
    let mut accts = Vec::new();
    for i in 0..200u64 {
        let a = AccountHash(keccak256(&format!("conc-v2-acct-{i}").into_bytes()));
        let s = SlotHash(keccak256(&format!("conc-v2-slot-{i}").into_bytes()));
        let st = AccountState {
            nonce: 1,
            balance: U256::from_u64(1000 + i),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        accts.push((a, s));
        flat_input.push((a, st, vec![(s, U256::from_u64(i + 1))]));
    }

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(2)
        .max_pending_sealed(8);
    let (db, _, _) = Database::bulk_load_v2(
        store,
        cfg,
        0,
        keccak256(b"conc-v2-gen"),
        BulkConfig::default(),
        flat_input,
    )
    .unwrap();
    let db = Arc::new(db);
    let accts = Arc::new(accts);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));

    std::thread::scope(|scope| {
        let mut readers = Vec::new();
        for tid in 0..16usize {
            let db_r = Arc::clone(&db);
            let accts_r = Arc::clone(&accts);
            let stop_r = Arc::clone(&stop);
            readers.push(scope.spawn(move || {
                let mut ops = 0u64;
                while !stop_r.load(std::sync::atomic::Ordering::Relaxed) || ops < 10 {
                    let snap = db_r.begin_read(At::Head).unwrap();
                    let (a, s) = accts_r[(tid * 13 + ops as usize) % accts_r.len()];
                    let st = snap.get_account_direct(a).unwrap().expect("acct exists");
                    let val = snap.get_storage_direct(a, s).unwrap().expect("slot exists");
                    assert_ne!(val, [0u8; 32]);
                    if ops.is_multiple_of(5) {
                        let proof = snap.get_proof_v2(a, &[s]).unwrap();
                        let verified = verify_mpt_proof(
                            snap.state_root(),
                            &NibblePath::from_account(a),
                            &proof.account_proof,
                        )
                        .unwrap();
                        assert_eq!(verified, Some(st.encode_rlp()));
                    }
                    ops += 1;
                }
            }));
        }

        for b in 1..=25u64 {
            let mut acct_muts = Vec::new();
            let mut slot_muts = Vec::new();
            for k in 0..8usize {
                let (a, s) = accts[(b as usize * 7 + k) % accts.len()];
                acct_muts.push((
                    a,
                    Some(AccountState {
                        nonce: b + 1,
                        balance: U256::from_u64(10_000 + b * 100 + k as u64),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ));
                slot_muts.push((a, vec![(s, Some(U256::from_u64(b * 1000 + k as u64 + 1)))]));
            }
            db.commit_flat_v2(FlatBlockUpdate {
                parent: db.head_block(),
                block_number: b,
                block_hash: keccak256(&format!("conc-v2-b-{b}").into_bytes()),
                accounts: acct_muts,
                storage: slot_muts,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        }
        let head_hash = db.head_block().hash;
        db.checkpoint_through(head_hash).unwrap();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);

        for r in readers {
            r.join().unwrap();
        }
    });

    db.verify_inline_merkle_v2().unwrap();
    db.audit_allocator().unwrap();
    db.shutdown().unwrap();
}

#[test]
fn format_v2_streaming_cursor_and_parallel_storage_merkleization_on_multi_mega_contracts() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("m4_parallel_stream.db");
    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());

    let mut model_accounts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut model_storages: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();
    let mut flat_input: Vec<BulkFlatAccount> = Vec::new();

    // 4 mega-contracts (200 slots each -> SplitBranchAt Tag 5) + 400 regular contracts.
    let mut megas = Vec::new();
    for m in 0..4u64 {
        let a = AccountHash(keccak256(&format!("m4-mega-{m}").into_bytes()));
        megas.push(a);
        let mut svec = Vec::new();
        let mut smap = BTreeMap::new();
        for s_idx in 0..200u64 {
            let s = SlotHash(keccak256(&format!("m4-ms-{m}-{s_idx}").into_bytes()));
            let v = U256::from_u64(m * 10_000 + s_idx + 1);
            svec.push((s, v));
            smap.insert(s, v);
        }
        let st = AccountState {
            nonce: m + 1,
            balance: U256::from_u64(500_000 + m),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: keccak256(b"m4-mega-code"),
        };
        model_accounts.insert(a, st);
        model_storages.insert(a, smap);
        flat_input.push((a, st, svec));
    }

    let mut regulars = Vec::new();
    for i in 0..400u64 {
        let a = AccountHash(keccak256(&format!("m4-reg-{i}").into_bytes()));
        regulars.push(a);
        let mut svec = Vec::new();
        let mut smap = BTreeMap::new();
        for j in 0..5u64 {
            let s = SlotHash(keccak256(&format!("m4-rs-{i}-{j}").into_bytes()));
            let v = U256::from_u64(i * 10 + j + 1);
            svec.push((s, v));
            smap.insert(s, v);
        }
        let st = AccountState {
            nonce: i + 1,
            balance: U256::from_u64(i * 100 + 7),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        model_accounts.insert(a, st);
        model_storages.insert(a, smap);
        flat_input.push((a, st, svec));
    }

    flat_input.sort_unstable_by_key(|(a, _, _)| *a);
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false);
    let (db, bstats, root0) = Database::bulk_load_v2_streaming(
        store,
        cfg,
        0,
        keccak256(b"m4-gen"),
        BulkConfig::default(),
        flat_input.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(root0, oracle_state_root(&model_accounts, &model_storages));

    // Drop cache so block-wide `prefetch_ranges` + parallel storage merkleization runs cold!
    db.clear_cache();

    // Mutate ALL 4 mega-contracts + 32 regular contracts in ONE block (triggers parallel storage
    // merkleization, batched sibling Tag 5 anchor loads, and zero-BTreeMap sorted merges!).
    let mut storage_deltas = Vec::new();
    for (m, &a) in megas.iter().enumerate() {
        let s_upd = SlotHash(keccak256(&format!("m4-ms-{m}-42").into_bytes()));
        let s_del = SlotHash(keccak256(&format!("m4-ms-{m}-7").into_bytes()));
        let s_new = SlotHash(keccak256(&format!("m4-ms-new-{m}").into_bytes()));
        let v_upd = U256::from_u64(0xbeef + m as u64);
        let v_new = U256::from_u64(0xcafe + m as u64);
        let smap = model_storages.get_mut(&a).unwrap();
        smap.insert(s_upd, v_upd);
        smap.remove(&s_del);
        smap.insert(s_new, v_new);
        storage_deltas.push((a, vec![(s_upd, Some(v_upd)), (s_del, None), (s_new, Some(v_new))]));
    }
    for (idx, &a) in regulars.iter().take(32).enumerate() {
        let s = SlotHash(keccak256(&format!("m4-rs-{idx}-0").into_bytes()));
        let v = U256::from_u64(999_000 + idx as u64);
        model_storages.get_mut(&a).unwrap().insert(s, v);
        storage_deltas.push((a, vec![(s, Some(v))]));
    }

    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 1,
            block_hash: keccak256(b"m4-b1"),
            accounts: Vec::new(),
            storage: storage_deltas,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let exp1 = oracle_state_root(&model_accounts, &model_storages);
    assert_eq!(r1.state_root, exp1);
    db.checkpoint_through(r1.visible.block.hash).unwrap();

    // Verify constant-RAM streaming verifier AND streaming cursor strict key ordering!
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), exp1);
    let mut prev_key: Option<ethrexdb::DbKey> = None;
    let mut streamed_count = 0u64;
    db.visit_durable_entries_streaming(|k, _v| {
        if let Some(prev) = prev_key {
            assert!(k > prev, "streamed keys must be strictly ascending");
        }
        prev_key = Some(k);
        streamed_count += 1;
        Ok(())
    })
    .unwrap();
    assert!(streamed_count >= bstats.entries);
    db.audit_allocator().unwrap();
}

#[test]
fn format_v2_split_branch16_and_lag20_indexed_overlays_match_oracle_bit_for_bit() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("m5_split16_lag20.db");
    let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());

    let mut model_accounts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut model_storages: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();
    let mut flat_input: Vec<BulkFlatAccount> = Vec::new();

    // 1. 400 accounts in prefix `0xabc` (splits D=3 -> D=4 -> D=5 via SplitBranch16!)
    for i in 0..400u32 {
        let a = account_with_prefix_abc(i);
        let mut svec = Vec::new();
        let mut smap = BTreeMap::new();
        // First 4 accounts have 30 slots each (> 20 -> SplitBranch16 Tag 5!).
        let num_s = if i < 4 { 30 } else { 2 };
        for j in 0..num_s {
            let s = SlotHash(keccak256(&format!("s16-s-{i}-{j}").into_bytes()));
            let v = U256::from_u64((i as u64 + 1) * 100 + j + 1);
            svec.push((s, v));
            smap.insert(s, v);
        }
        let st = AccountState {
            nonce: i as u64 + 1,
            balance: U256::from_u64((i as u64 + 1) * 1000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        model_accounts.insert(a, st);
        model_storages.insert(a, smap);
        flat_input.push((a, st, svec));
    }

    flat_input.sort_unstable_by_key(|(a, _, _)| *a);
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false)
        .checkpoint_lag(32);
    let (db, _, root0) = Database::bulk_load_v2_streaming(
        store,
        cfg,
        0,
        keccak256(b"s16-gen"),
        BulkConfig::default(),
        flat_input.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(root0, oracle_state_root(&model_accounts, &model_storages));

    // Commit 20 consecutive UNCHECKPOINTED blocks (testing 20 deep indexed CommitOverlay layers
    // + SplitBranch16 updates, splits, wipes, and deletes)!
    for b in 1..=20u64 {
        let mut accts_upd = Vec::new();
        let mut slots_upd = Vec::new();
        let mut wiped = Vec::new();

        for k in 0..10u32 {
            let idx = ((b as u32) * 17 + k) % 400;
            let a = account_with_prefix_abc(idx);
            let st = model_accounts.get_mut(&a).unwrap();
            st.nonce += 1;
            st.balance = U256::from_u64(b * 10_000 + k as u64);
            accts_upd.push((a, Some(*st)));

            let s = SlotHash(keccak256(&format!("s16-s-{idx}-0").into_bytes()));
            let v = if b % 5 == 0 && k == 0 {
                model_storages.get_mut(&a).unwrap().remove(&s);
                None
            } else {
                let nv = U256::from_u64(b * 999 + k as u64 + 1);
                model_storages.get_mut(&a).unwrap().insert(s, nv);
                Some(nv)
            };
            slots_upd.push((a, vec![(s, v)]));
        }

        // Block 10: wipe contract 0 (30-slot SplitBranch16!) and recreate with 2 slots!
        if b == 10 {
            let a0 = account_with_prefix_abc(0);
            wiped.push(a0);
            let smap = model_storages.get_mut(&a0).unwrap();
            smap.clear();
            let s_new = SlotHash(keccak256(b"s16-reborn-0"));
            let v_new = U256::from_u64(0x123456);
            smap.insert(s_new, v_new);
            slots_upd.push((a0, vec![(s_new, Some(v_new))]));
        }

        let r = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: db.head_block(),
                block_number: b,
                block_hash: keccak256(&format!("s16-b-{b}").into_bytes()),
                accounts: accts_upd,
                storage: slots_upd,
                wiped_storages: wiped,
            })
            .unwrap();
        let exp = oracle_state_root(&model_accounts, &model_storages);
        assert_eq!(r.state_root, exp, "state_root mismatch at uncheckpointed block {b}");
    }

    // Verify proof across 20 uncheckpointed overlay layers!
    let snap = db.begin_read(At::Head).unwrap();
    let probe = account_with_prefix_abc(1);
    let proof = snap.get_proof_v2(probe, &[]).unwrap();
    assert_eq!(
        verify_mpt_proof(
            snap.state_root(),
            &NibblePath::from_account(probe),
            &proof.account_proof,
        )
        .unwrap(),
        Some(proof.state.unwrap().encode_rlp())
    );

    // Checkpoint all 20 blocks, verify streaming inline-Merkle, reopen, and verify again!
    let final_head = db.head_block();
    db.checkpoint_through(final_head.hash).unwrap();
    let exp_final = oracle_state_root(&model_accounts, &model_storages);
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), exp_final);
    db.audit_allocator().unwrap();
    drop(snap);
    drop(db);

    let db2 = Database::open(Arc::new(PosixFileStore::open(&db_path).unwrap()), cfg).unwrap();
    assert_eq!(db2.verify_inline_merkle_v2().unwrap(), exp_final);
    db2.audit_allocator().unwrap();
}

#[test]
fn format_v2_streaming_exec_overlap_session_matches_commit_flat_v2_bit_for_bit() {
    let mut flat_input = Vec::new();
    let mut accts = Vec::new();
    for i in 0..100u64 {
        let a = AccountHash(keccak256(&format!("sess-acct-{i}").into_bytes()));
        let mut slots = Vec::new();
        for j in 0..25u64 {
            let s = SlotHash(keccak256(&format!("sess-slot-{i}-{j}").into_bytes()));
            slots.push((s, U256::from_u64(i * 100 + j + 1)));
        }
        let st = AccountState {
            nonce: i + 1,
            balance: U256::from_u64(10_000 + i),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        accts.push((a, slots.clone()));
        flat_input.push((a, st, slots));
    }

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false);
    let (db_direct, _, r0_a) = Database::bulk_load_v2(
        Arc::new(FaultInjectingMemoryStore::new()),
        cfg,
        0,
        keccak256(b"sess-gen"),
        BulkConfig::default(),
        flat_input.clone(),
    )
    .unwrap();
    let (db_session, _, r0_b) = Database::bulk_load_v2(
        Arc::new(FaultInjectingMemoryStore::new()),
        cfg,
        0,
        keccak256(b"sess-gen"),
        BulkConfig::default(),
        flat_input,
    )
    .unwrap();
    assert_eq!(r0_a, r0_b);

    let parent = db_session.head_block();
    let bhash = keccak256(b"sess-b1");
    let mut session = db_session.begin_v2_block_session(parent, 1, bhash).unwrap();

    let mut final_accounts = Vec::new();
    let mut final_storage = Vec::new();
    let mut final_wiped = Vec::new();

    // Simulate 16 txs executing: submit speculative prefetch + storage deltas as txs finish.
    // Contract 0 gets touched by tx 0 AND modified AGAIN in the final block update (stale spec!),
    // while contracts 1..16 match their speculative deltas exactly (O(1) reuse!).
    for (idx, &(a, ref slots)) in accts.iter().enumerate().take(16) {
        let s0 = slots[0].0;
        let v0 = U256::from_u64(777_000 + idx as u64);
        session.prefetch_touched(&[a]);
        session.submit_storage_deltas(a, &[(s0, Some(v0))], idx == 5);
        if idx == 5 {
            final_wiped.push(a);
        }
        final_accounts.push((
            a,
            Some(AccountState {
                nonce: 99,
                balance: U256::from_u64(55_000 + idx as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
        if idx == 0 {
            // Later tx overwrites slot 0 on contract 0 AND deletes slot 1 -> speculative entry MUST
            // be rejected and recomputed cleanly!
            final_storage.push((
                a,
                vec![
                    (s0, Some(U256::from_u64(999_999))),
                    (slots[1].0, None),
                ],
            ));
        } else {
            final_storage.push((a, vec![(s0, Some(v0))]));
        }
    }

    let update = FlatBlockUpdate {
        parent,
        block_number: 1,
        block_hash: bhash,
        accounts: final_accounts,
        storage: final_storage,
        wiped_storages: final_wiped,
    };

    let receipt_direct = db_direct.commit_flat_v2(update.clone()).unwrap();
    let receipt_session = session.finish(update).unwrap();
    assert_eq!(receipt_session.state_root, receipt_direct.state_root);

    db_session.checkpoint_through(bhash).unwrap();
    assert_eq!(
        db_session.verify_inline_merkle_v2().unwrap(),
        receipt_direct.state_root
    );
    db_session.audit_allocator().unwrap();
}

#[test]
fn format_v2_deep_d6_mainnet_density_split_branch16_and_o1_proofs_match_oracle() {
    // Pack 550 accounts into a single `D = 4` prefix `0xabcd` (simulating 300M-account mainnet
    // density forcing recursive `SplitBranch16` through `D = 3 -> 4 -> 5 -> 6`) PLUS a 500-slot
    // mega-contract whose slots share prefix `0x12` (forcing deep `D = 0 -> 1 -> 2 -> 3 -> 4`
    // storage `SplitBranch16` splits!). Verify exact Yellow Paper roots & O(1) `get_proof_v2`
    // inclusion + non-existence proofs across every split depth!
    let mut oracle_accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut oracle_slots: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();
    let mut bulk: Vec<BulkFlatAccount> = Vec::new();

    // 550 accounts under `0xabcd..` (spanning nibbles 4..6 so D=3, D=4, D=5 ALL split to SplitBranch16!)
    let mut deep_accts = Vec::new();
    for i in 0..550u32 {
        let mut raw = [0u8; 32];
        raw[0] = 0xab;
        raw[1] = 0xcd;
        // Spread across nibbles 4, 5, 6 so `0xabcd00..` has > 20 entries forcing D=6!
        raw[2] = if i < 200 {
            0x00
        } else {
            ((i - 200) / 16) as u8
        };
        raw[3] = (i & 0xff) as u8;
        raw[31] = ((i >> 8) as u8) ^ 0x5a;
        let a = AccountHash(H256(raw));
        let st = AccountState {
            nonce: i as u64 + 1,
            balance: U256::from_u64(10_000 + i as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let mut slots = Vec::new();
        if i == 0 {
            // Mega-contract at `0xabcd00...` with 500 slots sharing prefix `0x12` (forces deep
            // recursive storage `SplitBranch16` at D=0, 1, 2, 3!)
            for s in 0..500u32 {
                let mut sraw = [0u8; 32];
                sraw[0] = 0x12;
                sraw[1] = if s < 150 { 0x34 } else { (s / 8) as u8 };
                sraw[2] = (s & 0xff) as u8;
                sraw[31] = (s >> 8) as u8;
                slots.push((SlotHash(H256(sraw)), U256::from_u64(700 + s as u64)));
            }
            slots.sort_by_key(|(s, _)| *s);
        }
        oracle_accts.insert(a, st);
        if !slots.is_empty() {
            oracle_slots.insert(a, slots.iter().copied().collect());
        }
        bulk.push((a, st, slots));
        deep_accts.push(a);
    }
    // Add one distant account in `0xef..` so upper `D = 0..2` branches are also populated.
    let far_acct = AccountHash(H256([0xef; 32]));
    let far_st = AccountState {
        nonce: 7,
        balance: U256::from_u64(42),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    oracle_accts.insert(far_acct, far_st);
    bulk.push((far_acct, far_st, Vec::new()));
    bulk.sort_by_key(|(a, _, _)| *a);

    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config {
        async_checkpoint: false,
        auto_checkpoint: false,
        ..Config::default()
    };
    let (db, _, init_root) = Database::bulk_load_v2_streaming(
        store,
        cfg,
        0,
        H256([0x01; 32]),
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(init_root, oracle_state_root(&oracle_accts, &oracle_slots));
    assert_eq!(db.head_block().state_root, init_root);

    // Mutate accounts at D=6 + mutate mega-contract slots at D=4 + delete one deep account!
    let mega = deep_accts[0];
    let mut slot_hit = [0u8; 32];
    slot_hit[0] = 0x12;
    slot_hit[1] = 0x34;
    slot_hit[2] = 5;
    let slot_hit = SlotHash(H256(slot_hit));
    let mut slot_miss = [0u8; 32];
    slot_miss[0] = 0x12;
    slot_miss[1] = 0x34;
    slot_miss[2] = 0xfe;
    let slot_miss = SlotHash(H256(slot_miss));
    let mut slot_empty_nib = [0u8; 32];
    slot_empty_nib[0] = 0x99;
    let slot_empty_nib = SlotHash(H256(slot_empty_nib));

    let upd = FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 1,
        block_hash: H256([0x11; 32]),
        accounts: vec![
            (
                deep_accts[10],
                Some(AccountState {
                    nonce: 999,
                    balance: U256::from_u64(888_888),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ),
            (deep_accts[11], None),
        ],
        storage: vec![(mega, vec![(slot_hit, Some(U256::from_u64(99_999)))])],
        wiped_storages: Vec::new(),
    };
    oracle_accts.insert(
        deep_accts[10],
        AccountState {
            nonce: 999,
            balance: U256::from_u64(888_888),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        },
    );
    oracle_accts.remove(&deep_accts[11]);
    oracle_slots.remove(&deep_accts[11]);
    oracle_slots
        .entry(mega)
        .or_default()
        .insert(slot_hit, U256::from_u64(99_999));
    let expected_root = oracle_state_root(&oracle_accts, &oracle_slots);
    let rec = db.commit_flat_v2(upd).unwrap();
    assert_eq!(rec.state_root, expected_root);
    db.checkpoint_through(H256([0x11; 32])).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), expected_root);

    // Verify O(1) recursive `SplitBranch16` proofs:
    // 1. Inclusion proof for deep D=6 mega-contract + inclusion & non-existence storage proofs!
    let snap = db.begin_read(At::Head).unwrap();
    let proof_mega = snap
        .get_proof_v2(mega, &[slot_hit, slot_miss, slot_empty_nib])
        .unwrap();
    let acct_val = verify_mpt_proof(
        rec.state_root,
        &NibblePath::from_account(mega),
        &proof_mega.account_proof,
    )
    .unwrap()
    .expect("mega account inclusion");
    assert_eq!(acct_val, proof_mega.state.unwrap().encode_rlp());
    let sroot = proof_mega.state.unwrap().storage_root;

    // slot_hit: present with updated value 99_999
    assert_eq!(proof_mega.storage_proofs[0].value, U256::from_u64(99_999));
    let verified_s0 = verify_mpt_proof(
        sroot,
        &NibblePath::from_h256(&slot_hit.0),
        &proof_mega.storage_proofs[0].proof,
    )
    .unwrap()
    .expect("slot_hit inclusion");
    let mut rlp_buf = [0u8; 33];
    assert_eq!(
        verified_s0,
        ethrexdb::codec::rlp_encode_u256_stack(&U256::from_u64(99_999), &mut rlp_buf)
    );

    // slot_miss (inside populated D=4 prefix `0x1234`): cryptographic non-existence!
    assert_eq!(proof_mega.storage_proofs[1].value, U256::ZERO);
    assert_eq!(
        verify_mpt_proof(
            sroot,
            &NibblePath::from_h256(&slot_miss.0),
            &proof_mega.storage_proofs[1].proof,
        )
        .unwrap(),
        None
    );

    // slot_empty_nib (empty top nibble `0x99`): cryptographic non-existence with ZERO page scan!
    assert_eq!(proof_mega.storage_proofs[2].value, U256::ZERO);
    assert_eq!(
        verify_mpt_proof(
            sroot,
            &NibblePath::from_h256(&slot_empty_nib.0),
            &proof_mega.storage_proofs[2].proof,
        )
        .unwrap(),
        None
    );

    // 2. Non-existence proof for deleted account `deep_accts[11]` inside deep D=6 bucket!
    let proof_del = snap.get_proof_v2(deep_accts[11], &[]).unwrap();
    assert!(proof_del.state.is_none());
    assert_eq!(
        verify_mpt_proof(
            rec.state_root,
            &NibblePath::from_account(deep_accts[11]),
            &proof_del.account_proof,
        )
        .unwrap(),
        None
    );

    // 3. Inclusion proof for updated account `deep_accts[10]` & distant `far_acct`.
    for &acct in &[deep_accts[10], far_acct] {
        let pr = snap.get_proof_v2(acct, &[]).unwrap();
        let v = verify_mpt_proof(rec.state_root, &NibblePath::from_account(acct), &pr.account_proof)
            .unwrap()
            .expect("account present");
        assert_eq!(v, pr.state.unwrap().encode_rlp());
    }
    db.audit_allocator().unwrap();
}

#[test]
fn format_v2_full_state_and_contract_exec_overlap_session_matches_oracle() {
    // Exercise EVERY V2BlockCommitSession overlap path simultaneously:
    // - `submit_account_deltas` on SplitBranch16 (full hit + partial hit + stale overwrite miss!)
    // - `submit_account_deltas` on unsplit D=3 bucket (exact hit)
    // - `submit_contract_update` (combined background storage_root + D=4 state sub-bucket hash!)
    let mut bulk: Vec<BulkFlatAccount> = Vec::new();
    let mut split_accts = Vec::new();
    for i in 0..80u32 {
        let mut raw = [0u8; 32];
        raw[0] = 0x55;
        raw[1] = 0x50 | ((i % 16) as u8);
        raw[2] = (i / 16) as u8;
        let a = AccountHash(H256(raw));
        let mut slots = Vec::new();
        if i < 4 {
            for s in 0..30u32 {
                slots.push((
                    SlotHash(keccak256(&[i as u8, s as u8, 0xaa])),
                    U256::from_u64(100 + s as u64),
                ));
            }
            slots.sort_by_key(|(s, _)| *s);
        }
        let st = AccountState {
            nonce: i as u64 + 1,
            balance: U256::from_u64(1_000 + i as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        bulk.push((a, st, slots));
        split_accts.push(a);
    }
    // Unsplit D=3 bucket `0x777..` (3 accounts <= 20)
    let mut unsplit_accts = Vec::new();
    for i in 0..3u8 {
        let mut raw = [0u8; 32];
        raw[0] = 0x77;
        raw[1] = 0x70 | i;
        let a = AccountHash(H256(raw));
        let st = AccountState {
            nonce: 1,
            balance: U256::from_u64(500 + i as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        bulk.push((a, st, Vec::new()));
        unsplit_accts.push(a);
    }
    bulk.sort_by_key(|(a, _, _)| *a);

    let cfg = Config {
        async_checkpoint: false,
        auto_checkpoint: false,
        ..Config::default()
    };
    let s1 = Arc::new(FaultInjectingMemoryStore::new());
    let s2 = Arc::new(FaultInjectingMemoryStore::new());
    let (db_direct, _, _) = Database::bulk_load_v2_streaming(
        s1,
        cfg,
        0,
        H256([0x02; 32]),
        BulkConfig::default(),
        bulk.clone().into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    let (db_session, _, _) = Database::bulk_load_v2_streaming(
        s2,
        cfg,
        0,
        H256([0x02; 32]),
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();

    let parent = db_session.head_block();
    let bhash = H256([0x44; 32]);
    let mut session = db_session.begin_v2_block_session(parent, 1, bhash).unwrap();

    // 1. Contract 0: exact `submit_contract_update` hit (storage + D=4 state sub-bucket!)
    let c0_slot = SlotHash(keccak256(&[0u8, 0u8, 0xaa]));
    let c0_state = AccountState {
        nonce: 50,
        balance: U256::from_u64(9_999),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    session.submit_contract_update(
        split_accts[0],
        Some(c0_state),
        &[(c0_slot, Some(U256::from_u64(42_424)))],
        false,
    );

    // 2. Contract 1: `submit_contract_update` with wipe, then final update changes a slot (stale
    //    rejection must recompute cleanly!).
    let c1_slot = SlotHash(keccak256(&[1u8, 0u8, 0xaa]));
    let c1_state = AccountState {
        nonce: 60,
        balance: U256::from_u64(8_888),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    session.submit_contract_update(
        split_accts[1],
        Some(c1_state),
        &[(c1_slot, Some(U256::from_u64(111)))],
        true,
    );

    // 3. EOAs in SplitBranch16 (`split_accts[10]` exact hit; `split_accts[11]` omitted from
    //    speculative submission -> partial hit on `0x555`!) + unsplit D=3 exact hit!
    let eoa10 = AccountState {
        nonce: 77,
        balance: U256::from_u64(123_456),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let eoa11 = AccountState {
        nonce: 78,
        balance: U256::from_u64(234_567),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let unsplit0 = AccountState {
        nonce: 9,
        balance: U256::from_u64(999),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    // Contract 2: storage-unchanged contract updated via `submit_account_deltas` passing
    // `EMPTY_TRIE_HASH` -> speculative helper MUST preserve parent `storage_root`!
    let c2_unchanged_storage = AccountState {
        nonce: 88,
        balance: U256::from_u64(777),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    session.submit_account_deltas(&[
        (split_accts[10], Some(eoa10)),
        (split_accts[2], Some(c2_unchanged_storage)),
        (unsplit_accts[0], Some(unsplit0)),
    ]);

    let final_update = FlatBlockUpdate {
        parent,
        block_number: 1,
        block_hash: bhash,
        accounts: vec![
            (split_accts[0], Some(c0_state)),
            (split_accts[1], Some(c1_state)),
            (split_accts[2], Some(c2_unchanged_storage)),
            (split_accts[10], Some(eoa10)),
            (split_accts[11], Some(eoa11)),
            (unsplit_accts[0], Some(unsplit0)),
        ],
        storage: vec![
            (split_accts[0], vec![(c0_slot, Some(U256::from_u64(42_424)))]),
            // Deliberately diverge from speculative `111` -> `222` on contract 1!
            (split_accts[1], vec![(c1_slot, Some(U256::from_u64(222)))]),
        ],
        wiped_storages: vec![split_accts[1]],
    };

    let rec_direct = db_direct.commit_flat_v2(final_update.clone()).unwrap();
    let rec_session = session.finish(final_update).unwrap();
    assert_eq!(rec_session.state_root, rec_direct.state_root);

    db_session.checkpoint_through(bhash).unwrap();
    assert_eq!(
        db_session.verify_inline_merkle_v2().unwrap(),
        rec_direct.state_root
    );
}

#[test]
fn overlay_read_index_and_checkpoint_row_cache_write_through_stay_exact_across_wipes_and_rollbacks()
{
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let mut cfg = Config::with_two_tier_cache(8 * 1024 * 1024, 4 * 1024 * 1024);
    cfg.async_checkpoint = false;
    cfg.auto_checkpoint = false;
    cfg.ring_capacity = 32;
    let db = Database::create_v2(
        store,
        cfg,
        BlockId {
            number: 0,
            hash: H256([0x05; 32]),
            state_root: EMPTY_TRIE_HASH,
        },
    )
    .unwrap();

    let a1 = AccountHash(keccak256(b"acct_wipe_test_1"));
    let a2 = AccountHash(keccak256(b"acct_wipe_test_2"));
    let s1 = SlotHash(keccak256(b"slot_1"));
    let s2 = SlotHash(keccak256(b"slot_2"));
    let s3 = SlotHash(keccak256(b"slot_3"));

    // Block 1: create a1(s1=10, s2=20) & a2(s1=30).
    let b1 = H256([0x11; 32]);
    let st1 = AccountState {
        nonce: 1,
        balance: U256::from_u64(100),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    db.commit_flat_v2(FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 1,
        block_hash: b1,
        accounts: vec![(a1, Some(st1)), (a2, Some(st1))],
        storage: vec![
            (a1, vec![(s1, Some(U256::from_u64(10))), (s2, Some(U256::from_u64(20)))]),
            (a2, vec![(s1, Some(U256::from_u64(30)))]),
        ],
        wiped_storages: Vec::new(),
    })
    .unwrap();

    // Blocks 2..=17: 16 more uncheckpointed overlays including wipe + post-wipe write + delete!
    let mut last_hash = b1;
    for blk in 2..=17u64 {
        let mut bh = [0u8; 32];
        bh[0] = blk as u8;
        let bhash = H256(bh);
        let mut upd = FlatBlockUpdate {
            parent: db.head_block(),
            block_number: blk,
            block_hash: bhash,
            accounts: vec![(
                a2,
                Some(AccountState {
                    nonce: blk,
                    balance: U256::from_u64(100 + blk),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: vec![(a2, vec![(s2, Some(U256::from_u64(blk * 10)))])],
            wiped_storages: Vec::new(),
        };
        if blk == 8 {
            // Wipe a1 (dropping s1=10 and s2=20) and write post-wipe s3=888!
            upd.wiped_storages.push(a1);
            upd.storage.push((a1, vec![(s3, Some(U256::from_u64(888)))]));
        }
        if blk == 17 {
            // Delete a2 on block 17 (will be rolled back!).
            upd.accounts = vec![(a2, None)];
            upd.storage.clear();
        }
        db.commit_flat_v2(upd).unwrap();
        last_hash = bhash;
    }

    // At block 17: OverlayReadIndex MUST report a1(s1=None, s2=None, s3=888) and a2=None!
    let snap17 = db.begin_read(At::Head).unwrap();
    assert_eq!(snap17.storage(a1, s1).unwrap(), None);
    assert_eq!(snap17.storage(a1, s2).unwrap(), None);
    assert_eq!(snap17.storage(a1, s3).unwrap(), Some(U256::from_u64(888)));
    assert_eq!(snap17.account(a2).unwrap(), None);
    assert_eq!(snap17.storage(a2, s1).unwrap(), None);

    // Rollback block 17 -> OverlayReadIndex MUST restore block 16 state cleanly!
    db.rollback(1).unwrap();
    let snap16 = db.begin_read(At::Head).unwrap();
    assert_eq!(snap16.account(a2).unwrap().unwrap().nonce, 16);
    assert_eq!(snap16.storage(a2, s1).unwrap(), Some(U256::from_u64(30)));
    assert_eq!(snap16.storage(a2, s2).unwrap(), Some(U256::from_u64(160)));
    assert_eq!(snap16.storage(a1, s1).unwrap(), None);
    assert_eq!(snap16.storage(a1, s3).unwrap(), Some(U256::from_u64(888)));
    let _ = last_hash;

    // Checkpoint through block 16 -> HotRowCache write-through MUST keep a1, a2, s1, s2, s3 warm
    // with ZERO disk reads!
    let b16_hash = db.head_block().hash;
    db.checkpoint_through(b16_hash).unwrap();
    db.reset_io_stats();
    let snap_post = db.begin_read(At::Head).unwrap();
    assert_eq!(snap_post.account(a2).unwrap().unwrap().nonce, 16);
    assert_eq!(snap_post.storage(a2, s1).unwrap(), Some(U256::from_u64(30)));
    assert_eq!(snap_post.storage(a2, s2).unwrap(), Some(U256::from_u64(160)));
    assert_eq!(snap_post.storage(a1, s3).unwrap(), Some(U256::from_u64(888)));
    assert_eq!(
        db.io_stats().read_calls,
        0,
        "checkpoint HotRowCache write-through must serve freshly checkpointed accounts/slots with ZERO disk reads!"
    );
    // Wiped pre-wipe slots on a1 must remain strictly None!
    assert_eq!(snap_post.storage(a1, s1).unwrap(), None);
    assert_eq!(snap_post.storage(a1, s2).unwrap(), None);
}

#[test]
fn format_v2_account_scan_skips_mega_contract_flat_storage_pages_at_branch_level() {
    // Place a 10,000-slot mega-contract (~250+ FlatStorage 4 KiB pages!) inside D=4 bucket
    // `0xabcd` alongside sibling accounts BEFORE and AFTER it. Mutating a sibling EOA in `0xabcd`
    // MUST compute the exact Yellow Paper root while reading ONLY a handful of pages (skipping
    // >95% of the mega-contract's FlatStorage pages at the BranchPage level!).
    let mut oracle_accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut oracle_slots: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();
    let mut bulk: Vec<BulkFlatAccount> = Vec::new();

    let mk_acct = |b2: u8, b3: u8| {
        let mut raw = [0u8; 32];
        raw[0] = 0xab;
        raw[1] = 0xcd;
        raw[2] = b2;
        raw[3] = b3;
        AccountHash(H256(raw))
    };

    let eoa_before = mk_acct(0x10, 0x01);
    let mega = mk_acct(0x50, 0x00);
    let eoa_after_1 = mk_acct(0x90, 0x01);
    let eoa_after_2 = mk_acct(0x90, 0x02);

    let mut mega_slots: Vec<(SlotHash, U256)> = (0..10_000u32)
        .map(|s| {
            let mut buf = [0u8; 8];
            buf[..4].copy_from_slice(&s.to_le_bytes());
            buf[4..].copy_from_slice(b"mega");
            (SlotHash(keccak256(&buf)), U256::from_u64(1000 + s as u64))
        })
        .collect();
    mega_slots.sort_by_key(|(s, _)| *s);

    for &(a, nonce) in &[
        (eoa_before, 1u64),
        (mega, 2u64),
        (eoa_after_1, 3u64),
        (eoa_after_2, 4u64),
    ] {
        let st = AccountState {
            nonce,
            balance: U256::from_u64(500 + nonce),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let slots = if a == mega {
            mega_slots.clone()
        } else {
            Vec::new()
        };
        oracle_accts.insert(a, st);
        if !slots.is_empty() {
            oracle_slots.insert(a, slots.iter().copied().collect());
        }
        bulk.push((a, st, slots));
    }
    bulk.sort_by_key(|(a, _, _)| *a);

    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config {
        async_checkpoint: false,
        auto_checkpoint: false,
        ..Config::default()
    };
    let (db, stats, init_root) = Database::bulk_load_v2_streaming(
        store,
        cfg,
        0,
        H256([0x71; 32]),
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(init_root, oracle_state_root(&oracle_accts, &oracle_slots));
    assert!(
        stats.leaf_pages > 150,
        "expected mega-contract to span >150 FlatStorage leaf pages, got {}",
        stats.leaf_pages
    );

    // Clear all caches so every single page read is counted!
    db.clear_cache();
    db.reset_io_stats();

    // Mutate `eoa_after_2` in the exact same bucket as the 10,000-slot mega-contract!
    let new_st = AccountState {
        nonce: 99,
        balance: U256::from_u64(123_456),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let upd = FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 1,
        block_hash: H256([0x72; 32]),
        accounts: vec![(eoa_after_2, Some(new_st))],
        storage: Vec::new(),
        wiped_storages: Vec::new(),
    };
    oracle_accts.insert(eoa_after_2, new_st);
    let rec = db.commit_flat_v2(upd).unwrap();
    let pages_read = db.io_stats().read_pages_completed;

    assert_eq!(rec.state_root, oracle_state_root(&oracle_accts, &oracle_slots));
    assert!(
        pages_read < 25,
        "BranchPage FlatStorage pruning must skip >150 mega-contract storage pages! read {pages_read} pages out of {} leaves",
        stats.leaf_pages
    );

    db.checkpoint_through(H256([0x72; 32])).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        oracle_state_root(&oracle_accts, &oracle_slots)
    );
}

#[test]
fn format_v2_parallel_flat_d1_mega_contract_split_and_superseding_session_match_oracle() {
    // Exercise flat deadlock-free D=1 mega-contract SplitChild fanout (4 contracts < 8, including
    // a 500-slot mega-contract mutated across all 16 D=1 nibbles!), parallel ReadySplit16 combines
    // across 35 dirty D=3 buckets, and rapid atomic job superseding in V2BlockCommitSession!
    let mut bulk: Vec<BulkFlatAccount> = Vec::new();
    let mut contracts: Vec<(AccountHash, Vec<SlotHash>)> = Vec::new();
    let mut eoas: Vec<AccountHash> = Vec::new();

    // 4 contracts with 40..500 slots each -> all SplitBranch16 at D=0!
    for c in 0..4u32 {
        let a = AccountHash(keccak256(&[0xc0, c as u8, 0x11]));
        let n_slots = if c == 0 { 400 } else { 50 };
        let mut slots: Vec<(SlotHash, U256)> = (0..n_slots)
            .map(|s| {
                let mut raw = keccak256(&[c as u8, (s & 0xff) as u8, ((s >> 8) & 0xff) as u8]).0;
                raw[0] = ((s % 16) as u8) << 4 | ((s / 16) as u8 & 0x0f);
                (SlotHash(H256(raw)), U256::from_u64(500 + s as u64))
            })
            .collect();
        slots.sort_by_key(|(s, _)| *s);
        slots.dedup_by_key(|(s, _)| *s);
        let slot_keys: Vec<SlotHash> = slots.iter().map(|&(s, _)| s).collect();
        bulk.push((
            a,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(10_000 + c as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
        contracts.push((a, slot_keys));
    }

    // 35 split D=3 buckets (25 accounts each = 875 accounts) to exercise parallel ReadySplit16!
    for b in 0..35u16 {
        for j in 0..25u8 {
            let mut raw = [0u8; 32];
            raw[0] = ((b >> 4) & 0xff) as u8;
            raw[1] = (((b & 0x0f) << 4) as u8) | (j % 16);
            raw[2] = j / 16;
            raw[31] = 0x99;
            let a = AccountHash(H256(raw));
            bulk.push((
                a,
                AccountState {
                    nonce: 1,
                    balance: U256::from_u64(100 + j as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
                Vec::new(),
            ));
            if j == 0 {
                eoas.push(a);
            }
        }
    }
    bulk.sort_by_key(|(a, _, _)| *a);
    bulk.dedup_by_key(|(a, _, _)| *a);

    let cfg = Config {
        async_checkpoint: false,
        auto_checkpoint: false,
        ..Config::default()
    };
    let (db_direct, _, _) = Database::bulk_load_v2_streaming(
        Arc::new(FaultInjectingMemoryStore::new()),
        cfg,
        0,
        H256([0x81; 32]),
        BulkConfig::default(),
        bulk.clone().into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    let (db_session, _, _) = Database::bulk_load_v2_streaming(
        Arc::new(FaultInjectingMemoryStore::new()),
        cfg,
        0,
        H256([0x81; 32]),
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();

    let parent = db_session.head_block();
    let bhash = H256([0x82; 32]);
    let mut session = db_session.begin_v2_block_session(parent, 1, bhash).unwrap();

    // Rapid repeated submissions on the SAME EOAs & contracts to exercise atomic superseding!
    let mut final_accts = Vec::new();
    for (idx, &eoa) in eoas.iter().enumerate() {
        for rev in 0..3u64 {
            let st = AccountState {
                nonce: 10 + rev,
                balance: U256::from_u64(5000 + idx as u64 + rev),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            session.submit_account_deltas(&[(eoa, Some(st))]);
            if rev == 2 {
                final_accts.push((eoa, Some(st)));
            }
        }
    }

    // Mutate all 4 contracts across >= 12 D=1 nibbles; deliberately miss contract 0 & 1 from
    // session so finish() executes flat parallel SplitChild fanout on V2WorkerPool!
    let mut final_storage = Vec::new();
    for (ci, (acct, slots)) in contracts.iter().enumerate() {
        let st = AccountState {
            nonce: 50 + ci as u64,
            balance: U256::from_u64(80_000 + ci as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        final_accts.push((*acct, Some(st)));
        let mut muts = Vec::new();
        for (si, &sl) in slots.iter().step_by(3).take(24).enumerate() {
            let val = if si % 7 == 0 {
                None // delete
            } else {
                Some(U256::from_u64(77_000 + ci as u64 * 1000 + si as u64))
            };
            muts.push((sl, val));
        }
        if ci >= 2 {
            session.submit_contract_update(*acct, Some(st), &muts, false);
        }
        final_storage.push((*acct, muts));
    }

    let update = FlatBlockUpdate {
        parent,
        block_number: 1,
        block_hash: bhash,
        accounts: final_accts,
        storage: final_storage,
        wiped_storages: Vec::new(),
    };

    let rec_direct = db_direct.commit_flat_v2(update.clone()).unwrap();
    let rec_session = session.finish(update).unwrap();
    assert_eq!(rec_session.state_root, rec_direct.state_root);

    db_session.checkpoint_through(bhash).unwrap();
    assert_eq!(
        db_session.verify_inline_merkle_v2().unwrap(),
        rec_direct.state_root
    );
}

#[test]
fn spawned_v2_session_actor_abort_back_to_back_and_clean_shutdown_stay_exact() {
    // Verify `V2SessionActor` + `CheckpointActor` (`spawned-concurrency::threads`) lifecycle:
    // 1. Dropping an aborted session cleanly discards stale session_id messages via `SessionAbort`.
    // 2. Rapid back-to-back sessions + async `CheckpointActor` + `auto_compact` match oracle
    //    bit-for-bit.
    // 3. Explicit `shutdown()` stops both `spawned` actors cleanly and subsequent
    //    `begin_v2_block_session` returns `DbError::Shutdown`.
    let mut oracle_accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut oracle_slots: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config {
        async_checkpoint: true,
        auto_checkpoint: true,
        checkpoint_lag: Some(2),
        ..Config::default()
    };
    let db = Database::create_v2(
        store,
        cfg,
        BlockId {
            number: 0,
            hash: H256([0xaa; 32]),
            state_root: EMPTY_TRIE_HASH,
        },
    )
    .unwrap();
    db.set_auto_compact_policy(Some(60), 8);

    // 1. Aborted session: submit bogus mutations, then drop WITHOUT calling finish().
    let bogus_acct = AccountHash(keccak256(b"aborted_session_acct"));
    let bogus_slot = SlotHash(keccak256(b"aborted_session_slot"));
    {
        let mut aborted = db
            .begin_v2_block_session(db.head_block(), 1, H256([0xff; 32]))
            .unwrap();
        aborted.prefetch_touched(&[bogus_acct]);
        aborted.submit_contract_update(
            bogus_acct,
            Some(AccountState {
                nonce: 999,
                balance: U256::from_u64(999_999),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
            &[(bogus_slot, Some(U256::from_u64(777)))],
            false,
        );
        // Drop without finish() -> sends SessionAbort!
    }

    // 2. 6 rapid back-to-back sessions with async CheckpointActor active.
    for blk in 1..=6u64 {
        let parent = db.head_block();
        let bhash = keccak256(&[0xbb, blk as u8]);
        let mut sess = db.begin_v2_block_session(parent, blk, bhash).unwrap();

        let mut upd_accts = Vec::new();
        let mut upd_stor = Vec::new();
        for i in 0..20u8 {
            let a = AccountHash(keccak256(&[blk as u8, i, 0x33]));
            let s = SlotHash(keccak256(&[blk as u8, i, 0x44]));
            let st = AccountState {
                nonce: blk + i as u64,
                balance: U256::from_u64(1000 * blk + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            if i % 3 == 0 {
                let v = U256::from_u64(500 + blk * 10 + i as u64);
                sess.submit_contract_update(a, Some(st), &[(s, Some(v))], false);
                upd_stor.push((a, vec![(s, Some(v))]));
                oracle_slots.entry(a).or_default().insert(s, v);
            } else {
                sess.submit_account_deltas(&[(a, Some(st))]);
            }
            upd_accts.push((a, Some(st)));
            oracle_accts.insert(a, st);
        }

        let rec = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bhash,
                accounts: upd_accts,
                storage: upd_stor,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(
            rec.state_root,
            oracle_state_root(&oracle_accts, &oracle_slots)
        );
    }

    let head = db.head_block();
    db.checkpoint_through(head.hash).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        oracle_state_root(&oracle_accts, &oracle_slots)
    );
    db.audit_allocator().unwrap();

    // 3. Explicit shutdown stops both `CheckpointActor` and `V2SessionActor` cleanly!
    db.shutdown().unwrap();
    let post_shutdown = db.begin_v2_block_session(head, 7, H256([0x77; 32]));
    assert!(matches!(post_shutdown, Err(ethrexdb::DbError::Shutdown)));
}

#[test]
fn milestone8_incremental_d1_storage_precombined_l3_and_2slot_checkpoint_cache_match_oracle() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = block_id(0, 880, EMPTY_TRIE_HASH);
    let db = Database::create_v2(
        store,
        Config {
            cache_bytes: 2 * 1024 * 1024,
            row_cache_bytes: 512 * 1024,
            ring_capacity: 16,
            auto_checkpoint: true,
            async_checkpoint: true,
            checkpoint_lag: Some(2),
            ..Config::default()
        },
        genesis,
    )
    .unwrap();

    let mut oracle_accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut oracle_slots: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    // Seed 32 dense-prefix accounts (forcing D=3 SplitBranch16) + 2 split mega-contracts (64 slots each).
    let mut dense_accts = Vec::new();
    for i in 0..32u8 {
        let mut h = [0u8; 32];
        h[0] = 0x77;
        h[1] = 0x80 | (i & 0x0f);
        h[2] = i;
        dense_accts.push(AccountHash(H256(h)));
    }
    let mega_a = AccountHash(keccak256(b"m8-mega-a"));
    let mega_b = AccountHash(keccak256(b"m8-mega-b"));
    let slots: Vec<SlotHash> = (0..64u64)
        .map(|i| {
            let mut h = [0u8; 32];
            h[0] = ((i % 16) as u8) << 4;
            h[1] = (i / 16) as u8;
            h[31] = i as u8;
            SlotHash(H256(h))
        })
        .collect();

    let mut init_accts = Vec::new();
    for (idx, &a) in dense_accts.iter().enumerate() {
        let st = AccountState {
            nonce: 1,
            balance: U256::from_u64(10_000 + idx as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        init_accts.push((a, Some(st)));
        oracle_accts.insert(a, st);
    }
    let mut init_stor = Vec::new();
    for (m_idx, &m) in [mega_a, mega_b].iter().enumerate() {
        let st = AccountState {
            nonce: 1,
            balance: U256::from_u64(999_000 + m_idx as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        init_accts.push((m, Some(st)));
        oracle_accts.insert(m, st);
        let mut m_slots = Vec::new();
        for (s_i, &s) in slots.iter().enumerate() {
            let v = U256::from_u64((m_idx as u64 + 1) * 1000 + s_i as u64 + 1);
            m_slots.push((s, Some(v)));
            oracle_slots.entry(m).or_default().insert(s, v);
        }
        init_stor.push((m, m_slots));
    }

    let b1_hash = keccak256(b"m8-b1");
    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: b1_hash,
            accounts: init_accts,
            storage: init_stor,
            wiped_storages: vec![],
        })
        .unwrap();
    assert_eq!(r1.state_root, oracle_state_root(&oracle_accts, &oracle_slots));
    db.checkpoint_through(b1_hash).unwrap();

    // Run 12 blocks across multiple concurrent async checkpoints where:
    // - `mega_a` receives speculative deltas on nibbles 0..14 during `exec`, PLUS a late unsubmitted
    //   tx on nibble 15 only in `finish()` (proving per-D=1 incremental storage_children reuse!).
    // - `dense_accts` test both full precombined_l3 hits AND partial-hit D=4 fallback!
    for blk in 2..=13u64 {
        let parent = db.head_block();
        let bhash = keccak256(&format!("m8-blk-{blk}").into_bytes());
        let mut sess = db.begin_v2_block_session(parent, blk, bhash).unwrap();
        sess.prefetch_touched_owned(vec![mega_a, mega_b, dense_accts[0], dense_accts[5]]);

        let mut upd_accts = Vec::new();
        let mut upd_stor = Vec::new();

        // Submit 8 D=1 nibbles of `mega_a` speculatively during `exec` in 2 waves, then add a
        // 9th late nibble ONLY in `finish()` so whole-contract misses while 8/9 nibbles HIT!
        let mut mega_a_all = Vec::new();
        let wave1: Vec<(SlotHash, Option<U256>)> = (0..4usize)
            .map(|n| (slots[n], Some(U256::from_u64(blk * 100 + n as u64 + 1))))
            .collect();
        sess.submit_storage_deltas_owned(mega_a, wave1.clone(), false);
        mega_a_all.extend(wave1);

        let wave2: Vec<(SlotHash, Option<U256>)> = (4..8usize)
            .map(|n| (slots[n], Some(U256::from_u64(blk * 200 + n as u64 + 1))))
            .collect();
        let mega_a_st = AccountState {
            nonce: blk,
            balance: U256::from_u64(1_000_000 + blk),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        sess.submit_contract_update_owned(mega_a, Some(mega_a_st), wave2.clone(), false);
        mega_a_all.extend(wave2);

        // Late unsubmitted slot in nibble 15 (only in `finish()`)!
        let late_slot = slots[15];
        let late_val = U256::from_u64(blk * 777 + 15);
        mega_a_all.push((late_slot, Some(late_val)));
        for &(s, v_opt) in &mega_a_all {
            if let Some(v) = v_opt {
                oracle_slots.entry(mega_a).or_default().insert(s, v);
            }
        }
        oracle_accts.insert(mega_a, mega_a_st);
        upd_accts.push((mega_a, Some(mega_a_st)));
        upd_stor.push((mega_a, mega_a_all));

        // Submit dense-prefix accounts via owned zero-copy API (precombined_l3 hit!).
        let mut owned_deltas = Vec::new();
        for idx in [0usize, 3, 7, 11] {
            let a = dense_accts[(idx + blk as usize) % dense_accts.len()];
            let st = AccountState {
                nonce: blk + 10,
                balance: U256::from_u64(50_000 + blk * 33 + idx as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            owned_deltas.push((a, Some(st)));
            upd_accts.push((a, Some(st)));
            oracle_accts.insert(a, st);
        }
        sess.submit_account_deltas_owned(owned_deltas);

        // Let background workers finish some speculative work before `finish()`.
        std::thread::sleep(std::time::Duration::from_millis(1));

        let rec = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bhash,
                accounts: upd_accts,
                storage: upd_stor,
                wiped_storages: vec![],
            })
            .unwrap();
        assert_eq!(
            rec.state_root,
            oracle_state_root(&oracle_accts, &oracle_slots),
            "M8 state_root mismatch at block #{blk}"
        );
    }

    let head = db.head_block();
    db.checkpoint_through(head.hash).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        oracle_state_root(&oracle_accts, &oracle_slots)
    );
    let audit = db.audit_allocator().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2
    );
    db.shutdown().unwrap();
}

#[test]
fn format_v2_deep_split_mega_contract_prefetch_avoids_d2_flood() {
    // Regression test for 500 GB mainnet mega-contracts (USDT/USDC/WETH with 10M-180M slots):
    // pack 6,000 storage slots (>140 4 KiB leaf pages) under the SAME `D = 2` prefix `0xab`
    // (splitting down to `D = 4..5`). Mutating 1 slot under `0xab` MUST compute the exact
    // Yellow Paper `state_root` while reading O(1) pages (< 35) instead of prefetching the
    // entire `D = 2` subtree (> 140 pages)!
    let acct = AccountHash(H256([0x42; 32]));
    let mut slots: Vec<(SlotHash, U256)> = (0..8_000u32)
        .map(|i| {
            let mut raw = keccak256(&i.to_le_bytes()).0;
            raw[0] = 0xab; // Force all 6,000 slots into the exact same D=2 prefix!
            (SlotHash(H256(raw)), U256::from_u64(10_000 + i as u64))
        })
        .collect();
    slots.sort_by_key(|(s, _)| *s);
    slots.dedup_by_key(|(s, _)| *s);

    let st = AccountState {
        nonce: 7,
        balance: U256::from_u64(999),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };

    let mut oracle_accts = BTreeMap::new();
    oracle_accts.insert(acct, st);
    let mut oracle_slots = BTreeMap::new();
    oracle_slots.insert(acct, slots.iter().copied().collect::<BTreeMap<_, _>>());

    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config {
        async_checkpoint: false,
        auto_checkpoint: false,
        ..Config::default()
    };
    let (db, stats, init_root) = Database::bulk_load_v2_streaming(
        store,
        cfg,
        0,
        H256([0x91; 32]),
        BulkConfig::default(),
        vec![(acct, st, slots.clone())]
            .into_iter()
            .map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(init_root, oracle_state_root(&oracle_accts, &oracle_slots));
    assert!(
        stats.leaf_pages > 120,
        "expected >120 leaves under D=2 prefix 0xab, got {}",
        stats.leaf_pages
    );

    db.clear_cache();
    db.reset_io_stats();

    let target_slot = slots[slots.len() / 2].0;
    let new_val = U256::from_u64(0xdead_beef);
    oracle_slots
        .get_mut(&acct)
        .unwrap()
        .insert(target_slot, new_val);
    let upd = FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 1,
        block_hash: H256([0x92; 32]),
        accounts: vec![(acct, Some(st))],
        storage: vec![(acct, vec![(target_slot, Some(new_val))])],
        wiped_storages: Vec::new(),
    };
    let rec = db.commit_flat_v2(upd).unwrap();
    let pages_read = db.io_stats().read_pages_completed;

    assert_eq!(rec.state_root, oracle_state_root(&oracle_accts, &oracle_slots));
    assert!(
        pages_read < 35,
        "deep-split storage prefetch must NOT flood the entire D=2 subtree! read {pages_read} pages out of {} leaves",
        stats.leaf_pages
    );

    db.checkpoint_through(H256([0x92; 32])).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        oracle_state_root(&oracle_accts, &oracle_slots)
    );
}

#[test]
fn milestone9_deep_anchor_cache_d4_d5_tag5_coherence_across_reorgs_async_ckpt_wipes_and_h5_pin() {
    use ethrexdb::S3FifoPageCache;

    // 1. Verify H=5 500 GB Mainnet branch-pinning ratio (`>= 512 MiB` scales to 75% pin cap,
    //    so BOTH `1 GiB` hybrid `1,016 MiB` configs AND `2 GiB` configs get 75% pinning, with
    //    2 GiB pinning >= 356,279 branches — with ZERO eager RAM allocation!).
    let small = S3FifoPageCache::with_options(256 * 1024 * 1024, true);
    let mid_512m = S3FifoPageCache::with_options(512 * 1024 * 1024, true);
    let hybrid_1g = S3FifoPageCache::with_options(1016 * 1024 * 1024, true);
    let large_2g = S3FifoPageCache::with_options(2 * 1024 * 1024 * 1024, true);
    let small_ratio = small.upper_pin_capacity_frames() as f64 / small.capacity_frames() as f64;
    let m512_ratio =
        mid_512m.upper_pin_capacity_frames() as f64 / mid_512m.capacity_frames() as f64;
    let g1_ratio =
        hybrid_1g.upper_pin_capacity_frames() as f64 / hybrid_1g.capacity_frames() as f64;
    assert!(
        (0.48..=0.52).contains(&small_ratio),
        "expected ~50% upper pin cap below 512 MiB, got {small_ratio:.3}"
    );
    assert!(
        (0.86..=0.89).contains(&m512_ratio),
        "expected ~87.5% upper pin cap at 512 MiB, got {m512_ratio:.3}"
    );
    assert!(
        (0.86..=0.89).contains(&g1_ratio),
        "expected ~87.5% upper pin cap at 1,016 MiB hybrid 1 GiB, got {g1_ratio:.3}"
    );
    assert!(
        hybrid_1g.upper_pin_capacity_frames() >= 210_000,
        "1 GiB hybrid cache must pin >= 210k Format v4 branches, got {}",
        hybrid_1g.upper_pin_capacity_frames()
    );
    assert!(
        large_2g.upper_pin_capacity_frames() >= 356_279,
        "2 GiB cache must pin all 356,279 H=5 mainnet branches, got {}",
        large_2g.upper_pin_capacity_frames()
    );

    // 2. Build a deep `D = 5/6` mainnet-density Format v2 DB:
    //    - 2,000 accounts packed under the SAME `D = 3` prefix `0xabc` (forces splits to D=4, D=5, D=6!)
    //    - 2 deep-split mega-contracts (`mega_a` & `mega_b`) each with 2,500 slots packed under `0xde`
    //      (forces `Tag 5` splits down to `D = 3..5`!)
    type BulkAcctRec = (AccountHash, AccountState, Vec<(SlotHash, U256)>);
    type HistEntry = (
        BlockId,
        BTreeMap<AccountHash, AccountState>,
        BTreeMap<AccountHash, BTreeMap<SlotHash, U256>>,
    );
    let mut bulk_records: Vec<BulkAcctRec> = Vec::new();
    let mut oracle_accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut oracle_slots: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    let mut dense_accts: Vec<AccountHash> = Vec::new();
    // First 60 accounts share the exact `D = 5` prefix `0xabc01` so a REAL live `D = 5`
    // `SplitBranch16` `Tag 4` anchor exists on disk (not a tombstone!).
    for i in 0..60u32 {
        let mut h = keccak256(&format!("m9-d5-hot-acct-{i}").into_bytes()).0;
        h[0] = 0xab;
        h[1] = 0xc0;
        h[2] = (h[2] & 0x0f) | 0x10; // Exact D=5 prefix `0xabc01` -> forces D=5 SplitBranch16!
        let a = AccountHash(H256(h));
        if oracle_accts.contains_key(&a) {
            continue;
        }
        let st = AccountState {
            nonce: i as u64 + 1,
            balance: U256::from_u64(20_000 + i as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_accts.insert(a, st);
        dense_accts.push(a);
        bulk_records.push((a, st, Vec::new()));
    }
    for i in 0..2_000u32 {
        let mut h = keccak256(&format!("m9-dense-acct-{i}").into_bytes()).0;
        h[0] = 0xab;
        h[1] = (h[1] & 0x0f) | 0xc0; // Shared D=3 prefix `0xabc`!
        let a = AccountHash(H256(h));
        if oracle_accts.contains_key(&a) {
            continue;
        }
        let st = AccountState {
            nonce: i as u64 + 1,
            balance: U256::from_u64(10_000 + i as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_accts.insert(a, st);
        dense_accts.push(a);
        bulk_records.push((a, st, Vec::new()));
    }

    let make_mega_slots = |tag: &str, count: u32| -> Vec<(SlotHash, U256)> {
        let mut out: Vec<(SlotHash, U256)> = (0..count)
            .map(|i| {
                let mut h = keccak256(&format!("m9-{tag}-slot-{i}").into_bytes()).0;
                h[0] = 0xde; // Shared D=2 prefix forcing D=4/5 splits!
                (SlotHash(H256(h)), U256::from_u64(100 + i as u64))
            })
            .collect();
        out.sort_by_key(|(s, _)| *s);
        out.dedup_by_key(|(s, _)| *s);
        out
    };

    let mega_a = AccountHash(H256({
        let mut h = keccak256(b"m9-mega-a").0;
        h[0] = 0xab;
        h[1] = 0xc1;
        h
    }));
    let mega_b = AccountHash(H256({
        let mut h = keccak256(b"m9-mega-b").0;
        h[0] = 0xab;
        h[1] = 0xc2;
        h
    }));
    let mega_a_slots = make_mega_slots("a", 2_500);
    let mega_b_slots = make_mega_slots("b", 2_500);
    for (acct, slots) in [(mega_a, mega_a_slots.clone()), (mega_b, mega_b_slots.clone())] {
        let st = AccountState {
            nonce: 5,
            balance: U256::from_u64(999_999),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_accts.insert(acct, st);
        oracle_slots.insert(acct, slots.iter().copied().collect());
        bulk_records.push((acct, st, slots));
    }
    bulk_records.sort_by_key(|(a, _, _)| *a);

    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config {
        cache_bytes: 256 * 1024 * 1024, // Enables full 65,536 direct `D=4` + bounded hot `D=5`/`Tag 5`!
        row_cache_bytes: 2 * 1024 * 1024,
        auto_checkpoint: true,
        async_checkpoint: true,
        checkpoint_lag: Some(2),
        ring_capacity: 16,
        ..Config::default()
    };
    let (db, _, init_root) = Database::bulk_load_v2_streaming(
        store,
        cfg,
        0,
        keccak256(b"m9-genesis"),
        BulkConfig::default(),
        bulk_records.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(init_root, oracle_state_root(&oracle_accts, &oracle_slots));

    // 3. Commit 6 blocks via `V2BlockCommitSession` (hitting D=4, D=5, Tag 5 + async checkpoints)
    //    and verify `V2DeepAnchorCache` warms up AND maintains hits across checkpoints!
    let mut history: Vec<HistEntry> =
        vec![(db.head_block(), oracle_accts.clone(), oracle_slots.clone())];

    for blk in 1..=6u64 {
        let parent = db.head_block();
        let bhash = keccak256(&format!("m9-blk-{blk}").into_bytes());
        let mut sess = db.begin_v2_block_session(parent, blk, bhash).unwrap();
        let touched_accts = vec![
            dense_accts[0],
            dense_accts[1],
            dense_accts[10],
            mega_a,
            mega_b,
        ];
        sess.prefetch_touched(&touched_accts);

        let mut upd_accts = Vec::new();
        let mut upd_stor = Vec::new();
        for &a in &touched_accts[..3] {
            let st = AccountState {
                nonce: 100 + blk,
                balance: U256::from_u64(55_000 + blk * 17),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            oracle_accts.insert(a, st);
            upd_accts.push((a, Some(st)));
        }
        sess.submit_account_deltas_owned(upd_accts.clone());

        let sa = mega_a_slots[(blk as usize * 7) % mega_a_slots.len()].0;
        let va = U256::from_u64(700_000 + blk);
        let sb = mega_b_slots[(blk as usize * 13) % mega_b_slots.len()].0;
        let vb = U256::from_u64(800_000 + blk);
        let st_ma = AccountState {
            nonce: 5 + blk,
            balance: U256::from_u64(999_999 + blk),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let st_mb = AccountState {
            nonce: 5 + blk,
            balance: U256::from_u64(888_888 + blk),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_accts.insert(mega_a, st_ma);
        oracle_accts.insert(mega_b, st_mb);
        oracle_slots.get_mut(&mega_a).unwrap().insert(sa, va);
        oracle_slots.get_mut(&mega_b).unwrap().insert(sb, vb);

        sess.submit_contract_update_owned(mega_a, Some(st_ma), vec![(sa, Some(va))], false);
        upd_accts.push((mega_a, Some(st_ma)));
        upd_accts.push((mega_b, Some(st_mb)));
        upd_stor.push((mega_a, vec![(sa, Some(va))]));
        upd_stor.push((mega_b, vec![(sb, Some(vb))]));

        let rec = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bhash,
                accounts: upd_accts,
                storage: upd_stor,
                wiped_storages: vec![],
            })
            .unwrap();
        assert_eq!(
            rec.state_root,
            oracle_state_root(&oracle_accts, &oracle_slots),
            "M9 block {blk} state_root mismatch"
        );
        history.push((rec.visible.block, oracle_accts.clone(), oracle_slots.clone()));

        // Checkpoint after block 2 and block 4 so overlays flush into durable disk AND
        // `with_checkpoint_updates` writes `D=4`, `D=5`, and `Tag 5` through into
        // `V2DeepAnchorCache` — proving subsequent blocks hit RAM with 0 cold reloads!
        if blk == 2 || blk == 4 {
            db.checkpoint_through(bhash).unwrap();
        }
    }

    // Verify real D=4, D=5, and Tag 5 hits accumulated across blocks + checkpoint flips!
    let deep_stats = db.v2_deep_anchor_stats().expect("deep anchor cache enabled");
    assert!(deep_stats.d4_entries > 0, "expected D=4 entries populated");
    assert!(deep_stats.d5_entries > 0, "expected D=5 entries populated");
    assert!(deep_stats.storage_entries > 0, "expected Tag 5 entries populated");
    assert!(
        deep_stats.d4_hits > 0 && deep_stats.d5_hits > 0 && deep_stats.storage_hits > 0,
        "expected real D=4, D=5, and Tag 5 deep anchor cache hits: {deep_stats:?}"
    );

    // 4. Roll back 2 uncommitted blocks (6 -> 4) and commit a competing fork WITH `SELFDESTRUCT`
    //    wipe + recreate of `mega_a` -> checkpoint -> verify ZERO stale anchors!
    db.rollback(2).unwrap();
    assert_eq!(db.head_block(), history[4].0);
    oracle_accts = history[4].1.clone();
    oracle_slots = history[4].2.clone();

    // Fork block 5: SELFDESTRUCT `mega_a` and recreate with 1 brand-new slot!
    let fresh_slot = SlotHash(keccak256(b"m9-post-wipe-slot"));
    let fresh_val = U256::from_u64(42_424_242);
    let st_recreated = AccountState {
        nonce: 1,
        balance: U256::from_u64(777),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: keccak256(b"new-bytecode"),
    };
    oracle_accts.insert(mega_a, st_recreated);
    let mut new_ma_slots = BTreeMap::new();
    new_ma_slots.insert(fresh_slot, fresh_val);
    oracle_slots.insert(mega_a, new_ma_slots);

    let fork5_hash = keccak256(b"m9-fork-5-wipe");
    let rec5 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 5,
            block_hash: fork5_hash,
            accounts: vec![(mega_a, Some(st_recreated))],
            storage: vec![(mega_a, vec![(fresh_slot, Some(fresh_val))])],
            wiped_storages: vec![mega_a],
        })
        .unwrap();
    assert_eq!(
        rec5.state_root,
        oracle_state_root(&oracle_accts, &oracle_slots),
        "M9 post-reorg + SELFDESTRUCT state_root mismatch"
    );
    db.checkpoint_through(fork5_hash).unwrap();

    // Block 6 on top of checkpointed wiped `mega_a`: mutate a second slot and verify NO stale
    // pre-wipe `Tag 5` anchor leaked through `V2DeepAnchorCache`!
    let fresh_slot2 = SlotHash(keccak256(b"m9-post-wipe-slot-2"));
    let fresh_val2 = U256::from_u64(99_999);
    oracle_slots
        .get_mut(&mega_a)
        .unwrap()
        .insert(fresh_slot2, fresh_val2);
    let fork6_hash = keccak256(b"m9-fork-6-post-wipe");
    let rec6 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 6,
            block_hash: fork6_hash,
            accounts: vec![(mega_a, Some(st_recreated))],
            storage: vec![(mega_a, vec![(fresh_slot2, Some(fresh_val2))])],
            wiped_storages: vec![],
        })
        .unwrap();
    assert_eq!(
        rec6.state_root,
        oracle_state_root(&oracle_accts, &oracle_slots),
        "M9 post-wipe checkpointed mutation leaked stale Tag 5 anchor!"
    );
    db.checkpoint_through(fork6_hash).unwrap();

    // Verify full streaming Merkle, Yellow Paper proofs (using deep cache!), and 0 allocator leaks!
    let expected_root = oracle_state_root(&oracle_accts, &oracle_slots);
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), expected_root);
    let snap = db.begin_read(At::Head).unwrap();
    let proof_a = snap
        .get_proof_v2(mega_a, &[fresh_slot, fresh_slot2, mega_a_slots[0].0])
        .unwrap();
    let enc_acct = AccountState {
        storage_root: ethrexdb::sim::oracle_storage_root(&oracle_slots[&mega_a]),
        ..st_recreated
    }
    .encode_rlp();
    assert_eq!(
        verify_mpt_proof(
            expected_root,
            &NibblePath::from_account(mega_a),
            &proof_a.account_proof
        )
        .unwrap(),
        Some(enc_acct)
    );
    let sroot_a = ethrexdb::sim::oracle_storage_root(&oracle_slots[&mega_a]);
    assert_eq!(
        verify_mpt_proof(
            sroot_a,
            &NibblePath::from_h256(&mega_a_slots[0].0.0),
            &proof_a.storage_proofs[2].proof
        )
        .unwrap(),
        None,
        "wiped pre-SELFDESTRUCT slot must prove absent!"
    );
    drop(snap);

    let audit = db.audit_allocator().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2
    );
    db.shutdown().unwrap();
}

#[test]
fn milestone10_depth_guided_tag5_zero_tombstones_and_parallel_frontier_prefetch() {
    use ethrexdb::merkle_v2::V2DeepAnchorCache;

    // 1. Verify `V2DeepAnchorCache` scales `D = 5` and `Tag 5` caps to 131,072 at >= 900 MiB
    //    (covering Ethrex's `1 GiB` hybrid `1,016 MiB` config!) with zero eager allocation.
    let dc_1g = V2DeepAnchorCache::new_for_cache_bytes(1016 * 1024 * 1024).unwrap();
    let st_1g = dc_1g.stats();
    assert_eq!(st_1g.d4_capacity, 65_536);
    assert_eq!(st_1g.d5_capacity, 131_072);
    assert_eq!(st_1g.storage_capacity, 131_072);
    assert_eq!(st_1g.d4_entries, 0);
    assert_eq!(st_1g.d5_entries, 0);
    assert_eq!(st_1g.storage_entries, 0);

    // 2. Build a DB with:
    //    - A strictly `D = 2` split contract (`d2_contract`): 600 slots spread uniformly across
    //      `0x00..=0xff` so `D = 0` splits to `D = 1` (~37 slots/nibble), `D = 1` splits to `D = 2`
    //      (~2-3 slots per D=2 sub-nibble -> NEVER splits to D=3/4/5!).
    //    - 90 normal accounts spread across distinct `D = 3` buckets (so mutating all 90 exercises
    //      the `>= 64` parallel `V2WorkerPool` frontier prefetch & batch lookup paths!).
    //    - 80 accounts under one `D = 3` bucket `0x333` so `D = 3` splits to `D = 4` (~5 accounts
    //      per D=4 nibble -> NEVER splits to D=5!).
    type BulkAcctRec = (AccountHash, AccountState, Vec<(SlotHash, U256)>);
    let mut bulk: Vec<BulkAcctRec> = Vec::new();
    let mut oracle_accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut oracle_slots: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    let d2_contract = AccountHash(keccak256(b"m10-d2-only-contract"));
    let mut d2_slots: Vec<(SlotHash, U256)> = Vec::new();
    for nib0 in 0u8..16 {
        for nib1 in 0u8..16 {
            for k in 0u8..2 {
                let mut h = keccak256(&[nib0, nib1, k, 0xAA]).0;
                h[0] = (nib0 << 4) | nib1;
                d2_slots.push((
                    SlotHash(H256(h)),
                    U256::from_u64(1_000 + u64::from(nib0) * 100 + u64::from(nib1) * 10 + u64::from(k)),
                ));
            }
        }
    }
    d2_slots.sort_by_key(|(s, _)| *s);
    d2_slots.dedup_by_key(|(s, _)| *s);
    let d2_st = AccountState {
        nonce: 1,
        balance: U256::from_u64(500_000),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    oracle_accts.insert(d2_contract, d2_st);
    oracle_slots.insert(d2_contract, d2_slots.iter().copied().collect());
    bulk.push((d2_contract, d2_st, d2_slots.clone()));

    let mut wide_accts: Vec<AccountHash> = Vec::new();
    for i in 0..90u32 {
        let a = AccountHash(keccak256(&format!("m10-wide-{i}").into_bytes()));
        let st = AccountState {
            nonce: 1,
            balance: U256::from_u64(100 + i as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_accts.insert(a, st);
        wide_accts.push(a);
        bulk.push((a, st, Vec::new()));
    }

    let mut d4_only_accts: Vec<AccountHash> = Vec::new();
    for nib3 in 0u8..16 {
        for k in 0u8..5 {
            let mut h = keccak256(&[0x33, 0x30 | nib3, k, 0xBB]).0;
            h[0] = 0x33;
            h[1] = 0x30 | nib3; // Shared D=3 prefix `0x333`, 5 accts per D=4 nibble -> NEVER D=5!
            let a = AccountHash(H256(h));
            let st = AccountState {
                nonce: 2,
                balance: U256::from_u64(200 + u64::from(nib3) * 10 + u64::from(k)),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            oracle_accts.insert(a, st);
            d4_only_accts.push(a);
            bulk.push((a, st, Vec::new()));
        }
    }
    bulk.sort_by_key(|(a, _, _)| *a);
    bulk.dedup_by_key(|(a, _, _)| *a);

    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config {
        cache_bytes: 1016 * 1024 * 1024, // 1 GiB hybrid -> 65,536 deep anchor cache!
        row_cache_bytes: 4 * 1024 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ring_capacity: 16,
        ..Config::default()
    };
    let (db, _, init_root) = Database::bulk_load_v2_streaming(
        store,
        cfg,
        0,
        keccak256(b"m10-genesis"),
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(init_root, oracle_state_root(&oracle_accts, &oracle_slots));

    // 3. Commit 4 blocks (checkpointing after every block so disk is queried on every block)
    //    mutating 16 slots across ALL 16 nibbles of `d2_contract` + 80 wide accounts + D=4 accounts!
    for blk in 1..=4u64 {
        let parent = db.head_block();
        let bhash = keccak256(&format!("m10-blk-{blk}").into_bytes());
        let mut sess = db.begin_v2_block_session(parent, blk, bhash).unwrap();

        let mut upd_accts = Vec::new();
        let mut stor_muts = Vec::new();
        // Touch 1 slot in EVERY D=1 nibble (0..16) of `d2_contract`!
        for nib0 in 0usize..16 {
            let s = d2_slots[nib0 * 32 + (blk as usize % 32)].0;
            let v = U256::from_u64(900_000 + blk * 100 + nib0 as u64);
            stor_muts.push((s, Some(v)));
            oracle_slots.get_mut(&d2_contract).unwrap().insert(s, v);
        }
        let next_d2_st = AccountState {
            nonce: blk + 1,
            balance: U256::from_u64(500_000 + blk),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_accts.insert(d2_contract, next_d2_st);
        upd_accts.push((d2_contract, Some(next_d2_st)));

        // Touch 80 wide accounts (>= 64 ranges -> exercises parallel frontier prefetch!)
        let mut touched = vec![d2_contract];
        for &a in &wide_accts[..80] {
            let st = AccountState {
                nonce: blk + 10,
                balance: U256::from_u64(10_000 + blk),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            oracle_accts.insert(a, st);
            upd_accts.push((a, Some(st)));
            touched.push(a);
        }
        for &a in &d4_only_accts[..8] {
            let st = AccountState {
                nonce: blk + 20,
                balance: U256::from_u64(20_000 + blk),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            oracle_accts.insert(a, st);
            upd_accts.push((a, Some(st)));
            touched.push(a);
        }

        sess.prefetch_touched_owned(touched);
        // Submit half during exec, leave half for `finish()` so BOTH paths run!
        sess.submit_account_deltas_owned(upd_accts[1..40].to_vec());
        if blk % 2 == 1 {
            sess.submit_contract_update_owned(
                d2_contract,
                Some(next_d2_st),
                stor_muts.clone(),
                false,
            );
        }

        let rec = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bhash,
                accounts: upd_accts,
                storage: vec![(d2_contract, stor_muts)],
                wiped_storages: vec![],
            })
            .unwrap();
        assert_eq!(
            rec.state_root,
            oracle_state_root(&oracle_accts, &oracle_slots),
            "M10 block {blk} state_root mismatch"
        );
        db.checkpoint_through(bhash).unwrap();
    }

    // 4. Verify ZERO `None` tombstones & ZERO nonexistent d=2..5 lookups!
    //    `d2_contract` has AT MOST 1 root (`D=0`) + 16 (`D=1`) = 17 live `Tag 5` anchors!
    //    Previously (M9), querying `d=1..5` unconditionally inserted 65+ `None` tombstones!
    let deep = db.v2_deep_anchor_stats().unwrap();
    assert_eq!(deep.d5_capacity, 131_072);
    assert_eq!(deep.storage_capacity, 131_072);
    assert!(
        deep.storage_entries <= 17,
        "M10 depth-guided batching MUST NOT cache nonexistent d=2..5 tombstones! got {} entries (expected <= 17): {deep:?}",
        deep.storage_entries
    );
    assert_eq!(
        deep.d5_entries, 0,
        "D=4-only state buckets MUST NOT insert any D=5 tombstones! {deep:?}"
    );
    assert!(
        deep.storage_hits > 0 && deep.storage_hits > deep.storage_misses,
        "expected >50% steady storage anchor cache hit rate without tombstone pollution: {deep:?}"
    );

    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        oracle_state_root(&oracle_accts, &oracle_slots)
    );
    let audit = db.audit_allocator().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2
    );
    db.shutdown().unwrap();
}


#[test]
fn milestone13_parallel_anchor_fetch_160_contracts_exact_order_root_and_exec_tag5_prefetch() {
    // Regression test for the CRITICAL M10 shard-ordering bug (where `>= 64` contracts in a single
    // block returned out-of-order shards from `V2WorkerPool::map_batch`, mismatching
    // `storage_work[item_idx].root_anchor` on real mainnet block 26539879!), PLUS exercises
    // Milestone 13's Two-Phase Coalesced `parallel_fetch_storage_anchor_keys` /
    // `parallel_fetch_state_anchor_keys` and decoupled `V2BlockCommitSession::prefetch_storage_anchors`
    // on BOTH Format v2 and Format v3!
    const NUM_CONTRACTS: usize = 160;
    const SLOTS_PER_CONTRACT: usize = 36; // > ADAPTIVE_STORAGE_SPLIT_THRESHOLD -> split Tag 5 roots!

    let mut base_accts = BTreeMap::new();
    let mut base_slots: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();
    let mut bulk_accounts = Vec::with_capacity(NUM_CONTRACTS);
    let mut contract_addrs = Vec::with_capacity(NUM_CONTRACTS);

    for c in 0..NUM_CONTRACTS {
        let acct = AccountHash(keccak256(&format!("m13-contract-{c}").into_bytes()));
        contract_addrs.push(acct);
        let mut cslots = Vec::with_capacity(SLOTS_PER_CONTRACT);
        let mut oslots = BTreeMap::new();
        for s in 0..SLOTS_PER_CONTRACT {
            let sh = SlotHash(keccak256(&format!("m13-slot-{c}-{s}").into_bytes()));
            let val = U256::from_u64((c as u64 + 1) * 10_000 + s as u64 + 1);
            cslots.push((sh, val));
            oslots.insert(sh, val);
        }
        let st = AccountState {
            nonce: (c as u64) + 1,
            balance: U256::from_u64(1_000_000 + c as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        base_accts.insert(acct, st);
        base_slots.insert(acct, oslots);
        bulk_accounts.push((acct, st, cslots));
    }
    bulk_accounts.sort_by_key(|(a, _, _)| *a);
    let expected_genesis_root = oracle_state_root(&base_accts, &base_slots);

    for use_v3 in [false, true] {
        let mut oracle_accts = base_accts.clone();
        let mut oracle_slots = base_slots.clone();
        let store = Arc::new(FaultInjectingMemoryStore::new());
        let cfg = Config::default()
            .cache_bytes(32 * 1024 * 1024)
            .async_checkpoint(true)
            .checkpoint_lag(2);

        let bhash0 = keccak256(b"m13-genesis");
        let (db, _, root0) = if use_v3 {
            Database::bulk_load_v3_streaming(
                store.clone(),
                cfg,
                0,
                bhash0,
                BulkConfig::default(),
                bulk_accounts.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
            )
            .unwrap()
        } else {
            Database::bulk_load_v2_streaming(
                store.clone(),
                cfg,
                0,
                bhash0,
                BulkConfig::default(),
                bulk_accounts.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
            )
            .unwrap()
        };
        assert_eq!(root0, expected_genesis_root);

        // Run 6 consecutive blocks, EACH touching ALL 160 contracts (`>> 64` parallel shard
        // threshold!) with cold page cache on odd blocks & decoupled `prefetch_storage_anchors`
        // during `exec` on even blocks!
        for blk in 1..=6u64 {
            if blk % 2 == 1 {
                db.clear_cache();
            }
            let parent = db.head_block();
            let bhash = keccak256(&format!("m13-blk-{use_v3}-{blk}").into_bytes());
            let mut upd_accts = Vec::with_capacity(NUM_CONTRACTS);
            let mut upd_stor = Vec::with_capacity(NUM_CONTRACTS);
            let mut prefetch_pairs = Vec::with_capacity(NUM_CONTRACTS);

            // Deliberately supply contracts in UNSORTED reverse/scrambled order to maximize
            // shard-ordering stress!
            for idx in 0..NUM_CONTRACTS {
                let c = (idx * 73 + blk as usize * 19) % NUM_CONTRACTS;
                let acct = contract_addrs[c];
                let slot_idx = ((blk as usize * 7) + c) % SLOTS_PER_CONTRACT;
                let sh = SlotHash(keccak256(&format!("m13-slot-{c}-{slot_idx}").into_bytes()));
                let new_val = U256::from_u64(blk * 1_000_000 + (c as u64) * 100 + slot_idx as u64 + 1);
                let new_st = AccountState {
                    nonce: (c as u64) + 1 + blk,
                    balance: U256::from_u64(2_000_000 + blk * 1000 + c as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                };
                oracle_accts.insert(acct, new_st);
                oracle_slots.entry(acct).or_default().insert(sh, new_val);
                upd_accts.push((acct, Some(new_st)));
                upd_stor.push((acct, vec![(sh, Some(new_val))]));
                prefetch_pairs.push((acct, sh));
            }

            let rec = if blk % 2 == 0 {
                let mut sess = db.begin_v2_block_session(parent, blk, bhash).unwrap();
                sess.prefetch_touched(&contract_addrs);
                sess.prefetch_storage_anchors(&prefetch_pairs);
                // Wait briefly so decoupled `SessionPrefetchStorage` warms `Tag 5` anchors!
                std::thread::sleep(std::time::Duration::from_millis(2));
                sess.finish(FlatBlockUpdate {
                    parent,
                    block_number: blk,
                    block_hash: bhash,
                    accounts: upd_accts,
                    storage: upd_stor,
                    wiped_storages: vec![],
                })
                .unwrap()
            } else {
                db.commit_flat_v2(FlatBlockUpdate {
                    parent,
                    block_number: blk,
                    block_hash: bhash,
                    accounts: upd_accts,
                    storage: upd_stor,
                    wiped_storages: vec![],
                })
                .unwrap()
            };

            let expected = oracle_state_root(&oracle_accts, &oracle_slots);
            assert_eq!(
                rec.state_root, expected,
                "M13 160-contract block #{blk} (v3={use_v3}) state_root mismatch!"
            );
        }

        let head = db.head_block();
        db.checkpoint_through(head.hash).unwrap();
        assert_eq!(
            db.verify_inline_merkle_v2().unwrap(),
            oracle_state_root(&oracle_accts, &oracle_slots)
        );
        let audit = db.audit_allocator().unwrap();
        assert_eq!(
            audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
            audit.next_id - 2
        );
        db.shutdown().unwrap();
    }
}
