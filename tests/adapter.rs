#![forbid(unsafe_code)]

use std::sync::Arc;

use bytes::Bytes;
use ethrexdb::codec::rlp_decode_u256;
use ethrexdb::diff::encode_mpt_leaf_rlp;
use ethrexdb::{
    AccountState, Address, At, BlockId, Config, Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH,
    EthrexAccountUpdate, EthrexStateStore, EthrexTrieBatch, FaultInjectingMemoryStore, H256,
    NibblePath, NodeKey, U256, encode_ethrex_flat_account_key, encode_ethrex_flat_storage_key,
    encode_ethrex_storage_node_key, hash_address, hash_slot, keccak256, verify_mpt_proof,
};

fn addr(n: u8) -> Address {
    let mut a = [0u8; 20];
    a[19] = n;
    a[0] = 0xab;
    a
}

fn raw_slot(n: u64) -> H256 {
    let mut b = [0u8; 32];
    b[24..32].copy_from_slice(&n.to_be_bytes());
    H256(b)
}

#[test]
fn ethrex_adapter_state_view_trie_db_and_apply_account_updates_end_to_end() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"adapter-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Arc::new(Database::create(store, Config::default(), genesis, None).unwrap());
    let adapter = EthrexStateStore::new(db);

    let a1 = addr(1);
    let a2 = addr(2);
    let a3 = addr(3);
    let h1 = hash_address(&a1);
    let h2 = hash_address(&a2);
    let h3 = hash_address(&a3);

    let s1 = raw_slot(10);
    let s2 = raw_slot(20);
    let hs1 = hash_slot(s1.as_bytes());
    let hs2 = hash_slot(s2.as_bytes());

    let state1 = AccountState {
        nonce: 5,
        balance: U256::from_u64(10_000),
        storage_root: keccak256(b"a1-storage-root"),
        code_hash: keccak256(b"a1-code"),
    };
    // Default hashes (EMPTY_TRIE_HASH, EMPTY_KECCAK_HASH) stored as SlimAccount on disk,
    // MUST decode to canonical full 4-field AccountState RLP at TrieDB boundary!
    let state2_slim = AccountState {
        nonce: 0,
        balance: U256::from_u64(777),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };

    let state_node_path = NibblePath::from_nibbles(&[0xa, 0xb]).unwrap();
    let state_node_rlp = encode_mpt_leaf_rlp(&[1, 2, 3], b"state-node-payload");
    let storage_node_path = NibblePath::from_nibbles(&[0x3, 0x4]).unwrap();
    let storage_node_rlp = encode_mpt_leaf_rlp(&[5, 6], b"storage-node-payload");

    let b1 = BlockId {
        number: 1,
        hash: keccak256(b"adapter-b1"),
        state_root: keccak256(b"adapter-b1-root"),
    };

    adapter
        .apply_account_updates(
            genesis,
            b1,
            &[
                EthrexAccountUpdate {
                    address: a1,
                    removed: false,
                    info: Some(state1),
                    added_storage: vec![(s1, U256::from_u64(111)), (s2, U256::from_u64(222))],
                    removed_storage: false,
                },
                EthrexAccountUpdate {
                    address: a2,
                    removed: false,
                    info: Some(state2_slim),
                    added_storage: Vec::new(),
                    removed_storage: false,
                },
            ],
            Some(EthrexTrieBatch {
                state_nodes: vec![(state_node_path.to_nibbles(), Some(state_node_rlp.clone()))],
                storage_nodes: vec![(
                    h1,
                    vec![(storage_node_path.to_nibbles(), Some(storage_node_rlp.clone()))],
                )],
            }),
        )
        .unwrap();

    // Checkpoint block 1 so reads hit disk SlimAccount + flat storage + MPT nodes.
    adapter.checkpoint_through(b1.hash).unwrap();

    let view = adapter.state_view(At::Head).unwrap();
    assert!(view.flatkeyvalue_computed());

    // 1. StateView::account_states_batch(&[[u8; 20]])
    let acct_batch = view.account_states_batch(&[a1, a3, a2, a1]);
    assert_eq!(acct_batch[0].as_ref().unwrap(), &Some(state1));
    assert_eq!(acct_batch[1].as_ref().unwrap(), &None);
    assert_eq!(acct_batch[2].as_ref().unwrap(), &Some(state2_slim));
    assert_eq!(acct_batch[3].as_ref().unwrap(), &Some(state1));

    // 2. StateView::storage_slots_batch(&[(AccountHash, SlotHash)])
    let slot_batch = view.storage_slots_batch(&[(h1, hs1), (h1, hs2), (h2, hs1), (h3, hs1)]);
    assert_eq!(slot_batch[0].as_ref().unwrap(), &Some(U256::from_u64(111)));
    assert_eq!(slot_batch[1].as_ref().unwrap(), &Some(U256::from_u64(222)));
    assert_eq!(slot_batch[2].as_ref().unwrap(), &None);
    assert_eq!(slot_batch[3].as_ref().unwrap(), &None);

    // 3. StateView::storage_values_batch_raw(&[(AccountHash, storage_root, raw_slot)])
    let raw_batch = view.storage_values_batch_raw(&[
        (h1, state1.storage_root, s1),
        (h2, EMPTY_TRIE_HASH, s1), // short-circuited without disk read!
        (h1, state1.storage_root, s2),
    ]);
    assert_eq!(raw_batch[0].as_ref().unwrap(), &Some(U256::from_u64(111)));
    assert_eq!(raw_batch[1].as_ref().unwrap(), &None);
    assert_eq!(raw_batch[2].as_ref().unwrap(), &Some(U256::from_u64(222)));

    // 4. StateView::trie_nodes_batch(&[NodeKey])
    let node_batch = view.trie_nodes_batch(&[
        NodeKey::State(state_node_path),
        NodeKey::Storage {
            account: h1,
            path: storage_node_path,
        },
        NodeKey::Storage {
            account: h2,
            path: NibblePath::empty(), // live account with EMPTY_TRIE_HASH -> synthesizes [0x80]!
        },
    ]);
    assert_eq!(node_batch[0].as_ref().unwrap(), &Some(state_node_rlp.clone()));
    assert_eq!(node_batch[1].as_ref().unwrap(), &Some(storage_node_rlp.clone()));
    assert_eq!(
        node_batch[2].as_ref().unwrap(),
        &Some(Bytes::from_static(&[0x80]))
    );

    // 5. TrieDB single + mixed multi_get: canonical full AccountState RLP vs SlimAccount on disk!
    let trie_db = view.open_trie_db();
    assert!(trie_db.flatkeyvalue_computed());

    let k_acct2 = encode_ethrex_flat_account_key(h2);
    let k_slot1 = encode_ethrex_flat_storage_key(h1, hs1);
    let k_snode = state_node_path.to_nibbles();
    let k_stnode = encode_ethrex_storage_node_key(h1, &storage_node_path);
    let k_empty_stroot = encode_ethrex_storage_node_key(h2, &NibblePath::empty());
    let k_bad: &[u8] = &[20, 21, 22]; // invalid nibble key -> per-key error only!

    let t_res = trie_db.multi_get(&[
        &k_acct2,
        &k_slot1,
        &k_snode,
        &k_stnode,
        &k_empty_stroot,
        k_bad,
        &k_acct2, // duplicate preserved!
    ]);

    // Full canonical RLP restores EMPTY_TRIE_HASH & EMPTY_KECCAK_HASH cleanly!
    let decoded_a2 =
        AccountState::decode_rlp(t_res[0].as_ref().unwrap().as_ref().unwrap()).unwrap();
    assert_eq!(decoded_a2, state2_slim);
    assert_eq!(
        t_res[0].as_ref().unwrap().as_ref().unwrap().as_ref(),
        state2_slim.encode_rlp().as_slice()
    );
    assert_eq!(
        rlp_decode_u256(t_res[1].as_ref().unwrap().as_ref().unwrap()).unwrap(),
        U256::from_u64(111)
    );
    assert_eq!(t_res[2].as_ref().unwrap(), &Some(state_node_rlp));
    assert_eq!(t_res[3].as_ref().unwrap(), &Some(storage_node_rlp));
    assert_eq!(t_res[4].as_ref().unwrap(), &Some(Bytes::from_static(&[0x80])));
    assert!(t_res[5].is_err());
    assert_eq!(t_res[6].as_ref().unwrap(), t_res[0].as_ref().unwrap());

    // 6. Block 2: apply_account_updates with removed_storage wipe barrier + post-wipe write +
    //    repeated address order + removed account deletion!
    let b2 = BlockId {
        number: 2,
        hash: keccak256(b"adapter-b2"),
        state_root: keccak256(b"adapter-b2-root"),
    };
    let mut state1_after = state1;
    state1_after.nonce = 6;

    adapter
        .apply_account_updates(
            b1,
            b2,
            &[
                // Pre-wipe write to a1 (MUST be discarded by the subsequent removed_storage!)
                EthrexAccountUpdate {
                    address: a1,
                    removed: false,
                    info: Some(state1),
                    added_storage: vec![(s2, U256::from_u64(999))],
                    removed_storage: false,
                },
                // Wipe a1 storage and rewrite ONLY s1!
                EthrexAccountUpdate {
                    address: a1,
                    removed: false,
                    info: Some(state1_after),
                    added_storage: vec![(s1, U256::from_u64(555))],
                    removed_storage: true,
                },
                // Delete a2 completely!
                EthrexAccountUpdate::removed(a2),
            ],
            None,
        )
        .unwrap();

    // Check immediately in overlay view AND after durable checkpoint!
    for check_phase in 0..2 {
        if check_phase == 1 {
            adapter.checkpoint_through(b2.hash).unwrap();
        }
        let v2 = adapter.state_view(At::Head).unwrap();
        assert_eq!(v2.account_state(&a1).unwrap(), Some(state1_after));
        assert_eq!(v2.storage_at(&a1, &s1).unwrap(), Some(U256::from_u64(555)));
        assert_eq!(v2.storage_at(&a1, &s2).unwrap(), None);
        assert_eq!(v2.account_state(&a2).unwrap(), None);
        assert_eq!(
            v2.trie_nodes_batch(&[NodeKey::Storage {
                account: h1,
                path: storage_node_path,
            }])[0]
                .as_ref()
                .unwrap(),
            &None
        );
    }

    // Old Block 1 snapshot STILL sees pre-wipe a1/s2 and live a2!
    assert_eq!(view.storage_at(&a1, &s2).unwrap(), Some(U256::from_u64(222)));
    assert_eq!(view.account_state(&a2).unwrap(), Some(state2_slim));
    assert!(adapter.database().audit_allocator().is_ok());

    // 7. Regression tests for native ethrex 131-byte / 66-byte key byte vectors, `removed` with
    //    `info: Some(...)`, wipe-without-info resetting `storage_root`, and delete-then-storage-only!
    assert_eq!(k_acct2.len(), 65);
    assert_eq!(k_acct2[64], 16);
    assert_eq!(k_slot1.len(), 131);
    assert_eq!((k_slot1[64], k_slot1[65], k_slot1[130]), (16, 17, 16));
    assert_eq!(k_empty_stroot.len(), 66);
    assert_eq!((k_empty_stroot[64], k_empty_stroot[65]), (16, 17));
    assert_eq!(k_stnode.len(), 66 + storage_node_path.len());
    assert_eq!((k_stnode[64], k_stnode[65]), (16, 17));

    // Block 3:
    // - `a1`: wipe-only (`removed_storage: true, info: None`) -> must reset storage_root to EMPTY_TRIE_HASH!
    // - `a3`: `removed: true` WITH `info: Some(...)` -> must NOT resurrect in the same record!
    // - `a2`: deleted in b2, now storage-only update (`info: None, added_storage: [(s1, 888)]`) ->
    //         must recreate default owner so slot s1=888 survives!
    let b3 = BlockId {
        number: 3,
        hash: keccak256(b"adapter-b3"),
        state_root: keccak256(b"adapter-b3-root"),
    };
    adapter
        .apply_account_updates(
            b2,
            b3,
            &[
                EthrexAccountUpdate {
                    address: a1,
                    removed: false,
                    info: None,
                    added_storage: Vec::new(),
                    removed_storage: true,
                },
                EthrexAccountUpdate {
                    address: a3,
                    removed: true,
                    info: Some(state1),
                    added_storage: vec![(s1, U256::from_u64(42))],
                    removed_storage: true,
                },
                EthrexAccountUpdate {
                    address: a2,
                    removed: false,
                    info: None,
                    added_storage: vec![(s1, U256::from_u64(888))],
                    removed_storage: false,
                },
            ],
            None,
        )
        .unwrap();

    for phase in 0..2 {
        if phase == 1 {
            adapter.checkpoint_through(b3.hash).unwrap();
        }
        let v3 = adapter.state_view(At::Head).unwrap();
        let a1_after = v3.account_state(&a1).unwrap().expect("a1 still exists");
        assert_eq!(a1_after.storage_root, EMPTY_TRIE_HASH);
        assert_eq!(v3.storage_at(&a1, &s1).unwrap(), None);
        assert_eq!(v3.account_state(&a3).unwrap(), None);
        assert_eq!(v3.storage_at(&a3, &s1).unwrap(), None);
        assert_eq!(v3.account_state(&a2).unwrap(), Some(AccountState::default()));
        assert_eq!(v3.storage_at(&a2, &s1).unwrap(), Some(U256::from_u64(888)));
    }
    assert!(adapter.database().audit_allocator().is_ok());
}

#[test]
fn ethrex_adapter_v2_buffered_uring_apply_updates_proofs_and_reopen() {
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let db_path = dir.path().join("adapter_v2.db");
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false);
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"v2-adapter-gen"),
        state_root: EMPTY_TRIE_HASH,
    };

    let store = EthrexStateStore::create_v2_buffered_path(&db_path, cfg, genesis).unwrap();
    assert!(store.is_format_v2());

    let a1 = addr(1);
    let a2 = addr(2);
    let s1 = raw_slot(10);
    let s2 = raw_slot(20);

    // Block 1: create two accounts with storage slots via `apply_account_updates_v2` (zero trie nodes!).
    let r1 = store
        .apply_account_updates_v2(
            genesis,
            1,
            keccak256(b"v2-adapter-b1"),
            &[
                EthrexAccountUpdate {
                    address: a1,
                    removed: false,
                    info: Some(AccountState {
                        nonce: 1,
                        balance: U256::from_u64(10_000),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                    added_storage: vec![(s1, U256::from_u64(111)), (s2, U256::from_u64(222))],
                    removed_storage: false,
                },
                EthrexAccountUpdate {
                    address: a2,
                    removed: false,
                    info: Some(AccountState {
                        nonce: 2,
                        balance: U256::from_u64(20_000),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                    added_storage: vec![(s1, U256::from_u64(333))],
                    removed_storage: false,
                },
            ],
        )
        .unwrap();
    assert_ne!(r1.state_root, EMPTY_TRIE_HASH);

    // Block 2: same-block delete + recreate on a1, zero-slot delete on a2!
    let r2 = store
        .apply_account_updates_v2(
            r1.visible.block,
            2,
            keccak256(b"v2-adapter-b2"),
            &[
                EthrexAccountUpdate::removed(a1),
                EthrexAccountUpdate {
                    address: a1,
                    removed: false,
                    info: Some(AccountState {
                        nonce: 9,
                        balance: U256::from_u64(99_999),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                    added_storage: vec![(s1, U256::from_u64(777))],
                    removed_storage: false,
                },
                EthrexAccountUpdate {
                    address: a2,
                    removed: false,
                    info: None,
                    added_storage: vec![(s1, U256::ZERO)],
                    removed_storage: false,
                },
            ],
        )
        .unwrap();

    // Verify direct typed reads + on-demand Yellow Paper proofs before checkpoint!
    let view = store.state_view(At::Head).unwrap();
    let st1 = view.get_account_direct(hash_address(&a1)).unwrap().unwrap();
    assert_eq!(st1.nonce, 9);
    assert_eq!(
        view.get_storage_direct(hash_address(&a1), hash_slot(s1.as_bytes()))
            .unwrap(),
        Some(U256::from_u64(777).0)
    );
    assert_eq!(
        view.get_storage_direct(hash_address(&a1), hash_slot(s2.as_bytes()))
            .unwrap(),
        None
    );
    let st2 = view.get_account_direct(hash_address(&a2)).unwrap().unwrap();
    assert_eq!(st2.storage_root, EMPTY_TRIE_HASH);

    let proof1 = view.get_proof_v2(&a1, &[s1, s2]).unwrap();
    assert_eq!(
        verify_mpt_proof(
            r2.state_root,
            &NibblePath::from_account(hash_address(&a1)),
            &proof1.account_proof,
        )
        .unwrap(),
        Some(st1.encode_rlp())
    );
    assert_eq!(proof1.storage_proofs[0].value, U256::from_u64(777));
    assert_eq!(proof1.storage_proofs[1].value, U256::ZERO);
    assert_eq!(
        verify_mpt_proof(
            st1.storage_root,
            &NibblePath::from_h256(&hash_slot(s2.as_bytes()).0),
            &proof1.storage_proofs[1].proof,
        )
        .unwrap(),
        None
    );

    // Checkpoint, streaming verify, close & reopen via `open_buffered_path`!
    store.checkpoint_through(r2.visible.block.hash).unwrap();
    assert_eq!(store.verify_inline_merkle_v2().unwrap(), r2.state_root);
    drop(view);
    drop(store);

    let reopened = EthrexStateStore::open_buffered_path(&db_path, cfg).unwrap();
    assert!(reopened.is_format_v2());
    assert_eq!(reopened.verify_inline_merkle_v2().unwrap(), r2.state_root);
    reopened.database().audit_allocator().unwrap();
}
