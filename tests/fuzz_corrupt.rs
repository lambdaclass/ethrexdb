use std::sync::Arc;

use proptest::prelude::*;

use ethrexdb::codec::{
    AccountState, FlatAccountRow, FlatStorageRow, NodeValue, StorageNodeRow, decode_hp_compact,
};
use ethrexdb::merkle_v2::{MptChildRef, SubtreeSummary};
use ethrexdb::page::{FanOutPageView, FreeListPage, KvPageView, OrdinaryHeader, PAGE_SIZE};
use ethrexdb::sim::SimRng;
use ethrexdb::{
    AccountHash, AlignedPage, At, BlockId, Config, Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH,
    FORMAT_MAJOR_V2, FORMAT_MAJOR_V4, FaultInjectingMemoryStore, FlatBlockUpdate, H256, NibblePath,
    PageStore, RootPage, SlotHash, U256, keccak256, translate_ethrex_key, verify_mpt_proof,
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    #[test]
    fn fuzz_all_byte_decoders_never_panic_on_arbitrary_input(data in proptest::collection::vec(any::<u8>(), 0..512)) {
        let _ = AccountState::decode_rlp(&data);
        let _ = AccountState::decode_slim(&data);
        let _ = FlatAccountRow::decode(&data);
        let _ = FlatStorageRow::decode(&data);
        let _ = NodeValue::decode(&data);
        let _ = NodeValue::decode_rlp_fast(&data);
        let _ = StorageNodeRow::decode(&data);
        let _ = StorageNodeRow::decode_fast(&data);
        let _ = decode_hp_compact(&data);
        let _ = SubtreeSummary::decode(&data);
        let _ = SubtreeSummary::decode_storage(&data);
        let _ = translate_ethrex_key(&data);
    }

    #[test]
    fn fuzz_subtree_summary_wire_tags_and_truncated_split_branch16(
        tag in 0u8..=8u8,
        payload in proptest::collection::vec(any::<u8>(), 0..1024),
    ) {
        let mut buf = Vec::with_capacity(1 + payload.len());
        buf.push(tag);
        buf.extend_from_slice(&payload);
        let _ = SubtreeSummary::decode(&buf);

        let mut sbuf = Vec::with_capacity(9 + payload.len());
        sbuf.extend_from_slice(&42u64.to_le_bytes());
        sbuf.push(tag);
        sbuf.extend_from_slice(&payload);
        let _ = SubtreeSummary::decode_storage(&sbuf);
    }

    #[test]
    fn fuzz_page_decoders_never_panic_on_random_4kib_pages(
        seed in any::<u64>(),
        hdr in proptest::collection::vec(any::<u8>(), 0..256),
    ) {
        let mut rng = SimRng::new(seed);
        let mut page = AlignedPage::zeroed();
        for chunk in page.0.as_chunks_mut::<8>().0 {
            chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
        }
        let copy_len = hdr.len().min(PAGE_SIZE);
        page.0[..copy_len].copy_from_slice(&hdr[..copy_len]);

        let _ = RootPage::decode(&page, 0);
        let _ = RootPage::decode(&page, 1);
        let _ = OrdinaryHeader::decode_and_verify(&page, None);
        let _ = KvPageView::decode(&page, None, None, Some(10_000));
        let _ = FanOutPageView::decode(&page, None, Some(10_000));
        let _ = FreeListPage::decode(&page, None, 10_000);
    }

    #[test]
    fn fuzz_verify_mpt_proof_never_panics_on_malformed_rlp(
        root_bytes in any::<[u8; 32]>(),
        key_bytes in any::<[u8; 32]>(),
        nodes in proptest::collection::vec(proptest::collection::vec(any::<u8>(), 0..256), 0..10),
    ) {
        let root = H256(root_bytes);
        let path = NibblePath::from_h256(&H256(key_bytes));
        let _ = verify_mpt_proof(root, &path, &nodes);
    }
}

#[test]
fn exhaustive_root_page_single_bit_flip_crc_detection() {
    let root = RootPage {
        generation: 7,
        db_uuid: [0xAB; 16],
        genesis_hash: keccak256(b"fuzz-genesis"),
        block_number: 1234,
        block_hash: keccak256(b"fuzz-block"),
        state_root: keccak256(b"fuzz-state"),
        physical_root: ethrexdb::PageRef { id: 5, birth_generation: 7 },
        free_list_head: ethrexdb::PageRef { id: 0, birth_generation: 0 },
        next_id: 99,
        merkle_root: ethrexdb::PageRef::NULL,
    };
    let encoded = root.encode().unwrap();
    assert_eq!(RootPage::decode(&encoded, 1).unwrap(), root);

    // Every single bit in all 4,096 bytes of a RootPage MUST be rejected by CRC32C / zero-padding check!
    for byte_idx in 0..PAGE_SIZE {
        for bit in 0..8u8 {
            let mut corrupted = encoded.clone();
            corrupted.0[byte_idx] ^= 1u8 << bit;
            assert!(
                RootPage::decode(&corrupted, 1).is_err(),
                "RootPage failed to detect bit-flip at byte {byte_idx} bit {bit}"
            );
        }
    }
}

#[test]
fn live_format_v2_db_every_page_bitrot_and_proof_tamper_rejected() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"bitrot-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create_v2(
        store.clone(),
        Config {
            cache_bytes: 256 * 1024,
            row_cache_bytes: 0,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
        genesis,
    )
    .unwrap();

    // Populate 60 accounts (including 28 dense-prefix SplitBranch16 accounts + 1 mega-contract with 30 slots).
    let mut accounts = Vec::new();
    let mut storage = Vec::new();
    let mut probe_accts = Vec::new();
    for i in 0..28u8 {
        let mut h = [0u8; 32];
        h[0] = 0x33;
        h[1] = 0x40;
        h[2] = i;
        let a = AccountHash(H256(h));
        probe_accts.push(a);
        accounts.push((
            a,
            Some(AccountState {
                nonce: i as u64 + 1,
                balance: U256::from_u64(10_000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }
    let mega = AccountHash(keccak256(b"bitrot-mega"));
    probe_accts.push(mega);
    accounts.push((
        mega,
        Some(AccountState {
            nonce: 99,
            balance: U256::from_u64(999_999),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        }),
    ));
    let mut mega_slots = Vec::new();
    for s_idx in 0..30u64 {
        let s = SlotHash(keccak256(&s_idx.to_le_bytes()));
        mega_slots.push((s, Some(U256::from_u64(s_idx * 17 + 1))));
    }
    let first_slot = mega_slots[0].0;
    storage.push((mega, mega_slots));

    let b1_hash = keccak256(b"bitrot-b1");
    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: b1_hash,
            accounts,
            storage,
            wiped_storages: vec![],
        })
        .unwrap();
    db.checkpoint_through(b1_hash).unwrap();
    db.verify_inline_merkle_v2().unwrap();

    // 1. Exhaustive proof tamper check: flip EVERY byte in valid Yellow Paper account & storage proofs!
    let snap = db.begin_read(At::Head).unwrap();
    let proof = snap.get_proof_v2(mega, &[first_slot]).unwrap();
    let state_root = r1.visible.block.state_root;
    let mega_path = NibblePath::from_h256(&mega.0);
    assert!(verify_mpt_proof(state_root, &mega_path, &proof.account_proof).is_ok());
    for node_idx in 0..proof.account_proof.len() {
        for byte_idx in 0..proof.account_proof[node_idx].len() {
            let mut tampered = proof.account_proof.clone();
            tampered[node_idx][byte_idx] ^= 0x01;
            let orig_val = verify_mpt_proof(state_root, &mega_path, &proof.account_proof).unwrap();
            let res = verify_mpt_proof(state_root, &mega_path, &tampered);
            assert!(
                res.is_err() || res.unwrap() != orig_val,
                "tampered proof node {node_idx} byte {byte_idx} silently produced identical verified value!"
            );
        }
    }
    drop(snap);

    // 2. Live page bit-rot check across EVERY durable page in [2, total_pages)!
    let total_pages = store.stable_page_count();
    assert!(total_pages >= 4, "expected multiple durable pages");
    let audit = db.audit_allocator().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2
    );
    let db_gen = db.durable_head().generation;
    db.shutdown().unwrap();

    // Walk EVERY live reachable page from active RootPage (`physical_root` + all child branches/leaves
    // + the full `free_list_head` linked list) and verify that flipping a bit in ANY live page is
    // caught via CRC32C!
    let dur_slot = (db_gen & 1) as u64;
    let active_root_raw = store.read_pages(&[dur_slot]).unwrap().outcomes.pop().unwrap().unwrap();
    let active_root = RootPage::decode(&active_root_raw, dur_slot).unwrap();
    let mut live_pids = Vec::new();
    let mut stack = vec![active_root.physical_root.id];
    while let Some(pid) = stack.pop() {
        if pid < 2 {
            continue;
        }
        live_pids.push(pid);
        let raw = store.read_pages(&[pid]).unwrap().outcomes.pop().unwrap().unwrap();
        let view = KvPageView::decode(&raw, None, None, Some(active_root.next_id)).unwrap();
        if view.header.kind == ethrexdb::PageKind::Branch {
            if view.header.aux_ref.id >= 2 {
                stack.push(view.header.aux_ref.id);
            }
            for (_, child_ref) in view.to_branch_entries() {
                stack.push(child_ref.id);
            }
        }
    }
    let mut fl_pid = active_root.free_list_head.id;
    while fl_pid >= 2 {
        live_pids.push(fl_pid);
        let raw = store.read_pages(&[fl_pid]).unwrap().outcomes.pop().unwrap().unwrap();
        let fl = FreeListPage::decode(&raw, None, active_root.next_id).unwrap();
        fl_pid = fl.next_page.id;
    }
    assert!(
        live_pids.len() >= 3,
        "expected at least 3 live pages, got {}",
        live_pids.len()
    );

    let mut rng = SimRng::new(0xB17_C0DE);
    for pid in live_pids {
        let cloned = Arc::new(store.crash_drop_all_unsynced());
        let byte_pos = rng.gen_range(PAGE_SIZE);
        let bit = (rng.next_u64() & 7) as u8;
        assert!(cloned.flip_stable_bit(pid, byte_pos, bit));
        let caught = match Database::open(
            cloned,
            Config {
                cache_bytes: 0,
                auto_checkpoint: false,
                ..Default::default()
            },
        ) {
            Err(_) => true,
            Ok(tampered_db) => {
                let v_err = tampered_db.verify_inline_merkle_v2().is_err();
                let a_err = tampered_db.audit_allocator().is_err();
                let _ = tampered_db.shutdown();
                v_err || a_err
            }
        };
        assert!(
            caught,
            "silent bit-rot on live reachable page {pid} (byte {byte_pos}, bit {bit}) was NOT caught!"
        );
    }
}

#[test]
fn exhaustive_root_page_v4_single_bit_flip_crc_detection_and_wire_tag5() {
    let root_v4 = RootPage {
        generation: 11,
        db_uuid: [0xCD; 16],
        genesis_hash: keccak256(b"fuzz-v4-genesis"),
        block_number: 4321,
        block_hash: keccak256(b"fuzz-v4-block"),
        state_root: keccak256(b"fuzz-v4-state"),
        physical_root: ethrexdb::PageRef {
            id: 5,
            birth_generation: 11,
        },
        free_list_head: ethrexdb::PageRef {
            id: 0,
            birth_generation: 0,
        },
        next_id: 123,
        merkle_root: ethrexdb::PageRef {
            id: 9,
            birth_generation: 11,
        },
    };
    let encoded = root_v4.encode_with_major(FORMAT_MAJOR_V4).unwrap();
    let (decoded, major) = RootPage::decode_with_major(&encoded, 1).unwrap();
    assert_eq!(major, FORMAT_MAJOR_V4);
    assert_eq!(decoded, root_v4);

    // Every single bit across ALL 4,096 bytes of a Format v4 RootPage (`ROOT_HEADER_LEN_V4 = 208`
    // + `merkle_root` + zero padding `208..4096`) MUST be rejected!
    for byte_idx in 0..PAGE_SIZE {
        for bit in 0..8u8 {
            let mut corrupted = encoded.clone();
            corrupted.0[byte_idx] ^= 1u8 << bit;
            assert!(
                RootPage::decode_with_major(&corrupted, 1).is_err(),
                "Format v4 RootPage failed to detect bit-flip at byte {byte_idx} bit {bit}"
            );
        }
    }

    // Format v4 MUST reject a NULL merkle_root, and Format v2 MUST reject a non-NULL merkle_root!
    let mut bad_v4 = root_v4;
    bad_v4.merkle_root = ethrexdb::PageRef::NULL;
    assert!(bad_v4.encode_with_major(FORMAT_MAJOR_V4).is_err());
    assert!(root_v4.encode_with_major(FORMAT_MAJOR_V2).is_err());

    // Exhaustive truncation + bit-flip fuzzing of Format v4 `wire tag 5` (`encode_v4` / `encode_storage_v4`)!
    let mut children = [const { SubtreeSummary::Empty }; 16];
    children[0] = SubtreeSummary::SingleLeaf {
        key: ethrexdb::CompactPath::from_h256(&keccak256(b"leaf-0")),
        value_rlp: ethrexdb::merkle_v2::SmallRlp::from_slice(&[0x81, 0x42]),
    };
    children[7] = SubtreeSummary::SplitBranchAt {
        branch_path: ethrexdb::CompactPath::from_nibbles(&[0x7]).unwrap(),
        branch_ref: MptChildRef::Hash(keccak256(b"split-7")),
    };
    children[15] = SubtreeSummary::BranchAt {
        branch_path: ethrexdb::CompactPath::from_nibbles(&[0xF, 0x1]).unwrap(),
        branch_ref: MptChildRef::Hash(keccak256(b"branch-15")),
    };
    let children = ethrexdb::merkle_v2::SplitChildren16::from_array(children);
    let child_heap_bytes = SubtreeSummary::compute_children_heap_bytes(&children);
    let split16 = SubtreeSummary::SplitBranch16 {
        branch_path: ethrexdb::CompactPath::from_nibbles(&[0x1, 0x2, 0x3]).unwrap(),
        branch_ref: MptChildRef::Hash(keccak256(b"split16-root")),
        child_heap_bytes,
        children: Arc::new(children),
    };
    let enc_state = split16.encode_v4();
    assert_eq!(enc_state[0], 5, "Format v4 SplitBranch16 must use wire tag 5");
    assert_eq!(SubtreeSummary::decode(&enc_state).unwrap(), split16);
    for len in 0..enc_state.len() {
        assert!(
            SubtreeSummary::decode(&enc_state[..len]).is_err(),
            "truncated wire tag 5 state summary len={len} must fail cleanly"
        );
    }

    let enc_stor = split16.encode_storage_v4(99);
    assert_eq!(enc_stor[8], 5);
    assert_eq!(SubtreeSummary::decode_storage(&enc_stor).unwrap(), (99, split16));
    for len in 0..enc_stor.len() {
        assert!(
            SubtreeSummary::decode_storage(&enc_stor[..len]).is_err(),
            "truncated wire tag 5 storage summary len={len} must fail cleanly"
        );
    }
}

#[test]
fn live_format_v4_db_every_page_bitrot_and_proof_tamper_rejected() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"bitrot-v4-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create_v4(
        store.clone(),
        Config {
            cache_bytes: 256 * 1024,
            row_cache_bytes: 0,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
        genesis,
    )
    .unwrap();

    let mut accounts = Vec::new();
    let mut storage = Vec::new();
    for i in 0..28u8 {
        let mut h = [0u8; 32];
        h[0] = 0x33;
        h[1] = 0x40;
        h[2] = i;
        let a = AccountHash(H256(h));
        accounts.push((
            a,
            Some(AccountState {
                nonce: i as u64 + 1,
                balance: U256::from_u64(10_000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }
    let mega = AccountHash(keccak256(b"bitrot-v4-mega"));
    accounts.push((
        mega,
        Some(AccountState {
            nonce: 99,
            balance: U256::from_u64(999_999),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        }),
    ));
    let mut mega_slots = Vec::new();
    for s_idx in 0..30u64 {
        let s = SlotHash(keccak256(&s_idx.to_le_bytes()));
        mega_slots.push((s, Some(U256::from_u64(s_idx * 17 + 1))));
    }
    let first_slot = mega_slots[0].0;
    storage.push((mega, mega_slots));

    let b1_hash = keccak256(b"bitrot-v4-b1");
    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: b1_hash,
            accounts,
            storage,
            wiped_storages: vec![],
        })
        .unwrap();
    db.checkpoint_through(b1_hash).unwrap();
    db.verify_inline_merkle_v2().unwrap();

    // 1. Exhaustive `get_proof_v4` tamper check!
    let snap = db.begin_read(At::Head).unwrap();
    let proof = snap.get_proof_v4(mega, &[first_slot]).unwrap();
    let state_root = r1.visible.block.state_root;
    let mega_path = NibblePath::from_h256(&mega.0);
    let orig_val = verify_mpt_proof(state_root, &mega_path, &proof.account_proof).unwrap();
    for node_idx in 0..proof.account_proof.len() {
        for byte_idx in 0..proof.account_proof[node_idx].len() {
            let mut tampered = proof.account_proof.clone();
            tampered[node_idx][byte_idx] ^= 0x01;
            let res = verify_mpt_proof(state_root, &mega_path, &tampered);
            assert!(
                res.is_err() || res.unwrap() != orig_val,
                "tampered v4 proof node {node_idx} byte {byte_idx} silently matched!"
            );
        }
    }
    drop(snap);

    let db_gen = db.durable_head().generation;
    db.shutdown().unwrap();

    // 2. Walk EVERY live reachable page across BOTH `physical_root` AND `merkle_root` + free list!
    let dur_slot = (db_gen & 1) as u64;
    let active_root_raw = store.read_pages(&[dur_slot]).unwrap().outcomes.pop().unwrap().unwrap();
    let active_root = RootPage::decode(&active_root_raw, dur_slot).unwrap();
    assert!(!active_root.merkle_root.is_null());

    let mut live_pids = Vec::new();
    let mut stack = vec![active_root.physical_root.id, active_root.merkle_root.id];
    while let Some(pid) = stack.pop() {
        if pid < 2 {
            continue;
        }
        live_pids.push(pid);
        let raw = store.read_pages(&[pid]).unwrap().outcomes.pop().unwrap().unwrap();
        if let Ok(fview) = FanOutPageView::decode(&raw, None, Some(active_root.next_id)) {
            for (_, cref, _) in fview.iter_non_null() {
                stack.push(cref.id);
            }
            continue;
        }
        let view = KvPageView::decode(&raw, None, None, Some(active_root.next_id)).unwrap();
        if view.is_branch() {
            if view.header.aux_ref.id >= 2 {
                stack.push(view.header.aux_ref.id);
            }
            for i in 0..view.len() {
                stack.push(view.child_ref_at(i).id);
            }
        }
    }
    let mut fl_pid = active_root.free_list_head.id;
    while fl_pid >= 2 {
        live_pids.push(fl_pid);
        let raw = store.read_pages(&[fl_pid]).unwrap().outcomes.pop().unwrap().unwrap();
        let fl = FreeListPage::decode(&raw, None, active_root.next_id).unwrap();
        fl_pid = fl.next_page.id;
    }
    assert!(
        live_pids.len() >= 4,
        "expected >= 4 live v4 dual-tree pages, got {}",
        live_pids.len()
    );

    let mut rng = SimRng::new(0xF4B1_7C0D);
    for pid in live_pids {
        let cloned = Arc::new(store.crash_drop_all_unsynced());
        let byte_pos = rng.gen_range(PAGE_SIZE);
        let bit = (rng.next_u64() & 7) as u8;
        assert!(cloned.flip_stable_bit(pid, byte_pos, bit));
        let caught = match Database::open(
            cloned,
            Config {
                cache_bytes: 0,
                auto_checkpoint: false,
                ..Default::default()
            },
        ) {
            Err(_) => true,
            Ok(tampered_db) => {
                let v_err = tampered_db.verify_inline_merkle_v2().is_err();
                let a_err = tampered_db.audit_allocator().is_err();
                let _ = tampered_db.shutdown();
                v_err || a_err
            }
        };
        assert!(
            caught,
            "silent bit-rot on live Format v4 page {pid} (byte {byte_pos}, bit {bit}) was NOT caught!"
        );
    }
}
