use bytes::Bytes;
use ethrexdb::codec::{
    AccountState, CodecError, FlatAccountRow, FlatStorageRow, NodeKind, NodeValue, StorageNodeRow,
};
use ethrexdb::diff::{encode_mpt_branch_rlp, encode_mpt_leaf_rlp};
use ethrexdb::key::{
    AccountHash, DbKey, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256, NibblePath, SlotHash, U256,
    keccak256,
};
use ethrexdb::page::{
    AlignedPage, FreeExtent, FreeListPage, KvPageView, MAX_EXTENTS_PER_PAGE, PAGE_SIZE, PageError,
    PageKind, PageRef, RootPage, encode_branch_page, encode_data_page,
};

#[test]
fn crc32c_and_ethereum_constants_match_spec() {
    // ARCHITECTURE.md §2 check vector
    assert_eq!(crc32c::crc32c(b"123456789"), 0xe306_9283);
    assert_eq!(keccak256(&[0x80]), EMPTY_TRIE_HASH);
    assert_eq!(keccak256(&[]), EMPTY_KECCAK_HASH);
}

#[test]
fn canonical_account_rlp_golden_vectors_match_ethrex_common() {
    // Default account: RLP([0, 0, EMPTY_TRIE_HASH, EMPTY_KECCAK_HASH])
    // Payload: 0x80 (1) + 0x80 (1) + 0xa0||32B (33) + 0xa0||32B (33) = 68 bytes (>55 => 0xf8 0x44)
    let default_acct = AccountState::default();
    let rlp = default_acct.encode_rlp();
    assert_eq!(rlp.len(), 70);
    assert_eq!(rlp[0], 0xf8);
    assert_eq!(rlp[1], 68);
    assert_eq!(rlp[2], 0x80); // nonce 0
    assert_eq!(rlp[3], 0x80); // balance 0
    assert_eq!(rlp[4], 0xa0); // 32B string
    assert_eq!(&rlp[5..37], EMPTY_TRIE_HASH.as_bytes());
    assert_eq!(rlp[37], 0xa0); // 32B string
    assert_eq!(&rlp[38..70], EMPTY_KECCAK_HASH.as_bytes());
    assert_eq!(AccountState::decode_rlp(&rlp).unwrap(), default_acct);

    // Non-default account with nonce=1, balance=0x0100, custom storage_root and code_hash
    let custom = AccountState {
        nonce: 1,
        balance: U256::from_u64(0x0100),
        storage_root: H256([0x11; 32]),
        code_hash: H256([0x22; 32]),
    };
    let rlp2 = custom.encode_rlp();
    // Payload: 0x01 (1) + 0x82 0x01 0x00 (3) + 33 + 33 = 70 bytes => 0xf8 0x46
    assert_eq!(rlp2[0], 0xf8);
    assert_eq!(rlp2[1], 70);
    assert_eq!(rlp2[2], 0x01);
    assert_eq!(&rlp2[3..6], &[0x82, 0x01, 0x00]);
    assert_eq!(AccountState::decode_rlp(&rlp2).unwrap(), custom);
}

#[test]
fn slim_account_all_flag_combos_and_rejections() {
    // All-default account must be exact 3 bytes `00 00 00`
    let def = AccountState::default();
    assert_eq!(def.encode_slim_to_vec(), vec![0x00, 0x00, 0x00]);
    assert_eq!(AccountState::decode_slim(&[0, 0, 0]).unwrap(), def);

    // Literal zero hash is DISTINCT from default hash (must set flag bits!)
    let zero_hashes = AccountState {
        nonce: u64::MAX,
        balance: U256::MAX,
        storage_root: H256::ZERO,
        code_hash: H256::ZERO,
    };
    let enc = zero_hashes.encode_slim_to_vec();
    assert_eq!(enc[0], 0x03);
    assert_eq!(enc[1], 8);
    assert_eq!(enc[2], 32);
    assert_eq!(enc.len(), 3 + 8 + 32 + 32 + 32);
    assert_eq!(AccountState::decode_slim(&enc).unwrap(), zero_hashes);

    // All 4 flag combinations round-trip
    for flags in 0u8..4 {
        let acct = AccountState {
            nonce: if flags & 1 != 0 { 42 } else { 0 },
            balance: if flags & 2 != 0 {
                U256::from_u128(1_000_000_000_000_000_000)
            } else {
                U256::ZERO
            },
            storage_root: if flags & 1 != 0 {
                H256([0xab; 32])
            } else {
                EMPTY_TRIE_HASH
            },
            code_hash: if flags & 2 != 0 {
                H256([0xcd; 32])
            } else {
                EMPTY_KECCAK_HASH
            },
        };
        let bytes = acct.encode_slim_to_vec();
        assert_eq!(bytes[0], flags);
        assert_eq!(AccountState::decode_slim(&bytes).unwrap(), acct);
    }

    // Reject unknown flags
    assert_eq!(
        AccountState::decode_slim(&[0x04, 0, 0]),
        Err(CodecError::UnknownSlimFlags(0x04))
    );
    // Reject leading zero in nonce
    assert_eq!(
        AccountState::decode_slim(&[0x00, 2, 0, 0x00, 0x01]),
        Err(CodecError::LeadingZero)
    );
    // Reject leading zero in balance
    assert_eq!(
        AccountState::decode_slim(&[0x00, 0, 2, 0x00, 0xff]),
        Err(CodecError::LeadingZero)
    );
    // Reject explicit default storage root
    let mut bad_sr = vec![0x01, 0, 0];
    bad_sr.extend_from_slice(EMPTY_TRIE_HASH.as_bytes());
    assert_eq!(
        AccountState::decode_slim(&bad_sr),
        Err(CodecError::ExplicitDefaultStorageRoot)
    );
    // Reject explicit default code hash
    let mut bad_ch = vec![0x02, 0, 0];
    bad_ch.extend_from_slice(EMPTY_KECCAK_HASH.as_bytes());
    assert_eq!(
        AccountState::decode_slim(&bad_ch),
        Err(CodecError::ExplicitDefaultCodeHash)
    );
    // Reject trailing bytes
    assert_eq!(
        AccountState::decode_slim(&[0, 0, 0, 0x99]),
        Err(CodecError::TrailingBytes(1))
    );

    // Reject zero flat storage value
    assert_eq!(
        FlatStorageRow {
            storage_generation: 1,
            value: U256::ZERO
        }
        .encode(),
        Err(CodecError::ZeroStorageValue)
    );
}

#[test]
fn nibble_paths_prefixes_and_equal_path_different_tags() {
    // Test prefix lengths 0, 1, 63, 64, 65, 127, 128
    for &len in &[0usize, 1, 63, 64, 65, 127, 128] {
        let nibs: Vec<u8> = (0..len).map(|i| ((i * 7 + 3) % 16) as u8).collect();
        let path = NibblePath::from_nibbles(&nibs).unwrap();
        assert_eq!(path.len(), len);
        assert_eq!(path.to_nibbles(), nibs);
        let rt = NibblePath::from_packed_checked(path.packed_bytes(), len).unwrap();
        assert_eq!(rt, path);

        // Odd + odd / odd + even concatenation round-trips
        if len >= 2 {
            let split = len / 2;
            let p1 = path.slice(0, split);
            let p2 = path.slice(split, len);
            assert_eq!(p1.concat(&p2).unwrap(), path);
        }
    }

    // Equal path (64 nibbles) with tags 0, 1, 2 on the same DataPage!
    let acct = AccountHash(H256([0x42; 32]));
    let k0 = DbKey::state_node(NibblePath::from_account(acct)).unwrap();
    let k1 = DbKey::flat_account(acct);
    let k2 = DbKey::storage_node(acct, NibblePath::empty()).unwrap();
    let k3 = DbKey::flat_storage(acct, SlotHash(H256([0x99; 32])));
    assert!(k0 < k1 && k1 < k2 && k2 < k3);

    // Shortest fence for identical path / different tag must preserve exact key + tag
    assert_eq!(DbKey::shortest_fence(&k0, &k1), k1);
    assert_eq!(DbKey::shortest_fence(&k1, &k2), k2);

    let v0 = NodeValue::empty_root().encode();
    let v1 = FlatAccountRow {
        storage_generation: 7,
        account: AccountState::default(),
    }
    .encode();
    let v2 = StorageNodeRow {
        storage_generation: 7,
        node: NodeValue::empty_root(),
    }
    .encode();
    let v3 = FlatStorageRow {
        storage_generation: 7,
        value: U256::from_u64(12345),
    }
    .encode()
    .unwrap();

    let entries: Vec<(DbKey, &[u8])> = vec![(k0, &v0), (k1, &v1), (k2, &v2), (k3, &v3)];
    let page = encode_data_page(PageRef::new(5, 2), &entries).unwrap();
    let view = KvPageView::decode(&page, Some(PageRef::new(5, 2)), Some(PageKind::Data), Some(10))
        .unwrap();
    assert_eq!(view.prefix.len(), 64); // common prefix of all 4 keys is A (64 nibbles)
    assert_eq!(view.get(&k0).unwrap(), v0.as_slice());
    assert_eq!(view.get(&k1).unwrap(), v1.as_slice());
    assert_eq!(view.get(&k2).unwrap(), v2.as_slice());
    assert_eq!(view.get(&k3).unwrap(), v3.as_slice());
}

#[test]
fn golden_pages_and_malformed_rejections() {
    // 1. RootPage golden structure & mutations
    let root = RootPage {
        generation: 4,
        db_uuid: [0x11; 16],
        genesis_hash: H256([0x22; 32]),
        block_number: 100,
        block_hash: H256([0x33; 32]),
        state_root: EMPTY_TRIE_HASH,
        physical_root: PageRef::new(2, 4),
        free_list_head: PageRef::new(3, 4),
        next_id: 10,
        merkle_root: PageRef::NULL,
    };
    let page = root.encode().unwrap();
    assert_eq!(&page.0[0..8], b"ETHRXDB\0");
    assert_eq!(RootPage::decode(&page, 0).unwrap(), root);
    // Slot parity mismatch (gen 4 cannot live in slot 1)
    assert!(matches!(
        RootPage::decode(&page, 1),
        Err(PageError::RootSlotParity { .. })
    ));

    // Corrupt a byte -> CRC mismatch
    let mut bad_crc = page.clone();
    bad_crc.0[200] ^= 0x01;
    assert!(matches!(
        RootPage::decode(&bad_crc, 0),
        Err(PageError::CrcMismatch { .. })
    ));

    // Set unknown required feature bit + recompute CRC -> UnsupportedFeatures
    let mut bad_feat = page.clone();
    bad_feat.0[20] = 1;
    let new_crc = ethrexdb::page::page_crc32c(&bad_feat.0, 16);
    bad_feat.0[16..20].copy_from_slice(&new_crc.to_le_bytes());
    assert_eq!(
        RootPage::decode(&bad_feat, 0),
        Err(PageError::UnsupportedFeatures(1))
    );

    // 2. BranchPage golden & birth_generation / bounds / fence mutations
    let fence = DbKey::flat_account(AccountHash(H256([0x80; 32])));
    let bp = encode_branch_page(
        1,
        PageRef::new(7, 3),
        PageRef::new(2, 1),
        &[(fence, PageRef::new(4, 3))],
    )
    .unwrap();
    let bview =
        KvPageView::decode(&bp, Some(PageRef::new(7, 3)), Some(PageKind::Branch), Some(10))
            .unwrap();
    assert_eq!(
        bview.child_for(&DbKey::flat_account(AccountHash(H256([0x7f; 32])))),
        PageRef::new(2, 1)
    );
    assert_eq!(bview.child_for(&fence), PageRef::new(4, 3));
    // Expected birth_generation mismatch rejected
    assert!(matches!(
        KvPageView::decode(&bp, Some(PageRef::new(7, 4)), Some(PageKind::Branch), Some(10)),
        Err(PageError::PageRefMismatch { .. })
    ));
    // Child out of bounds rejected
    assert!(matches!(
        KvPageView::decode(&bp, Some(PageRef::new(7, 3)), Some(PageKind::Branch), Some(4)),
        Err(PageError::PageRefOutOfBounds { .. })
    ));

    // 3. FreeListPage golden (full 168 extents) & invalid extent rejections
    let extents: Vec<FreeExtent> = (0..MAX_EXTENTS_PER_PAGE as u64)
        .map(|i| FreeExtent {
            first_id: 10 + i * 2,
            page_count: 1,
            death_generation: 1,
        })
        .collect();
    let fl = FreeListPage {
        own_ref: PageRef::new(3, 4),
        next_page: PageRef::NULL,
        extents: extents.clone(),
    };
    let fl_page = fl.encode().unwrap();
    assert_eq!(fl_page.0[14..16], (PAGE_SIZE as u16).to_le_bytes()); // lo == 4096 when 168 extents!
    let fl_dec = FreeListPage::decode(&fl_page, Some(PageRef::new(3, 4)), 500).unwrap();
    assert_eq!(fl_dec.extents, extents);

    // Mutate extent count to 0 length and recompute CRC -> InvalidFreeExtent
    let mut bad_fl = fl_page.clone();
    bad_fl.0[64 + 8..64 + 16].fill(0);
    let crc = ethrexdb::page::page_crc32c(&bad_fl.0, 8);
    bad_fl.0[8..12].copy_from_slice(&crc.to_le_bytes());
    assert!(matches!(
        FreeListPage::decode(&bad_fl, Some(PageRef::new(3, 4)), 500),
        Err(PageError::InvalidFreeExtent(0))
    ));

    // 4. NodeValue branch & leaf encoding
    let leaf = encode_mpt_leaf_rlp(&[1, 2, 3], &[0xaa, 0xbb]);
    let nv_leaf = NodeValue::from_rlp(leaf.clone()).unwrap();
    assert_eq!(nv_leaf.kind, NodeKind::Leaf);
    assert_eq!(nv_leaf.child_bitmap, 0);
    assert_eq!(NodeValue::decode(&nv_leaf.encode()).unwrap(), nv_leaf);

    let mut children: [Option<&[u8]>; 16] = [None; 16];
    children[2] = Some(&leaf);
    children[15] = Some(&leaf);
    let branch = encode_mpt_branch_rlp(&children);
    let nv_branch = NodeValue::from_rlp(branch).unwrap();
    assert_eq!(nv_branch.kind, NodeKind::Branch);
    assert_eq!(nv_branch.child_bitmap, (1 << 2) | (1 << 15));
    assert_eq!(NodeValue::decode(&nv_branch.encode()).unwrap(), nv_branch);
    let _ = AlignedPage::zeroed();
    let _ = Bytes::new();
}

use proptest::prelude::*;

proptest! {
    #[test]
    fn prop_slim_and_rlp_account_roundtrip(
        nonce in any::<u64>(),
        balance_bytes in any::<[u8; 32]>(),
        use_custom_sr in any::<bool>(),
        use_custom_ch in any::<bool>(),
        sr_bytes in any::<[u8; 32]>(),
        ch_bytes in any::<[u8; 32]>(),
    ) {
        let acct = AccountState {
            nonce,
            balance: U256(balance_bytes),
            storage_root: if use_custom_sr { H256(sr_bytes) } else { EMPTY_TRIE_HASH },
            code_hash: if use_custom_ch { H256(ch_bytes) } else { EMPTY_KECCAK_HASH },
        };
        let slim = acct.encode_slim_to_vec();
        prop_assert_eq!(AccountState::decode_slim(&slim).unwrap(), acct);
        let rlp = acct.encode_rlp();
        prop_assert_eq!(AccountState::decode_rlp(&rlp).unwrap(), acct);
    }

    #[test]
    fn prop_shortest_fence_strictly_separates(
        a_nibs in proptest::collection::vec(0u8..16, 0..=128),
        b_nibs in proptest::collection::vec(0u8..16, 0..=128),
        a_tag in 0u8..4,
        b_tag in 0u8..4,
    ) {
        let k1 = DbKey {
            path: NibblePath::from_nibbles(&a_nibs).unwrap(),
            tag: ethrexdb::KeyTag::try_from(a_tag).unwrap(),
        };
        let k2 = DbKey {
            path: NibblePath::from_nibbles(&b_nibs).unwrap(),
            tag: ethrexdb::KeyTag::try_from(b_tag).unwrap(),
        };
        if k1 != k2 {
            let (lo, hi) = if k1 < k2 { (k1, k2) } else { (k2, k1) };
            let fence = DbKey::shortest_fence(&lo, &hi);
            prop_assert!(lo < fence);
            prop_assert!(fence <= hi);
        }
    }
}
