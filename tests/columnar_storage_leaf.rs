#![forbid(unsafe_code)]

use std::sync::Arc;

use ethrexdb::alloc::audit_partition;
use ethrexdb::codec::{AccountState, FlatAccountRow, FlatStorageRow};
use ethrexdb::page::{
    AlignedPage, FORMAT_MAJOR_V5, FORMAT_MAJOR_V6, FanOutPageView, KvPageView, ORDINARY_HEADER_LEN,
    PAGE_SIZE, PageError, PageKind, PageRef, ROOT_FEATURE_V6_COLUMNAR_STORAGE_LEAF,
    ROOT_FEATURE_V6_LOCAL_SINGLETON_REFS, ROOT_FEATURES_V6_ALL, RootPage, encode_data_v5_page,
    encode_data_v6_page, encoded_data_page_bytes_for_format, encoded_data_v6_page_bytes,
    page_crc32c,
};
use ethrexdb::{
    AccountHash, At, BulkConfig, BulkError, BulkFlatAccount, Config, Database, DbKey,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexStateStore, FaultInjectingMemoryStore,
    FlatBlockUpdate, H256, KeyTag, NibblePath, PageStore, PosixFileStore, SlotHash, U256,
    keccak256, verify_mpt_proof,
};

fn test_acct(seed: &str) -> AccountHash {
    AccountHash(keccak256(seed.as_bytes()))
}

fn test_slot(seed: &str) -> SlotHash {
    SlotHash(keccak256(seed.as_bytes()))
}

fn u256_wei(eth_units: u64) -> U256 {
    let mut b = [0u8; 32];
    b[8..16].copy_from_slice(&eth_units.to_be_bytes());
    U256(b)
}

fn u256_fixed_len(len: usize, seed: u64) -> U256 {
    assert!((1..=32).contains(&len));
    let h = keccak256(&seed.to_le_bytes()).0;
    let mut b = [0u8; 32];
    b[32 - len..].copy_from_slice(&h[..len]);
    // Guarantee minimal big-endian representation (leading byte != 0) and non-zero trailing byte.
    if b[32 - len] == 0 {
        b[32 - len] = 0x11;
    }
    if b[31] == 0 {
        b[31] = 0x22;
    }
    U256(b)
}

fn resign_ordinary_crc(page: &mut AlignedPage) {
    let crc = page_crc32c(&page.0, 8);
    page.0[8..12].copy_from_slice(&crc.to_le_bytes());
}

fn make_storage_entries(
    owner: AccountHash,
    sgen: u64,
    slot_prefix: &[u8],
    count: usize,
    mut make_val: impl FnMut(usize) -> U256,
) -> Vec<(DbKey, Vec<u8>)> {
    let mut entries: Vec<(DbKey, Vec<u8>)> = (0..count)
        .map(|i| {
            let mut sb = keccak256(&format!("col-slot-{i}").into_bytes()).0;
            sb[..slot_prefix.len()].copy_from_slice(slot_prefix);
            // For very long slot prefixes (e.g. 30B), embed deterministic unique suffix in last 2B.
            if slot_prefix.len() >= 28 {
                sb[30..32].copy_from_slice(&(i as u16).to_be_bytes());
            }
            let row = FlatStorageRow {
                storage_generation: sgen,
                value: make_val(i),
            };
            (DbKey::flat_storage(owner, SlotHash(H256(sb))), row.encode().unwrap())
        })
        .collect();
    entries.sort_by_key(|(k, _)| *k);
    entries.dedup_by_key(|(k, _)| *k);
    assert_eq!(entries.len(), count);
    entries
}

/// Assert 100% semantic equivalence between a Columnar v6 view and a standard DataV5 reference view.
fn assert_columnar_matches_v5_reference(
    own_ref: PageRef,
    entries: &[(DbKey, Vec<u8>)],
    expected_sgen: u64,
) {
    let slices: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let est_v6 = encoded_data_v6_page_bytes(slices.len(), |i| slices[i]).unwrap();
    let est_v5 = encoded_data_page_bytes_for_format(true, slices.len(), |i| slices[i]);

    assert!(
        est_v6 < est_v5,
        "Columnar v6 ({est_v6} B) MUST be strictly smaller than DataV5 ({est_v5} B) for n={}",
        entries.len()
    );

    let page_v6 = encode_data_v6_page(own_ref, &slices).expect("encode columnar v6");
    let view_v6 = KvPageView::decode(&page_v6, Some(own_ref), Some(PageKind::DataV5), Some(1000))
        .expect("decode columnar v6");
    assert!(view_v6.is_columnar_storage());
    assert_eq!(view_v6.owner_dict_len(), 0);
    assert_eq!(view_v6.len(), entries.len());
    assert_eq!(
        view_v6.occupied_bytes(),
        est_v6,
        "encoded_data_v6_page_bytes MUST be 100% byte-identical to encode_data_v6_page"
    );

    // Cached fast-path constructors must agree 100%.
    let cached1 = KvPageView::from_verified_cached(&page_v6).unwrap();
    let cached2 = KvPageView::from_verified_cached_checked(&page_v6, own_ref).unwrap();
    assert!(cached1.is_columnar_storage());
    assert!(cached2.is_columnar_storage());
    assert_eq!(cached1.to_data_entries(), entries);
    assert_eq!(cached2.to_data_entries(), entries);
    assert!(view_v6.verify_local_singleton_hashes().is_ok());

    // Verify every single entry via all KvPageView accessors.
    for (i, (k, expected_v)) in entries.iter().enumerate() {
        assert_eq!(view_v6.key_at(i), *k);
        assert_eq!(view_v6.entry_tag(i), KeyTag::FlatStorage);
        assert_eq!(view_v6.value_cow(i).as_ref(), expected_v.as_slice());
        view_v6.with_value_at(i, |v| assert_eq!(v, expected_v.as_slice()));
        let got = view_v6.get_with(k, |opt| opt.map(|s| s.to_vec()));
        assert_eq!(got.as_deref(), Some(expected_v.as_slice()));
        assert_eq!(view_v6.lower_bound(k), i);
        assert_eq!(view_v6.upper_bound_from(0, k), i + 1);
        assert_eq!(view_v6.upper_bound_from(i, k), i + 1);

        let expected_row = FlatStorageRow::decode(expected_v).unwrap();
        let (slot_np, val_u256) = view_v6
            .decode_flat_storage_at(i, expected_sgen)
            .unwrap()
            .expect("matching sgen");
        assert_eq!(slot_np, k.path.slice(64, 128));
        assert_eq!(val_u256, expected_row.value);
        assert_eq!(
            view_v6
                .decode_flat_storage_at(i, expected_sgen.wrapping_add(1))
                .unwrap(),
            None
        );
    }

    // Verify `for_each_flat_storage_in_range` matches entry-by-entry `decode_flat_storage_at`
    // across full range, sub-ranges crossing 32-entry checkpoints, gen mismatch, and early stop!
    {
        let mut collected = Vec::new();
        view_v6
            .for_each_flat_storage_in_range(0, entries.len(), expected_sgen, |sp, v| {
                collected.push((sp, v));
                true
            })
            .unwrap();
        assert_eq!(collected.len(), entries.len());
        for (i, (sp, v)) in collected.iter().enumerate() {
            let exp_row = FlatStorageRow::decode(&entries[i].1).unwrap();
            assert_eq!(*sp, entries[i].0.path.slice(64, 128));
            assert_eq!(*v, exp_row.value);
        }
        if entries.len() > 35 {
            let mut sub = Vec::new();
            view_v6
                .for_each_flat_storage_in_range(17, 35, expected_sgen, |sp, v| {
                    sub.push((sp, v));
                    true
                })
                .unwrap();
            assert_eq!(sub, collected[17..35]);
        }
        let mut early = Vec::new();
        view_v6
            .for_each_flat_storage_in_range(0, entries.len(), expected_sgen, |sp, v| {
                early.push((sp, v));
                false
            })
            .unwrap();
        assert_eq!(early, collected[..1]);
        let mut mismatch = Vec::new();
        view_v6
            .for_each_flat_storage_in_range(0, entries.len(), expected_sgen.wrapping_add(1), |sp, v| {
                mismatch.push((sp, v));
                true
            })
            .unwrap();
        assert!(mismatch.is_empty());
    }

    // If standard DataV5 also fits in 4 KiB, cross-check lower_bound / upper_bound_from across
    // synthetic probe keys of every path length and KeyTag!
    if est_v5 <= PAGE_SIZE {
        let page_v5 = encode_data_v5_page(own_ref, &slices).expect("encode ref DataV5");
        let view_v5 = KvPageView::decode(&page_v5, Some(own_ref), None, Some(1000)).unwrap();
        assert!(!view_v5.is_columnar_storage());

        let owner = AccountHash(H256(entries[0].0.path.packed_bytes()[..32].try_into().unwrap()));
        let other_lo = AccountHash(H256([0x00; 32]));
        let other_hi = AccountHash(H256([0xFF; 32]));

        let mut probes: Vec<DbKey> = vec![
            DbKey::flat_account(owner),
            DbKey::flat_account(other_lo),
            DbKey::flat_account(other_hi),
            DbKey::storage_range_bounds(owner).0,
            DbKey::storage_range_bounds(owner).1,
            DbKey::state_merkle_anchor(NibblePath::from_nibbles(&[0x0, 0x1]).unwrap()).unwrap(),
            DbKey::storage_merkle_anchor(owner, NibblePath::empty()).unwrap(),
            DbKey::storage_merkle_anchor(owner, NibblePath::from_nibbles(&[0x0]).unwrap()).unwrap(),
            DbKey::storage_merkle_anchor(owner, NibblePath::from_nibbles(&[0x8]).unwrap()).unwrap(),
            DbKey::storage_merkle_anchor(owner, NibblePath::from_nibbles(&[0xf]).unwrap()).unwrap(),
            DbKey::flat_storage(owner, SlotHash(H256([0x00; 32]))),
            DbKey::flat_storage(owner, SlotHash(H256([0xFF; 32]))),
            DbKey::flat_storage(other_lo, SlotHash(H256([0x55; 32]))),
            DbKey::flat_storage(other_hi, SlotHash(H256([0x55; 32]))),
        ];
        // Add same-path StorageNode (tag 2) and odd/even prefix StorageMerkleAnchors derived from actual entries!
        for &idx in &[0usize, entries.len() / 2, entries.len() - 1] {
            let ek = entries[idx].0;
            probes.push(DbKey {
                path: ek.path,
                tag: KeyTag::StorageNode,
            });
            for nib_len in [1usize, 2, 3, 4, 5, 16, 63] {
                probes.push(
                    DbKey::storage_merkle_anchor(owner, ek.path.slice(64, 64 + nib_len)).unwrap(),
                );
            }
            // Synthesize neighbor slot right before/after ek.
            let mut prev_slot: [u8; 32] = ek.path.packed_bytes()[32..64].try_into().unwrap();
            prev_slot[31] = prev_slot[31].wrapping_sub(1);
            probes.push(DbKey::flat_storage(owner, SlotHash(H256(prev_slot))));
            let mut next_slot: [u8; 32] = ek.path.packed_bytes()[32..64].try_into().unwrap();
            next_slot[31] = next_slot[31].wrapping_add(1);
            probes.push(DbKey::flat_storage(owner, SlotHash(H256(next_slot))));
        }

        for probe in &probes {
            assert_eq!(
                view_v6.get_with(probe, |v| v.map(|b| b.to_vec())),
                view_v5.get_with(probe, |v| v.map(|b| b.to_vec())),
                "get_with mismatch for probe {probe:?}"
            );
            assert_eq!(
                view_v6.lower_bound(probe),
                view_v5.lower_bound(probe),
                "lower_bound mismatch for probe {probe:?}"
            );
            for start in [0usize, 1, entries.len() / 2, entries.len()] {
                assert_eq!(
                    view_v6.upper_bound_from(start, probe),
                    view_v5.upper_bound_from(start, probe),
                    "upper_bound_from(start={start}) mismatch for probe {probe:?}"
                );
            }
        }
    }
}

#[test]
fn columnar_fixed_and_var_modes_exact_size_and_full_api_roundtrip() {
    let own_ref = PageRef::new(77, 3);
    let owner = test_acct("columnar-mega-usdt");

    // 1. Mode 0 (FixedVal): 1B, 8B, 20B, 32B values across boundary entry counts & generations.
    for &(val_len, count, sgen) in &[
        (1usize, 2usize, 1u64),
        (1, 32, 1),
        (1, 33, 1),
        (1, 64, 2),
        (1, 65, 1),
        (1, 115, 1),
        (8, 80, 1),
        (20, 72, 1),
        (32, 60, 1),
        (32, 55, 0),
        (16, 65, 16_384),
        (8, 70, u64::MAX),
    ] {
        let entries = make_storage_entries(owner, sgen, &[], count, |i| {
            u256_fixed_len(val_len, (i as u64 + 1) * 97 + val_len as u64)
        });
        assert_columnar_matches_v5_reference(own_ref, &entries, sgen);
    }

    // 2. Mode 1 (VarVal): mixed value widths + wei trailing-zero trimming across checkpoints (32, 64, 96).
    for &(count, sgen) in &[(2usize, 1u64), (31, 1), (32, 1), (33, 1), (64, 1), (65, 2), (96, 1), (97, u64::MAX)] {
        let entries = make_storage_entries(owner, sgen, &[0xAB, 0xCD], count, |i| match i % 5 {
            0 => U256::from_u64(1),                         // 1B
            1 => U256::from_u64(0x1200),                    // 2B, tz=1 (untrimmed)
            2 => U256::from_u64(0x12_0000),                 // 3B, tz=2 (trimmed)
            3 => u256_wei((i as u64 + 1) * 13),             // 24B, tz=16 (trimmed)
            _ => u256_fixed_len(20, i as u64 + 500),        // 20B address
        });
        assert_columnar_matches_v5_reference(own_ref, &entries, sgen);
    }

    // 3. Odd raw nibble LCP (e.g. 65 nibbles = 32B owner + 1 shared slot nibble): rounds down cleanly
    //    to 64 nibbles (even byte prefix) saving 1 header byte vs DataV5 and remaining byte-aligned!
    {
        let mut entries: Vec<(DbKey, Vec<u8>)> = (0u8..40)
            .map(|i| {
                let mut sb = keccak256(&[b'o', i]).0;
                // Force high nibble of byte 0 to 0xA while varying low nibble across 0x0..0xF.
                sb[0] = 0xA0 | (i & 0x0F);
                let row = FlatStorageRow {
                    storage_generation: 1,
                    value: u256_fixed_len(8, i as u64 + 1),
                };
                (DbKey::flat_storage(owner, SlotHash(H256(sb))), row.encode().unwrap())
            })
            .collect();
        entries.sort_by_key(|(k, _)| *k);
        assert_columnar_matches_v5_reference(own_ref, &entries, 1);
        let slices: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let page = encode_data_v6_page(own_ref, &slices).unwrap();
        let view = KvPageView::decode(&page, Some(own_ref), None, None).unwrap();
        assert_eq!(view.header.prefix_nibbles, 64); // rounded down from 65 -> 64!
    }

    // 4. High-density 30-byte shared slot prefix -> key_stride=2, val_stride=1 -> 1,150 entries on ONE 4 KiB page!
    //    (Exceeds legacy DataV5 MAX_PAGE_ENTRIES = 1010!)
    {
        let prefix30 = [0x42u8; 30];
        let entries = make_storage_entries(owner, 1, &prefix30, 1150, |i| {
            U256::from_u64(((i % 250) + 1) as u64)
        });
        let slices: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let est_v6 = encoded_data_v6_page_bytes(slices.len(), |i| slices[i]).unwrap();
        assert!(est_v6 <= PAGE_SIZE, "1150 dense entries must fit in 4 KiB (got {est_v6})");
        assert_columnar_matches_v5_reference(own_ref, &entries, 1);
    }
}

#[test]
fn columnar_automatic_fallback_on_non_eligible_pages() {
    let own_ref = PageRef::new(88, 1);
    let owner_a = test_acct("fallback-owner-a");
    let owner_b = test_acct("fallback-owner-b");
    let slot0 = test_slot("s0");
    let slot1 = test_slot("s1");
    let v_gen1 = FlatStorageRow {
        storage_generation: 1,
        value: U256::from_u64(42),
    }
    .encode()
    .unwrap();
    let v_gen2 = FlatStorageRow {
        storage_generation: 2,
        value: U256::from_u64(42),
    }
    .encode()
    .unwrap();
    let acct_v = FlatAccountRow {
        storage_generation: 1,
        account: AccountState {
            nonce: 1,
            balance: U256::from_u64(100),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        },
    }
    .encode();

    type EntryList = Vec<(DbKey, Vec<u8>)>;
    let cases: Vec<(&str, EntryList)> = vec![
        ("empty", vec![]),
        ("singleton", vec![(DbKey::flat_storage(owner_a, slot0), v_gen1.clone())]),
        (
            "mixed_owners",
            vec![
                (DbKey::flat_storage(owner_a, slot0), v_gen1.clone()),
                (DbKey::flat_storage(owner_b, slot1), v_gen1.clone()),
            ],
        ),
        (
            "mixed_generations",
            vec![
                (DbKey::flat_storage(owner_a, slot0), v_gen1.clone()),
                (DbKey::flat_storage(owner_a, slot1), v_gen2.clone()),
            ],
        ),
        (
            "mixed_account_and_storage",
            vec![
                (DbKey::flat_account(owner_a), acct_v),
                (DbKey::flat_storage(owner_a, slot0), v_gen1.clone()),
                (DbKey::flat_storage(owner_a, slot1), v_gen1.clone()),
            ],
        ),
        (
            "non_canonical_leading_zero_payload",
            vec![
                (DbKey::flat_storage(owner_a, slot0), v_gen1.clone()),
                (
                    DbKey::flat_storage(owner_a, slot1),
                    vec![1, 0, 0, 0, 0, 0, 0, 0, 0, 1], // payload[0] == 0
                ),
            ],
        ),
        (
            "raw_short_value",
            vec![
                (DbKey::flat_storage(owner_a, slot0), v_gen1.clone()),
                (DbKey::flat_storage(owner_a, slot1), vec![1, 2, 3]),
            ],
        ),
    ];

    for (label, mut entries) in cases {
        entries.sort_by_key(|(k, _)| *k);
        let slices: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let est = encoded_data_v6_page_bytes(slices.len(), |i| slices[i]).unwrap();
        let page = encode_data_v6_page(own_ref, &slices).expect(label);
        let view = KvPageView::decode(&page, Some(own_ref), None, None).expect(label);
        assert!(
            !view.is_columnar_storage(),
            "{label}: must fall back cleanly to standard DataV5"
        );
        assert_eq!(view.occupied_bytes(), est, "{label}: exact size match");
        assert_eq!(view.to_data_entries(), entries, "{label}: roundtrip match");
    }
}

#[test]
fn columnar_corrupt_adversarial_fail_closed_matrix() {
    let own_ref = PageRef::new(99, 5);
    let owner = test_acct("corrupt-matrix-owner");

    // Base Mode 0 (FixedVal, 8B values, 40 entries, gen=1)
    let fixed_entries = make_storage_entries(owner, 1, &[], 40, |i| u256_fixed_len(8, i as u64 + 1));
    let fixed_slices: Vec<(DbKey, &[u8])> =
        fixed_entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let fixed_page = encode_data_v6_page(own_ref, &fixed_slices).unwrap();
    let fixed_view = KvPageView::decode(&fixed_page, Some(own_ref), None, None).unwrap();
    assert!(fixed_view.is_columnar_storage());

    // Base Mode 1 (VarVal, 70 entries -> 2 checkpoints at 32 & 64, mixed lengths + tz, gen=2)
    let var_entries = make_storage_entries(owner, 2, &[0x11], 70, |i| match i % 3 {
        0 => U256::from_u64(7),
        1 => u256_wei((i as u64 + 1) * 3),
        _ => u256_fixed_len(12, i as u64 + 50),
    });
    let var_slices: Vec<(DbKey, &[u8])> =
        var_entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let var_page = encode_data_v6_page(own_ref, &var_slices).unwrap();
    let var_view = KvPageView::decode(&var_page, Some(own_ref), None, None).unwrap();
    assert!(var_view.is_columnar_storage());

    // 1. Raw bit flips across page without recomputing CRC -> fail closed!
    {
        let mut p0 = var_page.clone();
        p0.0[0] ^= 0x01;
        assert!(matches!(
            KvPageView::decode(&p0, Some(own_ref), None, None),
            Err(PageError::InvalidMagic)
        ));
        let mut p4 = var_page.clone();
        p4.0[4] ^= 0x01;
        assert!(matches!(
            KvPageView::decode(&p4, Some(own_ref), None, None),
            Err(PageError::InvalidKind(_))
        ));
        for pos in [6usize, 64, 96, 97, 98, 200, 1500, PAGE_SIZE - 1] {
            let mut p = var_page.clone();
            p.0[pos] ^= 0x01;
            assert!(matches!(
                KvPageView::decode(&p, Some(own_ref), None, None),
                Err(PageError::CrcMismatch { .. })
            ));
        }
    }

    // 2. Entry count 0 or 1 with 0xFF sentinel (recomputed CRC) -> fail closed!
    for bad_n in [0u16, 1u16, u16::MAX] {
        let mut p = fixed_page.clone();
        p.0[12..14].copy_from_slice(&bad_n.to_le_bytes());
        resign_ordinary_crc(&mut p);
        assert!(
            KvPageView::decode(&p, Some(own_ref), None, None).is_err(),
            "entry_count={bad_n} must fail closed"
        );
    }

    // 3. Invalid prefix_nibbles (odd 65/127, <64, 128) -> InvalidPrefixLen!
    for bad_p in [0u8, 62, 65, 67, 127, 128] {
        let mut p = fixed_page.clone();
        p.0[7] = bad_p;
        // Put 0xFF at the new prefix_end to force entering columnar decoder.
        let pe = ORDINARY_HEADER_LEN + (bad_p as usize).div_ceil(2);
        p.0[pe] = 0xFF;
        resign_ordinary_crc(&mut p);
        assert!(
            KvPageView::decode(&p, Some(own_ref), None, None).is_err(),
            "prefix_nibbles={bad_p} must fail closed"
        );
    }

    // 4. col_flags reserved bit 0x80 and invalid val_stride 33..=63 -> fail closed!
    {
        let mut p = fixed_page.clone();
        p.0[ORDINARY_HEADER_LEN + 32 + 1] |= 0x80;
        resign_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::NonZeroPadding)
        ));

        for bad_vs in [33u8, 40, 63] {
            let mut p2 = fixed_page.clone();
            p2.0[ORDINARY_HEADER_LEN + 32 + 1] = bad_vs;
            resign_ordinary_crc(&mut p2);
            assert!(
                KvPageView::decode(&p2, Some(own_ref), None, None).is_err(),
                "val_stride={bad_vs} must fail closed"
            );
        }
    }

    // 5. Non-canonical sgen==1 with COL_FLAG_GEN_VARINT, or non-canonical trailing 0x00 varint -> fail closed!
    {
        let mut p = var_page.clone();
        let gen_off = ORDINARY_HEADER_LEN + 33 + 2;
        p.0[gen_off] = 1; // sgen=1 encoded as varint -> non-canonical!
        resign_ordinary_crc(&mut p);
        assert!(KvPageView::decode(&p, Some(own_ref), None, None).is_err());

        let mut p2 = var_page.clone();
        for b in &mut p2.0[gen_off..gen_off + 11] {
            *b = 0x80; // unterminated varint!
        }
        resign_ordinary_crc(&mut p2);
        assert!(KvPageView::decode(&p2, Some(own_ref), None, None).is_err());
    }

    // 6. Non-zero byte in [lo..hi) free space -> NonZeroPadding!
    {
        let mut p = fixed_page.clone();
        let lo = u16::from_le_bytes([p.0[14], p.0[15]]) as usize;
        p.0[lo] = 0x01;
        resign_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::NonZeroPadding)
        ));
    }

    // 7. Swapped & duplicate keys in key column -> KeysOutOfOrder!
    {
        let keys_start = ORDINARY_HEADER_LEN + 32 + 2;
        let stride = 32usize;
        let mut p_swap = fixed_page.clone();
        let k0 = p_swap.0[keys_start..keys_start + stride].to_vec();
        let k1 = p_swap.0[keys_start + stride..keys_start + 2 * stride].to_vec();
        p_swap.0[keys_start..keys_start + stride].copy_from_slice(&k1);
        p_swap.0[keys_start + stride..keys_start + 2 * stride].copy_from_slice(&k0);
        resign_ordinary_crc(&mut p_swap);
        assert!(matches!(
            KvPageView::decode(&p_swap, Some(own_ref), None, None),
            Err(PageError::KeysOutOfOrder(1))
        ));

        let mut p_dup = fixed_page.clone();
        p_dup.0[keys_start + stride..keys_start + 2 * stride].copy_from_slice(&k0);
        resign_ordinary_crc(&mut p_dup);
        assert!(matches!(
            KvPageView::decode(&p_dup, Some(own_ref), None, None),
            Err(PageError::KeysOutOfOrder(1))
        ));
    }

    // 8. Non-maximal even byte prefix (all keys share byte 0) -> InvalidPrefixLen!
    {
        let keys_start = ORDINARY_HEADER_LEN + 32 + 2;
        let stride = 32usize;
        let mut p = fixed_page.clone();
        for i in 0..40 {
            p.0[keys_start + i * stride] = 0x55;
            p.0[keys_start + i * stride + 1] = i as u8;
        }
        resign_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::InvalidPrefixLen(64))
        ));
    }

    // 9. Mode 0 (FixedVal): leading zero byte in a value & mismatched hi -> fail closed!
    {
        let hi = u16::from_le_bytes([fixed_page.0[16], fixed_page.0[17]]) as usize;
        let mut p_lz = fixed_page.clone();
        p_lz.0[hi] = 0x00; // non-minimal U256!
        resign_ordinary_crc(&mut p_lz);
        assert!(matches!(
            KvPageView::decode(&p_lz, Some(own_ref), None, None),
            Err(PageError::InvalidCellLayout { index: 0, .. })
        ));

        let mut p_hi = fixed_page.clone();
        p_hi.0[16..18].copy_from_slice(&((hi - 8) as u16).to_le_bytes());
        resign_ordinary_crc(&mut p_hi);
        assert!(matches!(
            KvPageView::decode(&p_hi, Some(own_ref), None, None),
            Err(PageError::InvalidDirectoryBounds { .. })
        ));
    }

    // 10. Mode 1 (VarVal): tampered val_ckpts, reserved val_meta bit, bad tz/body_len/leading-0/trailing-0!
    {
        let p_bytes = 33usize;
        let key_stride = 31usize;
        let keys_start = ORDINARY_HEADER_LEN + p_bytes + 2 + 1; // +1 for sgen=2 varint
        let meta_start = keys_start + 70 * key_stride;
        let ckpt_start = meta_start + 70;
        let hi = u16::from_le_bytes([var_page.0[16], var_page.0[17]]) as usize;

        // 10a. Tampered checkpoint 0 (+1, OOB 4095, u16::MAX)
        for bad_delta in [1u16, 4095u16, u16::MAX] {
            let mut p = var_page.clone();
            let orig = u16::from_le_bytes([p.0[ckpt_start], p.0[ckpt_start + 1]]);
            let bad = if bad_delta == 1 { orig + 1 } else { bad_delta };
            p.0[ckpt_start..ckpt_start + 2].copy_from_slice(&bad.to_le_bytes());
            resign_ordinary_crc(&mut p);
            assert!(matches!(
                KvPageView::decode(&p, Some(own_ref), None, None),
                Err(PageError::InvalidCellLayout { index: 32, .. })
            ));
        }

        // 10b. Reserved val_meta bit 0x40 -> NonZeroPadding
        {
            let mut p = var_page.clone();
            p.0[meta_start] |= 0x40;
            resign_ordinary_crc(&mut p);
            assert!(matches!(
                KvPageView::decode(&p, Some(own_ref), None, None),
                Err(PageError::NonZeroPadding)
            ));
        }

        // 10c. Invalid val_meta == 0 or 33 or 0x80 (tz with body_len=0) or 0x80|31 (body_len>30)
        for bad_m in [0u8, 33u8, 0x80u8, 0x80u8 | 31u8] {
            let mut p = var_page.clone();
            p.0[meta_start] = bad_m;
            resign_ordinary_crc(&mut p);
            assert!(
                KvPageView::decode(&p, Some(own_ref), None, None).is_err(),
                "val_meta=0x{bad_m:02x} must fail closed"
            );
        }

        // 10d. Corrupt tz-trimmed entry (index 1 has u256_wei -> tz=16): set tz=1, tz=31 (overflow>32),
        //      body[0]=0, body[last]=0 -> all MUST fail closed!
        let mut tz_idx = None;
        let mut tz_val_off = hi;
        for i in 0..70 {
            let m = var_page.0[meta_start + i];
            if (m & 0x80) != 0 {
                tz_idx = Some((i, tz_val_off, (m & 0x3f) as usize));
                break;
            }
            tz_val_off += m as usize;
        }
        let (ti, toff, b_len) = tz_idx.expect("must have tz-trimmed entry");
        // tz = 1 (< 2)
        {
            let mut p = var_page.clone();
            p.0[toff] = 1;
            resign_ordinary_crc(&mut p);
            assert!(matches!(
                KvPageView::decode(&p, Some(own_ref), None, None),
                Err(PageError::InvalidCellLayout { index, .. }) if index == ti
            ));
        }
        // tz = 32 (body_len + tz > 32)
        {
            let mut p = var_page.clone();
            p.0[toff] = 32;
            resign_ordinary_crc(&mut p);
            assert!(matches!(
                KvPageView::decode(&p, Some(own_ref), None, None),
                Err(PageError::InvalidCellLayout { index, .. }) if index == ti
            ));
        }
        // body[0] = 0 (leading zero)
        {
            let mut p = var_page.clone();
            p.0[toff + 1] = 0;
            resign_ordinary_crc(&mut p);
            assert!(matches!(
                KvPageView::decode(&p, Some(own_ref), None, None),
                Err(PageError::InvalidCellLayout { index, .. }) if index == ti
            ));
        }
        // body[last] = 0 (unstripped trailing zero)
        {
            let mut p = var_page.clone();
            p.0[toff + b_len] = 0;
            resign_ordinary_crc(&mut p);
            assert!(matches!(
                KvPageView::decode(&p, Some(own_ref), None, None),
                Err(PageError::InvalidCellLayout { index, .. }) if index == ti
            ));
        }
    }
}

/// Read the winning active `RootPage` + slot from `store`.
fn read_active_root(store: &dyn PageStore) -> (RootPage, u64, AlignedPage) {
    let b = store.read_pages(&[0, 1]).unwrap();
    let mut best: Option<(RootPage, u64, AlignedPage)> = None;
    for (slot, out) in b.outcomes.into_iter().enumerate() {
        if let Ok(p) = out
            && let Ok((rp, _)) = RootPage::decode_with_major(&p, slot as u64)
            && best.as_ref().is_none_or(|(b, _, _)| rp.generation > b.generation)
        {
            best = Some((rp, slot as u64, p.as_ref().clone()));
        }
    }
    best.expect("valid active root")
}

/// Walk `physical_root` and count `(total_leaves, columnar_leaves)` + first columnar `PageId`.
fn count_columnar_leaves(store: &dyn PageStore, root: &RootPage) -> (usize, usize, Option<u64>) {
    let mut stack = vec![root.physical_root];
    let mut total_leaves = 0usize;
    let mut col_leaves = 0usize;
    let mut first_col_pid = None;
    while let Some(pref) = stack.pop() {
        let p = store.read_pages(&[pref.id]).unwrap().outcomes[0]
            .as_ref()
            .unwrap()
            .clone();
        if p.0[4] == PageKind::FanOut as u8 {
            let fv = FanOutPageView::decode(&p, Some(pref), Some(root.next_id)).unwrap();
            for (_, cref, _) in fv.iter_non_null() {
                stack.push(cref);
            }
        } else {
            let v = KvPageView::decode(&p, Some(pref), None, Some(root.next_id)).unwrap();
            if v.is_branch() {
                stack.push(v.header.aux_ref);
                for i in 0..v.len() {
                    stack.push(v.child_ref_at(i));
                }
            } else {
                total_leaves += 1;
                if v.is_columnar_storage() {
                    col_leaves += 1;
                    if first_col_pid.is_none() {
                        first_col_pid = Some(pref.id);
                    }
                }
            }
        }
    }
    (total_leaves, col_leaves, first_col_pid)
}

#[test]
fn columnar_v6_end_to_end_bulk_commit_split_merge_wipe_compact_and_migration() {
    // Build a realistic Mainnet-like mega-contract dataset (4 mega-contracts x 1,500 slots = 6,000 slots
    // + 50 EOAs) and compare Format v5 vs Format v6 disk footprint, bit-identical state_root & proofs!
    let mut accounts: Vec<BulkFlatAccount> = Vec::new();
    let mut mega_owners = Vec::new();
    for m in 0..4usize {
        let ah = test_acct(&format!("mega-contract-{m}"));
        mega_owners.push(ah);
        let mut slots: Vec<(SlotHash, U256)> = (0..1500usize)
            .map(|s| {
                let sh = test_slot(&format!("m{m}-s{s}"));
                let val = match m {
                    0 => u256_fixed_len(32, s as u64 + 1), // FixedVal 32B hashes
                    1 => u256_fixed_len(20, s as u64 + 1), // FixedVal 20B addresses
                    2 => u256_wei(s as u64 + 1),           // VarVal tz-trimmed wei
                    _ => {
                        if s % 3 == 0 {
                            U256::from_u64(1)
                        } else if s % 3 == 1 {
                            u256_wei(s as u64 + 1)
                        } else {
                            u256_fixed_len(12, s as u64 + 1)
                        }
                    }
                };
                (sh, val)
            })
            .collect();
        slots.sort_by_key(|(s, _)| *s);
        accounts.push((
            ah,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(1_000_000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }
    for e in 0..50usize {
        accounts.push((
            test_acct(&format!("eoa-{e}")),
            AccountState {
                nonce: e as u64,
                balance: U256::from_u64(10_000 + e as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            Vec::new(),
        ));
    }
    accounts.sort_by_key(|(a, _, _)| *a);

    let genesis_hash = keccak256(b"col-e2e-genesis");
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .auto_checkpoint(false)
        .async_checkpoint(false);
    let mem_v5 = Arc::new(FaultInjectingMemoryStore::new());
    let mem_v6 = Arc::new(FaultInjectingMemoryStore::new());

    let (db_v5, stats_v5, root_h_v5) = Database::bulk_load_v5_streaming(
        mem_v5.clone(),
        cfg,
        0,
        genesis_hash,
        BulkConfig::default(),
        accounts.iter().cloned().map(Ok::<_, BulkError>),
    )
    .expect("bulk load v5");
    let (db_v6, stats_v6, root_h_v6) = Database::bulk_load_v6_streaming(
        mem_v6.clone(),
        cfg,
        0,
        genesis_hash,
        BulkConfig::default(),
        accounts.iter().cloned().map(Ok::<_, BulkError>),
    )
    .expect("bulk load v6");

    assert_eq!(root_h_v6, root_h_v5);
    assert_eq!(
        db_v6.state_root(),
        db_v5.state_root(),
        "Format v6 columnar MUST produce bit-identical state_root to Format v5"
    );

    let (root_v5, _, _) = read_active_root(mem_v5.as_ref());
    let (root_v6, _, _) = read_active_root(mem_v6.as_ref());
    let (_, v5_col, _) = count_columnar_leaves(mem_v5.as_ref(), &root_v5);
    let (v6_leaves, v6_col, first_col_pid) = count_columnar_leaves(mem_v6.as_ref(), &root_v6);
    assert_eq!(v5_col, 0, "Format v5 MUST NEVER emit columnar storage leaves!");
    assert!(
        v6_col >= 30,
        "Format v6 MUST emit columnar storage leaves for mega-contracts (got {v6_col}/{v6_leaves})"
    );
    assert!(
        stats_v6.physical_bytes < stats_v5.physical_bytes,
        "Format v6 columnar ({}) MUST be strictly smaller than Format v5 ({})",
        stats_v6.physical_bytes,
        stats_v5.physical_bytes
    );

    // Verify full MPT proofs match across all 4 mega-contracts!
    let snap_v5 = db_v5.begin_read(At::Head).unwrap();
    let snap_v6 = db_v6.begin_read(At::Head).unwrap();
    for &ah in &mega_owners {
        let probe_slots: Vec<SlotHash> = (0..10)
            .map(|k| test_slot(&format!("m0-s{k}")))
            .chain((0..5).map(|k| test_slot(&format!("m1-s{}", k * 100))))
            .collect();
        let p5 = snap_v5.get_proof_v2(ah, &probe_slots).unwrap();
        let p6 = snap_v6.get_proof_v6(ah, &probe_slots).unwrap();
        assert_eq!(p5.state, p6.state);
        assert_eq!(p5.storage_proofs, p6.storage_proofs);
        verify_mpt_proof(
            db_v6.state_root(),
            &NibblePath::from_account(ah),
            &p6.account_proof,
        )
        .unwrap();
    }
    drop(snap_v5);
    drop(snap_v6);

    // Live commits on BOTH v5 & v6:
    // Block 1: insert 250 new slots into mega[0] (triggers columnar->columnar splits!) + delete 100 slots from mega[1]
    let m0_puts: Vec<(SlotHash, Option<U256>)> = (1500..1750usize)
        .map(|s| {
            (
                test_slot(&format!("m0-new-{s}")),
                Some(u256_fixed_len(32, s as u64 + 777)),
            )
        })
        .collect();
    let m1_dels: Vec<(SlotHash, Option<U256>)> = (0..100usize)
        .map(|s| (test_slot(&format!("m1-s{s}")), None))
        .collect();
    let bh1 = keccak256(b"col-blk-1");
    let upd1 = FlatBlockUpdate {
        parent: db_v6.head_block(),
        block_number: 1,
        block_hash: bh1,
        accounts: Vec::new(),
        storage: vec![(mega_owners[0], m0_puts), (mega_owners[1], m1_dels)],
        wiped_storages: Vec::new(),
    };
    let r1_v5 = db_v5.commit_flat_v2(upd1.clone()).unwrap().state_root;
    let r1_v6 = db_v6.commit_flat_v2(upd1).unwrap().state_root;
    assert_eq!(r1_v6, r1_v5);

    // Block 2: SELFDESTRUCT + recreate mega[2] with 300 brand-new slots (storage_generation == 2 uniform columnar!)
    let m2_new: Vec<(SlotHash, Option<U256>)> = (0..300usize)
        .map(|s| {
            (
                test_slot(&format!("m2-recreated-{s}")),
                Some(u256_fixed_len(16, s as u64 + 999)),
            )
        })
        .collect();
    let bh2 = keccak256(b"col-blk-2");
    let upd2 = FlatBlockUpdate {
        parent: db_v6.head_block(),
        block_number: 2,
        block_hash: bh2,
        accounts: vec![(
            mega_owners[2],
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(555),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        )],
        storage: vec![(mega_owners[2], m2_new)],
        wiped_storages: vec![mega_owners[2]],
    };
    let r2_v5 = db_v5.commit_flat_v2(upd2.clone()).unwrap().state_root;
    let r2_v6 = db_v6.commit_flat_v2(upd2).unwrap().state_root;
    assert_eq!(r2_v6, r2_v5);

    db_v5.checkpoint_through(bh2).unwrap();
    db_v6.checkpoint_through(bh2).unwrap();
    db_v6.compact_underfilled_pages(90, 256).unwrap();

    // Full partition audit + deep scrub + inline merkle verification on v6!
    let (post_root_v6, active_slot, active_root_page) = read_active_root(mem_v6.as_ref());
    let report = audit_partition(mem_v6.as_ref(), &post_root_v6).unwrap();
    assert!(report.live_tree_pages > 0);
    db_v6.scrub_all_pages().unwrap();
    assert_eq!(db_v6.verify_inline_merkle_v2().unwrap(), r2_v6);

    // Verify RootPage required_features has bit 0 | bit 1 (0x03).
    assert_eq!(
        u32::from_le_bytes(active_root_page.0[20..24].try_into().unwrap()),
        ROOT_FEATURES_V6_ALL
    );

    // Verify legacy v6 (required_features == 1, bit 0 only) decodes cleanly!
    {
        let mut legacy_root = active_root_page.clone();
        legacy_root.0[20..24].copy_from_slice(&ROOT_FEATURE_V6_LOCAL_SINGLETON_REFS.to_le_bytes());
        let crc = page_crc32c(&legacy_root.0, 16);
        legacy_root.0[16..20].copy_from_slice(&crc.to_le_bytes());
        let (decoded_rp, maj) = RootPage::decode_with_major(&legacy_root, active_slot).unwrap();
        assert_eq!(maj, FORMAT_MAJOR_V6);
        assert_eq!(decoded_rp.state_root, r2_v6);
    }

    // Verify v5 -> v6 on-disk migration converts single-owner storage leaves to columnar with identical root!
    {
        let tmp = tempfile::tempdir().unwrap();
        let v5_path = tmp.path().join("src_v5.db");
        let v6_path = tmp.path().join("dst_v6.db");
        let (file_v5, _, file_root_v5) = EthrexStateStore::bulk_load_v5_streaming_path(
            &v5_path,
            cfg,
            0,
            genesis_hash,
            BulkConfig::default(),
            accounts.iter().cloned().map(Ok::<_, BulkError>),
        )
        .unwrap();
        let v5_bytes = std::fs::metadata(&v5_path).unwrap().len();
        file_v5.migrate_to_v6(&v6_path, BulkConfig::default()).unwrap();
        let v6_bytes = std::fs::metadata(&v6_path).unwrap().len();
        assert!(
            v6_bytes < v5_bytes,
            "Migrated v6 ({v6_bytes} B) must be smaller than v5 ({v5_bytes} B)"
        );
        let v6_store: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&v6_path).unwrap());
        let file_v6 = Database::open(v6_store, cfg).unwrap();
        assert_eq!(file_v6.state_root(), file_root_v5);
        file_v6.scrub_all_pages().unwrap();
        file_v5.shutdown().unwrap();
        file_v6.shutdown().unwrap();
    }

    // Verify live on-disk corruption of a columnar leaf fails closed in scrub_all_pages & audit_partition!
    db_v5.shutdown().unwrap();
    db_v6.shutdown().unwrap();
    drop(db_v5);
    drop(db_v6);
    if let Some(_col_pid) = first_col_pid {
        let db_reopen = Database::open(mem_v6.clone(), cfg).unwrap();
        let (cur_root, _, _) = read_active_root(mem_v6.as_ref());
        let (_, _, cur_col_pid) = count_columnar_leaves(mem_v6.as_ref(), &cur_root);
        let target_pid = cur_col_pid.expect("post-compaction tree has columnar leaves");
        let mut corrupted = mem_v6.read_pages(&[target_pid]).unwrap().outcomes[0]
            .as_ref()
            .unwrap()
            .as_ref()
            .clone();
        // Flip a byte in the key column without recomputing CRC -> scrub & audit fail closed!
        corrupted.0[ORDINARY_HEADER_LEN + 40] ^= 0x80;
        mem_v6
            .write_pages(&[ethrexdb::io::WritePage {
                id: target_pid,
                data: &corrupted,
            }])
            .unwrap();
        assert!(audit_partition(mem_v6.as_ref(), &cur_root).is_err());
        assert!(db_reopen.scrub_all_pages().is_err());
        db_reopen.shutdown().unwrap();
    }

    // Verify bit 1 constant value explicitly matches specification (`1 << 1`).
    assert_eq!(ROOT_FEATURE_V6_COLUMNAR_STORAGE_LEAF, 1 << 1);
    assert_eq!(FORMAT_MAJOR_V5, 5);
    assert_eq!(FORMAT_MAJOR_V6, 6);
}

#[test]
fn columnar_codex_regressions_short_paths_255_owners_checked_sizing_and_canonical_tz() {
    let own_ref = PageRef::new(123, 4);
    let owner = test_acct("codex-reg-owner");

    // 1. P1 #1: `get_with` across ALL path lengths 0..=128 and ALL 6 KeyTags (including 127-nibble
    //    probe matching a stored 128-nibble slot ending in nibble 0x0!) MUST match DataV5 100%
    //    with ZERO panics and ZERO false positives!
    {
        let mut s0 = [0x10u8; 32];
        s0[31] = 0xA0; // trailing low nibble == 0 -> 127-nibble slice shares all 64 packed bytes!
        let mut s1 = [0x80u8; 32];
        s1[31] = 0xB0;
        let v0 = FlatStorageRow {
            storage_generation: 1,
            value: u256_fixed_len(12, 1),
        }
        .encode()
        .unwrap();
        let v1 = FlatStorageRow {
            storage_generation: 1,
            value: u256_wei(9),
        }
        .encode()
        .unwrap();
        let entries = [
            (DbKey::flat_storage(owner, SlotHash(H256(s0))), v0),
            (DbKey::flat_storage(owner, SlotHash(H256(s1))), v1),
        ];
        let slices: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let p_col = encode_data_v6_page(own_ref, &slices).unwrap();
        let p_v5 = encode_data_v5_page(own_ref, &slices).unwrap();
        let v_col = KvPageView::decode(&p_col, Some(own_ref), None, None).unwrap();
        let v_v5 = KvPageView::decode(&p_v5, Some(own_ref), None, None).unwrap();
        assert!(v_col.is_columnar_storage());

        let full_key = entries[0].0.path;
        let all_tags = [
            KeyTag::StateNode,
            KeyTag::FlatAccount,
            KeyTag::StorageNode,
            KeyTag::FlatStorage,
            KeyTag::StateMerkleAnchor,
            KeyTag::StorageMerkleAnchor,
        ];
        for len in 0..=128usize {
            let sliced = full_key.slice(0, len);
            for tag in all_tags {
                let probe = DbKey { path: sliced, tag };
                let got_col = v_col.get_with(&probe, |o| o.map(|b| b.to_vec()));
                let got_v5 = v_v5.get_with(&probe, |o| o.map(|b| b.to_vec()));
                assert_eq!(
                    got_col, got_v5,
                    "get_with mismatch for len={len}, tag={tag:?}"
                );
                assert_eq!(
                    v_col.lower_bound(&probe),
                    v_v5.lower_bound(&probe),
                    "lower_bound mismatch for len={len}, tag={tag:?}"
                );
                assert_eq!(
                    v_col.upper_bound_from(0, &probe),
                    v_v5.upper_bound_from(0, &probe),
                    "upper_bound_from mismatch for len={len}, tag={tag:?}"
                );
            }
        }
    }

    // 2. P2 #2: Legacy standard DataV5 page with `prefix_nibbles == 60` and `owner_count == 255`
    //    (0xFF) MUST still decode as standard non-columnar DataV5 (sentinel disjoint via prefix > 60)!
    {
        let mut p = AlignedPage::zeroed();
        let b = &mut p.0;
        let prefix_nibbles = 60usize;
        let prefix_bytes = 30usize;
        let owner_count = 255usize;
        let owner_suffix_bytes = 2usize; // (64 - 60) / 2 = 2
        let n = 255usize;
        let val_len = 4usize; // GEN_DEFAULT_1 FlatAccount payload (3..=75 B)

        let prefix_end = ORDINARY_HEADER_LEN + prefix_bytes;
        let owner_dict_start = prefix_end + 1;
        let dir_start = owner_dict_start + owner_count * owner_suffix_bytes;
        let lo = dir_start + n * 4;
        let hi = PAGE_SIZE - n * val_len;
        assert!(lo < hi);

        b[0..4].copy_from_slice(b"EDP1");
        b[4] = PageKind::DataV5 as u8;
        b[5] = 1;
        b[6] = 0;
        b[7] = prefix_nibbles as u8;
        b[12..14].copy_from_slice(&(n as u16).to_le_bytes());
        b[14..16].copy_from_slice(&(lo as u16).to_le_bytes());
        b[16..18].copy_from_slice(&(hi as u16).to_le_bytes());
        b[24..32].copy_from_slice(&own_ref.id.to_le_bytes());
        b[32..40].copy_from_slice(&own_ref.birth_generation.to_le_bytes());
        b[ORDINARY_HEADER_LEN..prefix_end].fill(0xAA);
        b[prefix_end] = 0xFF; // 255 owners!

        let mut cursor = PAGE_SIZE;
        for i in 0..n {
            // Strictly increasing 2-byte owner suffixes: 0x0001..=0x00FF
            let ow_off = owner_dict_start + i * owner_suffix_bytes;
            b[ow_off..ow_off + 2].copy_from_slice(&((i as u16) + 1).to_be_bytes());
            cursor -= val_len;
            b[cursor..cursor + val_len].copy_from_slice(&[0x01, 0x02, 0x03, 0x04]);
            let slot_off = dir_start + i * 4;
            b[slot_off..slot_off + 2].copy_from_slice(&(cursor as u16).to_le_bytes());
            b[slot_off + 2] = i as u8;
            // FlatAccount (1) | OWNER_DICT (0x08) | GEN_DEFAULT_1 (0x10)
            b[slot_off + 3] = (KeyTag::FlatAccount as u8) | 0x08 | 0x10;
        }
        assert_eq!(cursor, hi);
        resign_ordinary_crc(&mut p);

        let view = KvPageView::decode(&p, Some(own_ref), Some(PageKind::DataV5), None)
            .expect("legacy 255-owner DataV5 page with prefix_nibbles=60 must decode cleanly");
        assert!(!view.is_columnar_storage());
        assert_eq!(view.owner_dict_len(), 255);
        assert_eq!(view.len(), 255);
        let cached = KvPageView::from_verified_cached(&p).unwrap();
        assert!(!cached.is_columnar_storage());
        assert_eq!(cached.owner_dict_len(), 255);
    }

    // 3. P2 #3: Public `encoded_data_v6_page_bytes` MUST return `Err(...)` (zero panic!) on
    //    malformed key lengths or unsorted/duplicate keys!
    {
        let bad_key = DbKey {
            path: NibblePath::empty(),
            tag: KeyTag::FlatStorage,
        };
        assert!(encoded_data_v6_page_bytes(1, |_| (bad_key, &[1u8; 9])).is_err());

        let k_hi = DbKey::flat_storage(owner, SlotHash(H256([0xFF; 32])));
        let k_lo = DbKey::flat_storage(owner, SlotHash(H256([0x01; 32])));
        let v = FlatStorageRow {
            storage_generation: 1,
            value: U256::from_u64(1),
        }
        .encode()
        .unwrap();
        let unsorted = [(k_hi, v.as_slice()), (k_lo, v.as_slice())];
        assert!(matches!(
            encoded_data_v6_page_bytes(2, |i| unsorted[i]),
            Err(PageError::KeysOutOfOrder(1))
        ));
    }

    // 4. Canonical VarVal tz rejection: an untrimmed Mode 1 value with >=2 trailing zero bytes
    //    (`vlen >= 3, last 2 bytes == 0`) with valid recomputed CRC MUST fail closed!
    {
        let entries = make_storage_entries(owner, 1, &[], 4, |i| match i {
            0 => U256::from_u64(0x12_34_56), // 3B untrimmed (tz = 0)
            1 => u256_wei(1),                // forces Mode 1 (VarVal)
            _ => U256::from_u64(i as u64 + 1),
        });
        let slices: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let mut p = encode_data_v6_page(own_ref, &slices).unwrap();
        let v = KvPageView::decode(&p, Some(own_ref), None, None).unwrap();
        assert!(v.is_columnar_storage());
        // Entry 0 is 3B untrimmed (`0x12, 0x34, 0x56`) at `hi..hi+3`; mutate last 2 bytes to 0x00, 0x00!
        let hi = u16::from_le_bytes([p.0[16], p.0[17]]) as usize;
        // Find entry 0's meta byte (must be 3, untrimmed) — since keys are sorted, locate the 3B entry!
        let keys_start = ORDINARY_HEADER_LEN + (v.header.prefix_nibbles as usize / 2) + 2;
        let stride = 64 - (v.header.prefix_nibbles as usize / 2);
        let meta_start = keys_start + 4 * stride;
        let mut v_off = hi;
        let mut mutated = false;
        for i in 0..4 {
            let m = p.0[meta_start + i];
            if m == 3 {
                p.0[v_off + 1] = 0;
                p.0[v_off + 2] = 0;
                mutated = true;
                break;
            }
            v_off += ((m & 0x3f) + (m >> 7)) as usize;
        }
        assert!(mutated);
        resign_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::InvalidCellLayout { .. })
        ));
    }

    // 5. P2 #5 (follow-up): Mixed-owner 61->60-nibble prefix owner-dict non-monotonicity
    //    counterexample (225 entries, exact split at 107 fits in 2 pages: 3629 B + 4088 B!)
    //    MUST split into 2 pages (NOT 4!) via Format v6 checkpoint mutation path!
    {
        let mut prefix30 = [0x44u8; 30];
        prefix30[0] = 0x12; // single FanOut bucket 0x12
        let mk_owner = |tail: u16| -> AccountHash {
            let mut b = [0u8; 32];
            b[..30].copy_from_slice(&prefix30);
            b[30..32].copy_from_slice(&tail.to_be_bytes());
            AccountHash(H256(b))
        };
        let o_first = mk_owner(0x0000);
        let o_last = mk_owner(0x2F00);

        let mut mid_accts: Vec<(AccountHash, Option<AccountState>)> = Vec::new();
        let acct_empty = AccountState {
            nonce: 1,
            balance: U256::ZERO,
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        mid_accts.push((mk_owner(0x1000), Some(acct_empty)));
        for t in 0x2000u16..=0x200Cu16 {
            mid_accts.push((mk_owner(t), Some(acct_empty)));
        }
        mid_accts.push((
            o_last,
            Some(AccountState {
                nonce: 1,
                balance: U256::ZERO,
                storage_root: keccak256(b"nonempty-root"),
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));

        let slots_first: Vec<(SlotHash, Option<U256>)> = (0u16..107)
            .map(|i| {
                let mut sb = [0u8; 32];
                sb[0..2].copy_from_slice(&(i * 500).to_be_bytes());
                sb[31] = 1;
                (SlotHash(H256(sb)), Some(U256::from_u64(1)))
            })
            .collect();
        let slots_last: Vec<(SlotHash, Option<U256>)> = (0u16..103)
            .map(|i| {
                let mut sb = [0u8; 32];
                sb[0..2].copy_from_slice(&(i * 500).to_be_bytes());
                sb[31] = 2;
                (SlotHash(H256(sb)), Some(U256::from_u64(1)))
            })
            .collect();

        // Verify the exact 225-entry split sizes match Codex's counterexample (both halves <= 4096 B).
        let mut flat_entries: Vec<(DbKey, Vec<u8>)> = Vec::with_capacity(225);
        for (sh, v) in &slots_first {
            flat_entries.push((
                DbKey::flat_storage(o_first, *sh),
                FlatStorageRow {
                    storage_generation: 1,
                    value: v.unwrap(),
                }
                .encode()
                .unwrap(),
            ));
        }
        for (ah, st) in &mid_accts {
            flat_entries.push((
                DbKey::flat_account(*ah),
                FlatAccountRow {
                    storage_generation: 1,
                    account: st.unwrap(),
                }
                .encode(),
            ));
        }
        for (sh, v) in &slots_last {
            flat_entries.push((
                DbKey::flat_storage(o_last, *sh),
                FlatStorageRow {
                    storage_generation: 1,
                    value: v.unwrap(),
                }
                .encode()
                .unwrap(),
            ));
        }
        flat_entries.sort_by_key(|(k, _)| *k);
        assert_eq!(flat_entries.len(), 225);
        let l107 = encoded_data_v6_page_bytes(107, |i| {
            (flat_entries[i].0, flat_entries[i].1.as_slice())
        })
        .unwrap();
        let r107 = encoded_data_v6_page_bytes(225 - 107, |i| {
            (flat_entries[107 + i].0, flat_entries[107 + i].1.as_slice())
        })
        .unwrap();
        assert!(l107 <= PAGE_SIZE && r107 <= PAGE_SIZE);

        // Apply the exact 225 flat entries in ONE DataV5 tree mutation -> MUST produce exactly 2 leaves!
        {
            let tree_mem = Arc::new(FaultInjectingMemoryStore::new());
            let empty_root_ref = PageRef::new(2, 0);
            let empty_page = encode_data_v5_page(empty_root_ref, &[]).unwrap();
            tree_mem
                .write_pages(&[ethrexdb::io::WritePage {
                    id: 2,
                    data: &empty_page,
                }])
                .unwrap();
            let cache = ethrexdb::S3FifoPageCache::new(1024 * 1024);
            let mut alloc = ethrexdb::alloc::EpochAllocator::new(3);
            let ops: Vec<(DbKey, ethrexdb::tree::TreeOp)> = flat_entries
                .iter()
                .map(|(k, v)| (*k, ethrexdb::tree::TreeOp::Put(v.clone())))
                .collect();
            let out = ethrexdb::tree::apply_mutations_for_format(
                empty_root_ref,
                3,
                &[],
                &ops,
                tree_mem.as_ref(),
                &cache,
                &mut alloc,
                1,
                0,
                true,
            )
            .unwrap();
            assert_eq!(
                out.metrics.data_splits, 1,
                "exact 225-entry 61->60 owner-dict counterexample MUST split into 2 leaves (1 split)"
            );
        }

        // Apply via full Format v6 Database checkpoint (with co-located anchors + columnar leaves).
        let mem = Arc::new(FaultInjectingMemoryStore::new());
        let cfg = Config::default()
            .cache_bytes(4 * 1024 * 1024)
            .auto_checkpoint(false)
            .async_checkpoint(false);
        let gen_hash = keccak256(b"codex-split-gen");
        let db = Database::create_v6(
            mem.clone(),
            cfg,
            ethrexdb::BlockId {
                number: 0,
                hash: gen_hash,
                state_root: EMPTY_TRIE_HASH,
            },
        )
        .unwrap();
        let b1 = keccak256(b"codex-split-b1");
        let mut all_accts = mid_accts;
        all_accts.push((o_first, Some(acct_empty)));
        db.commit_flat_v2(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 1,
            block_hash: b1,
            accounts: all_accts,
            storage: vec![(o_first, slots_first), (o_last, slots_last)],
            wiped_storages: Vec::new(),
        })
        .unwrap();
        db.checkpoint_through(b1).unwrap();
        let (root_p, _, _) = read_active_root(mem.as_ref());
        let (_, col_leaves, _) = count_columnar_leaves(mem.as_ref(), &root_p);
        assert!(col_leaves >= 1);
        db.verify_inline_merkle_v2().unwrap();
        db.shutdown().unwrap();
    }
}
