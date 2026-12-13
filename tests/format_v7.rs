#![forbid(unsafe_code)]

use std::sync::Arc;

use ethrexdb::codec::{FlatAccountRow, FlatStorageRow, StorageAnchorLoc};
use ethrexdb::merkle_v2::{compute_state_bucket_auth, compute_storage_bucket_auth};
use ethrexdb::page::{
    AlignedPage, FORMAT_MAJOR_V7, KvPageView, LeafBoundaryProof, PAGE_SIZE, PageError, PageKind,
    PageRef, encode_data_v7_page, encode_data_v7_page_with_records, page_crc32c,
};
use ethrexdb::{
    AccountHash, AccountState, BlockId, BulkConfig, BulkFlatAccount, Config, Database, DbKey,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexStateStore, FaultInjectingMemoryStore,
    FlatBlockUpdate, H256, NibblePath, PageStore, PosixFileStore, SlotHash, U256, keccak256,
    verify_mpt_proof,
};

fn make_acct(seed: &str, prefix_nibbles: Option<&[u8]>) -> AccountHash {
    let mut h = keccak256(seed.as_bytes()).0;
    if let Some(pfx) = prefix_nibbles {
        for (i, &nib) in pfx.iter().enumerate() {
            if (i & 1) == 0 {
                h[i >> 1] = (h[i >> 1] & 0x0f) | ((nib & 0x0f) << 4);
            } else {
                h[i >> 1] = (h[i >> 1] & 0xf0) | (nib & 0x0f);
            }
        }
    }
    AccountHash(H256(h))
}

fn make_slot(seed: &str, prefix_nibbles: Option<&[u8]>) -> SlotHash {
    let mut h = keccak256(seed.as_bytes()).0;
    if let Some(pfx) = prefix_nibbles {
        for (i, &nib) in pfx.iter().enumerate() {
            if (i & 1) == 0 {
                h[i >> 1] = (h[i >> 1] & 0x0f) | ((nib & 0x0f) << 4);
            } else {
                h[i >> 1] = (h[i >> 1] & 0xf0) | (nib & 0x0f);
            }
        }
    }
    SlotHash(H256(h))
}

fn recompute_ordinary_crc(page: &mut AlignedPage) {
    let crc = page_crc32c(&page.0, 8);
    page.0[8..12].copy_from_slice(&crc.to_le_bytes());
}

#[allow(clippy::type_complexity)]
fn sample_v7_page_entries() -> (
    Vec<(DbKey, Vec<u8>)>,
    NibblePath,
    Vec<(NibblePath, AccountState)>,
    AccountHash,
    u64,
    Vec<(NibblePath, U256)>,
) {
    let mut entries: Vec<(DbKey, Vec<u8>)> = Vec::new();

    // Sentinel account strictly before state bucket 0x2a5.
    let a_pre = make_acct("pre-sentinel", Some(&[0x1, 0x0, 0x0]));
    let row_pre = FlatAccountRow {
        storage_generation: 1,
        account: AccountState {
            nonce: 1,
            balance: U256::from_u64(11),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        },
    };
    entries.push((
        DbKey::flat_account(a_pre),
        row_pre.encode_v6(StorageAnchorLoc::Unknown),
    ));

    // Pure-EOA state bucket with D=3 prefix [0x2, 0xa, 0x5] (6 accounts across distinct nibbles).
    let state_pfx = NibblePath::from_nibbles(&[0x2, 0xa, 0x5]).unwrap();
    let mut state_accts: Vec<(NibblePath, AccountState)> = Vec::new();
    for i in 0..6u8 {
        let a = make_acct(&format!("state-eoa-{i}"), Some(&[0x2, 0xa, 0x5, i * 2 + 1]));
        let acct = AccountState {
            nonce: (i + 1) as u64,
            balance: U256::from_u64(1000 + i as u64 * 77),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let row = FlatAccountRow {
            storage_generation: 1,
            account: acct,
        };
        entries.push((
            DbKey::flat_account(a),
            row.encode_v6(StorageAnchorLoc::Unknown),
        ));
        state_accts.push((NibblePath::from_account(a), acct));
    }
    state_accts.sort_by_key(|(p, _)| *p);

    // Small contract at 0x5b0 with 7 storage slots at generation 3 (non-default varint gen!).
    let contract = make_acct("contract-v7", Some(&[0x5, 0xb, 0x0]));
    let sgen = 3u64;
    let contract_row = FlatAccountRow {
        storage_generation: sgen,
        account: AccountState {
            nonce: 9,
            balance: U256::from_u64(50_000),
            storage_root: keccak256(b"placeholder-sroot"),
            code_hash: EMPTY_KECCAK_HASH,
        },
    };
    entries.push((
        DbKey::flat_account(contract),
        contract_row.encode_v6(StorageAnchorLoc::Inline),
    ));
    let mut stor_slots: Vec<(NibblePath, U256)> = Vec::new();
    for i in 0..7u8 {
        let s = make_slot(&format!("slot-{i}"), Some(&[i * 2]));
        let val = U256::from_u64((i as u64 + 1) * 0x1_0000);
        entries.push((
            DbKey::flat_storage(contract, s),
            FlatStorageRow {
                storage_generation: sgen,
                value: val,
            }
            .encode()
            .unwrap(),
        ));
        stor_slots.push((NibblePath::from_h256(&s.0), val));
    }
    stor_slots.sort_by_key(|(p, _)| *p);

    // Trailing sentinel strictly after contract.
    let a_post = make_acct("post-sentinel", Some(&[0xf, 0x0, 0x0]));
    entries.push((
        DbKey::flat_account(a_post),
        row_pre.encode_v6(StorageAnchorLoc::Unknown),
    ));

    entries.sort_by_key(|(k, _)| *k);
    (entries, state_pfx, state_accts, contract, sgen, stor_slots)
}

#[test]
fn data_v7_encode_decode_roundtrip_and_zero_copy_lookup() {
    let (entries, state_pfx, state_accts, contract, sgen, stor_slots) = sample_v7_page_entries();
    let slices: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let own_ref = PageRef::new(42, 7);

    // Both INTERIOR_ONLY and SINGLE_LEAF_TREE must prove containment for the interior buckets!
    for boundary in [
        LeafBoundaryProof::INTERIOR_ONLY,
        LeafBoundaryProof::SINGLE_LEAF_TREE,
    ] {
        let page = encode_data_v7_page(own_ref, &slices, boundary).expect("encode DataV7");
        let view = KvPageView::decode(&page, Some(own_ref), Some(PageKind::DataV7), Some(100))
            .expect("decode DataV7");
        assert_eq!(view.header.kind, PageKind::DataV7);
        assert_eq!(view.header.footer_flags, 0);
        assert!(view.has_footer());
        assert_eq!(view.footer_record_count(), 2);
        assert_eq!(view.len(), entries.len());

        // Verify every point_get / key_at / with_value_at entry is 100% lossless!
        for (i, (k, v)) in entries.iter().enumerate() {
            assert_eq!(view.key_at(i), *k);
            view.with_value_at(i, |got| assert_eq!(got, v.as_slice()));
            view.get_with(k, |got| assert_eq!(got, Some(v.as_slice())));
        }

        // Verify zero-copy state BucketAuthRecord matches freshly computed auth bit-for-bit.
        let expected_state_auth = compute_state_bucket_auth(3, &state_accts);
        let (sf, se, got_state_auth) = view
            .lookup_state_bucket_auth(state_pfx)
            .expect("state BucketAuthRecord hit");
        assert_eq!(se - sf, state_accts.len());
        assert_eq!(got_state_auth, expected_state_auth);
        // Wrong depth or prefix must miss cleanly.
        assert!(
            view.lookup_state_bucket_auth(NibblePath::from_nibbles(&[0x2, 0xa]).unwrap())
                .is_none()
        );
        assert!(
            view.lookup_state_bucket_auth(NibblePath::from_nibbles(&[0x2, 0xa, 0x6]).unwrap())
                .is_none()
        );

        // Verify zero-copy storage BucketAuthRecord matches freshly computed auth bit-for-bit.
        let expected_stor_auth = compute_storage_bucket_auth(0, &stor_slots);
        let (tf, te, got_stor_auth) = view
            .lookup_storage_bucket_auth(contract, NibblePath::empty(), sgen)
            .expect("storage BucketAuthRecord hit");
        assert_eq!(te - tf, stor_slots.len());
        assert_eq!(got_stor_auth, expected_stor_auth);
        // Wrong storage_generation must NEVER hit (soundness across SELFDESTRUCT+recreate!).
        assert!(
            view.lookup_storage_bucket_auth(contract, NibblePath::empty(), sgen + 1)
                .is_none()
        );
        assert!(
            view.lookup_storage_bucket_auth(contract, NibblePath::empty(), 1)
                .is_none()
        );
        // Wrong depth must miss cleanly.
        assert!(
            view.lookup_storage_bucket_auth(
                contract,
                NibblePath::from_nibbles(&[0x0]).unwrap(),
                sgen,
            )
            .is_none()
        );
    }
}

#[test]
fn data_v7_page_full_graceful_footer_fallback() {
    // Fill a DataV7 page close to 4096 B so no BucketAuthRecord can fit in remaining free space.
    let acct = make_acct("full-page-contract", Some(&[0x7, 0x7, 0x7]));
    let entries: Vec<(DbKey, Vec<u8>)> = vec![(
        DbKey::flat_account(acct),
        FlatAccountRow {
            storage_generation: 1,
            account: AccountState {
                nonce: 1,
                balance: U256::from_u64(1),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
        }
        .encode_v6(StorageAnchorLoc::Inline),
    )];
    let mut slots: Vec<(DbKey, Vec<u8>)> = Vec::new();
    for i in 0..80u32 {
        let s = make_slot(&format!("full-slot-{i}"), None);
        // Full 32-byte non-zero U256 (no trailing-zero trimming) = ~68 B/slot -> ~58 slots fill 4 KiB.
        let v = U256::from_be_bytes(keccak256(&format!("val-{i}").into_bytes()).0);
        slots.push((
            DbKey::flat_storage(acct, s),
            FlatStorageRow {
                storage_generation: 1,
                value: v,
            }
            .encode()
            .unwrap(),
        ));
    }
    slots.sort_by_key(|(k, _)| *k);

    let own_ref = PageRef::new(99, 1);
    let mut fitted = entries.clone();
    for item in slots {
        fitted.push(item);
        let slices: Vec<(DbKey, &[u8])> = fitted.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        if encode_data_v7_page(own_ref, &slices, LeafBoundaryProof::SINGLE_LEAF_TREE).is_err() {
            fitted.pop();
            break;
        }
    }
    assert!(fitted.len() > 40, "expected a nearly-full DataV7 page");

    let slices: Vec<(DbKey, &[u8])> = fitted.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let page = encode_data_v7_page(own_ref, &slices, LeafBoundaryProof::SINGLE_LEAF_TREE)
        .expect("page-full DataV7 must fall back gracefully instead of overflowing");
    let view = KvPageView::decode(&page, Some(own_ref), Some(PageKind::DataV7), Some(200))
        .expect("decode page-full DataV7");
    assert_eq!(view.header.footer_off as usize, PAGE_SIZE);
    assert!(!view.has_footer());
    assert_eq!(view.len(), fitted.len());
    for (k, v) in &fitted {
        view.get_with(k, |got| assert_eq!(got, Some(v.as_slice())));
    }
}

#[test]
fn data_v7_corruption_crc_and_malformed_footer_rejection() {
    let (entries, _, _, _, _, _) = sample_v7_page_entries();
    let slices: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let own_ref = PageRef::new(17, 3);
    let valid_page = encode_data_v7_page(own_ref, &slices, LeafBoundaryProof::INTERIOR_ONLY)
        .expect("encode valid DataV7");
    let valid_view = KvPageView::decode(&valid_page, Some(own_ref), None, None).unwrap();
    let foff = valid_view.header.footer_off as usize;
    assert!(foff < PAGE_SIZE);

    // 1. Flip a byte inside the footer without updating CRC32C -> CrcMismatch.
    {
        let mut p = valid_page.clone();
        p.0[PAGE_SIZE - 1] ^= 0x01;
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::CrcMismatch { .. })
        ));
    }

    // 2. Unknown footer_flags != 0 -> UnsupportedFooterFlags.
    {
        let mut p = valid_page.clone();
        p.0[20..22].copy_from_slice(&1u16.to_le_bytes());
        recompute_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::UnsupportedFooterFlags(1))
        ));
    }

    // 3. Non-zero header reserved bytes [22..24) -> NonZeroPadding.
    {
        let mut p = valid_page.clone();
        p.0[22] = 0xff;
        recompute_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::NonZeroPadding)
        ));
    }

    // 4. footer_off > PAGE_SIZE -> InvalidFooter.
    {
        let mut p = valid_page.clone();
        p.0[18..20].copy_from_slice(&(PAGE_SIZE as u16 + 1).to_le_bytes());
        recompute_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::InvalidFooter(_))
        ));
    }

    // 5. footer_off < hi -> InvalidDirectoryBounds.
    {
        let mut p = valid_page.clone();
        let bad_foff = valid_view.header.hi - 1;
        p.0[18..20].copy_from_slice(&bad_foff.to_le_bytes());
        recompute_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::InvalidDirectoryBounds { .. })
        ));
    }

    // 6. Footer record_count == 0 while footer_off < 4096 -> InvalidFooter.
    {
        let mut p = valid_page.clone();
        p.0[foff..foff + 2].copy_from_slice(&0u16.to_le_bytes());
        recompute_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::InvalidFooter(_))
        ));
    }

    // 7. Non-zero footer header reserved bytes -> NonZeroPadding.
    {
        let mut p = valid_page.clone();
        p.0[foff + 2] = 1;
        recompute_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::NonZeroPadding)
        ));
    }

    // 8. Missing sparse bit 0x40 in record ctrl -> InvalidFooter.
    {
        let mut p = valid_page.clone();
        p.0[foff + 4] &= !0x40;
        recompute_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::InvalidFooter(_))
        ));
    }

    // 9. Non-zero record reserved byte -> NonZeroPadding.
    {
        let mut p = valid_page.clone();
        p.0[foff + 5] = 0x55;
        recompute_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::NonZeroPadding)
        ));
    }

    // 10. Non-zero padding in free gap [lo..hi) -> NonZeroPadding.
    {
        let mut p = valid_page.clone();
        let lo = valid_view.header.lo as usize;
        p.0[lo] = 0x01;
        recompute_ordinary_crc(&mut p);
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::NonZeroPadding)
        ));
    }

    // 11. Overlapping explicit BucketAuthRecords rejected by decoder.
    {
        let recs = valid_view.decode_footer_records();
        assert_eq!(recs.len(), 2);
        let dup = vec![recs[0], recs[0]];
        let p = encode_data_v7_page_with_records(own_ref, &slices, &dup).expect("encode dup");
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::InvalidFooter(_))
        ));
    }

    // 12. Corrupted child_slot_count sum mismatch rejected by decoder.
    {
        let mut recs = valid_view.decode_footer_records();
        let mut bad = recs.remove(0);
        // Shrink end_slot_idx by 1 while keeping child_offsets unchanged -> sum mismatch!
        bad.end_slot_idx -= 1;
        let p = encode_data_v7_page_with_records(own_ref, &slices, &[bad]).expect("encode bad sum");
        assert!(matches!(
            KvPageView::decode(&p, Some(own_ref), None, None),
            Err(PageError::InvalidFooter(_))
        ));
    }
}

#[test]
fn format_v7_bit_identical_state_root_proofs_and_0b_hot_cache_telemetry() {
    // Build a mixed dataset exercising:
    // - Pure-EOA state buckets (`D=3` with 6..12 EOAs each -> State BucketAuthRecords)
    // - Small/medium contracts (`6..=14` slots -> D=0 Storage BucketAuthRecords)
    // - Large split contract (`160` slots -> D=1/2 co-located SplitBranch16 + unsplit child BucketAuthRecords)
    let mut bulk: Vec<BulkFlatAccount> = Vec::new();
    let mut eoas: Vec<AccountHash> = Vec::new();
    let mut small_contracts: Vec<(AccountHash, Vec<SlotHash>)> = Vec::new();

    // 24 pure-EOA buckets (D=3 prefixes 0x100..0x117) with 10 EOAs each = 240 EOAs.
    for b in 0..24u8 {
        for j in 0..10u8 {
            let a = make_acct(
                &format!("v7-eoa-{b}-{j}"),
                Some(&[0x1, b >> 4, b & 0x0f, (j + 1) % 16]),
            );
            eoas.push(a);
            bulk.push((
                a,
                AccountState {
                    nonce: 1,
                    balance: U256::from_u64(10_000 + b as u64 * 100 + j as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
                Vec::new(),
            ));
        }
    }

    // 16 small contracts (8..=14 slots each) in separate buckets (0x400..0x40f).
    for c in 0..16u8 {
        let a = make_acct(&format!("v7-small-c-{c}"), Some(&[0x4, 0x0, c]));
        let nslots = 8 + (c % 7) as usize;
        let mut slots = Vec::new();
        let mut s_hashes = Vec::new();
        for s in 0..nslots {
            let sh = make_slot(&format!("v7-sc-{c}-{s}"), Some(&[(s % 16) as u8]));
            s_hashes.push(sh);
            slots.push((sh, U256::from_u64((s + 1) as u64 * 17)));
        }
        slots.sort_by_key(|(s, _)| *s);
        small_contracts.push((a, s_hashes));
        bulk.push((
            a,
            AccountState {
                nonce: 2,
                balance: U256::from_u64(50_000 + c as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }

    // 1 large split contract with 160 slots (10 slots per D=1 nibble -> co-located SplitBranch16 + 16 unsplit D=1 buckets!).
    let big_contract = make_acct("v7-big-contract", Some(&[0x8, 0x8, 0x8]));
    let mut big_slots: Vec<SlotHash> = Vec::new();
    let mut big_entries: Vec<(SlotHash, U256)> = Vec::new();
    for nib in 0..16u8 {
        for j in 0..10u8 {
            let sh = make_slot(&format!("v7-big-{nib}-{j}"), Some(&[nib, (j + 2) % 16]));
            big_slots.push(sh);
            big_entries.push((sh, U256::from_u64((nib as u64 + 1) * 1000 + j as u64 + 1)));
        }
    }
    big_entries.sort_by_key(|(s, _)| *s);
    bulk.push((
        big_contract,
        AccountState {
            nonce: 10,
            balance: U256::from_u64(999_999),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        },
        big_entries,
    ));
    bulk.sort_by_key(|(a, _, _)| *a);

    // Crucial: hot_subtree_cache_bytes(0) proves O(dirty) DataV7 footer auth hits fire with 0 B hot cache!
    let cfg = Config::default()
        .cache_bytes(8 * 1024 * 1024)
        .hot_subtree_cache_bytes(0)
        .async_checkpoint(false)
        .auto_checkpoint(false);

    let bhash0 = keccak256(b"v7-test-genesis");
    let store_v6 = Arc::new(FaultInjectingMemoryStore::new());
    let store_v7 = Arc::new(FaultInjectingMemoryStore::new());

    let (db_v6, _, root0_v6) = Database::bulk_load_v6_streaming(
        store_v6,
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
    )
    .expect("bulk_load_v6");
    let (db_v7, _, root0_v7) = Database::bulk_load_v7_streaming(
        store_v7,
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
    )
    .expect("bulk_load_v7");

    assert!(db_v7.is_format_v7());
    assert_eq!(db_v7.format_major(), FORMAT_MAJOR_V7);
    assert_eq!(root0_v6, root0_v7, "initial bulk state_root must match v6");
    assert_eq!(db_v7.verify_inline_merkle_v2().unwrap(), root0_v7);

    // Commit 18 blocks exercising updates, deletions, single-nibble collapses, splits, and checkpoints.
    for blk in 1..=18u64 {
        let bh = keccak256(&format!("v7-blk-{blk}").into_bytes());
        let mut accts = Vec::new();
        let mut stor = Vec::new();

        // Update EOAs across multiple buckets (triggers State BucketAuthRecord hits!).
        for j in 0..8usize {
            let a = eoas[(blk as usize * 13 + j * 19) % eoas.len()];
            accts.push((
                a,
                Some(AccountState {
                    nonce: blk + 1,
                    balance: U256::from_u64(20_000 + blk * 10 + j as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }

        // Delete all but 1 account in bucket 0 on block 5 to exercise 1-clean-nibble collapse!
        if blk == 5 {
            for &a in &eoas[1..10] {
                accts.push((a, None));
            }
        }

        // Update small contracts (triggers D=0 Storage BucketAuthRecord hits!).
        for c in 0..4usize {
            let (ca, ref cslots) = small_contracts[(blk as usize + c * 3) % small_contracts.len()];
            let mut sm = vec![(
                cslots[(blk as usize + c) % cslots.len()],
                Some(U256::from_u64(blk * 500 + c as u64 + 1)),
            )];
            // On block 8, delete all slots of small_contracts[0] except 1 clean slot -> 1-clean-nibble collapse!
            if blk == 8 && c == 0 {
                sm.clear();
                for &sh in &small_contracts[0].1[1..] {
                    sm.push((sh, None));
                }
                stor.push((small_contracts[0].0, sm));
                continue;
            }
            // On block 10, insert 18 new slots into small_contracts[1] -> triggers unsplit -> split transition!
            if blk == 10 && c == 1 {
                for k in 0..18u8 {
                    let ns = make_slot(&format!("v7-grow-{k}"), Some(&[k % 16]));
                    sm.push((ns, Some(U256::from_u64(9000 + k as u64))));
                }
                stor.push((small_contracts[1].0, sm));
                continue;
            }
            stor.push((ca, sm));
        }

        // Update 2 slots in big_contract (triggers co-located SplitBranch16 child BucketAuthRecord hits!).
        let mut bsm = Vec::new();
        for k in 0..2usize {
            let sh = big_slots[(blk as usize * 17 + k * 23) % big_slots.len()];
            bsm.push((sh, Some(U256::from_u64(blk * 10_000 + k as u64 + 9))));
        }
        stor.push((big_contract, bsm));

        let upd6 = FlatBlockUpdate {
            parent: db_v6.head_block(),
            block_number: blk,
            block_hash: bh,
            accounts: accts.clone(),
            storage: stor.clone(),
            wiped_storages: Vec::new(),
        };
        let upd7 = FlatBlockUpdate {
            parent: db_v7.head_block(),
            block_number: blk,
            block_hash: bh,
            accounts: accts,
            storage: stor,
            wiped_storages: Vec::new(),
        };

        let r6 = db_v6.commit_flat_v2(upd6).expect("commit v6");
        let r7 = db_v7.commit_flat_v2(upd7).expect("commit v7");
        assert_eq!(
            r6.state_root, r7.state_root,
            "block {blk}: Format v7 state_root diverged from Format v6!"
        );

        // Checkpoint every 6 blocks so DataV7 CoW page rewrites refresh footers too!
        if blk % 6 == 0 {
            db_v6.checkpoint_through(bh).expect("ckpt v6");
            db_v7.checkpoint_through(bh).expect("ckpt v7");
            assert_eq!(db_v7.verify_inline_merkle_v2().unwrap(), r7.state_root);
        }
    }

    // Verify explicit telemetry counters fired on BOTH storage and state buckets with 0 B hot cache!
    let fstats = db_v7.v7_footer_stats();
    assert!(
        fstats.storage_auth_hits > 0,
        "expected DataV7 storage footer auth hits > 0 with 0 B hot cache, got {fstats:?}"
    );
    assert!(
        fstats.state_auth_hits > 0,
        "expected DataV7 state footer auth hits > 0 with 0 B hot cache, got {fstats:?}"
    );

    // Verify eth_getProof bit-identical against Format v6 and Yellow Paper proof verifier!
    let snap6 = db_v6.begin_read(ethrexdb::At::Head).unwrap();
    let snap7 = db_v7.begin_read(ethrexdb::At::Head).unwrap();
    let proof_targets = [eoas[0], eoas[25], small_contracts[1].0, big_contract];
    for acct in proof_targets {
        let slots: &[SlotHash] = if acct == big_contract {
            &big_slots[..2]
        } else {
            &[]
        };
        let p6 = snap6.get_proof_v2(acct, slots).expect("proof v6");
        let p7 = snap7.get_proof_v2(acct, slots).expect("proof v7");
        assert_eq!(p6, p7, "proof mismatch for {acct:?}");
        let verified = verify_mpt_proof(
            db_v7.state_root(),
            &NibblePath::from_account(acct),
            &p7.account_proof,
        )
        .expect("verify_mpt_proof account");
        assert!(verified.is_some());
        if acct == big_contract {
            let sroot = p7.state.unwrap().storage_root;
            for sp in &p7.storage_proofs {
                let sv = verify_mpt_proof(sroot, &NibblePath::from_h256(&sp.slot.0), &sp.proof)
                    .expect("verify_mpt_proof storage");
                assert!(sv.is_some());
            }
        }
    }

    // Full deep scrub (allocator partition + v6 anchors + cryptographic DataV7 footer verification!).
    let scrub = db_v7.scrub_all_pages().expect("scrub_all_pages v7");
    assert_eq!(scrub.state_root, db_v6.state_root());
    assert_eq!(scrub.state_root, db_v7.state_root());
}

#[test]
fn format_v7_selfdestruct_reorg_compaction_sflt_lidx_migrate_and_odirect() {
    let dir = tempfile::tempdir().expect("tempdir");
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"v7-lifecycle-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg_0b = Config::default()
        .cache_bytes(4 * 1024 * 1024)
        .hot_subtree_cache_bytes(0)
        .async_checkpoint(false)
        .auto_checkpoint(false);

    // 1. Test create_v7 + SELFDESTRUCT/recreate (storage_generation bump) + reorg + compaction!
    let p_create = dir.path().join("create_v7.dat");
    let store_v7: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&p_create).unwrap());
    let store_v6 = Arc::new(FaultInjectingMemoryStore::new());
    let db7 = Database::create_v7(store_v7, cfg_0b, genesis).expect("create_v7");
    let db6 = Database::create_v6(store_v6, cfg_0b, genesis).expect("create_v6");
    assert!(db7.is_format_v7());

    let c1 = make_acct("sd-contract-1", Some(&[0x3, 0x1, 0x0]));
    let c2 = make_acct("sd-contract-2", Some(&[0x3, 0x2, 0x0]));
    let mut c1_slots: Vec<SlotHash> = (0..10u8)
        .map(|i| make_slot(&format!("sd-c1-{i}"), Some(&[i])))
        .collect();
    c1_slots.sort();
    let mut c2_slots: Vec<SlotHash> = (0..10u8)
        .map(|i| make_slot(&format!("sd-c2-{i}"), Some(&[i])))
        .collect();
    c2_slots.sort();

    // Block 1: populate c1 & c2 (10 slots each, gen=1) + 8 EOAs in same D=3 bucket.
    let eoas: Vec<AccountHash> = (0..8u8)
        .map(|i| make_acct(&format!("life-eoa-{i}"), Some(&[0x9, 0x1, 0x2, i * 2])))
        .collect();
    let bh1 = keccak256(b"life-b1");
    let mut b1_accts = vec![
        (
            c1,
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(100),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ),
        (
            c2,
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(200),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ),
    ];
    for &e in &eoas {
        b1_accts.push((
            e,
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(500),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }
    let b1_stor = vec![
        (
            c1,
            c1_slots
                .iter()
                .enumerate()
                .map(|(i, &s)| (s, Some(U256::from_u64((i + 1) as u64))))
                .collect::<Vec<_>>(),
        ),
        (
            c2,
            c2_slots
                .iter()
                .enumerate()
                .map(|(i, &s)| (s, Some(U256::from_u64((i + 101) as u64))))
                .collect::<Vec<_>>(),
        ),
    ];
    let r6_1 = db6
        .commit_flat_v2(FlatBlockUpdate {
            parent: db6.head_block(),
            block_number: 1,
            block_hash: bh1,
            accounts: b1_accts.clone(),
            storage: b1_stor.clone(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let r7_1 = db7
        .commit_flat_v2(FlatBlockUpdate {
            parent: db7.head_block(),
            block_number: 1,
            block_hash: bh1,
            accounts: b1_accts,
            storage: b1_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(r6_1.state_root, r7_1.state_root);
    db6.checkpoint_through(bh1).unwrap();
    db7.checkpoint_through(bh1).unwrap();
    assert_eq!(db7.verify_inline_merkle_v2().unwrap(), r7_1.state_root);

    // Block 2: SELFDESTRUCT + recreate c1 with DIFFERENT 6 slots (`storage_generation` bumps 1 -> 2!).
    // Must NEVER reuse stale gen=1 DataV7 footer auth!
    let bh2 = keccak256(b"life-b2");
    let b2_accts = vec![(
        c1,
        Some(AccountState {
            nonce: 1,
            balance: U256::from_u64(999),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        }),
    )];
    let b2_stor = vec![
        (
            c1,
            c1_slots[..6]
                .iter()
                .enumerate()
                .map(|(i, &s)| (s, Some(U256::from_u64(7777 + i as u64))))
                .collect::<Vec<_>>(),
        ),
        (c2, vec![(c2_slots[0], Some(U256::from_u64(4242)))]),
    ];
    let r6_2 = db6
        .commit_flat_v2(FlatBlockUpdate {
            parent: db6.head_block(),
            block_number: 2,
            block_hash: bh2,
            accounts: b2_accts.clone(),
            storage: b2_stor.clone(),
            wiped_storages: vec![c1],
        })
        .unwrap();
    let r7_2 = db7
        .commit_flat_v2(FlatBlockUpdate {
            parent: db7.head_block(),
            block_number: 2,
            block_hash: bh2,
            accounts: b2_accts,
            storage: b2_stor,
            wiped_storages: vec![c1],
        })
        .unwrap();
    assert_eq!(r6_2.state_root, r7_2.state_root);

    // Block 3: uncommitted block, then REORG back to block 2!
    let bh3_bad = keccak256(b"life-b3-bad");
    db7.commit_flat_v2(FlatBlockUpdate {
        parent: db7.head_block(),
        block_number: 3,
        block_hash: bh3_bad,
        accounts: vec![(eoas[0], None)],
        storage: vec![(c1, vec![(c1_slots[0], Some(U256::from_u64(1)))])],
        wiped_storages: Vec::new(),
    })
    .unwrap();
    db7.rollback(1).expect("rollback to bh2");
    assert_eq!(db7.state_root(), r7_2.state_root);

    // Checkpoint block 2 (writes fresh gen=2 DataV7 footer for c1!), then update c1 in block 3!
    db6.checkpoint_through(bh2).unwrap();
    db7.checkpoint_through(bh2).unwrap();
    assert_eq!(db7.verify_inline_merkle_v2().unwrap(), r7_2.state_root);

    db7.reset_v7_footer_stats();
    let bh3 = keccak256(b"life-b3-good");
    let b3_stor = vec![(c1, vec![(c1_slots[1], Some(U256::from_u64(8888)))])];
    let b3_accts = vec![(
        eoas[2],
        Some(AccountState {
            nonce: 9,
            balance: U256::from_u64(12345),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        }),
    )];
    let r6_3 = db6
        .commit_flat_v2(FlatBlockUpdate {
            parent: db6.head_block(),
            block_number: 3,
            block_hash: bh3,
            accounts: b3_accts.clone(),
            storage: b3_stor.clone(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let r7_3 = db7
        .commit_flat_v2(FlatBlockUpdate {
            parent: db7.head_block(),
            block_number: 3,
            block_hash: bh3,
            accounts: b3_accts,
            storage: b3_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(r6_3.state_root, r7_3.state_root);
    let post_sd_stats = db7.v7_footer_stats();
    assert!(
        post_sd_stats.storage_auth_hits > 0 && post_sd_stats.state_auth_hits > 0,
        "expected fresh gen=2 storage & state footer auth hits after checkpoint, got {post_sd_stats:?}"
    );
    db7.checkpoint_through(bh3).unwrap();

    // Online compaction + .sflt Ribbon filter + .lidx 1-hop LeafDirectory compatibility!
    let _ = db7.compact_underfilled_pages(90, 64).expect("compact v7");
    let sflt_stats = db7.build_storage_filter(1024 * 1024, 0).expect("sflt v7");
    assert!(sflt_stats.covered_slots > 0);
    let lidx_stats = db7.build_leaf_directory().expect("lidx v7");
    assert!(lidx_stats.leaf_count > 0);

    // Verify reads through .sflt + .lidx return exact values!
    let snap = db7.begin_read(ethrexdb::At::Head).unwrap();
    assert_eq!(
        snap.storage(c1, c1_slots[1]).unwrap(),
        Some(U256::from_u64(8888))
    );
    assert_eq!(snap.storage(c1, c1_slots[9]).unwrap(), None);
    assert_eq!(db7.verify_inline_merkle_v2().unwrap(), r7_3.state_root);

    // 2. Test migrate_to_v7 (from Format v6 -> Format v7)!
    let p_mig = dir.path().join("migrated_v7.dat");
    db6.checkpoint_through(bh3).unwrap();
    let mig = db6
        .migrate_to_v7(&p_mig, BulkConfig::default())
        .expect("migrate_to_v7");
    assert_eq!(mig.target_format, FORMAT_MAJOR_V7);
    assert_eq!(mig.state_root, r6_3.state_root);

    let mig_store: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&p_mig).unwrap());
    let db_mig = Database::open(mig_store, cfg_0b).expect("open migrated v7");
    assert!(db_mig.is_format_v7());
    assert_eq!(db_mig.verify_inline_merkle_v2().unwrap(), r6_3.state_root);
    db_mig.shutdown().unwrap();

    // 3. Test EthrexStateStore v7 constructors (buffered, direct O_DIRECT, bulk_load_v7_streaming_path) + cold O_DIRECT reopen!
    let p_buf = dir.path().join("ethrex_v7_buf.dat");
    let st_buf =
        EthrexStateStore::create_v7_buffered_path(&p_buf, cfg_0b, genesis).expect("v7 buffered");
    assert!(st_buf.is_format_v7());
    drop(st_buf);

    let p_dir = dir.path().join("ethrex_v7_direct.dat");
    let st_dir =
        EthrexStateStore::create_v7_direct_path(&p_dir, cfg_0b, genesis).expect("v7 direct");
    assert!(st_dir.is_format_v7());
    drop(st_dir);

    let p_bulk = dir.path().join("ethrex_v7_bulk.dat");
    let mut bulk_accts: Vec<BulkFlatAccount> = eoas
        .iter()
        .map(|&a| {
            (
                a,
                AccountState {
                    nonce: 3,
                    balance: U256::from_u64(42),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
                Vec::new(),
            )
        })
        .collect();
    bulk_accts.push((
        c1,
        AccountState {
            nonce: 5,
            balance: U256::from_u64(777),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        },
        c1_slots
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, U256::from_u64(i as u64 + 1)))
            .collect(),
    ));
    bulk_accts.sort_by_key(|(a, _, _)| *a);
    let (st_bulk, _, bulk_root) = EthrexStateStore::bulk_load_v7_streaming_path(
        &p_bulk,
        cfg_0b,
        0,
        genesis.hash,
        BulkConfig::default(),
        bulk_accts.into_iter().map(Ok::<_, ethrexdb::BulkError>),
    )
    .expect("bulk_load_v7_streaming_path");
    assert!(st_bulk.is_format_v7());
    drop(st_bulk);

    // Cold O_DIRECT reopen with 0 B hot cache and verify footer auth hits fire!
    let st_reopen = EthrexStateStore::open_direct_path_with_qd(&p_bulk, cfg_0b, 64, 4)
        .expect("cold O_DIRECT reopen v7");
    assert!(st_reopen.is_format_v7());
    assert_eq!(st_reopen.verify_inline_merkle_v2().unwrap(), bulk_root);
    let db_reopen = st_reopen.database();
    let bh_cold = keccak256(b"cold-odirect-blk1");
    db_reopen
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_reopen.head_block(),
            block_number: 1,
            block_hash: bh_cold,
            accounts: vec![(
                eoas[0],
                Some(AccountState {
                    nonce: 4,
                    balance: U256::from_u64(99),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: vec![(c1, vec![(c1_slots[0], Some(U256::from_u64(555)))])],
            wiped_storages: Vec::new(),
        })
        .expect("cold O_DIRECT commit");
    let cold_stats = st_reopen.v7_footer_stats();
    assert!(
        cold_stats.storage_auth_hits > 0 && cold_stats.state_auth_hits > 0,
        "expected cold O_DIRECT 0 B hot-cache footer auth hits, got {cold_stats:?}"
    );
}

#[test]
fn format_v7_v2_session_and_v1_to_v6_backward_compat() {
    // 1. Pipelined V2BlockCommitSession on Format v7 with 0 B hot cache matches Format v6 bit-for-bit!
    let mut bulk: Vec<BulkFlatAccount> = Vec::new();
    let mut accts: Vec<AccountHash> = Vec::new();
    let mut contracts: Vec<(AccountHash, Vec<SlotHash>)> = Vec::new();
    for b in 0..8u8 {
        for j in 0..8u8 {
            let a = make_acct(&format!("sess-eoa-{b}-{j}"), Some(&[0x2, 0x0, b, j * 2]));
            accts.push(a);
            bulk.push((
                a,
                AccountState {
                    nonce: 1,
                    balance: U256::from_u64(5_000 + j as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
                Vec::new(),
            ));
        }
    }
    for c in 0..6u8 {
        let a = make_acct(&format!("sess-c-{c}"), Some(&[0x6, 0x0, c]));
        let mut svec = Vec::new();
        let mut shashes = Vec::new();
        for s in 0..10u8 {
            let sh = make_slot(&format!("sess-s-{c}-{s}"), Some(&[s]));
            shashes.push(sh);
            svec.push((sh, U256::from_u64(s as u64 + 1)));
        }
        svec.sort_by_key(|(s, _)| *s);
        contracts.push((a, shashes));
        bulk.push((
            a,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(10_000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            svec,
        ));
    }
    bulk.sort_by_key(|(a, _, _)| *a);

    let cfg = Config::default()
        .cache_bytes(4 * 1024 * 1024)
        .hot_subtree_cache_bytes(0)
        .async_checkpoint(true)
        .auto_checkpoint(true)
        .checkpoint_lag(4);
    let bhash0 = keccak256(b"v7-sess-genesis");
    let (db6, _, r6_0) = Database::bulk_load_v6_streaming(
        Arc::new(FaultInjectingMemoryStore::new()),
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
    )
    .unwrap();
    let (db7, _, r7_0) = Database::bulk_load_v7_streaming(
        Arc::new(FaultInjectingMemoryStore::new()),
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
    )
    .unwrap();
    assert_eq!(r6_0, r7_0);

    for blk in 1..=8u64 {
        let bh = keccak256(&format!("v7-sess-blk-{blk}").into_bytes());
        let p6 = db6.head_block();
        let p7 = db7.head_block();
        let mut s6 = db6.begin_v2_block_session(p6, blk, bh).unwrap();
        let mut s7 = db7.begin_v2_block_session(p7, blk, bh).unwrap();
        let mut stor_upd = Vec::new();
        for (c, (ca, cslots)) in contracts.iter().enumerate() {
            let sm = vec![(
                cslots[(blk as usize + c) % cslots.len()],
                Some(U256::from_u64(blk * 100 + c as u64 + 1)),
            )];
            s6.submit_contract_storage_overlap(*ca, &sm, false);
            s7.submit_contract_storage_overlap(*ca, &sm, false);
            stor_upd.push((*ca, sm));
        }
        let mut a_upd = Vec::new();
        for j in 0..6usize {
            let a = accts[(blk as usize * 7 + j * 5) % accts.len()];
            a_upd.push((
                a,
                Some(AccountState {
                    nonce: blk + 1,
                    balance: U256::from_u64(99_000 + blk + j as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }
        let rec6 = s6
            .finish(FlatBlockUpdate {
                parent: p6,
                block_number: blk,
                block_hash: bh,
                accounts: a_upd.clone(),
                storage: stor_upd.clone(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let rec7 = s7
            .finish(FlatBlockUpdate {
                parent: p7,
                block_number: blk,
                block_hash: bh,
                accounts: a_upd,
                storage: stor_upd,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(rec6.state_root, rec7.state_root, "session block {blk} mismatch");
    }
    let fstats = db7.v7_footer_stats();
    assert!(
        fstats.storage_auth_hits > 0 && fstats.state_auth_hits > 0,
        "expected V2BlockCommitSession v7 footer auth hits, got {fstats:?}"
    );
    db7.checkpoint_through(db7.head_block().hash).unwrap();
    assert_eq!(db7.verify_inline_merkle_v2().unwrap(), db6.state_root());

    // 2. Verify Format v1-v6 databases still create, open, and report exact versions unchanged!
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"compat-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let c = Config::default().async_checkpoint(false);
    let d1 = Database::create(Arc::new(FaultInjectingMemoryStore::new()), c, genesis, None).unwrap();
    let d2 = Database::create_v2(Arc::new(FaultInjectingMemoryStore::new()), c, genesis).unwrap();
    let d3 = Database::create_v3(Arc::new(FaultInjectingMemoryStore::new()), c, genesis).unwrap();
    let d4 = Database::create_v4(Arc::new(FaultInjectingMemoryStore::new()), c, genesis).unwrap();
    let d5 = Database::create_v5(Arc::new(FaultInjectingMemoryStore::new()), c, genesis).unwrap();
    let d6 = Database::create_v6(Arc::new(FaultInjectingMemoryStore::new()), c, genesis).unwrap();
    let d7 = Database::create_v7(Arc::new(FaultInjectingMemoryStore::new()), c, genesis).unwrap();
    assert_eq!(d1.format_major(), 1);
    assert_eq!(d2.format_major(), 2);
    assert!(d3.is_format_v3() && !d3.is_format_v7());
    assert!(d4.is_format_v4() && !d4.is_format_v7());
    assert!(d5.is_format_v5() && !d5.is_format_v7());
    assert!(d6.is_format_v6() && !d6.is_format_v7());
    assert!(d7.is_format_v7() && !d7.is_format_v6());
}

#[test]
fn format_v7_codex_audit_regression_suite() {
    use ethrexdb::merkle_v2::{MptChildRef, StorageBucketAuth};
    use ethrexdb::page::{BucketAuthRecord, RootPage};

    // 1. P2 #1: encode_data_v7_page_with_records must return Err(InvalidFooter) on malformed
    //    caller records instead of panicking (Empty ref on set bit, oversized Inline len,
    //    decreasing child_offsets).
    {
        let (entries, _, _, _, _, _) = sample_v7_page_entries();
        let slices: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let own_ref = PageRef::new(55, 1);

        let bad_empty_ref = BucketAuthRecord {
            is_storage: false,
            prefix_depth: 3,
            first_slot_idx: 1,
            end_slot_idx: 7,
            storage_gen: 0,
            auth: StorageBucketAuth {
                child_refs: [MptChildRef::Empty; 16],
                child_offsets: [0, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6],
                non_empty_mask: 1,
            },
        };
        assert!(matches!(
            encode_data_v7_page_with_records(own_ref, &slices, &[bad_empty_ref]),
            Err(PageError::InvalidFooter(_))
        ));

        let mut bad_inline = bad_empty_ref;
        bad_inline.auth.child_refs[0] = MptChildRef::Inline {
            len: 32, // invalid: Inline len must be 1..=31
            bytes: [0u8; 31],
        };
        assert!(matches!(
            encode_data_v7_page_with_records(own_ref, &slices, &[bad_inline]),
            Err(PageError::InvalidFooter(_))
        ));

        let mut bad_offsets = bad_empty_ref;
        bad_offsets.auth.child_refs[0] = MptChildRef::Hash(H256::ZERO);
        bad_offsets.auth.child_offsets[1] = 3;
        bad_offsets.auth.child_offsets[2] = 1; // decreasing -> would underflow without check
        assert!(matches!(
            encode_data_v7_page_with_records(own_ref, &slices, &[bad_offsets]),
            Err(PageError::InvalidFooter(_))
        ));
    }

    // 2. P1 #2: Partial/truncated intra-page footer record AND mismatched storage_gen in footer
    //    record MUST be rejected fail-closed on KvPageView::decode!
    {
        let (entries, _, _, _, sgen, _) = sample_v7_page_entries();
        let slices: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let own_ref = PageRef::new(56, 1);
        let valid_page =
            encode_data_v7_page(own_ref, &slices, LeafBoundaryProof::INTERIOR_ONLY).unwrap();
        let valid_view = KvPageView::decode(&valid_page, Some(own_ref), None, None).unwrap();
        let recs = valid_view.decode_footer_records();
        let stor_rec = recs.iter().copied().find(|r| r.is_storage).unwrap();
        assert_eq!(stor_rec.storage_gen, sgen);

        // Wrong storage_gen in footer record -> rejected at KvPageView::decode!
        let mut wrong_gen = stor_rec;
        wrong_gen.storage_gen = sgen + 1;
        let p_wrong_gen =
            encode_data_v7_page_with_records(own_ref, &slices, &[wrong_gen]).unwrap();
        assert!(matches!(
            KvPageView::decode(&p_wrong_gen, Some(own_ref), None, None),
            Err(PageError::InvalidFooter(_))
        ));
    }

    // 3. P1 #1: Multi-leaf bulk-load boundary insert regression!
    //    Create enough entries in ONE FanOut shard (byte 0x11) so bulk_load_v7 splits it into
    //    multiple leaves, with contracts near leaf boundaries whose initial slots are all high
    //    (`0x80..`), then insert LOWER slots (`0x01..`) that route to the previous leaf via
    //    `shortest_fence`, checkpoint, and verify bit-identical root + verify_inline_merkle_v2!
    {
        let mut bulk: Vec<BulkFlatAccount> = Vec::new();
        let mut contracts: Vec<AccountHash> = Vec::new();
        for i in 0..80u16 {
            let a = make_acct(
                &format!("bnd-c-{i}"),
                Some(&[0x1, 0x1, ((i >> 4) & 0x0f) as u8, (i & 0x0f) as u8]),
            );
            contracts.push(a);
            let mut slots = Vec::new();
            for s in 0..6u8 {
                // High first nibble 0x8..0xd so inserting 0x0.. can route left of a boundary!
                let sh = make_slot(&format!("bnd-s-{i}-{s}"), Some(&[0x8 + s]));
                slots.push((sh, U256::from_u64((s + 1) as u64)));
            }
            slots.sort_by_key(|(s, _)| *s);
            bulk.push((
                a,
                AccountState {
                    nonce: 1,
                    balance: U256::from_u64(1000 + i as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
                slots,
            ));
        }
        bulk.sort_by_key(|(a, _, _)| *a);

        let cfg = Config::default()
            .cache_bytes(4 * 1024 * 1024)
            .hot_subtree_cache_bytes_strict(0)
            .async_checkpoint(false)
            .auto_checkpoint(false);
        let bhash0 = keccak256(b"bnd-genesis");
        let (db6, _, r6_0) = Database::bulk_load_v6_streaming(
            Arc::new(FaultInjectingMemoryStore::new()),
            cfg,
            0,
            bhash0,
            BulkConfig::default(),
            bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
        )
        .unwrap();
        let (db7, _, r7_0) = Database::bulk_load_v7_streaming(
            Arc::new(FaultInjectingMemoryStore::new()),
            cfg,
            0,
            bhash0,
            BulkConfig::default(),
            bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
        )
        .unwrap();
        assert_eq!(r6_0, r7_0);
        assert!(db7.tree_stats().unwrap().leaf_pages >= 4);

        // Insert a low slot `0x00..` into EVERY contract and checkpoint!
        let bh1 = keccak256(b"bnd-blk1");
        let low_stor: Vec<_> = contracts
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                let low = make_slot(&format!("bnd-low-{i}"), Some(&[0x0, 0x0]));
                (a, vec![(low, Some(U256::from_u64(777)))])
            })
            .collect();
        let r6_1 = db6
            .commit_flat_v2(FlatBlockUpdate {
                parent: db6.head_block(),
                block_number: 1,
                block_hash: bh1,
                accounts: Vec::new(),
                storage: low_stor.clone(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let r7_1 = db7
            .commit_flat_v2(FlatBlockUpdate {
                parent: db7.head_block(),
                block_number: 1,
                block_hash: bh1,
                accounts: Vec::new(),
                storage: low_stor,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(r6_1.state_root, r7_1.state_root);
        db6.checkpoint_through(bh1).unwrap();
        db7.checkpoint_through(bh1).unwrap();
        // Fused single-pass verify MUST pass with zero stale boundary footers!
        assert_eq!(db7.verify_inline_merkle_v2().unwrap(), r7_1.state_root);

        // Update one high slot in every contract after checkpoint and verify root parity again!
        let bh2 = keccak256(b"bnd-blk2");
        let high_stor: Vec<_> = contracts
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                let hi = make_slot(&format!("bnd-s-{i}-0"), Some(&[0x8]));
                (a, vec![(hi, Some(U256::from_u64(9999)))])
            })
            .collect();
        let r6_2 = db6
            .commit_flat_v2(FlatBlockUpdate {
                parent: db6.head_block(),
                block_number: 2,
                block_hash: bh2,
                accounts: Vec::new(),
                storage: high_stor.clone(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let r7_2 = db7
            .commit_flat_v2(FlatBlockUpdate {
                parent: db7.head_block(),
                block_number: 2,
                block_hash: bh2,
                accounts: Vec::new(),
                storage: high_stor,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(r6_2.state_root, r7_2.state_root);
    }

    // 4. P3 #3: Targeted <=8 dirty nibble transition tests inside DataV7 footer fast path:
    //    - 1-clean-nibble collapse (state + storage) -> MUST HIT DataV7 footer!
    //    - 0-survivor collapse (state + storage) -> MUST HIT DataV7 footer!
    //    - Split transition (16 -> 22 slots in <=8 dirty nibbles) -> MUST fall back cleanly!
    {
        let eoa_bucket: Vec<AccountHash> = (0..5u8)
            .map(|i| make_acct(&format!("tr-eoa-{i}"), Some(&[0x5, 0x5, 0x5, i])))
            .collect();
        let eoa_zero: Vec<AccountHash> = (0..4u8)
            .map(|i| make_acct(&format!("tr-zero-{i}"), Some(&[0x5, 0x5, 0x6, i])))
            .collect();
        let c_collapse = make_acct("tr-c-col", Some(&[0x5, 0x5, 0x7]));
        let c_collapse_slots: Vec<SlotHash> = (0..5u8)
            .map(|i| make_slot(&format!("tr-cs-{i}"), Some(&[i])))
            .collect();
        let c_zero = make_acct("tr-c-zero", Some(&[0x5, 0x5, 0x8]));
        let c_zero_slots: Vec<SlotHash> = (0..4u8)
            .map(|i| make_slot(&format!("tr-zs-{i}"), Some(&[i])))
            .collect();
        let c_split = make_acct("tr-c-split", Some(&[0x5, 0x5, 0x9]));
        let c_split_slots: Vec<SlotHash> = (0..16u8)
            .map(|i| make_slot(&format!("tr-ss-{i}"), Some(&[i % 8, i])))
            .collect();

        let mut bulk: Vec<BulkFlatAccount> = Vec::new();
        for &a in eoa_bucket.iter().chain(eoa_zero.iter()) {
            bulk.push((
                a,
                AccountState {
                    nonce: 1,
                    balance: U256::from_u64(100),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
                Vec::new(),
            ));
        }
        for (ca, cslots) in [
            (c_collapse, &c_collapse_slots),
            (c_zero, &c_zero_slots),
            (c_split, &c_split_slots),
        ] {
            let mut sv: Vec<(SlotHash, U256)> = cslots
                .iter()
                .enumerate()
                .map(|(i, &s)| (s, U256::from_u64((i + 1) as u64)))
                .collect();
            sv.sort_by_key(|(s, _)| *s);
            bulk.push((
                ca,
                AccountState {
                    nonce: 1,
                    balance: U256::from_u64(500),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
                sv,
            ));
        }
        bulk.sort_by_key(|(a, _, _)| *a);

        let cfg = Config::default()
            .cache_bytes(4 * 1024 * 1024)
            .hot_subtree_cache_bytes_strict(0)
            .async_checkpoint(false)
            .auto_checkpoint(false);
        let bhash0 = keccak256(b"tr-genesis");
        let (db6, _, _) = Database::bulk_load_v6_streaming(
            Arc::new(FaultInjectingMemoryStore::new()),
            cfg,
            0,
            bhash0,
            BulkConfig::default(),
            bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
        )
        .unwrap();
        let (db7, _, _) = Database::bulk_load_v7_streaming(
            Arc::new(FaultInjectingMemoryStore::new()),
            cfg,
            0,
            bhash0,
            BulkConfig::default(),
            bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
        )
        .unwrap();

        // 4a. 1-clean-nibble collapse: delete 4 of 5 nibbles (<= 8 dirty nibbles!), leaving nibble 0 clean!
        db7.reset_v7_footer_stats();
        let bh1 = keccak256(b"tr-b1");
        let a1: Vec<_> = eoa_bucket[1..].iter().map(|&a| (a, None)).collect();
        let s1 = vec![(
            c_collapse,
            c_collapse_slots[1..].iter().map(|&s| (s, None)).collect(),
        )];
        let r6 = db6
            .commit_flat_v2(FlatBlockUpdate {
                parent: db6.head_block(),
                block_number: 1,
                block_hash: bh1,
                accounts: a1.clone(),
                storage: s1.clone(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let r7 = db7
            .commit_flat_v2(FlatBlockUpdate {
                parent: db7.head_block(),
                block_number: 1,
                block_hash: bh1,
                accounts: a1,
                storage: s1,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(r6.state_root, r7.state_root);
        let st1 = db7.v7_footer_stats();
        assert!(
            st1.state_auth_hits >= 1 && st1.storage_auth_hits >= 1,
            "1-clean-nibble collapse must hit DataV7 footer: {st1:?}"
        );

        // 4b. 0-survivor collapse: delete ALL 4 nibbles (<= 8 dirty nibbles!) -> Empty!
        db7.reset_v7_footer_stats();
        let bh2 = keccak256(b"tr-b2");
        let a2: Vec<_> = eoa_zero.iter().map(|&a| (a, None)).collect();
        let s2 = vec![(
            c_zero,
            c_zero_slots.iter().map(|&s| (s, None)).collect(),
        )];
        let r6 = db6
            .commit_flat_v2(FlatBlockUpdate {
                parent: db6.head_block(),
                block_number: 2,
                block_hash: bh2,
                accounts: a2.clone(),
                storage: s2.clone(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let r7 = db7
            .commit_flat_v2(FlatBlockUpdate {
                parent: db7.head_block(),
                block_number: 2,
                block_hash: bh2,
                accounts: a2,
                storage: s2,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(r6.state_root, r7.state_root);
        let st2 = db7.v7_footer_stats();
        assert!(
            st2.state_auth_hits >= 1 && st2.storage_auth_hits >= 1,
            "0-survivor collapse must hit DataV7 footer: {st2:?}"
        );

        // 4c. Split transition (16 -> 22 slots using only 2 dirty nibbles <= 8!) -> clean fallback!
        db7.reset_v7_footer_stats();
        let bh3 = keccak256(b"tr-b3");
        let new_slots: Vec<_> = (0..6u8)
            .map(|k| {
                (
                    make_slot(&format!("tr-add-{k}"), Some(&[k % 2, 0xf])),
                    Some(U256::from_u64(800 + k as u64)),
                )
            })
            .collect();
        let r6 = db6
            .commit_flat_v2(FlatBlockUpdate {
                parent: db6.head_block(),
                block_number: 3,
                block_hash: bh3,
                accounts: Vec::new(),
                storage: vec![(c_split, new_slots.clone())],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let r7 = db7
            .commit_flat_v2(FlatBlockUpdate {
                parent: db7.head_block(),
                block_number: 3,
                block_hash: bh3,
                accounts: Vec::new(),
                storage: vec![(c_split, new_slots)],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(r6.state_root, r7.state_root);
        let st3 = db7.v7_footer_stats();
        assert!(
            st3.footer_misses >= 1,
            "split transition must fall back cleanly from DataV7 footer: {st3:?}"
        );

        // 5. P2 #2: Post-genesis migrate_to_v7 preserves original genesis_hash AND block_hash!
        let dir = tempfile::tempdir().unwrap();
        let mig_path = dir.path().join("mig_post_genesis_v7.dat");
        db6.checkpoint_through(bh3).unwrap();
        let report = db6.migrate_to_v7(&mig_path, BulkConfig::default()).unwrap();
        assert_eq!(report.block_number, 3);
        assert_eq!(report.block_hash, bh3);
        assert_eq!(report.state_root, r6.state_root);

        let raw_store = PosixFileStore::open(&mig_path).unwrap();
        let root_buf = raw_store.read_pages(&[0]).unwrap().outcomes.pop().unwrap().unwrap();
        let (decoded_root, major) = RootPage::decode_with_major(&root_buf, 0).unwrap();
        assert_eq!(major, FORMAT_MAJOR_V7);
        assert_eq!(decoded_root.genesis_hash, bhash0, "genesis_hash must be preserved across migrate_to_v7");
        assert_eq!(decoded_root.block_hash, bh3, "block_hash must match durable tip");
        assert_eq!(decoded_root.block_number, 3);
        assert_eq!(decoded_root.state_root, r6.state_root);
    }
}

#[test]
fn format_v7_composes_with_1hop_lidx_directory_and_checkpoints() {
    let mut bulk: Vec<BulkFlatAccount> = Vec::new();
    let mut eoas: Vec<AccountHash> = Vec::new();
    let mut small_contracts: Vec<(AccountHash, Vec<SlotHash>)> = Vec::new();

    for b in 0..32u8 {
        for j in 0..10u8 {
            let a = make_acct(
                &format!("v7-lidx-eoa-{b}-{j}"),
                Some(&[0x2, b >> 4, b & 0x0f, (j + 1) % 16]),
            );
            eoas.push(a);
            bulk.push((
                a,
                AccountState {
                    nonce: 1,
                    balance: U256::from_u64(1000 + b as u64 * 10 + j as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
                Vec::new(),
            ));
        }
    }
    for c in 0..20u8 {
        let a = make_acct(&format!("v7-lidx-c-{c}"), Some(&[0x5, c >> 4, c & 0x0f]));
        let mut slots = Vec::new();
        let mut shs = Vec::new();
        for s in 0..10u8 {
            let sh = make_slot(&format!("v7-lidx-s-{c}-{s}"), Some(&[s % 16, (c + s) % 16]));
            shs.push(sh);
            slots.push((sh, U256::from_u64(100 + c as u64 * 20 + s as u64)));
        }
        slots.sort_by_key(|(s, _)| *s);
        small_contracts.push((a, shs));
        bulk.push((
            a,
            AccountState {
                nonce: 2,
                balance: U256::from_u64(50_000 + c as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }
    bulk.sort_by_key(|(a, _, _)| *a);

    let cfg = Config::default()
        .cache_bytes(4 * 1024 * 1024)
        .hot_subtree_cache_bytes(0)
        .async_checkpoint(false)
        .auto_checkpoint(false);

    let bhash0 = keccak256(b"v7-lidx-genesis");
    let store_v6 = Arc::new(FaultInjectingMemoryStore::new());
    let store_v7 = Arc::new(FaultInjectingMemoryStore::new());

    let (db_v6, _, root0_v6) = Database::bulk_load_v6_streaming(
        store_v6,
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
    )
    .expect("bulk_load_v6");
    let (db_v7, _, root0_v7) = Database::bulk_load_v7_streaming(
        store_v7,
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
    )
    .expect("bulk_load_v7");
    assert_eq!(root0_v6, root0_v7);

    let lidx_stats = db_v7
        .build_leaf_directory()
        .expect("build_leaf_directory on Format v7");
    assert!(lidx_stats.leaf_count >= 2);

    db_v7.reset_v7_footer_stats();
    for blk in 1..=8u64 {
        let bh = keccak256(&format!("v7-lidx-blk-{blk}").into_bytes());
        let eoa = eoas[(blk as usize * 11) % eoas.len()];
        let (ca, ref cslots) = small_contracts[(blk as usize * 3) % small_contracts.len()];
        let sh = cslots[(blk as usize) % cslots.len()];
        let update_accts = vec![(
            eoa,
            Some(AccountState {
                nonce: blk + 2,
                balance: U256::from_u64(9_000 + blk),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        )];
        let update_stor = vec![(ca, vec![(sh, Some(U256::from_u64(7_000 + blk)))])];

        let r6 = db_v6
            .commit_flat_v2(FlatBlockUpdate {
                parent: db_v6.head_block(),
                block_number: blk,
                block_hash: bh,
                accounts: update_accts.clone(),
                storage: update_stor.clone(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let r7 = db_v7
            .commit_flat_v2(FlatBlockUpdate {
                parent: db_v7.head_block(),
                block_number: blk,
                block_hash: bh,
                accounts: update_accts,
                storage: update_stor,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(
            r6.state_root, r7.state_root,
            "Format v7 + .lidx block {blk} state root mismatch"
        );
        if blk % 3 == 0 {
            db_v6.checkpoint_through(bh).unwrap();
            db_v7.checkpoint_through(bh).unwrap();
        }
    }

    let fstats = db_v7.v7_footer_stats();
    let lstats = db_v7.leaf_directory_stats().expect("lidx stats");
    assert!(
        fstats.state_auth_hits > 0 && fstats.storage_auth_hits > 0,
        "Format v7 + .lidx must hit BOTH state and storage footers: {fstats:?}"
    );
    assert!(
        lstats.hits > 0,
        "Format v7 + .lidx must record 1-hop .lidx hits: {lstats:?}"
    );
    assert_eq!(
        db_v7.verify_inline_merkle_v2().unwrap(),
        db_v6.verify_inline_merkle_v2().unwrap()
    );
}
