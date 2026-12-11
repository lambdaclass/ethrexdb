#![forbid(unsafe_code)]

use std::sync::Arc;

use ethrexdb::alloc::audit_partition;
use ethrexdb::codec::{AccountState, FlatAccountRow, FlatStorageRow};
#[cfg(target_os = "linux")]
use ethrexdb::io::uring::IoUringDirectStore;
use ethrexdb::page::{
    KvPageView, PAGE_SIZE, PageKind, PageRef, RootPage, encode_data_page,
    encode_data_page_for_format, encode_data_v5_page, encoded_data_page_bytes_for_format,
};
use ethrexdb::sim::{VoprConfig, run_vopr_seed_v5};
use ethrexdb::{
    AccountHash, At, BulkConfig, BulkError, BulkFlatAccount, Config, Database, DbKey,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexStateStore, FORMAT_MAJOR_V5,
    FaultInjectingMemoryStore, FlatBlockUpdate, H256, NibblePath, PageStore, SlotHash, U256,
    keccak256, verify_mpt_proof,
};

fn test_acct(seed: &str) -> AccountHash {
    AccountHash(keccak256(seed.as_bytes()))
}

fn test_slot(seed: &str) -> SlotHash {
    SlotHash(keccak256(seed.as_bytes()))
}

fn u256_wei(eth_units: u64) -> U256 {
    // Realistic wei value with 16 trailing zero bytes (tz = 16 -> trimmed by DataV5!).
    let mut b = [0u8; 32];
    b[8..16].copy_from_slice(&eth_units.to_be_bytes());
    U256(b)
}

#[test]
fn data_v5_codec_roundtrip_owner_dict_varint_tz_and_corruption_rejection() {
    let own_ref = PageRef::new(42, 7);

    // 1. Mixed-contract page with common prefix (even & odd nibble prefix tests!).
    for &odd_prefix in &[false, true] {
        let mut entries: Vec<(DbKey, Vec<u8>)> = Vec::new();
        for c in 0u8..8 {
            let mut ah = keccak256(&[b'c', c, if odd_prefix { 1 } else { 0 }]).0;
            // Force exact 2-byte or 5-nibble common prefix across all contracts on this page.
            ah[0] = 0xAB;
            ah[1] = 0xCD;
            if odd_prefix {
                ah[2] = (ah[2] & 0x0F) | 0x50; // 5-nibble common prefix: 0xABCD5
            }
            let acct = AccountHash(H256(ah));
            let sgen = match c {
                0..=3 => 1u64, // gen == 1 elision (0 bytes!)
                4 => 0u64,             // varint 0 (1 byte)
                5 => 2u64,             // varint 2 (1 byte)
                6 => 16_384u64,        // multi-byte varint
                _ => u64::MAX,         // 10-byte varint
            };
            let acc_row = FlatAccountRow {
                storage_generation: sgen,
                account: AccountState {
                    nonce: c as u64 * 17,
                    balance: U256::from_u64(1_000_000_000 * (c as u64 + 1)),
                    storage_root: H256([c.wrapping_add(1); 32]),
                    code_hash: EMPTY_KECCAK_HASH,
                },
            };
            entries.push((DbKey::flat_account(acct), acc_row.encode()));

            for s in 0u8..4 {
                let slot = SlotHash(keccak256(&[b's', c, s]));
                let val = match s {
                    0 => U256::from_u64(1),            // tz = 0
                    1 => U256::from_u64(0x1200),       // tz = 1 (not trimmed)
                    2 => U256::from_u64(0x12_0000),    // tz = 2 (trimmed!)
                    _ => u256_wei((c as u64 + 1) * 7), // tz = 16 (trimmed!)
                };
                let srow = FlatStorageRow {
                    storage_generation: sgen,
                    value: val,
                };
                entries.push((DbKey::flat_storage(acct, slot), srow.encode().unwrap()));
            }
        }
        entries.sort_by_key(|a| a.0);

        let slices: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let est_v5 = encoded_data_page_bytes_for_format(true, slices.len(), |i| slices[i]);
        let page_v5 = encode_data_v5_page(own_ref, &slices).expect("encode DataV5");
        let page_v4 = encode_data_page(own_ref, &slices).expect("encode v4 DataPage");

        let view_v5 = KvPageView::decode(&page_v5, Some(own_ref), None, Some(1000))
            .expect("decode DataV5");
        let view_v4 = KvPageView::decode(&page_v4, Some(own_ref), Some(PageKind::Data), Some(1000))
            .expect("decode v4 Data");

        assert_eq!(view_v5.header.kind, PageKind::DataV5);
        assert!(view_v5.is_data());
        assert!(
            view_v5.owner_dict_len() >= 8,
            "mixed-contract page must populate in-page Owner Dictionary"
        );
        assert_eq!(
            view_v5.occupied_bytes(),
            est_v5,
            "encoded_data_page_bytes_for_format MUST be 100% byte-identical to encode_data_v5_page"
        );
        assert!(
            view_v5.occupied_bytes() < view_v4.occupied_bytes(),
            "DataV5 ({}) must beat v4 DataPage ({}) on mixed-contract page",
            view_v5.occupied_bytes(),
            view_v4.occupied_bytes()
        );

        // Verify every single entry via key_at, with_value_at, value_cow, get_with, lower_bound, entry_tag, to_data_entries.
        assert_eq!(view_v5.len(), entries.len());
        for (i, (k, expected_v)) in entries.iter().enumerate() {
            assert_eq!(view_v5.key_at(i), *k);
            assert_eq!(view_v5.entry_tag(i), k.tag);
            assert_eq!(view_v5.lower_bound(k), i);
            assert_eq!(view_v5.value_cow(i).as_ref(), expected_v.as_slice());
            view_v5.with_value_at(i, |v| assert_eq!(v, expected_v.as_slice()));
            let found = view_v5.get_with(k, |opt| opt.map(|s| s.to_vec()));
            assert_eq!(found.as_deref(), Some(expected_v.as_slice()));
        }
        assert_eq!(view_v5.to_data_entries(), entries);

        // Absent key lookup returns None.
        let missing = DbKey::flat_account(test_acct("absent-key-not-in-page"));
        assert!(view_v5.get_with(&missing, |opt| opt.is_none()));

        // Bit-flip corruption rejection (CRC32C check).
        for flip_pos in [0usize, 4, 64, 70, PAGE_SIZE - 1] {
            let mut corrupt = page_v5.clone();
            corrupt.0[flip_pos] ^= 0x80;
            assert!(
                KvPageView::decode(&corrupt, Some(own_ref), None, Some(1000)).is_err(),
                "bit flip at byte {flip_pos} must be rejected"
            );
        }

        // Tampered semantic flag WITH valid recomputed CRC32C MUST also be rejected!
        let mut bad_meta = page_v5.clone();
        // Flip both GEN_DEFAULT_1 and GEN_VARINT on slot 0 (illegal simultaneous flags).
        let slot0_meta_off = 64
            + view_v5.prefix.packed_len()
            + 2
            + view_v5.owner_dict_len() * (64 - view_v5.prefix.len()).div_ceil(2)
            + 3;
        bad_meta.0[slot0_meta_off] |= 0x20 | 0x40;
        // Recompute hardware CRC32C over header[0..56] + payload[64..4096] (ordinary page checksum).
        bad_meta.0[56..60].fill(0);
        let crc = crc32c::crc32c(&bad_meta.0);
        bad_meta.0[56..60].copy_from_slice(&crc.to_le_bytes());
        assert!(
            KvPageView::decode(&bad_meta, Some(own_ref), None, Some(1000)).is_err(),
            "illegal simultaneous GEN_DEFAULT_1 | GEN_VARINT flags must be rejected even with valid CRC"
        );
    }

    // 2. Single-contract mega-contract page: verify high slot packing density (`prefix == 64`).
    let mega = test_acct("mega-usdt-contract");
    let mut mega_entries: Vec<(DbKey, Vec<u8>)> = (0u64..80)
        .map(|s| {
            let slot = test_slot(&format!("slot-{s}"));
            let val = if s % 2 == 0 {
                u256_wei(s + 1)
            } else {
                U256::from_u64(1000 + s)
            };
            let row = FlatStorageRow {
                storage_generation: 1,
                value: val,
            };
            (DbKey::flat_storage(mega, slot), row.encode().unwrap())
        })
        .collect();
    mega_entries.sort_by_key(|a| a.0);
    let slices: Vec<(DbKey, &[u8])> = mega_entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let v5_bytes = encoded_data_page_bytes_for_format(true, slices.len(), |i| slices[i]);
    let v4_bytes = encoded_data_page_bytes_for_format(false, slices.len(), |i| slices[i]);
    assert!(
        v5_bytes <= PAGE_SIZE,
        "80 mega-contract slots must fit on ONE 4 KiB DataV5 page (got {v5_bytes} B)"
    );
    assert!(
        v4_bytes > PAGE_SIZE,
        "same 80 mega-contract slots overflow a v4 DataPage ({v4_bytes} B > 4096 B)"
    );
    let page = encode_data_page_for_format(true, own_ref, &slices).expect("encode mega DataV5");
    let view = KvPageView::decode(&page, Some(own_ref), None, Some(1000)).unwrap();
    assert_eq!(view.owner_dict_len(), 0);
    assert_eq!(view.occupied_bytes(), v5_bytes);
    assert_eq!(view.to_data_entries(), mega_entries);
}

#[test]
fn format_v5_vs_v4_disk_size_and_bit_identical_state_root_proof() {
    // Build realistic mainnet-like flat state large enough to span multiple leaves per FanOut bucket:
    // - 10,000 EOAs (no storage)
    // - 2,000 small/medium contracts (8-24 slots each -> ~32,000 mixed-contract slots, triggers Owner Dictionary!)
    // - 8 mega-contracts (2,500 slots each -> 20,000 single-contract slots, triggers prefix + gen==1 elision + tz U256 trimming!)
    let mut bulk: Vec<BulkFlatAccount> = Vec::with_capacity(12_008);
    let mut eoa_accts = Vec::new();
    let mut small_contracts = Vec::new();
    let mut mega_contracts = Vec::new();

    for i in 0..10_000u64 {
        let a = test_acct(&format!("v5-eoa-{i}"));
        if i < 200 {
            eoa_accts.push(a);
        }
        bulk.push((
            a,
            AccountState {
                nonce: i % 50,
                balance: u256_wei(i + 1),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            Vec::new(),
        ));
    }
    for c in 0..2_000u64 {
        let a = test_acct(&format!("v5-small-c-{c}"));
        let n_slots = 8 + (c % 17);
        let mut slots = Vec::with_capacity(n_slots as usize);
        for s in 0..n_slots {
            let sh = test_slot(&format!("v5-small-{c}-{s}"));
            let val = if s % 3 == 0 {
                u256_wei(c * 10 + s + 1)
            } else {
                U256::from_u64(c * 1000 + s + 1)
            };
            slots.push((sh, val));
        }
        if c < 16 {
            small_contracts.push((a, slots.clone()));
        }
        bulk.push((
            a,
            AccountState {
                nonce: 1,
                balance: U256::ZERO,
                storage_root: EMPTY_TRIE_HASH,
                code_hash: keccak256(&c.to_le_bytes()),
            },
            slots,
        ));
    }
    for m in 0..8u64 {
        let a = test_acct(&format!("v5-mega-c-{m}"));
        let mut slots = Vec::with_capacity(2_500);
        for s in 0..2_500u64 {
            let sh = test_slot(&format!("v5-mega-{m}-{s}"));
            let val = if s % 2 == 0 {
                u256_wei(m * 1000 + s + 1)
            } else {
                U256::from_u64(100_000 + m * 1000 + s)
            };
            slots.push((sh, val));
        }
        mega_contracts.push((a, slots.clone()));
        bulk.push((
            a,
            AccountState {
                nonce: 1,
                balance: u256_wei(500 + m),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: keccak256(&[0xAA, m as u8]),
            },
            slots,
        ));
    }
    bulk.sort_unstable_by_key(|(a, _, _)| *a);

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .row_cache_bytes(2 * 1024 * 1024)
        .auto_checkpoint(true)
        .async_checkpoint(true)
        .checkpoint_lag(4);
    let genesis_hash = keccak256(b"v5-vs-v4-genesis");

    let store_v4 = Arc::new(FaultInjectingMemoryStore::new());
    let (db_v4, stats_v4, root_v4) = Database::bulk_load_v4_streaming(
        store_v4.clone(),
        cfg,
        0,
        genesis_hash,
        BulkConfig::default(),
        bulk.iter().cloned().map(Ok::<_, BulkError>),
    )
    .expect("bulk_load_v4_streaming");

    let store_v5 = Arc::new(FaultInjectingMemoryStore::new());
    let (db_v5, stats_v5, root_v5) = Database::bulk_load_v5_streaming(
        store_v5.clone(),
        cfg,
        0,
        genesis_hash,
        BulkConfig::default(),
        bulk.iter().cloned().map(Ok::<_, BulkError>),
    )
    .expect("bulk_load_v5_streaming");

    assert!(db_v4.is_format_v4());
    assert!(!db_v4.is_format_v5());
    assert!(db_v5.is_format_v5());
    assert_eq!(db_v5.format_major(), FORMAT_MAJOR_V5);
    assert_eq!(
        root_v5, root_v4,
        "Format v5 and Format v4 bulk-loaded state roots MUST be bit-identical!"
    );

    let savings_pct =
        (1.0 - (stats_v5.physical_bytes as f64 / stats_v4.physical_bytes as f64)) * 100.0;
    let leaf_savings_pct =
        (1.0 - (stats_v5.leaf_pages as f64 / stats_v4.leaf_pages as f64)) * 100.0;
    println!(
        "Format v5 vs v4 compression proof: v4={} KiB ({} leaves) -> v5={} KiB ({} leaves) | -{:.1}% disk, -{:.1}% leaves!",
        stats_v4.physical_bytes / 1024,
        stats_v4.leaf_pages,
        stats_v5.physical_bytes / 1024,
        stats_v5.leaf_pages,
        savings_pct,
        leaf_savings_pct,
    );
    assert!(
        savings_pct >= 20.0,
        "expected >= 20% disk savings on realistic mainnet-like state, got {savings_pct:.1}%"
    );
    assert!(
        leaf_savings_pct >= 20.0,
        "expected >= 20% fewer leaf pages, got {leaf_savings_pct:.1}%"
    );

    // Replay 20 blocks (mixed direct commits + V2BlockCommitSession + SELFDESTRUCT+recreate + rollback + checkpoints).
    for blk in 1u64..=20 {
        let p4 = db_v4.head_block();
        let p5 = db_v5.head_block();
        assert_eq!(p4, p5);
        let bhash = keccak256(&blk.to_le_bytes());

        let mut upd_accounts = Vec::new();
        let mut upd_storage = Vec::new();
        let mut wiped = Vec::new();

        for j in 0..10usize {
            let a = eoa_accts[((blk as usize) * 19 + j * 7) % eoa_accts.len()];
            upd_accounts.push((
                a,
                Some(AccountState {
                    nonce: blk + j as u64,
                    balance: u256_wei(blk * 100 + j as u64 + 1),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }
        // On block 7, SELFDESTRUCT + recreate a small contract (bumping storage_generation -> 2 -> varint path!).
        if blk == 7 {
            let (c_acct, ref c_slots) = small_contracts[0];
            wiped.push(c_acct);
            upd_accounts.push((
                c_acct,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(42),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: keccak256(b"recreated-code"),
                }),
            ));
            upd_storage.push((
                c_acct,
                vec![(c_slots[0].0, Some(U256::from_u64(999_000)))],
            ));
        }
        // Mutate 2 mega-contracts (updates + deletions + new slots).
        for m in 0..2usize {
            let (m_acct, ref m_slots) = mega_contracts[(blk as usize + m) % mega_contracts.len()];
            let mut smuts = Vec::new();
            for k in 0..8usize {
                let sh = m_slots[((blk as usize) * 13 + k * 29) % m_slots.len()].0;
                let val = if k == 0 && blk % 3 == 0 {
                    None // delete slot
                } else {
                    Some(u256_wei(blk * 50 + k as u64 + 1))
                };
                smuts.push((sh, val));
            }
            smuts.push((
                test_slot(&format!("new-slot-{blk}-{m}")),
                Some(U256::from_u64(blk * 777 + m as u64 + 1)),
            ));
            upd_storage.push((m_acct, smuts));
        }

        if blk % 2 == 0 {
            let mut s4 = db_v4.begin_v2_block_session(p4, blk, bhash).unwrap();
            let mut s5 = db_v5.begin_v2_block_session(p5, blk, bhash).unwrap();
            s4.submit_account_deltas(&upd_accounts);
            s5.submit_account_deltas(&upd_accounts);
            for (acct, smuts) in &upd_storage {
                let is_wiped = wiped.contains(acct);
                s4.submit_storage_deltas(*acct, smuts, is_wiped);
                s5.submit_storage_deltas(*acct, smuts, is_wiped);
            }
            let r4 = s4
                .finish(FlatBlockUpdate {
                    parent: p4,
                    block_number: blk,
                    block_hash: bhash,
                    accounts: upd_accounts.clone(),
                    storage: upd_storage.clone(),
                    wiped_storages: wiped.clone(),
                })
                .unwrap();
            let r5 = s5
                .finish(FlatBlockUpdate {
                    parent: p5,
                    block_number: blk,
                    block_hash: bhash,
                    accounts: upd_accounts,
                    storage: upd_storage,
                    wiped_storages: wiped,
                })
                .unwrap();
            assert_eq!(
                r4.state_root, r5.state_root,
                "session block {blk} root mismatch"
            );
        } else {
            let r4 = db_v4
                .commit_flat_v2(FlatBlockUpdate {
                    parent: p4,
                    block_number: blk,
                    block_hash: bhash,
                    accounts: upd_accounts.clone(),
                    storage: upd_storage.clone(),
                    wiped_storages: wiped.clone(),
                })
                .unwrap();
            let r5 = db_v5
                .commit_flat_v2(FlatBlockUpdate {
                    parent: p5,
                    block_number: blk,
                    block_hash: bhash,
                    accounts: upd_accounts,
                    storage: upd_storage,
                    wiped_storages: wiped,
                })
                .unwrap();
            assert_eq!(
                r4.state_root, r5.state_root,
                "direct block {blk} root mismatch"
            );
        }

        // On block 13, test a 2-block rollback on both!
        if blk == 13 {
            let uncommitted = (db_v4.head_block().number - db_v4.durable_head().block.number) as usize;
            if uncommitted >= 2 {
                db_v4.rollback(2).unwrap();
                db_v5.rollback(2).unwrap();
                assert_eq!(db_v4.state_root(), db_v5.state_root());
            }
        }
    }

    let h4 = db_v4.head_block().hash;
    let h5 = db_v5.head_block().hash;
    db_v4.checkpoint_through(h4).unwrap();
    db_v5.checkpoint_through(h5).unwrap();
    assert_eq!(db_v4.state_root(), db_v5.state_root());

    // Full streaming Merkle verification + deep TigerBeetle scrub on Format v5!
    let verified_root = db_v5.verify_inline_merkle_v2().expect("verify v5");
    assert_eq!(verified_root, db_v5.state_root());
    let scrub = db_v5.scrub_all_pages().expect("scrub v5");
    assert_eq!(scrub.state_root, db_v5.state_root());
    assert!(scrub.merkle_anchors_verified > 0);

    // Verify MPT proofs for mega-contract on Format v5!
    let snap5 = db_v5.begin_read(At::Head).unwrap();
    let (m0, ref m0_slots) = mega_contracts[0];
    let proof = snap5
        .get_proof_v2(m0, &[m0_slots[0].0, m0_slots[1].0])
        .expect("get_proof_v2 on v5");
    verify_mpt_proof(
        db_v5.state_root(),
        &NibblePath::from_account(m0),
        &proof.account_proof,
    )
    .expect("v5 account proof valid");
    for sp in &proof.storage_proofs {
        verify_mpt_proof(
            proof.state.unwrap().storage_root,
            &NibblePath::from_h256(&sp.slot.0),
            &sp.proof,
        )
        .expect("v5 storage proof valid");
    }
    drop(snap5);

    // Cold reopen from MemoryPageStore!
    let final_root = db_v5.state_root();
    db_v4.shutdown().unwrap();
    db_v5.shutdown().unwrap();
    drop(db_v4);
    drop(db_v5);

    let reopened = Database::open(store_v5.clone(), cfg).expect("reopen v5");
    assert!(reopened.is_format_v5());
    assert_eq!(reopened.state_root(), final_root);
    assert_eq!(reopened.verify_inline_merkle_v2().unwrap(), final_root);
    reopened.shutdown().unwrap();
}

#[test]
fn format_v5_full_lifecycle_compaction_sflt_and_disk_io_parity() {
    let dir = std::env::temp_dir().join(format!(
        "ethrexdb_format_v5_test_{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("state_v5.dat");
    let sflt_path = dir.join("state_v5.sflt");

    let mut bulk: Vec<BulkFlatAccount> = Vec::new();
    let mut all_slots = Vec::new();
    for c in 0..40u64 {
        let a = test_acct(&format!("disk-v5-c-{c}"));
        let mut slots = Vec::new();
        for s in 0..30u64 {
            let sh = test_slot(&format!("disk-v5-s-{c}-{s}"));
            slots.push((sh, u256_wei(c * 100 + s + 1)));
            all_slots.push((a, sh));
        }
        bulk.push((
            a,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(1000 + c),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }
    bulk.sort_unstable_by_key(|(a, _, _)| *a);

    let cfg = Config::default()
        .cache_bytes(8 * 1024 * 1024)
        .auto_checkpoint(true)
        .async_checkpoint(true)
        .checkpoint_lag(4);
    let (store_adapter, _bstats, init_root) = EthrexStateStore::bulk_load_v5_streaming_path(
        &path,
        cfg,
        0,
        keccak256(b"disk-v5-gen"),
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .expect("bulk_load_v5_streaming_path");
    let db = store_adapter.database();
    assert!(db.is_format_v5());
    assert_eq!(db.state_root(), init_root);

    // Delete 50% of slots across several blocks to create underfilled DataV5 leaves, then compact!
    for blk in 1u64..=5 {
        let parent = db.head_block();
        let bhash = keccak256(&[b'd', blk as u8]);
        let mut del_map: std::collections::BTreeMap<AccountHash, Vec<(SlotHash, Option<U256>)>> =
            std::collections::BTreeMap::new();
        for (idx, &(a, sh)) in all_slots.iter().enumerate() {
            if idx % 5 == (blk as usize - 1) && idx % 2 == 0 {
                del_map.entry(a).or_default().push((sh, None));
            }
        }
        db.commit_flat_v2(FlatBlockUpdate {
            parent,
            block_number: blk,
            block_hash: bhash,
            accounts: Vec::new(),
            storage: del_map.into_iter().collect(),
            wiped_storages: Vec::new(),
        })
        .expect("delete commit");
    }
    let tip_hash = db.head_block().hash;
    db.checkpoint_through(tip_hash).unwrap();

    // Online sibling compaction MUST keep leaves as DataV5 and pass full audit + scrub!
    let _creport = db
        .compact_underfilled_pages(85, 256)
        .expect("compact_underfilled_pages on v5");

    // Build + persist + reload StorageSlotFilter (Ribbon EDBSFLT2) on Format v5!
    let _fstats = db
        .build_storage_filter(1024 * 1024, 1)
        .expect("build_storage_filter on v5");
    db.save_storage_filter(&sflt_path)
        .expect("save_storage_filter");
    db.load_storage_filter(&sflt_path)
        .expect("load_storage_filter on v5");

    // Verify 0 false negatives for every surviving slot!
    let snap = db.begin_read(At::Head).unwrap();
    for (idx, &(a, sh)) in all_slots.iter().enumerate() {
        let val = snap.storage(a, sh).expect("storage");
        if idx % 2 != 0 {
            assert!(val.is_some(), "surviving slot must NOT be false-negative!");
        } else {
            assert!(val.is_none());
        }
    }
    drop(snap);

    let expected_root = db.state_root();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), expected_root);
    db.scrub_all_pages().expect("scrub v5 disk");
    db.shutdown().unwrap();
    drop(store_adapter);

    // Reopen via strict O_DIRECT IoUringDirectStore on Linux + verify on-disk RootPage major == 5!
    #[cfg(target_os = "linux")]
    {
        let ustore = Arc::new(
            IoUringDirectStore::open(&path, 64, 4).expect("open O_DIRECT IoUringDirectStore v5"),
        );
        let root_batch = ustore.read_pages(&[0, 1]).unwrap();
        let mut best_major = 0u16;
        let mut best_root: Option<RootPage> = None;
        for (slot, out) in root_batch.outcomes.into_iter().enumerate() {
            if let Ok(p) = out
                && let Ok((rp, maj)) = RootPage::decode_with_major(&p, slot as u64)
                && best_root
                    .as_ref()
                    .is_none_or(|b| rp.generation > b.generation)
            {
                best_major = maj;
                best_root = Some(rp);
            }
        }
        assert_eq!(best_major, FORMAT_MAJOR_V5);
        let audit = audit_partition(ustore.as_ref(), best_root.as_ref().unwrap())
            .expect("audit_partition on O_DIRECT v5");
        assert!(audit.live_tree_pages > 2);

        let db_direct = Database::open(ustore, cfg).expect("open v5 O_DIRECT");
        assert!(db_direct.is_format_v5());
        assert_eq!(db_direct.state_root(), expected_root);
        assert_eq!(db_direct.verify_inline_merkle_v2().unwrap(), expected_root);
        db_direct.shutdown().unwrap();
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn format_v5_vopr_async_30_seeds_and_determinism() {
    let vcfg = VoprConfig {
        steps: 55,
        async_checkpoint: true,
        ..Default::default()
    };
    for seed in 0x5500_0001u64..0x5500_001Fu64 {
        let st = run_vopr_seed_v5(seed, vcfg)
            .unwrap_or_else(|e| panic!("Format v5 VOPR failed: {e}"));
        assert!(st.commits + st.session_commits > 0);
    }

    // Strict bit-for-bit seed determinism check on Format v5 (sync mode = 100% deterministic)!
    let det_cfg = VoprConfig {
        steps: 60,
        async_checkpoint: false,
        ..Default::default()
    };
    let s1 = run_vopr_seed_v5(0x55DE_7E11, det_cfg).expect("v5 det run 1");
    let s2 = run_vopr_seed_v5(0x55DE_7E11, det_cfg).expect("v5 det run 2");
    assert_eq!(s1, s2, "Format v5 VOPR MUST be bit-for-bit deterministic!");
}

#[test]
fn format_v5_edge_cases_and_ethrex_adapter_direct_reads_and_code_slab() {
    // 1. Edge-case codec soundness: synthetic all-zero FlatStorage payload AND interleaved tags
    //    sharing the same account prefix MUST encode & decode canonically with exact byte sizing!
    let acct_a = test_acct("edge_acct_a");
    let acct_b = test_acct("edge_acct_b");
    let mut s_lo = [0u8; 32];
    s_lo[0] = 0x01;
    let mut s_hi = [0u8; 32];
    s_hi[0] = 0x20;
    let mut s_hi2 = [0u8; 32];
    s_hi2[0] = 0x21;

    let mut entries: Vec<(DbKey, Vec<u8>)> = vec![
        (DbKey::flat_account(acct_a), FlatAccountRow {
            storage_generation: 1,
            account: AccountState {
                nonce: 1,
                balance: U256::from_u64(42),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
        }.encode()),
        // Synthetic all-zero 4-byte payload after gen=1 (len 12) must NOT emit invalid FLAG_VAL_TZ!
        (
            DbKey::flat_storage(acct_a, SlotHash(H256(s_lo))),
            vec![1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ),
        // Interleaved StorageNode interrupts acct_a's flat run -> second flat run for acct_a
        // must NOT duplicate acct_a inside the sorted Owner Dictionary!
        (
            DbKey::storage_node(acct_a, NibblePath::from_nibbles(&[0x1, 0x0]).unwrap()).unwrap(),
            vec![0xaa, 0xbb, 0xcc],
        ),
        (
            DbKey::flat_storage(acct_a, SlotHash(H256(s_hi))),
            FlatStorageRow {
                storage_generation: 1,
                value: u256_wei(7),
            }
            .encode()
            .unwrap(),
        ),
        (
            DbKey::flat_storage(acct_a, SlotHash(H256(s_hi2))),
            FlatStorageRow {
                storage_generation: 3,
                value: U256::from_u64(999),
            }
            .encode()
            .unwrap(),
        ),
        (
            DbKey::flat_account(acct_b),
            FlatAccountRow {
                storage_generation: 2,
                account: AccountState {
                    nonce: 5,
                    balance: U256::from_u64(100),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
            }
            .encode(),
        ),
    ];
    entries.sort_by_key(|(k, _)| *k);

    let slice_entries: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let own_ref = PageRef::new(9, 1);
    let est = encoded_data_page_bytes_for_format(true, slice_entries.len(), |i| slice_entries[i]);
    let page = encode_data_v5_page(own_ref, &slice_entries).expect("encode edge-case DataV5");
    let view = KvPageView::decode(&page, Some(own_ref), Some(PageKind::DataV5), None)
        .expect("decode edge-case DataV5");
    assert_eq!(est, view.header.lo as usize + (PAGE_SIZE - view.header.hi as usize));
    for (i, (k, expected_val)) in entries.iter().enumerate() {
        assert_eq!(view.key_at(i), *k);
        assert_eq!(view.entry_tag(i), k.tag);
        assert_eq!(view.lower_bound(k), i);
        let got = view.get_with(k, |opt| opt.map(|b| b.to_vec()));
        assert_eq!(got.as_deref(), Some(expected_val.as_slice()));
    }

    // 2. EthrexStateStore Format v5 + zero-copy direct reads + prefetch_mixed + CodeSlab!
    let dir = std::env::temp_dir().join(format!(
        "ethrexdb_v5_adapter_codeslab_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("state_v5.dat");
    let code_path = dir.join("state_v5.code");

    let bytecode = vec![0x60u8, 0x80, 0x60, 0x40, 0x52, 0x00, 0xf3];
    let code_hash = keccak256(&bytecode);
    let acct1 = test_acct("v5_adapter_acct1");
    let slot1 = test_slot("v5_adapter_slot1");
    let slot2 = test_slot("v5_adapter_slot2");
    let val1 = u256_wei(123);
    let val2 = U256::from_u64(456_789);
    let bulk_accts: Vec<BulkFlatAccount> = vec![(
        acct1,
        AccountState {
            nonce: 7,
            balance: u256_wei(10),
            storage_root: EMPTY_TRIE_HASH,
            code_hash,
        },
        vec![(slot1, val1), (slot2, val2)],
    )];

    let cfg = Config {
        cache_bytes: 8 * 1024 * 1024,
        row_cache_bytes: 1024 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    };
    let (adapter, _stats, root) = EthrexStateStore::bulk_load_v5_streaming_path(
        &db_path,
        cfg,
        1,
        H256([0x55; 32]),
        BulkConfig::default(),
        bulk_accts.into_iter().map(Ok::<_, BulkError>),
    )
    .expect("bulk_load_v5_streaming_path");
    assert_eq!(adapter.format_major(), FORMAT_MAJOR_V5);
    assert!(adapter.is_format_v5());
    assert!(!adapter.is_format_v4());

    adapter
        .attach_code_slab(&code_path, 4 * 1024 * 1024)
        .expect("attach code slab");
    let code_stats = adapter
        .bulk_load_code(std::iter::once(Ok::<_, ethrexdb::DbError>((
            code_hash,
            bytecode.clone(),
        ))))
        .expect("bulk_load_code");
    assert_eq!(code_stats.num_codes, 1);
    assert_eq!(
        adapter.get_code(code_hash).unwrap().as_deref(),
        Some(bytecode.as_slice())
    );

    let view = adapter.state_view(At::Head).unwrap();
    let _pstats = view.prefetch_mixed(&[acct1], &[(acct1, slot1), (acct1, slot2)], &[]);
    let got_acct = view.get_account_direct(acct1).unwrap().unwrap();
    assert_eq!(got_acct.nonce, 7);
    assert_eq!(got_acct.code_hash, code_hash);
    assert_eq!(view.get_storage_direct(acct1, slot1).unwrap(), Some(val1.0));
    let multi = view.multi_get_storage_direct(&[(acct1, slot1), (acct1, slot2)]);
    assert_eq!(multi[0].as_ref().unwrap(), &Some(val1.0));
    assert_eq!(multi[1].as_ref().unwrap(), &Some(val2.0));

    let proof = view.get_proof_v5_hashed(acct1, &[slot1, slot2]).unwrap();
    assert_eq!(proof.storage_proofs.len(), 2);
    assert!(
        verify_mpt_proof(root, &NibblePath::from_account(acct1), &proof.account_proof)
            .unwrap()
            .is_some()
    );

    drop(view);
    adapter.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
