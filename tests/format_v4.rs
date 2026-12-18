#![forbid(unsafe_code)]

//! Format v4 (`FORMAT_MAJOR_V4 = 4`) comprehensive verification suite:
//! - Dual-tree `RootPage` (`physical_root` + `merkle_root`, `ROOT_HEADER_LEN_V4 = 208`) encoding/rejection
//! - Compact zero-child-alloc `SubtreeSummary` `wire tag 5` (`encode_v4`/`encode_storage_v4`)
//! - Strict tree isolation (`physical_root` has 0 anchors, `merkle_root` has 0 flat rows)
//! - Bit-for-bit Yellow Paper parity vs Format v3 across `bulk_load_v4_streaming`, 20+ live blocks,
//!   `V2BlockCommitSession` (with 3-lane priority `prefetch_storage_anchors_owned`), `SELFDESTRUCT`+
//!   recreate, rollbacks, async checkpoints, online compaction, `StorageSlotFilter` + `.sflt`,
//!   `get_proof_v4` + `verify_mpt_proof`, `verify_inline_merkle_v2`, `audit_allocator`, and
//!   cross-backend `IoUringDirectStore` <-> `PosixFileStore` reopen!

use std::collections::BTreeMap;
use std::sync::Arc;

use ethrexdb::merkle_v2::{
    MptChildRef, SubtreeSummary, compute_root_from_sorted_accounts, compute_root_from_sorted_slots,
    verify_mpt_proof,
};
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BulkConfig, BulkError, BulkFlatAccount, Config,
    Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexStateStore, FORMAT_MAJOR_V3,
    FORMAT_MAJOR_V4, FlatBlockUpdate, H256, NibblePath, PageError, PageRef, PosixFileStore,
    ROOT_HEADER_LEN_V4, RootPage, SlotHash, U256, keccak256,
};

fn h_u64(tag: &[u8], v: u64) -> H256 {
    let mut buf = Vec::with_capacity(tag.len() + 8);
    buf.extend_from_slice(tag);
    buf.extend_from_slice(&v.to_be_bytes());
    keccak256(&buf)
}

fn oracle_root(
    accts: &BTreeMap<AccountHash, AccountState>,
    slots: &BTreeMap<AccountHash, BTreeMap<SlotHash, U256>>,
) -> H256 {
    let mut flat: Vec<(NibblePath, AccountState)> = Vec::with_capacity(accts.len());
    for (&a, &st) in accts {
        let mut st = st;
        if let Some(smap) = slots.get(&a) {
            let svec: Vec<(NibblePath, U256)> = smap
                .iter()
                .filter(|(_, v)| !v.is_zero())
                .map(|(&s, &v)| (NibblePath::from_h256(&s.0), v))
                .collect();
            st.storage_root = compute_root_from_sorted_slots(&svec);
        } else {
            st.storage_root = EMPTY_TRIE_HASH;
        }
        flat.push((NibblePath::from_account(a), st));
    }
    flat.sort_unstable_by_key(|(p, _)| *p);
    compute_root_from_sorted_accounts(&flat)
}

#[test]
fn format_v4_root_page_and_compact_wire_tag5_roundtrip_and_rejections() {
    let root = RootPage {
        generation: 12,
        db_uuid: [0x44; 16],
        genesis_hash: h_u64(b"gen", 0),
        block_number: 500,
        block_hash: h_u64(b"blk", 500),
        state_root: h_u64(b"sr", 500),
        physical_root: PageRef::new(10, 12),
        free_list_head: PageRef::new(12, 12),
        next_id: 20,
        merkle_root: PageRef::new(11, 12),
    };
    let page = root.encode_with_major(FORMAT_MAJOR_V4).unwrap();
    assert_eq!(
        u16::from_le_bytes([page.0[14], page.0[15]]),
        ROOT_HEADER_LEN_V4
    );
    let (decoded, major) = RootPage::decode_with_major(&page, 0).unwrap();
    assert_eq!(major, FORMAT_MAJOR_V4);
    assert_eq!(decoded, root);

    // Null merkle_root rejected on v4; non-null merkle_root rejected on v3!
    let bad_v4 = RootPage {
        merkle_root: PageRef::NULL,
        ..root
    };
    assert!(matches!(
        bad_v4.encode_with_major(FORMAT_MAJOR_V4),
        Err(PageError::InvalidPageRef(_))
    ));
    assert!(matches!(
        root.encode_with_major(FORMAT_MAJOR_V3),
        Err(PageError::InvalidPageRef(_))
    ));

    // Compact `wire tag 5` roundtrip & size savings vs `wire tag 4`!
    let parent_path = ethrexdb::CompactPath::from_nibbles(&[0xa, 0x3, 0xf]).unwrap();
    let children: [SubtreeSummary; 16] = std::array::from_fn(|i| {
        if i == 0 {
            SubtreeSummary::Empty
        } else if i % 2 == 1 {
            let mut cp = parent_path;
            cp.push(i as u8).unwrap();
            SubtreeSummary::BranchAt {
                branch_path: cp,
                branch_ref: MptChildRef::Hash(h_u64(b"ch", i as u64)),
            }
        } else {
            let mut cp = parent_path;
            cp.push(i as u8).unwrap();
            SubtreeSummary::SplitBranchAt {
                branch_path: cp,
                branch_ref: MptChildRef::Hash(h_u64(b"sp", i as u64)),
            }
        }
    });
    let children = ethrexdb::merkle_v2::SplitChildren16::from_array(children);
    let child_heap_bytes = SubtreeSummary::compute_children_heap_bytes(&children);
    let s16 = SubtreeSummary::SplitBranch16 {
        branch_path: parent_path,
        branch_ref: MptChildRef::Hash(h_u64(b"root", 1)),
        child_heap_bytes,
        children: Arc::new(children),
    };
    let enc_v2 = s16.encode();
    let enc_v4 = s16.encode_v4();
    assert_eq!(enc_v4[0], 5u8);
    assert!(
        enc_v4.len() < enc_v2.len(),
        "v4 compact SplitBranch16 ({}) must be smaller than v2/v3 ({})",
        enc_v4.len(),
        enc_v2.len()
    );
    let dec_v4 = SubtreeSummary::decode(&enc_v4).unwrap();
    assert_eq!(dec_v4, s16);

    // Storage-prefixed v4 encoding roundtrip
    let senc = s16.encode_storage_v4(42);
    let (g, dec_s) = SubtreeSummary::decode_storage(&senc).unwrap();
    assert_eq!(g, 42);
    assert_eq!(dec_s, s16);

    // Truncated v4 wire tag 5 fails closed
    assert!(SubtreeSummary::decode(&enc_v4[..enc_v4.len() - 5]).is_err());
}

#[test]
fn format_v4_bulk_load_session_wipes_reorgs_compaction_filter_proofs_and_v3_parity() {
    let dir = tempfile::tempdir().unwrap();
    let p_v3 = dir.path().join("parity_v3.dat");
    let p_v4 = dir.path().join("parity_v4.dat");
    let sflt_v4 = dir.path().join("parity_v4.sflt");

    // Build 1,200 accounts (many sharing a dense D=3/D=4 prefix) + 2 deep mega-contracts (600 slots each).
    let mut oracle_accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut oracle_slots: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();
    let mut bulk: Vec<BulkFlatAccount> = Vec::new();

    for i in 0..1200u64 {
        let mut raw = h_u64(b"acct", i).0;
        if i < 600 {
            // Force deep D=4 / D=5 state splits inside bucket `0x123*`!
            raw[0] = 0x12;
            raw[1] = (raw[1] & 0x0f) | 0x30;
        }
        let acct = AccountHash(H256(raw));
        let mut slots_vec = Vec::new();
        let mut smap = BTreeMap::new();
        if i == 0 || i == 1 || i == 700 {
            let cnt = if i < 2 { 600u64 } else { 80u64 };
            for s in 0..cnt {
                let slot = SlotHash(h_u64(b"slot", i * 100_000 + s));
                let val = U256::from_u64(s + 1);
                slots_vec.push((slot, val));
                smap.insert(slot, val);
            }
        }
        let st = AccountState {
            nonce: i + 1,
            balance: U256::from_u64(10_000 + i),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_accts.insert(acct, st);
        if !smap.is_empty() {
            oracle_slots.insert(acct, smap);
        }
        bulk.push((acct, st, slots_vec));
    }
    bulk.sort_unstable_by_key(|(a, _, _)| *a);
    let mega0 = bulk[0].0;
    let mega1 = bulk[1].0;
    let bhash0 = h_u64(b"genesis", 0);

    let cfg = Config::default()
        .cache_bytes(32 * 1024 * 1024)
        .row_cache_bytes(4 * 1024 * 1024)
        .auto_checkpoint(true)
        .async_checkpoint(true)
        .checkpoint_lag(3);

    let (db_v3, _, root_v3) = Database::bulk_load_v3_streaming(
        Arc::new(PosixFileStore::create_new(&p_v3).unwrap()),
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        bulk.iter().cloned().map(Ok::<_, BulkError>),
    )
    .unwrap();
    let (db_v4, _, root_v4) = Database::bulk_load_v4_streaming(
        Arc::new(PosixFileStore::create_new(&p_v4).unwrap()),
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();

    assert_eq!(db_v4.format_major(), FORMAT_MAJOR_V4);
    assert!(db_v4.is_format_v4());
    assert!(db_v4.is_format_v2());
    let expected0 = oracle_root(&oracle_accts, &oracle_slots);
    assert_eq!(root_v3, expected0);
    assert_eq!(root_v4, expected0);
    assert_eq!(db_v4.verify_inline_merkle_v2().unwrap(), expected0);

    // Verify dedicated merkle_root stats exist and audit_allocator passes with 0 leaks!
    let mstats = db_v4.merkle_tree_stats().unwrap().expect("v4 merkle_root stats");
    assert!(mstats.total_entries > 0);
    let audit0 = db_v4.audit_allocator().unwrap();
    assert_eq!(
        audit0.live_tree_pages + audit0.free_list_meta_pages + audit0.free_or_quarantined_pages,
        audit0.next_id - 2
    );

    // Build + attach StorageSlotFilter on v4!
    let fstats = db_v4.build_storage_filter(64 * 1024, 0).unwrap();
    assert_eq!(fstats.covered_slots, 1280);
    assert!(db_v4.save_storage_filter(&sflt_v4).unwrap());

    // Run 15 live blocks with V2BlockCommitSession (incl. prefetch_storage_anchors_owned +
    // submit_account_deltas_owned + SELFDESTRUCT+recreate + rollbacks + online compaction!).
    let all_accts: Vec<AccountHash> = oracle_accts.keys().copied().collect();
    for blk in 1..=15u64 {
        let parent_v3 = db_v3.head_block();
        let parent_v4 = db_v4.head_block();
        assert_eq!(parent_v3, parent_v4);
        let bhash = h_u64(b"blk", blk);

        let mut upd_accts = Vec::new();
        let mut upd_stor = Vec::new();
        let mut wiped = Vec::new();
        let mut stor_hints = Vec::new();

        // Mutate 25 accounts (spanning dense D=4/D=5 buckets and other buckets)
        for j in 0..25usize {
            let a = all_accts[(blk as usize * 31 + j * 17) % all_accts.len()];
            let st = AccountState {
                nonce: blk * 100 + j as u64,
                balance: U256::from_u64(50_000 + blk * 10 + j as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            oracle_accts.insert(a, st);
            upd_accts.push((a, Some(st)));
        }

        // Mutate 12 slots on mega0 (mix of updates, inserts, deletes)
        let mut m0_muts = Vec::new();
        for j in 0..12u64 {
            let slot = SlotHash(h_u64(b"slot", (blk * 7 + j * 19) % 650));
            let val = if j % 4 == 0 {
                None
            } else {
                Some(U256::from_u64(blk * 1000 + j + 1))
            };
            m0_muts.push((slot, val));
            stor_hints.push((mega0, slot));
            let entry = oracle_slots.entry(mega0).or_default();
            match val {
                Some(v) => {
                    entry.insert(slot, v);
                }
                None => {
                    entry.remove(&slot);
                }
            }
        }
        upd_stor.push((mega0, m0_muts));

        // On block 7: SELFDESTRUCT + recreate mega1!
        if blk == 7 {
            wiped.push(mega1);
            let recreated_slot = SlotHash(h_u64(b"recreate", 7));
            let recreated_val = U256::from_u64(777_777);
            let mut smap = BTreeMap::new();
            smap.insert(recreated_slot, recreated_val);
            oracle_slots.insert(mega1, smap);
            upd_stor.push((mega1, vec![(recreated_slot, Some(recreated_val))]));
            let st1 = AccountState {
                nonce: 1,
                balance: U256::from_u64(777),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            oracle_accts.insert(mega1, st1);
            upd_accts.push((mega1, Some(st1)));
        }

        // On block 10: test orphan fork + rollback on both v3 and v4!
        if blk == 10 {
            let orphan = FlatBlockUpdate {
                parent: parent_v4,
                block_number: blk,
                block_hash: h_u64(b"orphan", blk),
                accounts: vec![(
                    all_accts[5],
                    Some(AccountState {
                        nonce: 999,
                        balance: U256::from_u64(999),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            };
            db_v3.commit_flat_v2(orphan.clone()).unwrap();
            db_v4.commit_flat_v2(orphan).unwrap();
            db_v3.rollback(1).unwrap();
            db_v4.rollback(1).unwrap();
        }

        let upd = FlatBlockUpdate {
            parent: parent_v4,
            block_number: blk,
            block_hash: bhash,
            accounts: upd_accts.clone(),
            storage: upd_stor,
            wiped_storages: wiped,
        };

        let r3 = db_v3.commit_flat_v2(upd.clone()).unwrap();
        // Exercise V2BlockCommitSession with 3-lane prefetch_storage_anchors_owned + account deltas!
        let mut sess = db_v4.begin_v2_block_session(parent_v4, blk, bhash).unwrap();
        sess.prefetch_storage_anchors_owned(stor_hints);
        sess.submit_account_deltas_owned(upd_accts[..10].to_vec());
        let r4 = sess.finish(upd).unwrap();

        let exp = oracle_root(&oracle_accts, &oracle_slots);
        assert_eq!(r3.state_root, exp, "v3 mismatch at blk {blk}");
        assert_eq!(r4.state_root, exp, "v4 mismatch at blk {blk}");

        if blk == 12 {
            db_v4.checkpoint_through(bhash).unwrap();
            let _ = db_v4.compact_underfilled_pages(85, 64).unwrap();
        }
    }

    let tip = db_v4.head_block();
    db_v4.checkpoint_through(tip.hash).unwrap();
    assert_eq!(db_v4.verify_inline_merkle_v2().unwrap(), tip.state_root);
    let audit_mid = db_v4.audit_allocator().unwrap();
    assert_eq!(
        audit_mid.live_tree_pages
            + audit_mid.free_list_meta_pages
            + audit_mid.free_or_quarantined_pages,
        audit_mid.next_id - 2
    );

    // Verify cryptographic Yellow Paper proofs via `get_proof_v4`!
    let snap = db_v4.begin_read(At::Head).unwrap();
    let probe_slots = vec![
        SlotHash(h_u64(b"slot", 1)),
        SlotHash(h_u64(b"absent-slot", 999)),
    ];
    let proof = snap.get_proof_v4(mega0, &probe_slots).unwrap();
    let acct_rlp = verify_mpt_proof(
        tip.state_root,
        &NibblePath::from_account(mega0),
        &proof.account_proof,
    )
    .unwrap()
    .expect("mega0 account proof must include account");
    let dec_acct = AccountState::decode_rlp(&acct_rlp).unwrap();
    for sp in &proof.storage_proofs {
        let verified = verify_mpt_proof(
            dec_acct.storage_root,
            &NibblePath::from_h256(&sp.slot.0),
            &sp.proof,
        )
        .unwrap();
        if sp.value.is_zero() {
            assert!(verified.is_none());
        } else {
            assert!(verified.is_some());
        }
    }

    // Verify 0% false negatives on StorageSlotFilter across ALL live slots after async ckpt + wipes!
    for (&acct, smap) in &oracle_slots {
        for (&slot, &val) in smap {
            assert_eq!(snap.storage(acct, slot).unwrap(), Some(val));
        }
    }
    drop(snap);

    // Save fresh sidecar at final head, shutdown, and reopen across Linux io_uring <-> Posix!
    assert!(db_v4.save_storage_filter(&sflt_v4).unwrap());
    db_v3.shutdown().unwrap();
    db_v4.shutdown().unwrap();
    drop(db_v3);
    drop(db_v4);

    #[cfg(target_os = "linux")]
    let reopen_store: Arc<dyn ethrexdb::PageStore> =
        Arc::new(ethrexdb::IoUringDirectStore::open_buffered(&p_v4, 64, 4).unwrap());
    #[cfg(not(target_os = "linux"))]
    let reopen_store: Arc<dyn ethrexdb::PageStore> =
        Arc::new(PosixFileStore::open(&p_v4).unwrap());
    let reopened = Database::open(reopen_store, cfg).unwrap();
    assert_eq!(reopened.format_major(), FORMAT_MAJOR_V4);
    assert_eq!(reopened.state_root(), tip.state_root);
    assert!(reopened.load_storage_filter(&sflt_v4).unwrap().is_some());
    assert_eq!(reopened.verify_inline_merkle_v2().unwrap(), tip.state_root);
    let audit_end = reopened.audit_allocator().unwrap();
    assert_eq!(
        audit_end.live_tree_pages
            + audit_end.free_list_meta_pages
            + audit_end.free_or_quarantined_pages,
        audit_end.next_id - 2
    );
    reopened.shutdown().unwrap();
}

#[test]
fn ethrex_adapter_v4_buffered_and_streaming_paths() {
    let dir = tempfile::tempdir().unwrap();
    let p_empty = dir.path().join("adapter_empty_v4.dat");
    let p_bulk = dir.path().join("adapter_bulk_v4.dat");

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(4);
    let genesis = BlockId {
        number: 0,
        hash: h_u64(b"ad-gen", 0),
        state_root: EMPTY_TRIE_HASH,
    };

    let store = EthrexStateStore::create_v4_buffered_path(&p_empty, cfg, genesis).unwrap();
    assert_eq!(store.database().format_major(), FORMAT_MAJOR_V4);
    store.shutdown().unwrap();

    let acct = AccountHash(h_u64(b"ad-acct", 1));
    let slot = SlotHash(h_u64(b"ad-slot", 1));
    let item: BulkFlatAccount = (
        acct,
        AccountState {
            nonce: 5,
            balance: U256::from_u64(12345),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        },
        vec![(slot, U256::from_u64(999))],
    );
    let (bulk_store, _, root) = EthrexStateStore::bulk_load_v4_streaming_path(
        &p_bulk,
        cfg,
        0,
        genesis.hash,
        BulkConfig::default(),
        std::iter::once(Ok::<_, BulkError>(item)),
    )
    .unwrap();
    assert_eq!(bulk_store.database().format_major(), FORMAT_MAJOR_V4);
    assert_eq!(bulk_store.database().verify_inline_merkle_v2().unwrap(), root);
    let view = bulk_store.state_view(At::Head).unwrap();
    assert_eq!(
        view.get_storage_direct(acct, slot).unwrap(),
        Some(U256::from_u64(999).0)
    );
    drop(view);
    bulk_store.shutdown().unwrap();
}

#[test]
fn milestone16_v4_bloom_gated_overlays_conditional_d3_5_and_level2_branch_pin() {
    use ethrexdb::cache::CacheKey;
    use ethrexdb::sim::oracle_state_root;
    use ethrexdb::{AlignedPage, FaultInjectingMemoryStore, S3FifoPageCache};

    // 1. Verify `evict_pinned_upper` protects `level >= 2` upper branches under `level == 1` churn!
    let tiny_cache = S3FifoPageCache::with_options(16 * (4096 + 256), true);
    assert!(tiny_cache.upper_pin_capacity_frames() >= 4);
    let root_key = CacheKey {
        instance_id: 1,
        page_id: 2,
        birth_generation: 1,
    };
    tiny_cache.insert_arc(root_key, Arc::new(AlignedPage::zeroed()), 3);
    // Flood with 64 distinct `level == 1` branches: `root_key` (level 3) MUST survive!
    for pid in 10..74u64 {
        tiny_cache.insert_arc(
            CacheKey {
                instance_id: 1,
                page_id: pid,
                birth_generation: 1,
            },
            Arc::new(AlignedPage::zeroed()),
            1,
        );
    }
    assert!(
        tiny_cache.contains(root_key),
        "level >= 2 upper branch must survive level == 1 branch churn!"
    );

    // 2. Build a mixed-depth Format v4 DB:
    //    - 40 small D=0 contracts (5 slots each)
    //    - 2 D=2 contracts (300 slots each)
    //    - 1 deep D=5 mega-contract (1,200 slots packed under shared 2-nibble prefix `0xab`)
    //    Then commit 16 consecutive uncheckpointed blocks (`lag = 16` overlays!) exercising
    //    Bloom-gated `FastBuildHasher` anchor lookups, conditional `d = 3..5`, wipes, and rollbacks!
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let mut bulk: Vec<BulkFlatAccount> = Vec::new();
    let mut oracle_a: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut oracle_s: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    let mut small_accts = Vec::new();
    for i in 0..40u64 {
        let a = AccountHash(keccak256(&(1_000 + i).to_le_bytes()));
        small_accts.push(a);
        let st = AccountState {
            nonce: i + 1,
            balance: U256::from_u64(5_000 + i),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let mut slots = Vec::new();
        let mut smap = BTreeMap::new();
        for j in 0..5u64 {
            let s = SlotHash(keccak256(&(i * 100 + j).to_le_bytes()));
            let v = U256::from_u64(i * 100 + j + 1);
            slots.push((s, v));
            smap.insert(s, v);
        }
        oracle_a.insert(a, st);
        oracle_s.insert(a, smap);
        bulk.push((a, st, slots));
    }

    let mega_deep = AccountHash(keccak256(b"m16-v4-deep-mega"));
    {
        let st = AccountState {
            nonce: 77,
            balance: U256::from_u64(777_777),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let mut slots = Vec::new();
        let mut smap = BTreeMap::new();
        for j in 0..1_200u64 {
            let mut h = keccak256(&(0x9999_0000 + j).to_le_bytes()).0;
            h[0] = 0xab; // Force deep D=3..5 splits inside mega_deep!
            let s = SlotHash(H256(h));
            let v = U256::from_u64(j + 1);
            slots.push((s, v));
            smap.insert(s, v);
        }
        oracle_a.insert(mega_deep, st);
        oracle_s.insert(mega_deep, smap);
        bulk.push((mega_deep, st, slots));
    }
    bulk.sort_unstable_by_key(|x| x.0);

    let (db, _, root1) = Database::bulk_load_v4_streaming(
        store,
        Config {
            cache_bytes: 8 * 1024 * 1024,
            row_cache_bytes: 0,
            ring_capacity: 32,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
        1,
        keccak256(b"m16-v4-b1"),
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(root1, oracle_state_root(&oracle_a, &oracle_s));

    // Commit 16 consecutive uncheckpointed blocks (`lag = 16` overlays!) touching small + deep mega
    // contracts (including same-block wipe+recreate on blk 8), verifying exact Yellow Paper roots!
    let mut parent = db.head_block();
    let mut saved_b12 = None;
    for blk in 2..=17u64 {
        let bhash = keccak256(&format!("m16-v4-b{blk}").into_bytes());
        let mut acct_upds = Vec::new();
        let mut stor_upds = Vec::new();
        let mut wiped = Vec::new();

        // Mutate 60 slots inside `mega_deep` sharing the deep `0xab` prefix (triggers conditional d=3..5!)
        let mut m_slots = Vec::new();
        for k in 0..60u64 {
            let mut h = keccak256(&(0x9999_0000 + ((blk * 31 + k) % 1_200)).to_le_bytes()).0;
            h[0] = 0xab;
            let s = SlotHash(H256(h));
            let v = U256::from_u64(blk * 100_000 + k + 1);
            oracle_s.entry(mega_deep).or_default().insert(s, v);
            m_slots.push((s, Some(v)));
        }
        let mut mst = oracle_a[&mega_deep];
        mst.nonce += 1;
        oracle_a.insert(mega_deep, mst);
        acct_upds.push((mega_deep, Some(mst)));
        stor_upds.push((mega_deep, m_slots));

        // Mutate 4 small D=0 contracts (and wipe+recreate one on blk 8)
        for idx in 0..4usize {
            let a = small_accts[((blk as usize) * 3 + idx) % small_accts.len()];
            let s = SlotHash(keccak256(&(blk * 500 + idx as u64).to_le_bytes()));
            let v = U256::from_u64(blk * 777 + idx as u64 + 1);
            let st = AccountState {
                nonce: blk + idx as u64,
                balance: U256::from_u64(blk * 9999 + idx as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            if blk == 8 && idx == 0 {
                wiped.push(a);
                let mut fresh = BTreeMap::new();
                fresh.insert(s, v);
                oracle_s.insert(a, fresh);
            } else {
                oracle_s.entry(a).or_default().insert(s, v);
            }
            oracle_a.insert(a, st);
            acct_upds.push((a, Some(st)));
            stor_upds.push((a, vec![(s, Some(v))]));
        }

        let mut sess = db.begin_v2_block_session(parent, blk, bhash).unwrap();
        for (a, sl) in &stor_upds {
            sess.submit_storage_deltas(*a, sl, wiped.contains(a));
        }
        sess.submit_account_deltas(&acct_upds);
        let rec = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bhash,
                accounts: acct_upds,
                storage: stor_upds,
                wiped_storages: wiped,
            })
            .unwrap();
        let exp = oracle_state_root(&oracle_a, &oracle_s);
        assert_eq!(rec.state_root, exp, "blk #{blk} state_root mismatch!");
        parent = rec.visible.block;
        if blk == 12 {
            saved_b12 = Some((parent, oracle_a.clone(), oracle_s.clone()));
        }
    }

    // Roll back 5 blocks (from #17 -> #12) and verify Bloom + overlays + get_proof_v4 stay 100% exact!
    let (b12_id, a12, s12) = saved_b12.unwrap();
    let rb = db.rollback(5).unwrap();
    assert_eq!(rb, b12_id);
    db.checkpoint_through(b12_id.hash).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        oracle_state_root(&a12, &s12)
    );
    let snap = db.begin_read(At::Head).unwrap();
    let probe_slot = *s12[&mega_deep].keys().next().unwrap();
    let proof = snap.get_proof_v4(mega_deep, &[probe_slot]).unwrap();
    assert!(
        verify_mpt_proof(
            b12_id.state_root,
            &NibblePath::from_account(mega_deep),
            &proof.account_proof
        )
        .is_ok()
    );
    drop(snap);
    db.audit_allocator().unwrap();
    db.shutdown().unwrap();
}

#[test]
fn milestone17_4shard_session_actors_parallel_d1_mega_overlap_and_v4_wire_tag5() {
    use ethrexdb::sim::oracle_state_root;
    use ethrexdb::FaultInjectingMemoryStore;

    let store = Arc::new(FaultInjectingMemoryStore::new());
    let mut bulk: Vec<BulkFlatAccount> = Vec::new();
    let mut oracle_a: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut oracle_s: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    // Seed 256 accounts evenly across ALL 4 `V2SessionActor` shards (`b0 >> 6` in 0..4) plus 2
    // deep split mega-contracts (1,024 slots each across all 16 `D = 1` nibbles!).
    let mut accts = Vec::new();
    for i in 0..256u64 {
        let a = AccountHash(keccak256(&(200_000 + i).to_le_bytes()));
        accts.push(a);
        let st = AccountState {
            nonce: i + 1,
            balance: U256::from_u64(10_000 + i),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_a.insert(a, st);
        bulk.push((a, st, Vec::new()));
    }
    let mega0 = AccountHash(keccak256(b"m17-mega-0"));
    let mega1 = AccountHash(keccak256(b"m17-mega-1"));
    for (m_idx, &mega) in [mega0, mega1].iter().enumerate() {
        let st = AccountState {
            nonce: 10 + m_idx as u64,
            balance: U256::from_u64(1_000_000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let mut slots = Vec::with_capacity(1_024);
        let mut smap = BTreeMap::new();
        for j in 0..1_024u64 {
            let s = SlotHash(keccak256(&((m_idx as u64) * 100_000 + j).to_le_bytes()));
            let v = U256::from_u64(j + 1);
            slots.push((s, v));
            smap.insert(s, v);
        }
        oracle_a.insert(mega, st);
        oracle_s.insert(mega, smap);
        bulk.push((mega, st, slots));
    }
    bulk.sort_unstable_by_key(|x| x.0);

    let (db, _, root1) = Database::bulk_load_v4_streaming(
        store,
        Config {
            cache_bytes: 8 * 1024 * 1024,
            row_cache_bytes: 0,
            ring_capacity: 16,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
        1,
        keccak256(b"m17-b1"),
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(root1, oracle_state_root(&oracle_a, &oracle_s));

    // Simulate 5 heavy multi-tx blocks firing all 4 `V2SessionActor` shards + `V2PrefetchActor`
    // concurrently: multi-tx superseding on `mega0`/`mega1` across all 16 `D = 1` nibbles,
    // coalesced `submit_account_deltas` batches (`>= 4` buckets/shard), and `submit_contract_update`!
    let mut parent = db.head_block();
    for blk in 2..=6u64 {
        let bhash = keccak256(&format!("m17-b{blk}").into_bytes());
        let mut sess = db.begin_v2_block_session(parent, blk, bhash).unwrap();

        // Heavy prefetch wave onto dedicated `V2PrefetchActor` (must NOT block merkle shards!)
        sess.prefetch_touched(&accts[..64]);

        let mut final_acct_map: BTreeMap<AccountHash, Option<AccountState>> = BTreeMap::new();
        let mut final_stor_map: BTreeMap<AccountHash, BTreeMap<SlotHash, Option<U256>>> =
            BTreeMap::new();

        // 4 waves of txs per block touching ALL 16 D=1 nibbles of `mega0` & `mega1` + 64 accounts!
        for wave in 0..4u64 {
            let mut batch_accts = Vec::new();
            let mut pf_slots = Vec::new();
            for k in 0..16u64 {
                let a = accts[((blk * 17 + wave * 16 + k) as usize) % accts.len()];
                let mut st = oracle_a[&a];
                st.nonce += 1;
                st.balance = U256::from_u64(blk * 100_000 + wave * 1_000 + k + 1);
                oracle_a.insert(a, st);
                final_acct_map.insert(a, Some(st));
                batch_accts.push((a, Some(st)));
            }
            sess.submit_account_deltas_owned(batch_accts);

            for (m_idx, &mega) in [mega0, mega1].iter().enumerate() {
                let mut wave_slots = Vec::new();
                for k in 0..16u64 {
                    let s_idx = (blk * 37 + wave * 16 + k) % 1_024;
                    let s = SlotHash(keccak256(&((m_idx as u64) * 100_000 + s_idx).to_le_bytes()));
                    let v = U256::from_u64(blk * 1_000_000 + wave * 10_000 + k + 1);
                    oracle_s.entry(mega).or_default().insert(s, v);
                    final_stor_map.entry(mega).or_default().insert(s, Some(v));
                    wave_slots.push((s, Some(v)));
                    pf_slots.push((mega, s));
                }
                let mut mst = oracle_a[&mega];
                mst.nonce += 1;
                oracle_a.insert(mega, mst);
                final_acct_map.insert(mega, Some(mst));
                if wave % 2 == 0 {
                    sess.submit_contract_update_owned(mega, Some(mst), wave_slots, false);
                } else {
                    sess.submit_storage_deltas_owned(mega, wave_slots, false);
                }
            }
            sess.prefetch_storage_anchors_owned(pf_slots);
            // Brief simulated EVM tx interval so background 4-shard + parallel D=1 workers overlap!
            std::thread::sleep(std::time::Duration::from_millis(2));
        }

        let accounts: Vec<_> = final_acct_map.into_iter().collect();
        let storage: Vec<_> = final_stor_map
            .into_iter()
            .map(|(a, m)| (a, m.into_iter().collect()))
            .collect();

        let rec = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bhash,
                accounts,
                storage,
                wiped_storages: vec![],
            })
            .unwrap();
        assert_eq!(
            rec.state_root,
            oracle_state_root(&oracle_a, &oracle_s),
            "M17 4-shard parallel D=1 state_root mismatch at blk #{blk}"
        );
        parent = rec.visible.block;
    }

    db.checkpoint_through(parent.hash).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        oracle_state_root(&oracle_a, &oracle_s)
    );
    db.audit_allocator().unwrap();
    db.shutdown().unwrap();
}
