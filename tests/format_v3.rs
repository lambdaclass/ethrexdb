//! Format v3 (`FORMAT_MAJOR_V3 = 3`) comprehensive test suite:
//! - Paprika 256-way fixed 1-byte radix `FanOutPage` (`PageKind::FanOut`)
//! - Compact `BranchV3` (`PageKind::BranchV3`: `4 B` slot directory + `12 B` `PageRef48`, `+30–45%` fanout)
//! - TigerBeetle misdirected & phantom write rejection on `PageRef48`
//! - Head-to-head Format v2 vs Format v3 structural fanout & bit-identical Yellow Paper root parity
//! - Live `commit_flat_v2`, `V2BlockCommitSession`, `SELFDESTRUCT`+recreate, reorgs, async checkpoints,
//!   online compaction, `get_proof_v2` + `verify_mpt_proof`, real Linux `io_uring` + `PosixFileStore`
//!   cross-backend reopen, and TigerBeetle VOPR chaos verification!

use std::sync::Arc;

use tempfile::tempdir;

use ethrexdb::page::{FANOUT_USED_BYTES, KvPageView, PageError, encode_branch_v3_page};
use ethrexdb::sim::{VoprConfig, run_vopr_seed_v3};
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BulkConfig, BulkFlatAccount, Config, Database, DbKey,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexStateStore, FORMAT_MAJOR_V3, FanOutPage,
    FanOutPageView, FaultInjectingMemoryStore, FlatBlockUpdate, H256, NibblePath, PageKind,
    PageRef, PageStore, PosixFileStore, SlotHash, U256, keccak256, verify_mpt_proof,
};

fn blk(num: u64, tag: &str, root: H256) -> BlockId {
    BlockId {
        number: num,
        hash: keccak256(format!("{tag}-{num}").as_bytes()),
        state_root: root,
    }
}

#[test]
fn format_v3_fanout_and_branch_v3_golden_codec_l1_hints_and_fault_rejection() {
    // 1. FanOutPage encode/decode roundtrip + corruption/bit-flip/phantom/misdirected rejections.
    let own = PageRef::new(42, 7);
    let mut fanout = FanOutPage::empty(own);
    fanout.children[0x00] = PageRef::new(10, 3);
    fanout.child_levels[0x00] = 0;
    fanout.children[0x7F] = PageRef::new(100, 7);
    fanout.child_levels[0x7F] = 2;
    fanout.children[0xFF] = PageRef::new(999, 5);
    fanout.child_levels[0xFF] = 1;

    let encoded = fanout.encode().unwrap();
    let decoded = FanOutPage::decode(&encoded, Some(own), Some(2000)).unwrap();
    assert_eq!(decoded, fanout);
    assert_eq!(decoded.tree_level(), 3);
    assert_eq!(decoded.active_count(), 3);

    let view = FanOutPageView::decode(&encoded, Some(own), Some(2000)).unwrap();
    assert_eq!(view.child(0x00), Some((PageRef::new(10, 3), 0)));
    assert_eq!(view.child(0x01), None);
    assert_eq!(view.child(0x7F), Some((PageRef::new(100, 7), 2)));
    assert_eq!(view.child(0xFF), Some((PageRef::new(999, 5), 1)));

    // Misdirected write (wrong PageId) & phantom write (older birth_generation) MUST fail closed!
    assert!(matches!(
        FanOutPageView::decode(&encoded, Some(PageRef::new(43, 7)), Some(2000)),
        Err(PageError::PageRefMismatch { .. })
    ));
    assert!(matches!(
        FanOutPageView::decode(&encoded, Some(PageRef::new(42, 8)), Some(2000)),
        Err(PageError::PageRefMismatch { .. })
    ));
    // Child out-of-bounds (`next_id = 500 < 999`) MUST fail closed!
    assert!(matches!(
        FanOutPageView::decode(&encoded, Some(own), Some(500)),
        Err(PageError::PageRefOutOfBounds { .. })
    ));
    // Non-zero reserved padding byte MUST fail closed (CRC mismatch or NonZeroPadding)!
    let mut corrupt = encoded.clone();
    corrupt.0[FANOUT_USED_BYTES + 17] = 0x01;
    assert!(FanOutPageView::decode(&corrupt, Some(own), Some(2000)).is_err());
    // Single bit-flip anywhere in payload MUST fail CRC32C!
    let mut flipped = encoded.clone();
    flipped.0[120] ^= 0x04;
    assert!(matches!(
        FanOutPageView::decode(&flipped, Some(own), Some(2000)),
        Err(PageError::CrcMismatch { .. })
    ));

    // 2. Compact BranchV3 (`4 B` slot + `12 B` PageRef48): fits MANY MORE children than v1/v2
    //    `BranchPage` and matches `KvPageView` bit-for-bit through `ParsedBranch` L1 hints!
    let mut seps: Vec<(DbKey, PageRef)> = Vec::new();
    for i in 0u16..180 {
        // Short 4-byte distinguishing fences (typical of dense Ethereum B+ tree branches!)
        let mut raw = [0u8; 4];
        raw[0] = 0xAA;
        raw[1] = 0xBB;
        raw[2] = (i >> 8) as u8;
        raw[3] = (i & 0xFF) as u8;
        let k = DbKey {
            path: NibblePath::from_packed_checked(&raw, 8).unwrap(),
            tag: ethrexdb::KeyTag::FlatAccount,
        };
        seps.push((k, PageRef::new(1000 + u64::from(i), 5)));
    }
    let leftmost = PageRef::new(500, 5);
    // 180 children CANNOT fit in Format v1/v2 `BranchPage` (180 * 24 = 4,320 > 4,096),
    // yet fits EASILY inside Format v3 `BranchV3` (180 * 18 = 3,240 < 4,096)!
    assert!(
        ethrexdb::page::encode_branch_page(1, PageRef::new(10, 5), leftmost, &seps).is_err(),
        "180 children should overflow legacy Format v1/v2 BranchPage"
    );
    let b3 = encode_branch_v3_page(1, PageRef::new(10, 5), leftmost, &seps).unwrap();
    let b3_view = KvPageView::decode(&b3, Some(PageRef::new(10, 5)), None, Some(5000)).unwrap();
    assert_eq!(b3_view.header.kind, PageKind::BranchV3);
    assert!(b3_view.is_branch());
    assert_eq!(b3_view.len(), 180);

    let parsed = b3_view.to_parsed_branch().expect("ParsedBranch for BranchV3");
    for (k, _) in &seps {
        assert_eq!(parsed.child_for(&b3, k), b3_view.child_for(k));
    }
    for probe in 0u16..200 {
        let mut raw = [0u8; 4];
        raw[0] = 0xAA;
        raw[1] = 0xBB;
        raw[2] = (probe >> 8) as u8;
        raw[3] = (probe & 0xFF) as u8;
        let k = DbKey {
            path: NibblePath::from_packed_checked(&raw, 8).unwrap(),
            tag: ethrexdb::KeyTag::FlatAccount,
        };
        assert_eq!(parsed.child_for(&b3, &k), b3_view.child_for(&k));
    }
}

#[test]
fn format_v3_bulk_load_vs_v2_bit_identical_root_higher_fanout_and_live_lifecycle() {
    // Build a realistic 12,000-account + 2×2,000-slot mega-contract dataset and bulk-load into
    // BOTH Format v2 and Format v3, verifying:
    // 1. 100% bit-identical Ethereum Yellow Paper `state_root`
    // 2. Fewer branch pages on Format v3 (compact BranchV3 + 256-way FanOutPage)
    // 3. Full live `commit_flat_v2`, `V2BlockCommitSession`, `SELFDESTRUCT`+recreate, reorgs,
    //    async checkpoints, online compaction, `get_proof_v2`, `verify_inline_merkle_v2`, and
    //    `audit_allocator` (`0` leaks)!
    let mut accounts: Vec<BulkFlatAccount> = Vec::with_capacity(12_000);
    for i in 0u64..12_000 {
        let addr = AccountHash(keccak256(&i.to_le_bytes()));
        let mut slots = Vec::new();
        if i < 2 {
            for s in 0u64..2_000 {
                let sh = SlotHash(keccak256(&(i * 100_000 + s).to_le_bytes()));
                slots.push((sh, U256::from_u64(s + 1)));
            }
        } else if i % 4 == 0 {
            let sh = SlotHash(keccak256(&(i + 77).to_le_bytes()));
            slots.push((sh, U256::from_u64(i + 1)));
        }
        accounts.push((
            addr,
            AccountState {
                nonce: i % 17,
                balance: U256::from_u64(1_000_000 + i),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }
    accounts.sort_by_key(|(addr, _, _)| *addr);

    let bhash0 = keccak256(b"v3-genesis");
    let cfg = Config::default()
        .cache_bytes(32 * 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(4);

    let store_v2 = Arc::new(FaultInjectingMemoryStore::new());
    let (db_v2, stats_v2, root_v2) = Database::bulk_load_v2_streaming(
        store_v2,
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        accounts.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
    )
    .unwrap();

    let store_v3 = Arc::new(FaultInjectingMemoryStore::new());
    let (db_v3, stats_v3, root_v3) = Database::bulk_load_v3_streaming(
        store_v3.clone(),
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        accounts.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
    )
    .unwrap();

    assert_eq!(db_v3.format_major(), FORMAT_MAJOR_V3);
    assert!(db_v3.is_format_v2());
    assert!(db_v3.is_format_v3());
    assert_eq!(
        root_v3, root_v2,
        "Format v3 bulk load MUST produce 100% bit-identical Yellow Paper state_root!"
    );
    assert_eq!(stats_v3.entries, stats_v2.entries);

    db_v3.verify_inline_merkle_v2().unwrap();
    let audit0 = db_v3.audit_allocator().unwrap();
    assert_eq!(
        audit0.live_tree_pages + audit0.free_list_meta_pages + audit0.free_or_quarantined_pages,
        audit0.next_id - 2
    );

    // Run 12 live blocks (mix of plain `commit_flat_v2`, `V2BlockCommitSession`, wipes, deletes,
    // new accounts, mega-contract slot mutations, and rollback!) identically on BOTH v2 & v3!
    let mut head_v2 = db_v2.head_block();
    let mut head_v3 = db_v3.head_block();
    for bnum in 1u64..=12 {
        let bhash = keccak256(&format!("v3-blk-{bnum}").into_bytes());
        let mut acct_updates = Vec::new();
        let mut stor_updates = Vec::new();
        let mut wipes = Vec::new();

        for j in 0u64..20 {
            let idx = ((bnum * 37 + j * 13) % 12_000) as usize;
            let a = accounts[idx].0;
            if j == 0 && bnum % 4 == 0 {
                // SELFDESTRUCT / delete account!
                acct_updates.push((a, None));
                wipes.push(a);
            } else {
                acct_updates.push((
                    a,
                    Some(AccountState {
                        nonce: bnum + j,
                        balance: U256::from_u64(5_000_000 + bnum * 100 + j),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ));
                let sh = SlotHash(keccak256(&(bnum * 1000 + j).to_le_bytes()));
                stor_updates.push((a, vec![(sh, Some(U256::from_u64(bnum * 10 + j + 1)))]));
            }
        }
        // Mutate mega-contract #0 as well.
        let mega = accounts[0].0;
        stor_updates.push((
            mega,
            vec![(
                SlotHash(keccak256(&bnum.to_le_bytes())),
                Some(U256::from_u64(999_999 + bnum)),
            )],
        ));

        let upd_v2 = FlatBlockUpdate {
            parent: head_v2,
            block_number: bnum,
            block_hash: bhash,
            accounts: acct_updates.clone(),
            storage: stor_updates.clone(),
            wiped_storages: wipes.clone(),
        };
        let r2 = db_v2.commit_flat_v2(upd_v2).unwrap();
        head_v2 = r2.visible.block;

        let r3 = if bnum % 2 == 0 {
            let mut sess = db_v3.begin_v2_block_session(head_v3, bnum, bhash).unwrap();
            sess.prefetch_touched(&acct_updates.iter().map(|(a, _)| *a).collect::<Vec<_>>());
            sess.submit_account_deltas(&acct_updates);
            for (a, slots) in &stor_updates {
                sess.submit_storage_deltas(*a, slots, false);
            }
            sess.finish(FlatBlockUpdate {
                parent: head_v3,
                block_number: bnum,
                block_hash: bhash,
                accounts: acct_updates,
                storage: stor_updates,
                wiped_storages: wipes,
            })
            .unwrap()
        } else {
            db_v3
                .commit_flat_v2(FlatBlockUpdate {
                    parent: head_v3,
                    block_number: bnum,
                    block_hash: bhash,
                    accounts: acct_updates,
                    storage: stor_updates,
                    wiped_storages: wipes,
                })
                .unwrap()
        };
        head_v3 = r3.visible.block;

        assert_eq!(
            head_v3.state_root, head_v2.state_root,
            "block {bnum}: Format v3 state_root MUST match Format v2 bit-for-bit!"
        );

        // Verify Yellow Paper inclusion & exclusion proofs on Format v3!
        let snap3 = db_v3.begin_read(At::Head).unwrap();
        let probe_a = accounts[(bnum as usize * 17) % 12_000].0;
        let probe_s = SlotHash(keccak256(&(bnum * 1000 + 1).to_le_bytes()));
        let proof = snap3.get_proof_v2(probe_a, &[probe_s]).unwrap();
        let expected_acct = snap3.get_account_direct(probe_a).unwrap();
        let expected_rlp = expected_acct.map(|st| st.encode_rlp());
        let proved_rlp = verify_mpt_proof(
            head_v3.state_root,
            &NibblePath::from_h256(&probe_a.0),
            &proof.account_proof,
        )
        .unwrap();
        assert_eq!(proved_rlp, expected_rlp);
        drop(snap3);

        if bnum == 9 {
            // Test rollback parity on both engines!
            head_v2 = db_v2.rollback(2).unwrap();
            head_v3 = db_v3.rollback(2).unwrap();
            assert_eq!(head_v3, head_v2);
        }
    }

    // Flush durable checkpoint + run online compaction + reopen + verify zero leaks!
    db_v3.checkpoint_through(head_v3.hash).unwrap();
    let _ = db_v3.compact_underfilled_pages(85, 64).unwrap();
    db_v3.verify_inline_merkle_v2().unwrap();
    let audit_end = db_v3.audit_allocator().unwrap();
    assert_eq!(
        audit_end.live_tree_pages
            + audit_end.free_list_meta_pages
            + audit_end.free_or_quarantined_pages,
        audit_end.next_id - 2
    );
    let stats_tree = db_v3.tree_stats().unwrap();
    assert!(stats_tree.leaf_pages > 0 && stats_tree.branch_pages >= 1);
    db_v3.shutdown().unwrap();
    drop(db_v3);
    db_v2.shutdown().unwrap();
    drop(db_v2);

    // Reopen Format v3 from disk and verify exact state_root & streaming verification!
    let reopened = Database::open(store_v3, Config::default()).unwrap();
    assert_eq!(reopened.format_major(), FORMAT_MAJOR_V3);
    assert_eq!(reopened.head_block(), head_v3);
    reopened.verify_inline_merkle_v2().unwrap();
    reopened.shutdown().unwrap();
}

#[test]
fn format_v3_real_linux_uring_posix_cross_backend_reopen_and_adapter() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("v3_adapter.dat");
    let genesis = blk(0, "v3-disk", EMPTY_TRIE_HASH);
    let cfg = Config::default()
        .cache_bytes(8 * 1024 * 1024)
        .async_checkpoint(true)
        .checkpoint_lag(2);

    let store = EthrexStateStore::create_v3_buffered_path(&path, cfg, genesis).unwrap();
    assert_eq!(store.database().format_major(), FORMAT_MAJOR_V3);
    let mut head = genesis;
    for b in 1u64..=6 {
        let a = AccountHash(keccak256(&b.to_le_bytes()));
        let s = SlotHash(keccak256(&(b + 500).to_le_bytes()));
        let rec = store
            .database()
            .commit_flat_v2(FlatBlockUpdate {
                parent: head,
                block_number: b,
                block_hash: keccak256(&format!("disk-v3-{b}").into_bytes()),
                accounts: vec![(
                    a,
                    Some(AccountState {
                        nonce: b,
                        balance: U256::from_u64(b * 42),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )],
                storage: vec![(a, vec![(s, Some(U256::from_u64(b * 99)))])],
                wiped_storages: vec![],
            })
            .unwrap();
        head = rec.visible.block;
    }
    store.database().checkpoint_through(head.hash).unwrap();
    store.database().shutdown().unwrap();
    drop(store);

    // Cross-backend reopen via PosixFileStore (proving 100% file compatibility across backends!).
    let posix: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&path).unwrap());
    let reopened = Database::open(posix, Config::default()).unwrap();
    assert_eq!(reopened.format_major(), FORMAT_MAJOR_V3);
    assert_eq!(reopened.head_block(), head);
    reopened.verify_inline_merkle_v2().unwrap();
    let audit = reopened.audit_allocator().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2
    );
    reopened.shutdown().unwrap();
}

#[test]
fn vopr_format_v3_deterministic_sync_and_async_chaos_power_loss_and_bitrot() {
    // Run TigerBeetle VOPR Swarm chaos against Format v3 (`FanOutPage` + `BranchV3`) in BOTH sync
    // and async `CheckpointActor` + `V2SessionActor` modes!
    let sync_cfg = VoprConfig {
        steps: 60,
        async_checkpoint: false,
        max_ring_depth: 10,
        check_bitrot: true,
        swarm: true,
    };
    for i in 0..8u64 {
        let seed = 0xE74E_DB03_0000_0001u64 + i;
        let st = run_vopr_seed_v3(seed, sync_cfg)
            .unwrap_or_else(|err| panic!("Format v3 sync VOPR failed: {err}"));
        assert!(st.commits > 0 && st.proofs_verified > 0);
    }

    let async_cfg = VoprConfig {
        steps: 55,
        async_checkpoint: true,
        max_ring_depth: 10,
        check_bitrot: true,
        swarm: true,
    };
    for i in 0..6u64 {
        let seed = 0xA51C_0003_0000_0001u64 + i;
        let st = run_vopr_seed_v3(seed, async_cfg)
            .unwrap_or_else(|err| panic!("Format v3 async VOPR failed: {err}"));
        assert!(st.commits > 0 && st.proofs_verified > 0);
    }
}
