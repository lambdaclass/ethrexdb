#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use ethrexdb::codec::{AccountState, FlatAccountRow, StorageAnchorLoc};
#[cfg(target_os = "linux")]
use ethrexdb::io::uring::IoUringDirectStore;
use ethrexdb::key::{DbKey, KeyTag};
use ethrexdb::merkle_v2::{DEFAULT_STATE_ANCHOR_DEPTH, MptChildRef, SubtreeSummary};
use ethrexdb::sim::{VoprConfig, run_vopr_seed_v6};
use ethrexdb::{
    AccountHash, At, BulkConfig, BulkError, BulkFlatAccount, Config, Database, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, EthrexStateStore, FORMAT_MAJOR_V6, FaultInjectingMemoryStore, FlatBlockUpdate,
    H256, NibblePath, PageStore, SlotHash, U256, keccak256, verify_mpt_proof,
};
#[cfg(not(target_os = "linux"))]
use ethrexdb::PosixFileStore;

fn test_acct(seed: &str) -> AccountHash {
    AccountHash(keccak256(seed.as_bytes()))
}

fn test_slot(seed: &str) -> SlotHash {
    SlotHash(keccak256(seed.as_bytes()))
}

fn dense_acct(prefix: [u8; 3], idx: u64) -> AccountHash {
    let mut h = keccak256(&idx.to_le_bytes()).0;
    h[0] = prefix[0];
    h[1] = prefix[1];
    h[2] = prefix[2];
    AccountHash(H256(h))
}

fn u256_wei(eth_units: u64) -> U256 {
    let mut b = [0u8; 32];
    b[8..16].copy_from_slice(&eth_units.to_be_bytes());
    U256(b)
}

/// Assert Format v6's fundamental dual-tree anchor partition invariants on disk:
/// 1. Every `Tag 4`/`5` anchor in `physical_root` decodes cleanly and `is_leaf_split()`.
/// 2. Every `Tag 4` (`D > 3`) / `Tag 5` anchor in `merkle_root` decodes cleanly and is NOT `is_leaf_split()`.
/// 3. `physical_root` anchors and `merkle_root` anchors are 100% disjoint (ZERO cross-tree zombies).
fn assert_v6_anchor_invariants(db: &Database, label: &str) -> (usize, usize) {
    assert!(db.is_format_v6(), "{label}: expected Format v6");
    let mut phys_anchors: BTreeSet<DbKey> = BTreeSet::new();
    db.visit_durable_entries_streaming(|key, val| {
        match key.tag {
            KeyTag::StateMerkleAnchor => {
                let sum = SubtreeSummary::decode(val).expect("decode phys Tag 4");
                assert!(
                    sum.is_leaf_split(),
                    "{label}: physical_root Tag 4 {:?} must be leaf_split, got {sum:?}",
                    key.path
                );
                phys_anchors.insert(key);
            }
            KeyTag::StorageMerkleAnchor => {
                let (_, sum) = SubtreeSummary::decode_storage(val).expect("decode phys Tag 5");
                assert!(
                    sum.is_leaf_split(),
                    "{label}: physical_root Tag 5 {:?} must be leaf_split, got {sum:?}",
                    key.path
                );
                phys_anchors.insert(key);
            }
            _ => {}
        }
        Ok(())
    })
    .expect("scan physical_root");

    let mut merkle_anchors = 0usize;
    db.visit_durable_merkle_entries_streaming(|key, val| {
        assert!(
            !phys_anchors.contains(&key),
            "{label}: cross-tree ZOMBIE anchor {:?} found in BOTH physical_root and merkle_root!",
            key
        );
        match key.tag {
            KeyTag::StateMerkleAnchor => {
                let sum = SubtreeSummary::decode(val).expect("decode merkle Tag 4");
                if key.path.len() > DEFAULT_STATE_ANCHOR_DEPTH {
                    assert!(
                        !sum.is_leaf_split(),
                        "{label}: merkle_root D>3 Tag 4 {:?} must NOT be leaf_split!",
                        key.path
                    );
                }
                merkle_anchors += 1;
            }
            KeyTag::StorageMerkleAnchor => {
                let (_, sum) = SubtreeSummary::decode_storage(val).expect("decode merkle Tag 5");
                assert!(
                    !sum.is_leaf_split(),
                    "{label}: merkle_root Tag 5 {:?} must NOT be leaf_split!",
                    key.path
                );
                merkle_anchors += 1;
            }
            other => panic!("{label}: unexpected key tag {other:?} inside merkle_root"),
        }
        Ok(())
    })
    .expect("scan merkle_root");

    (phys_anchors.len(), merkle_anchors)
}

#[test]
fn format_v6_codec_storage_anchor_loc_and_colocated_summary_roundtrip() {
    // 1. StorageAnchorLoc packed in SlimAccount.flags bits 0x0c -> 0 B overhead!
    let contract_acct = AccountState {
        nonce: 42,
        balance: u256_wei(7),
        storage_root: H256([0x55; 32]),
        code_hash: H256([0xAA; 32]),
    };
    let mut legacy_buf = Vec::new();
    contract_acct.encode_slim(&mut legacy_buf);
    let legacy_len = legacy_buf.len();
    for loc in [
        StorageAnchorLoc::Unknown,
        StorageAnchorLoc::Inline,
        StorageAnchorLoc::CoLocated,
        StorageAnchorLoc::MerkleTree,
    ] {
        let mut enc = Vec::new();
        contract_acct.encode_slim_with_loc(&mut enc, loc);
        assert_eq!(enc.len(), legacy_len, "0 B overhead for {loc:?}");
        let (dec, dec_loc) = AccountState::decode_slim_v6(&enc).expect("decode_slim_v6");
        assert_eq!(dec, contract_acct);
        assert_eq!(dec_loc, loc);

        if loc != StorageAnchorLoc::Unknown {
            // Strict legacy decoder MUST reject bits 0x0c for v1-v5 fuzz soundness!
            assert!(
                AccountState::decode_slim(&enc).is_err(),
                "legacy decode_slim must reject non-zero v6 loc bits for {loc:?}"
            );
        }

        let row = FlatAccountRow {
            storage_generation: 3,
            account: contract_acct,
        };
        let row_enc = row.encode_v6(loc);
        let (row_dec, row_loc) = FlatAccountRow::decode_v6(&row_enc).expect("decode_v6");
        assert_eq!(row_dec, row);
        assert_eq!(row_loc, loc);
        if loc != StorageAnchorLoc::Unknown {
            // Strict legacy FlatAccountRow::decode must reject bits 0x0c for v1-v5 parity!
            assert!(
                FlatAccountRow::decode(&row_enc).is_err(),
                "legacy FlatAccountRow::decode must reject v6 loc bits for {loc:?}"
            );
        }
    }

    // Empty storage_root forces StorageAnchorLoc::Unknown regardless of passed hint.
    let eoa = AccountState {
        nonce: 1,
        balance: U256::from_u64(100),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let mut eoa_enc = Vec::new();
    eoa.encode_slim_with_loc(&mut eoa_enc, StorageAnchorLoc::CoLocated);
    let (eoa_dec, eoa_loc) = AccountState::decode_slim_v6(&eoa_enc).unwrap();
    assert_eq!(eoa_dec, eoa);
    assert_eq!(eoa_loc, StorageAnchorLoc::Unknown);
    assert!(AccountState::decode_slim(&eoa_enc).is_ok());

    // 2. SubtreeSummary::CoLocatedSplitBranchAt standalone (wire tag 6) & compact child (ctag 4).
    let path = ethrexdb::CompactPath::from_nibbles(&[0xA, 0xB, 0xC, 0xD]).unwrap();
    let coloc = SubtreeSummary::CoLocatedSplitBranchAt {
        branch_path: path,
        branch_ref: MptChildRef::Hash(H256([0x33; 32])),
    };
    assert!(coloc.is_colocated_split());
    assert!(coloc.is_split());
    let coloc_enc = coloc.encode();
    assert_eq!(coloc_enc[0], 6, "wire tag 6 for CoLocatedSplitBranchAt");
    assert_eq!(SubtreeSummary::decode(&coloc_enc).unwrap(), coloc);

    let mut children: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
    children[2] = SubtreeSummary::CoLocatedSplitBranchAt {
        branch_path: ethrexdb::CompactPath::from_nibbles(&[0xA, 0xB, 0xC, 0x2]).unwrap(),
        branch_ref: MptChildRef::Hash(H256([0x77; 32])),
    };
    children[9] = SubtreeSummary::SplitBranchAt {
        branch_path: ethrexdb::CompactPath::from_nibbles(&[0xA, 0xB, 0xC, 0x9]).unwrap(),
        branch_ref: MptChildRef::Hash(H256([0x88; 32])),
    };
    let children = ethrexdb::merkle_v2::SplitChildren16::from_array(children);
    let child_heap_bytes = SubtreeSummary::compute_children_heap_bytes(&children);
    let parent = SubtreeSummary::SplitBranch16 {
        branch_path: ethrexdb::CompactPath::from_nibbles(&[0xA, 0xB, 0xC]).unwrap(),
        branch_ref: MptChildRef::Hash(H256([0x99; 32])),
        child_heap_bytes,
        children: Arc::new(children),
    };
    assert!(!parent.is_leaf_split());
    let enc_v4 = parent.encode_v4();
    assert_eq!(enc_v4[0], 5);
    let dec_v4 = SubtreeSummary::decode(&enc_v4).expect("decode wire tag 5 with ctag=4");
    assert_eq!(dec_v4, parent);

    // Storage wrapper roundtrip.
    let s_enc = parent.encode_storage_v4(19);
    let (s_gen, s_dec) = SubtreeSummary::decode_storage(&s_enc).expect("decode storage tag 5");
    assert_eq!(s_gen, 19);
    assert_eq!(s_dec, parent);
}

#[test]
fn format_v6_vs_v5_merkle_root_shrinkage_bit_identical_root_and_proofs() {
    // Realistic mainnet-shaped workload:
    // - 8,000 random EOAs
    // - 256 dense accounts under 0xAB,0xCD,0x0* forcing D=5/6/7 state splits & co-location!
    // - 600 small/medium contracts (4..=48 slots -> Inline and CoLocated D=0 Tag 5!)
    // - 4 mega-contracts (600 slots each -> MerkleTree D=0/1 + CoLocated D=2/3 leaf splits!)
    let mut bulk: Vec<BulkFlatAccount> = Vec::with_capacity(8_900);
    let mut eoa_accts = Vec::new();
    let mut dense_accts = Vec::new();
    let mut inline_contracts = Vec::new();
    let mut coloc_contracts = Vec::new();
    let mut mega_contracts = Vec::new();

    for i in 0..8_000u64 {
        let a = test_acct(&format!("v6-eoa-{i}"));
        if i < 32 {
            eoa_accts.push(a);
        }
        bulk.push((
            a,
            AccountState {
                nonce: i % 100,
                balance: u256_wei(i + 1),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            Vec::new(),
        ));
    }
    for i in 0..256u64 {
        let a = dense_acct([0xAB, 0xCD, 0x00], i);
        dense_accts.push(a);
        bulk.push((
            a,
            AccountState {
                nonce: i + 1,
                balance: U256::from_u64(50_000 + i),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            Vec::new(),
        ));
    }
    for c in 0..600u64 {
        let a = test_acct(&format!("v6-med-c-{c}"));
        // Mix Inline (<= 20 slots) and CoLocated (24..=56 slots).
        let n_slots = if c % 3 == 0 {
            4 + (c % 12)
        } else {
            24 + (c % 33)
        };
        let mut slots = Vec::with_capacity(n_slots as usize);
        for s in 0..n_slots {
            slots.push((
                test_slot(&format!("v6-med-{c}-{s}")),
                u256_wei(c * 100 + s + 1),
            ));
        }
        slots.sort_by_key(|(s, _)| *s);
        if c % 3 == 0 && inline_contracts.len() < 8 {
            inline_contracts.push((a, slots.clone()));
        } else if c % 3 != 0 && coloc_contracts.len() < 8 {
            coloc_contracts.push((a, slots.clone()));
        }
        bulk.push((
            a,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(c + 1),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: keccak256(&c.to_le_bytes()),
            },
            slots,
        ));
    }
    for m in 0..4u64 {
        let a = test_acct(&format!("v6-mega-{m}"));
        let mut slots = Vec::with_capacity(600);
        for s in 0..600u64 {
            slots.push((
                test_slot(&format!("v6-mega-{m}-{s}")),
                U256::from_u64(m * 100_000 + s + 1),
            ));
        }
        slots.sort_by_key(|(s, _)| *s);
        mega_contracts.push((a, slots.clone()));
        bulk.push((
            a,
            AccountState {
                nonce: 10,
                balance: u256_wei(999 + m),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: keccak256(&[0xEE, m as u8]),
            },
            slots,
        ));
    }
    bulk.sort_by_key(|(a, _, _)| *a);

    let bhash0 = keccak256(b"format-v6-vs-v5-genesis");
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .row_cache_bytes(4 * 1024 * 1024)
        .auto_checkpoint(true)
        .async_checkpoint(true)
        .checkpoint_lag(4);

    let store_v5 = Arc::new(FaultInjectingMemoryStore::new());
    let (db_v5, _stats_v5, root_v5) = Database::bulk_load_v5_streaming(
        store_v5.clone(),
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        bulk.iter().cloned().map(Ok::<_, BulkError>),
    )
    .expect("bulk_load_v5");

    let store_v6 = Arc::new(FaultInjectingMemoryStore::new());
    let (db_v6, _stats_v6, root_v6) = Database::bulk_load_v6_streaming(
        store_v6.clone(),
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        bulk.iter().cloned().map(Ok::<_, BulkError>),
    )
    .expect("bulk_load_v6");

    assert_eq!(db_v6.format_major(), FORMAT_MAJOR_V6);
    assert!(db_v6.is_format_v6());
    assert_eq!(
        root_v6, root_v5,
        "Format v6 bulk load state_root MUST be 100% bit-identical to Format v5!"
    );

    // Prove dramatic `merkle_root` shrinkage from co-locating leaf-split anchors!
    let m5 = db_v5.merkle_tree_stats().unwrap().unwrap();
    let m6 = db_v6.merkle_tree_stats().unwrap().unwrap();
    println!(
        "Format v6 vs v5 merkle_root shrinkage: v5 leaves={} -> v6 leaves={}",
        m5.leaf_pages, m6.leaf_pages
    );
    assert!(
        m6.leaf_pages < m5.leaf_pages,
        "Format v6 merkle_root leaves ({}) must shrink vs Format v5 ({})",
        m6.leaf_pages,
        m5.leaf_pages
    );
    let (phys_cnt, merkle_cnt) = assert_v6_anchor_invariants(&db_v6, "after bulk_load_v6");
    assert!(
        phys_cnt > 100,
        "expected many co-located leaf-split anchors in physical_root, got {phys_cnt}"
    );
    assert!(
        merkle_cnt > 0,
        "expected upper anchors in merkle_root, got {merkle_cnt}"
    );

    // Check StorageAnchorLoc classification on disk for Inline, CoLocated, and MerkleTree contracts.
    {
        let snap6 = db_v6.begin_read(At::Head).unwrap();
        for (a, _) in &inline_contracts {
            let (_, loc) = snap6.account_row_with_loc(*a).unwrap().unwrap();
            assert_eq!(loc, StorageAnchorLoc::Inline, "small contract must be Inline");
        }
        for (a, _) in &coloc_contracts {
            let (_, loc) = snap6.account_row_with_loc(*a).unwrap().unwrap();
            assert!(
                matches!(loc, StorageAnchorLoc::CoLocated | StorageAnchorLoc::MerkleTree),
                "medium contract must be CoLocated or MerkleTree, got {loc:?}"
            );
        }
        for (a, _) in &mega_contracts {
            let (_, loc) = snap6.account_row_with_loc(*a).unwrap().unwrap();
            assert_eq!(
                loc,
                StorageAnchorLoc::MerkleTree,
                "600-slot mega-contract must be MerkleTree"
            );
        }
    }

    // Execute 12 live blocks alternating direct commit_flat_v2 and V2BlockCommitSession,
    // mutating dense D=6/7 accounts, Inline/CoLocated/Mega contracts, and SELFDESTRUCT+recreate.
    for blk in 1..=12u64 {
        let p5 = db_v5.head_block();
        let p6 = db_v6.head_block();
        let bhash = keccak256(&format!("v6-vs-v5-blk-{blk}").into_bytes());

        let mut accts = Vec::new();
        let mut stor = Vec::new();
        let mut wiped = Vec::new();

        // Mutate 6 dense accounts (forcing D=5/6/7 state updates & deletions).
        for j in 0..6usize {
            let a = dense_accts[((blk as usize) * 17 + j * 13) % dense_accts.len()];
            if blk == 7 && j == 0 {
                accts.push((a, None));
                wiped.push(a);
            } else {
                accts.push((
                    a,
                    Some(AccountState {
                        nonce: blk * 10 + j as u64,
                        balance: U256::from_u64(1_000_000 + blk * 100 + j as u64),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ));
            }
        }
        // Mutate EOAs.
        let eoa = eoa_accts[(blk as usize) % eoa_accts.len()];
        accts.push((
            eoa,
            Some(AccountState {
                nonce: blk + 5,
                balance: u256_wei(blk * 11),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));

        // Mutate Inline, CoLocated, and Mega contracts.
        for (idx, (a, slots)) in inline_contracts.iter().take(2).enumerate() {
            let mut sm = Vec::new();
            sm.push((slots[0].0, Some(U256::from_u64(blk * 1000 + idx as u64 + 1))));
            sm.push((
                test_slot(&format!("inline-new-{blk}-{idx}")),
                Some(U256::from_u64(blk * 77 + 1)),
            ));
            stor.push((*a, sm));
        }
        for (idx, (a, slots)) in coloc_contracts.iter().take(2).enumerate() {
            let mut sm = Vec::new();
            sm.push((
                slots[blk as usize % slots.len()].0,
                Some(U256::from_u64(blk * 500 + idx as u64 + 3)),
            ));
            if blk % 2 == 0 {
                sm.push((slots[(blk as usize + 1) % slots.len()].0, None));
            }
            stor.push((*a, sm));
        }
        for (m, (a, slots)) in mega_contracts.iter().enumerate() {
            let mut sm = Vec::new();
            for k in 0..8usize {
                let sh = slots[(blk as usize * 31 + k * 73) % slots.len()].0;
                sm.push((
                    sh,
                    Some(U256::from_u64(blk * 10_000 + m as u64 * 100 + k as u64 + 1)),
                ));
            }
            if blk == 5 && m == 0 {
                // SELFDESTRUCT + recreate mega contract #0 with 12 fresh slots!
                wiped.push(*a);
                accts.push((
                    *a,
                    Some(AccountState {
                        nonce: 99,
                        balance: U256::from_u64(555),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ));
                sm.clear();
                for k in 0..12u64 {
                    sm.push((
                        test_slot(&format!("recreated-{k}")),
                        Some(U256::from_u64(k + 1)),
                    ));
                }
            }
            stor.push((*a, sm));
        }

        let (r5, r6) = if blk % 2 == 0 {
            let mut s5 = db_v5.begin_v2_block_session(p5, blk, bhash).unwrap();
            let mut s6 = db_v6.begin_v2_block_session(p6, blk, bhash).unwrap();
            s5.submit_account_deltas(&accts);
            s6.submit_account_deltas(&accts);
            for (a, sm) in &stor {
                let is_wiped = wiped.contains(a);
                s5.submit_storage_deltas(*a, sm, is_wiped);
                s6.submit_storage_deltas(*a, sm, is_wiped);
            }
            let u5 = FlatBlockUpdate {
                parent: p5,
                block_number: blk,
                block_hash: bhash,
                accounts: accts.clone(),
                storage: stor.clone(),
                wiped_storages: wiped.clone(),
            };
            let u6 = FlatBlockUpdate {
                parent: p6,
                block_number: blk,
                block_hash: bhash,
                accounts: accts,
                storage: stor,
                wiped_storages: wiped,
            };
            (
                s5.finish(u5).unwrap().state_root,
                s6.finish(u6).unwrap().state_root,
            )
        } else {
            let u5 = FlatBlockUpdate {
                parent: p5,
                block_number: blk,
                block_hash: bhash,
                accounts: accts.clone(),
                storage: stor.clone(),
                wiped_storages: wiped.clone(),
            };
            let u6 = FlatBlockUpdate {
                parent: p6,
                block_number: blk,
                block_hash: bhash,
                accounts: accts,
                storage: stor,
                wiped_storages: wiped,
            };
            (
                db_v5.commit_flat_v2(u5).unwrap().state_root,
                db_v6.commit_flat_v2(u6).unwrap().state_root,
            )
        };
        assert_eq!(
            r6, r5,
            "Block #{blk}: Format v6 state_root MUST be 100% bit-identical to Format v5!"
        );
    }

    db_v5.checkpoint_through(db_v5.head_block().hash).unwrap();
    db_v6.checkpoint_through(db_v6.head_block().hash).unwrap();
    assert_eq!(db_v6.verify_inline_merkle_v2().unwrap(), db_v6.state_root());
    assert_v6_anchor_invariants(&db_v6, "after 12 blocks + checkpoint");

    let (audit6, _) = db_v6.audit_allocator_and_stats().expect("audit v6");
    assert_eq!(
        audit6.live_tree_pages + audit6.free_list_meta_pages + audit6.free_or_quarantined_pages,
        audit6.next_id - 2,
        "zero page leaks on Format v6"
    );

    // Verify canonical Yellow Paper MPT inclusion + exclusion proofs across ALL account tiers!
    let snap6 = db_v6.begin_read(At::Head).unwrap();
    let root = snap6.state_root();
    let absent_acct = test_acct("totally-absent-account");
    let absent_slot = test_slot("totally-absent-slot");

    let p_absent = snap6.get_proof_v6(absent_acct, &[]).unwrap();
    assert!(p_absent.state.is_none());
    assert_eq!(
        verify_mpt_proof(root, &NibblePath::from_account(absent_acct), &p_absent.account_proof)
            .expect("exclusion proof for absent account"),
        None
    );

    for &a in dense_accts.iter().take(6) {
        let p = snap6.get_proof_v6(a, &[]).unwrap();
        let exp = p.state.map(|st| st.encode_rlp());
        assert_eq!(
            verify_mpt_proof(root, &NibblePath::from_account(a), &p.account_proof)
                .expect("dense D=6/7 account proof"),
            exp
        );
    }
    for (a, slots) in inline_contracts
        .iter()
        .take(2)
        .chain(coloc_contracts.iter().take(2))
        .chain(mega_contracts.iter().take(2))
    {
        let probe_slots = [slots[0].0, slots[slots.len() / 2].0, absent_slot];
        let p = snap6.get_proof_v6(*a, &probe_slots).unwrap();
        let acc = p.state.expect("contract exists");
        assert_eq!(
            verify_mpt_proof(root, &NibblePath::from_account(*a), &p.account_proof)
                .expect("contract account proof"),
            Some(acc.encode_rlp())
        );
        for sp in &p.storage_proofs {
            let exp_val = (!sp.value.is_zero()).then(|| {
                let mut b = Vec::new();
                ethrexdb::codec::rlp_encode_u256(&sp.value, &mut b);
                b
            });
            assert_eq!(
                verify_mpt_proof(
                    acc.storage_root,
                    &NibblePath::from_h256(&sp.slot.0),
                    &sp.proof,
                )
                .expect("contract storage proof"),
                exp_val
            );
        }
    }

    db_v5.shutdown().unwrap();
    db_v6.shutdown().unwrap();
}

#[test]
fn format_v6_exhaustive_contract_lifecycle_transitions_and_zero_zombie_anchors() {
    // Drive a single contract across EVERY Format v6 transition:
    // Empty -> Inline (4) -> CoLocated (24) -> MerkleTree (260) -> CoLocated (24)
    //       -> Inline (4) -> Empty -> SELFDESTRUCT+recreate (24) -> Reorg -> Checkpoint -> Compact!
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config::default()
        .cache_bytes(8 * 1024 * 1024)
        .row_cache_bytes(2 * 1024 * 1024)
        .auto_checkpoint(false)
        .async_checkpoint(false);
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"v6-lifecycle-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create_v6(store.clone(), cfg, genesis).expect("create_v6");

    // Legacy StateDiff commits MUST be rejected on Format v6 (use commit_flat_v2 / V2BlockCommitSession).
    let legacy_diff = ethrexdb::StateDiff {
        parent: genesis,
        block: ethrexdb::BlockId {
            number: 1,
            hash: keccak256(b"legacy-diff-rejected"),
            state_root: EMPTY_TRIE_HASH,
        },
        state_updates: Vec::new(),
        storage_updates: Vec::new(),
        wiped_storages: Vec::new(),
    };
    assert!(
        db.commit_block(legacy_diff.clone()).is_err(),
        "commit_block(StateDiff) must fail closed on Format v6"
    );
    assert!(
        db.commit_block_prevalidated(legacy_diff).is_err(),
        "commit_block_prevalidated(StateDiff) must fail closed on Format v6"
    );

    let contract = test_acct("lifecycle-contract");
    let all_slots: Vec<SlotHash> = (0..500u64)
        .map(|i| test_slot(&format!("lc-slot-{i}")))
        .collect();
    let mut live_slots: BTreeMap<SlotHash, U256> = BTreeMap::new();
    let mut blk = 0u64;

    let mut apply_stage = |target_count: usize,
                           wipe: bool,
                           expect_loc: StorageAnchorLoc,
                           label: &str| {
        blk += 1;
        let parent = db.head_block();
        let bhash = keccak256(&format!("lc-blk-{blk}-{label}").into_bytes());
        let mut sm = Vec::new();
        if wipe {
            live_slots.clear();
        }
        // Add up to target_count or delete excess slots.
        for (i, &sh) in all_slots.iter().enumerate() {
            if i < target_count {
                let val = U256::from_u64(blk * 1000 + i as u64 + 1);
                live_slots.insert(sh, val);
                sm.push((sh, Some(val)));
            } else if live_slots.remove(&sh).is_some() {
                sm.push((sh, None));
            }
        }
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bhash,
                accounts: vec![(
                    contract,
                    Some(AccountState {
                        nonce: blk,
                        balance: U256::from_u64(blk * 10),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )],
                storage: vec![(contract, sm)],
                wiped_storages: if wipe { vec![contract] } else { Vec::new() },
            })
            .expect(label);
        db.checkpoint_through(bhash).expect("checkpoint");
        assert_eq!(
            db.verify_inline_merkle_v2().unwrap(),
            rec.state_root,
            "{label}: verify_inline_merkle_v2 mismatch"
        );
        assert_v6_anchor_invariants(&db, label);

        let snap = db.begin_read(At::Head).unwrap();
        let (row, loc) = snap.account_row_with_loc(contract).unwrap().unwrap();
        assert_eq!(
            loc, expect_loc,
            "{label}: expected StorageAnchorLoc::{expect_loc:?}, got {loc:?}"
        );
        // Verify MPT proof at every single lifecycle stage!
        let probe = [all_slots[0], all_slots[target_count.min(299)], all_slots[299]];
        let proof = snap.get_proof_v6(contract, &probe).unwrap();
        let acc = proof.state.unwrap();
        assert_eq!(acc.storage_root, row.account.storage_root);
        assert_eq!(
            verify_mpt_proof(
                rec.state_root,
                &NibblePath::from_account(contract),
                &proof.account_proof,
            )
            .expect("account proof"),
            Some(acc.encode_rlp())
        );
        for sp in &proof.storage_proofs {
            let exp_val = live_slots.get(&sp.slot).map(|v| {
                let mut b = Vec::new();
                ethrexdb::codec::rlp_encode_u256(v, &mut b);
                b
            });
            assert_eq!(
                verify_mpt_proof(
                    acc.storage_root,
                    &NibblePath::from_h256(&sp.slot.0),
                    &sp.proof,
                )
                .expect("storage proof"),
                exp_val
            );
        }
    };

    apply_stage(8, false, StorageAnchorLoc::Inline, "empty->inline(8)");
    apply_stage(36, false, StorageAnchorLoc::CoLocated, "inline->colocated(36)");
    apply_stage(
        480,
        false,
        StorageAnchorLoc::MerkleTree,
        "colocated->merkletree(480)",
    );
    // Shrinking 480 -> 4 collapses every D=1 split child (<=1 slot per nibble), transitioning
    // D=0 cleanly from merkle_root -> physical_root (MerkleTree -> CoLocated) with 0 zombies!
    apply_stage(
        4,
        false,
        StorageAnchorLoc::CoLocated,
        "merkletree->colocated(4)",
    );
    // Shrinking 4 -> 1 collapses D=0 itself (SingleLeaf), transitioning CoLocated -> Inline!
    apply_stage(1, false, StorageAnchorLoc::Inline, "colocated->inline(1)");
    apply_stage(0, false, StorageAnchorLoc::Unknown, "inline->empty(0)");
    apply_stage(
        36,
        true,
        StorageAnchorLoc::CoLocated,
        "wipe+recreate->colocated(36)",
    );

    // Uncommitted block + rollback test across CoLocated -> MerkleTree!
    let pre_reorg_head = db.head_block();
    blk += 1;
    let mut big_sm = Vec::new();
    for (i, &sh) in all_slots.iter().enumerate().take(480) {
        big_sm.push((sh, Some(U256::from_u64(999_000 + i as u64))));
    }
    db.commit_flat_v2(FlatBlockUpdate {
        parent: pre_reorg_head,
        block_number: blk,
        block_hash: keccak256(b"reorg-branch"),
        accounts: Vec::new(),
        storage: vec![(contract, big_sm)],
        wiped_storages: Vec::new(),
    })
    .unwrap();
    db.rollback(1).unwrap();
    assert_eq!(db.state_root(), pre_reorg_head.state_root);
    let snap = db.begin_read(At::Head).unwrap();
    assert_eq!(
        snap.account_row_with_loc(contract).unwrap().unwrap().1,
        StorageAnchorLoc::CoLocated
    );

    // Online compaction + tail shrink must preserve Format v6 invariants and zero leaks!
    let _ = db.compact_underfilled_pages(80, 64).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        pre_reorg_head.state_root
    );
    assert_v6_anchor_invariants(&db, "after compaction");
    let (audit, _) = db.audit_allocator_and_stats().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2
    );
    db.shutdown().unwrap();
}

#[test]
fn format_v6_migrate_from_v5_ribbon_sflt_and_cold_uring_reopen() {
    let dir = std::env::temp_dir().join(format!("ethrexdb_v6_mig_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let v5_path = dir.join("src_v5.dat");
    let v6_path = dir.join("dst_v6.dat");
    let sflt_path = dir.join("dst_v6.sflt");

    let mut bulk: Vec<BulkFlatAccount> = Vec::new();
    let mut known_slots: Vec<(AccountHash, SlotHash, U256)> = Vec::new();
    for c in 0..40u64 {
        let a = test_acct(&format!("mig-c-{c}"));
        let n_slots = if c < 2 { 220 } else { 20 };
        let mut slots = Vec::with_capacity(n_slots);
        for s in 0..n_slots {
            let sh = test_slot(&format!("mig-{c}-{s}"));
            let val = U256::from_u64(c * 10_000 + s as u64 + 1);
            slots.push((sh, val));
            known_slots.push((a, sh, val));
        }
        slots.sort_by_key(|(s, _)| *s);
        bulk.push((
            a,
            AccountState {
                nonce: c + 1,
                balance: u256_wei(c + 1),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }
    bulk.sort_by_key(|(a, _, _)| *a);

    let bhash0 = keccak256(b"mig-v5-to-v6");
    let cfg = Config::default()
        .cache_bytes(8 * 1024 * 1024)
        .auto_checkpoint(false)
        .async_checkpoint(false);

    // 1. Create Format v5 on disk and migrate_to_v6.
    let (v5_store_wrap, _, root_v5) = EthrexStateStore::bulk_load_v5_streaming_path(
        &v5_path,
        cfg,
        10,
        bhash0,
        BulkConfig::default(),
        bulk.iter().cloned().map(Ok::<_, BulkError>),
    )
    .expect("bulk_load_v5_streaming_path");
    let rep = v5_store_wrap
        .migrate_to_v6(&v6_path, BulkConfig::default())
        .expect("migrate_to_v6");
    assert_eq!(rep.source_format, 5);
    assert_eq!(rep.target_format, 6);
    assert_eq!(rep.block_number, 10);
    assert_eq!(rep.state_root, root_v5);
    v5_store_wrap.shutdown().unwrap();

    // 2. Cold reopen migrated Format v6 with O_DIRECT io_uring (Linux) + Ribbon .sflt!
    #[cfg(target_os = "linux")]
    let v6_store: Arc<dyn PageStore> =
        Arc::new(IoUringDirectStore::open(&v6_path, 64, 2).expect("open O_DIRECT v6"));
    #[cfg(not(target_os = "linux"))]
    let v6_store: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(&v6_path).unwrap());

    let db6 = Database::open(v6_store.clone(), cfg).expect("Database::open migrated v6");
    assert!(db6.is_format_v6());
    assert_eq!(db6.state_root(), root_v5);
    assert_eq!(db6.verify_inline_merkle_v2().unwrap(), root_v5);
    assert_v6_anchor_invariants(&db6, "migrated v6");

    // Build + save + reload Ribbon .sflt on Format v6 (verifies zero false negatives!).
    let fstats = db6.build_storage_filter_ribbon(4 * 1024 * 1024, 0).unwrap();
    assert!(fstats.covered_slots >= known_slots.len() as u64);
    db6.save_storage_filter(&sflt_path).unwrap();
    db6.load_storage_filter(&sflt_path).unwrap();

    let snap = db6.begin_read(At::Head).unwrap();
    for &(a, s, val) in known_slots.iter().take(200) {
        assert_eq!(snap.storage(a, s).unwrap(), Some(val));
    }
    // Cold absent SLOADs should be rejected by Ribbon filter cleanly.
    let absent = test_slot("definitely-absent-slot");
    assert_eq!(snap.storage(known_slots[0].0, absent).unwrap(), None);

    // Commit a new block via V2BlockCommitSession + checkpoint on O_DIRECT v6!
    let parent = db6.head_block();
    let bhash1 = keccak256(b"v6-post-migrate-blk");
    let mut sess = db6.begin_v2_block_session(parent, 11, bhash1).unwrap();
    let sm = vec![(absent, Some(U256::from_u64(42_4242)))];
    sess.submit_storage_deltas(known_slots[0].0, &sm, false);
    let rec = sess
        .finish(FlatBlockUpdate {
            parent,
            block_number: 11,
            block_hash: bhash1,
            accounts: Vec::new(),
            storage: vec![(known_slots[0].0, sm)],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db6.checkpoint_through(bhash1).unwrap();
    assert_eq!(db6.verify_inline_merkle_v2().unwrap(), rec.state_root);
    assert_v6_anchor_invariants(&db6, "post-migrate commit");
    let snap2 = db6.begin_read(At::Head).unwrap();
    assert_eq!(
        snap2.storage(known_slots[0].0, absent).unwrap(),
        Some(U256::from_u64(42_4242))
    );

    let (audit, _) = db6.audit_allocator_and_stats().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2
    );
    db6.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn format_v6_deterministic_async_swarm_vopr_12_seeds() {
    let vcfg = VoprConfig {
        steps: 60,
        async_checkpoint: true,
        max_ring_depth: 10,
        check_bitrot: true,
        swarm: true,
    };
    let mut total_commits = 0usize;
    let mut total_crashes = 0usize;
    let mut total_proofs = 0usize;
    let mut total_checker = 0usize;
    for i in 0..12u64 {
        let seed = 0xF006_0000_0000_0001u64.wrapping_add(i);
        let st = run_vopr_seed_v6(seed, vcfg).unwrap_or_else(|e| panic!("VOPR v6 failed: {e}"));
        total_commits += st.commits;
        total_crashes += st.power_loss_crashes;
        total_proofs += st.proofs_verified;
        total_checker += st.storage_checker_passes;
    }
    assert!(total_commits > 100);
    assert!(total_crashes > 10);
    assert!(total_proofs > 100);
    assert!(total_checker > 10);
}

#[test]
fn milestone26_astra_p1_soundness_and_single_leaf_direct_delta() {
    let dir = std::env::temp_dir().join(format!("ethrexdb-m26-p1-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let v1_path = dir.join("v1.dat");
    let v6_path = dir.join("v6.dat");
    let snap_path = dir.join("snap.dat");

    let cfg = Config::default()
        .cache_bytes(4 * 1024 * 1024)
        .auto_checkpoint(false)
        .async_checkpoint(false);

    // 1. P1 #3: Direct `commit_flat_v2` rejects Format v1 databases cleanly!
    {
        let store1 = Arc::new(ethrexdb::PosixFileStore::create_new(&v1_path).unwrap());
        let db1 = Database::create(
            store1,
            cfg,
            ethrexdb::BlockId {
                number: 0,
                hash: keccak256(b"m26-v1"),
                state_root: EMPTY_TRIE_HASH,
            },
            None,
        )
        .unwrap();
        let parent = db1.head_block();
        let err = db1
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: 1,
                block_hash: keccak256(b"m26-v1-blk1"),
                accounts: Vec::new(),
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap_err();
        assert!(
            matches!(
                err,
                ethrexdb::DbError::Page(ethrexdb::PageError::UnsupportedVersion { major: 1, .. })
            ),
            "expected UnsupportedVersion on Format v1 commit_flat_v2, got {err:?}"
        );
        db1.shutdown().unwrap();
    }

    // 2. Format v6 DB for P1 #1 (wipe-only absent account), P1 #2 (pinned snapshot vs filter
    //    replacement after slot deletion), P1 #4 (no-replace snapshot/migrate), and direct
    //    Empty/SingleLeaf delta application!
    let store6 = Arc::new(ethrexdb::PosixFileStore::create_new(&v6_path).unwrap());
    let db = Database::create_v6(
        store6,
        cfg,
        ethrexdb::BlockId {
            number: 0,
            hash: keccak256(b"m26-v6"),
            state_root: EMPTY_TRIE_HASH,
        },
    )
    .unwrap();

    let contract = test_acct("m26-contract");
    let slot_a = test_slot("m26-slot-a");
    let slot_b = test_slot("m26-slot-b");
    let absent_acct = test_acct("m26-absent-wipe-only");

    // Block 1: create contract with 2 slots and checkpoint to disk gen G0.
    let p0 = db.head_block();
    let h1 = keccak256(b"m26-blk1");
    let acct_st = AccountState {
        nonce: 1,
        balance: U256::from_u64(999),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: p0,
            block_number: 1,
            block_hash: h1,
            accounts: vec![(contract, Some(acct_st))],
            storage: vec![(
                contract,
                vec![
                    (slot_a, Some(U256::from_u64(111))),
                    (slot_b, Some(U256::from_u64(222))),
                ],
            )],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(h1).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), r1.state_root);

    // Pin a ReadSnapshot at G0 (where slot_a == 111 is durable!).
    let pinned_snap = db.begin_read(At::BlockHash(h1)).unwrap();
    assert_eq!(
        pinned_snap.storage(contract, slot_a).unwrap(),
        Some(U256::from_u64(111))
    );

    // Block 2: P1 #1 wipe-only on absent_acct MUST preserve absence & identical state_root,
    // AND delete slot_a from contract then checkpoint to G1 + rebuild replacement .sflt!
    let p1 = db.head_block();
    let h2 = keccak256(b"m26-blk2");
    let r2 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: p1,
            block_number: 2,
            block_hash: h2,
            accounts: Vec::new(),
            storage: vec![(contract, vec![(slot_a, None)])],
            wiped_storages: vec![absent_acct],
        })
        .unwrap();
    assert_eq!(
        db.begin_read(At::Head).unwrap().account(absent_acct).unwrap(),
        None,
        "wipe-only update must NOT create an absent account!"
    );
    db.checkpoint_through(h2).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), r2.state_root);

    // Rebuild storage filter at G1 (where slot_a is DELETED!).
    db.build_storage_filter(1024 * 1024, 0).unwrap();

    // P1 #2 check: pinned_snap at G0 MUST STILL see slot_a == 111, AND a new read at G1 sees None!
    assert_eq!(
        pinned_snap.storage(contract, slot_a).unwrap(),
        Some(U256::from_u64(111))
    );
    assert_eq!(
        db.begin_read(At::Head).unwrap().storage(contract, slot_a).unwrap(),
        None
    );
    drop(pinned_snap);

    // P1 #4 check: snapshot_to_file and migrate_to_v6 MUST refuse to overwrite existing paths
    // (including the live source database pathname!).
    assert!(db.snapshot_to_file(&v6_path).is_err());
    assert!(db.migrate_to_v6(&v6_path, BulkConfig::default()).is_err());
    db.snapshot_to_file(&snap_path).unwrap();
    assert!(db.snapshot_to_file(&snap_path).is_err());

    assert_v6_anchor_invariants(&db, "m26 final");
    db.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone26b_astra_p2_hardening_regression() {
    // 1. P2 #5: `SubtreeSummary::decode_for_format(..., false)` MUST reject wire tag 6 and
    //    compact child `ctag = 4` (`CoLocatedSplitBranchAt`) on legacy Formats v1-v5!
    let coloc = SubtreeSummary::CoLocatedSplitBranchAt {
        branch_path: ethrexdb::CompactPath::from_nibbles(&[1, 2, 3, 4]).unwrap(),
        branch_ref: MptChildRef::Hash(keccak256(b"m26b-coloc-ref")),
    };
    let enc_coloc = coloc.encode();
    assert!(SubtreeSummary::decode_for_format(&enc_coloc, true).is_ok());
    assert!(SubtreeSummary::decode_for_format(&enc_coloc, false).is_err());

    let mut ch: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
    ch[0] = SubtreeSummary::CoLocatedSplitBranchAt {
        branch_path: ethrexdb::CompactPath::from_nibbles(&[1, 2, 3, 0]).unwrap(),
        branch_ref: MptChildRef::Hash(keccak256(b"m26b-ch0")),
    };
    let ch = ethrexdb::merkle_v2::SplitChildren16::from_array(ch);
    let child_heap_bytes = SubtreeSummary::compute_children_heap_bytes(&ch);
    let parent_split = SubtreeSummary::SplitBranch16 {
        branch_path: ethrexdb::CompactPath::from_nibbles(&[1, 2, 3]).unwrap(),
        branch_ref: MptChildRef::Hash(keccak256(b"m26b-parent")),
        child_heap_bytes,
        children: Arc::new(ch),
    };
    let enc_parent_v4 = parent_split.encode_v4();
    assert!(SubtreeSummary::decode_for_format(&enc_parent_v4, true).is_ok());
    assert!(SubtreeSummary::decode_for_format(&enc_parent_v4, false).is_err());

    // 2. P2 #6: `Config { max_pending_sealed: 0, .. }` with async auto-checkpoint MUST normalize
    //    to >= 1 and commit cleanly without spinning!
    let dir = std::env::temp_dir().join(format!("ethrexdb-m26b-p2-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let v6_path = dir.join("v6_p2.dat");
    let mut cfg = Config::default()
        .cache_bytes(4 * 1024 * 1024)
        .auto_checkpoint(true)
        .async_checkpoint(true)
        .checkpoint_lag(1);
    cfg.max_pending_sealed = 0; // direct struct-field zero!

    let store = Arc::new(ethrexdb::PosixFileStore::create_new(&v6_path).unwrap());
    let db = Database::create_v6(
        store,
        cfg,
        ethrexdb::BlockId {
            number: 0,
            hash: keccak256(b"m26b-genesis"),
            state_root: EMPTY_TRIE_HASH,
        },
    )
    .unwrap();

    // Commit a medium co-located contract (`30` slots > V6_STORAGE_SPLIT_THRESHOLD=20)
    // while also exercising overlapping old/new sessions (P2 #2) + full Format v6 scrub (P2 #4)!
    let p0 = db.head_block();
    let old_sess = db
        .begin_v2_block_session(p0, 1, keccak256(b"m26b-stale-blk"))
        .unwrap();
    let mut new_sess = db
        .begin_v2_block_session(p0, 1, keccak256(b"m26b-real-blk"))
        .unwrap();
    let acct = test_acct("m26b-coloc-contract");
    let slots: Vec<(SlotHash, Option<U256>)> = (0..30u64)
        .map(|i| (test_slot(&format!("m26b-s-{i}")), Some(U256::from_u64(i + 1))))
        .collect();
    let st = AccountState {
        nonce: 1,
        balance: U256::from_u64(42),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    new_sess.submit_contract_update(acct, Some(st), &slots, false);
    drop(old_sess); // Dropping older session MUST NOT disrupt newer session!
    let rec = new_sess
        .finish(FlatBlockUpdate {
            parent: p0,
            block_number: 1,
            block_hash: keccak256(b"m26b-real-blk"),
            accounts: vec![(acct, Some(st))],
            storage: vec![(acct, slots)],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(keccak256(b"m26b-real-blk")).unwrap();

    // P2 #4: `scrub_all_pages()` verifies physical anchors, merkle anchors, StorageAnchorLoc,
    // AND recomputes canonical state_root against ONE pinned `DiskVersion`!
    let scrub = db.scrub_all_pages().expect("Format v6 scrub_all_pages");
    assert_eq!(scrub.state_root, rec.state_root);
    assert!(scrub.merkle_anchors_verified > 0);
    assert_v6_anchor_invariants(&db, "m26b final");

    db.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone27_zero_copy_decode_sharded_session_and_simd_branches() {
    use ethrexdb::merkle_v2::{
        compute_root_from_sorted_accounts, compute_root_from_sorted_slots,
        compute_summary_from_sorted_flat,
    };

    // 1. Verify AVX-512/AVX2 batched pure-leaf child branch hashing matches exact flat reference
    //    across n = 2..=96 accounts & storage slots (covering pure-leaf, nested, inline <32B, and
    //    shared-prefix extension nodes!).
    for n in [2usize, 3, 5, 16, 24, 48, 64, 96] {
        let mut slots: Vec<(NibblePath, U256)> = (0..n)
            .map(|i| {
                let h = keccak256(&format!("m27-slot-{n}-{i}").into_bytes());
                (NibblePath::from_h256(&h), U256::from_u64((i as u64) + 1))
            })
            .collect();
        slots.sort_unstable_by_key(|(p, _)| *p);
        let fast_root = compute_root_from_sorted_slots(&slots);
        let flat_entries: Vec<(NibblePath, Vec<u8>)> = slots
            .iter()
            .map(|(p, v)| {
                let mut rlp = Vec::new();
                ethrexdb::codec::rlp_encode_u256(v, &mut rlp);
                (*p, rlp)
            })
            .collect();
        let ref_root = compute_summary_from_sorted_flat(&flat_entries).to_root_hash();
        assert_eq!(fast_root, ref_root, "slot SIMD branch mismatch for n={n}");

        let mut accts: Vec<(NibblePath, AccountState)> = (0..n)
            .map(|i| {
                let h = keccak256(&format!("m27-acct-{n}-{i}").into_bytes());
                let st = AccountState {
                    nonce: i as u64,
                    balance: U256::from_u64((i as u64) * 1000 + 7),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                };
                (NibblePath::from_h256(&h), st)
            })
            .collect();
        accts.sort_unstable_by_key(|(p, _)| *p);
        let fast_aroot = compute_root_from_sorted_accounts(&accts);
        let flat_accts: Vec<(NibblePath, Vec<u8>)> = accts
            .iter()
            .map(|(p, a)| (*p, a.encode_rlp()))
            .collect();
        let ref_aroot = compute_summary_from_sorted_flat(&flat_accts).to_root_hash();
        assert_eq!(fast_aroot, ref_aroot, "acct SIMD branch mismatch for n={n}");
    }

    // 2. Verify zero-merge sharded `SpeculativeBundle` + parallel `v6_coloc_phys_keys` + batched
    //    `split_accums` across 48 co-located & mega contracts + 128 EOAs spanning all 4 shards!
    let dir = std::env::temp_dir().join(format!("ethrexdb-m27-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let v6_path = dir.join("v6_m27.dat");
    let store = Arc::new(ethrexdb::PosixFileStore::create_new(&v6_path).unwrap());
    let db = Database::create_v6(
        store,
        Config::default()
            .cache_bytes(16 * 1024 * 1024)
            .auto_checkpoint(true)
            .async_checkpoint(true)
            .checkpoint_lag(2),
        ethrexdb::BlockId {
            number: 0,
            hash: keccak256(b"m27-genesis"),
            state_root: EMPTY_TRIE_HASH,
        },
    )
    .unwrap();

    // Seed 40 co-located contracts (36 slots each) + 8 mega contracts (300 slots each) + 128 EOAs.
    let mut seed_accts = Vec::new();
    let mut seed_storage = Vec::new();
    let mut coloc_contracts = Vec::new();
    let mut mega_contracts = Vec::new();
    for i in 0..40usize {
        let a = test_acct(&format!("m27-coloc-{i}"));
        coloc_contracts.push(a);
        seed_accts.push((
            a,
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(i as u64 + 10),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
        let slots: Vec<(SlotHash, Option<U256>)> = (0..36usize)
            .map(|s| (test_slot(&format!("m27-c-{i}-{s}")), Some(U256::from_u64(s as u64 + 1))))
            .collect();
        seed_storage.push((a, slots));
    }
    for i in 0..8usize {
        let a = test_acct(&format!("m27-mega-{i}"));
        mega_contracts.push(a);
        seed_accts.push((
            a,
            Some(AccountState {
                nonce: 2,
                balance: U256::from_u64(i as u64 + 100),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
        let slots: Vec<(SlotHash, Option<U256>)> = (0..300usize)
            .map(|s| (test_slot(&format!("m27-m-{i}-{s}")), Some(U256::from_u64(s as u64 + 1))))
            .collect();
        seed_storage.push((a, slots));
    }
    for i in 0..128usize {
        let a = test_acct(&format!("m27-eoa-{i}"));
        seed_accts.push((
            a,
            Some(AccountState {
                nonce: i as u64,
                balance: U256::from_u64(i as u64 * 17 + 1),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }
    let p0 = db.head_block();
    let h1 = keccak256(b"m27-blk1");
    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: p0,
            block_number: 1,
            block_hash: h1,
            accounts: seed_accts,
            storage: seed_storage,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(h1).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), r1.state_root);

    // Block 2..=5 via `V2BlockCommitSession` exercising all 4 disjoint shards, parallel
    // `v6_coloc_phys_keys` (>= 32 keys), batched `split_accums` (>= 3 mega contracts), and
    // zero-copy `KvPageView::decode` on cold misses!
    for blk in 2..=5u64 {
        let parent = db.head_block();
        let bh = keccak256(&format!("m27-blk-{blk}").into_bytes());
        let mut sess = db.begin_v2_block_session(parent, blk, bh).unwrap();
        let mut accts = Vec::new();
        let mut storage = Vec::new();
        for (i, &c) in coloc_contracts.iter().enumerate() {
            let slot = test_slot(&format!("m27-c-{i}-{}", (blk as usize) % 36));
            let val = Some(U256::from_u64(blk * 100 + i as u64));
            if i % 2 == 0 {
                sess.submit_storage_deltas(c, &[(slot, val)], false);
            }
            storage.push((c, vec![(slot, val)]));
        }
        for (i, &m) in mega_contracts.iter().enumerate() {
            let slots: Vec<(SlotHash, Option<U256>)> = (0..4usize)
                .map(|k| {
                    (
                        test_slot(&format!("m27-m-{i}-{}", (blk as usize * 7 + k * 53) % 300)),
                        Some(U256::from_u64(blk * 1000 + k as u64 + 1)),
                    )
                })
                .collect();
            if i % 2 == 0 {
                sess.submit_storage_deltas(m, &slots, false);
            }
            storage.push((m, slots));
        }
        for i in 0..32usize {
            let a = test_acct(&format!("m27-eoa-{}", (blk as usize * 13 + i) % 128));
            let st = AccountState {
                nonce: blk + i as u64,
                balance: U256::from_u64(blk * 999 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            accts.push((a, Some(st)));
        }
        sess.submit_account_deltas(&accts[..16]);
        let rec = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bh,
                accounts: accts,
                storage,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(db.head_block().state_root, rec.state_root);
    }
    let final_head = db.head_block();
    db.checkpoint_through(final_head.hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), final_head.state_root);
    let scrub = db.scrub_all_pages().expect("m27 scrub_all_pages");
    assert_eq!(scrub.state_root, final_head.state_root);
    assert!(scrub.merkle_anchors_verified > 0);
    assert_v6_anchor_invariants(&db, "m27 final");
    db.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone28_promoted_finish_drain_prefetch_cancel_isolation_and_telemetry() {
    let dir = std::env::temp_dir().join(format!("ethrexdb-m28-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let v6_path = dir.join("v6_m28.dat");
    let ref_path = dir.join("v6_m28_ref.dat");
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .auto_checkpoint(true)
        .async_checkpoint(true)
        .checkpoint_lag(2);
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"m28-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&v6_path).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    let db_ref = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&ref_path).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();

    // Seed 24 co-located contracts (36 slots each) + 6 mega contracts (280 slots each) + 64 EOAs.
    let mut seed_accts = Vec::new();
    let mut seed_storage = Vec::new();
    let mut coloc = Vec::new();
    let mut mega = Vec::new();
    for i in 0..24usize {
        let a = test_acct(&format!("m28-coloc-{i}"));
        coloc.push(a);
        seed_accts.push((
            a,
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(i as u64 + 10),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
        let slots: Vec<(SlotHash, Option<U256>)> = (0..36usize)
            .map(|s| (test_slot(&format!("m28-c-{i}-{s}")), Some(U256::from_u64(s as u64 + 1))))
            .collect();
        seed_storage.push((a, slots));
    }
    for i in 0..6usize {
        let a = test_acct(&format!("m28-mega-{i}"));
        mega.push(a);
        seed_accts.push((
            a,
            Some(AccountState {
                nonce: 2,
                balance: U256::from_u64(i as u64 + 100),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
        let slots: Vec<(SlotHash, Option<U256>)> = (0..280usize)
            .map(|s| (test_slot(&format!("m28-m-{i}-{s}")), Some(U256::from_u64(s as u64 + 1))))
            .collect();
        seed_storage.push((a, slots));
    }
    for i in 0..64usize {
        let a = test_acct(&format!("m28-eoa-{i}"));
        seed_accts.push((
            a,
            Some(AccountState {
                nonce: i as u64,
                balance: U256::from_u64(i as u64 * 11 + 1),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }
    let h1 = keccak256(b"m28-blk1");
    let u1 = FlatBlockUpdate {
        parent: genesis,
        block_number: 1,
        block_hash: h1,
        accounts: seed_accts,
        storage: seed_storage,
        wiped_storages: Vec::new(),
    };
    let r1 = db.commit_flat_v2(u1.clone()).unwrap();
    let r1_ref = db_ref.commit_flat_v2(u1).unwrap();
    assert_eq!(r1.state_root, r1_ref.state_root);
    db.checkpoint_through(h1).unwrap();
    db_ref.checkpoint_through(h1).unwrap();

    // Run 6 blocks exercising:
    //  - Prefetch + burst speculative submits immediately before `finish()` (exercises promotion
    //    into `priority_jobs` + `prefetch_cancelled` isolation so prefetch abort never cancels
    //    in-flight merkle shards),
    //  - Repeated superseding writes to `mega[0]` within the same block (latest-generation safety),
    //  - Dropped abandoned session right before a live session (RAII guard cleanup safety).
    let mut saw_promoted_or_ready = false;
    for blk in 2..=7u64 {
        let parent = db.head_block();
        let parent_ref = db_ref.head_block();
        let bh = keccak256(&format!("m28-blk-{blk}").into_bytes());

        // Drop an abandoned session before creating the live session to ensure zero counter leaks.
        if blk == 4 {
            let mut abandoned = db
                .begin_v2_block_session(parent, blk, keccak256(b"m28-abandoned"))
                .unwrap();
            abandoned.prefetch_touched(&coloc[..4]);
            abandoned.submit_storage_deltas(
                mega[0],
                &[(test_slot("m28-m-0-0"), Some(U256::from_u64(999)))],
                false,
            );
            drop(abandoned);
        }

        let mut sess = db.begin_v2_block_session(parent, blk, bh).unwrap();
        sess.prefetch_touched(&coloc);
        let pf_slots: Vec<(AccountHash, SlotHash)> = coloc
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, test_slot(&format!("m28-c-{i}-0"))))
            .collect();
        sess.prefetch_storage_anchors(&pf_slots);

        let mut final_accts = Vec::new();
        let mut final_storage = Vec::new();

        // Repeatedly overwrite mega[0] 10 times during exec (testing latest-gen superseding!).
        let mut mega0_final: BTreeMap<SlotHash, Option<U256>> = BTreeMap::new();
        for wave in 0..10u64 {
            let s0 = test_slot(&format!("m28-m-0-{}", (blk * 7 + wave) % 280));
            let s1 = test_slot("m28-m-0-0");
            let v0 = Some(U256::from_u64(blk * 10_000 + wave + 1));
            let v1 = Some(U256::from_u64(blk * 20_000 + wave + 1));
            let delta = vec![(s0, v0), (s1, v1)];
            sess.submit_storage_deltas(mega[0], &delta, false);
            mega0_final.insert(s0, v0);
            mega0_final.insert(s1, v1);
        }
        final_storage.push((mega[0], mega0_final.into_iter().collect()));

        for (i, &m) in mega.iter().enumerate().skip(1) {
            let slots: Vec<(SlotHash, Option<U256>)> = (0..4usize)
                .map(|k| {
                    (
                        test_slot(&format!("m28-m-{i}-{}", (blk as usize * 11 + k * 41) % 280)),
                        Some(U256::from_u64(blk * 1000 + k as u64 + 1)),
                    )
                })
                .collect();
            sess.submit_storage_deltas(m, &slots, false);
            final_storage.push((m, slots));
        }

        for (i, &c) in coloc.iter().enumerate() {
            let slot = test_slot(&format!("m28-c-{i}-{}", (blk as usize + i) % 36));
            let val = Some(U256::from_u64(blk * 500 + i as u64 + 1));
            sess.submit_storage_deltas(c, &[(slot, val)], false);
            final_storage.push((c, vec![(slot, val)]));
        }

        for i in 0..32usize {
            let a = test_acct(&format!("m28-eoa-{}", (blk as usize * 5 + i) % 64));
            let st = AccountState {
                nonce: blk * 10 + i as u64,
                balance: U256::from_u64(blk * 777 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            final_accts.push((a, Some(st)));
        }
        sess.submit_account_deltas(&final_accts);

        let upd = FlatBlockUpdate {
            parent,
            block_number: blk,
            block_hash: bh,
            accounts: final_accts.clone(),
            storage: final_storage.clone(),
            wiped_storages: Vec::new(),
        };
        let rec = sess.finish(upd).unwrap();
        let rec_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: parent_ref,
                block_number: blk,
                block_hash: bh,
                accounts: final_accts,
                storage: final_storage,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(
            rec.state_root, rec_ref.state_root,
            "blk {blk}: M28 promoted finish root MUST match reference commit_flat_v2"
        );
        let t = rec.session_telemetry;
        assert!(t.b_total > 0 && t.stor_total > 0);
        if t.spec_promoted > 0 || t.b_ready > 0 || t.stor_ready > 0 {
            saw_promoted_or_ready = true;
        }
    }
    assert!(
        saw_promoted_or_ready,
        "expected M28 sessions to promote or reuse speculative work"
    );

    let head = db.head_block();
    db.checkpoint_through(head.hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), head.state_root);
    let scrub = db.scrub_all_pages().expect("m28 scrub_all_pages");
    assert_eq!(scrub.state_root, head.state_root);
    assert_v6_anchor_invariants(&db, "m28 final");

    db.shutdown().unwrap();
    drop(db);
    db_ref.shutdown().unwrap();
    drop(db_ref);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone29_off_core0_storage_overlap_and_coloc_prefetch() {
    let dir = std::env::temp_dir().join(format!("ethrexdb-m29-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let v6_path = dir.join("v6_m29.dat");
    let ref_path = dir.join("v6_m29_ref.dat");
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .auto_checkpoint(true)
        .async_checkpoint(true)
        .checkpoint_lag(2);
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"m29-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&v6_path).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    let db_ref = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&ref_path).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();

    // Seed 16 CoLocated contracts (36 slots) + 4 Mega contracts (280 slots).
    let mut seed_accts = Vec::new();
    let mut seed_storage = Vec::new();
    let mut coloc = Vec::new();
    let mut mega = Vec::new();
    for i in 0..16usize {
        let a = test_acct(&format!("m29-coloc-{i}"));
        coloc.push(a);
        seed_accts.push((
            a,
            Some(AccountState {
                nonce: 5 + i as u64,
                balance: U256::from_u64(1000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
        let slots: Vec<(SlotHash, Option<U256>)> = (0..36usize)
            .map(|s| (test_slot(&format!("m29-c-{i}-{s}")), Some(U256::from_u64(s as u64 + 1))))
            .collect();
        seed_storage.push((a, slots));
    }
    for i in 0..4usize {
        let a = test_acct(&format!("m29-mega-{i}"));
        mega.push(a);
        seed_accts.push((
            a,
            Some(AccountState {
                nonce: 9 + i as u64,
                balance: U256::from_u64(9000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
        let slots: Vec<(SlotHash, Option<U256>)> = (0..280usize)
            .map(|s| (test_slot(&format!("m29-m-{i}-{s}")), Some(U256::from_u64(s as u64 + 1))))
            .collect();
        seed_storage.push((a, slots));
    }
    let h1 = keccak256(b"m29-blk1");
    let u1 = FlatBlockUpdate {
        parent: genesis,
        block_number: 1,
        block_hash: h1,
        accounts: seed_accts,
        storage: seed_storage,
        wiped_storages: Vec::new(),
    };
    let r1 = db.commit_flat_v2(u1.clone()).unwrap();
    let r1_ref = db_ref.commit_flat_v2(u1).unwrap();
    assert_eq!(r1.state_root, r1_ref.state_root);
    db.checkpoint_through(h1).unwrap();
    db_ref.checkpoint_through(h1).unwrap();

    // Test 3 critical invariants via `submit_contract_storage_overlap_owned`:
    //  1. Storage-only updates on existing CoLocated & Mega contracts resolve parent off Core 0
    //     and overlap D=4/D=3 state buckets (b_ready > 0, bit-identical Yellow Paper root).
    //  2. Explicit account header change in Wave 1 followed by `Unchanged` storage-only update in
    //     Wave 2 preserves the explicit header change (never clobbered by stale parent!).
    //  3. Wipe-only `Unchanged` on an absent account never fabricates a phantom AccountState!
    let absent = test_acct("m29-absent-contract");
    for blk in 2..=5u64 {
        let parent = db.head_block();
        let parent_ref = db_ref.head_block();
        let bh = keccak256(&format!("m29-blk-{blk}").into_bytes());
        let mut sess = db.begin_v2_block_session(parent, blk, bh).unwrap();
        let mut final_accts = Vec::new();
        let mut final_storage = Vec::new();

        // Case 2: coloc[0] changes balance/nonce in Wave 1, then storage-only Unchanged in Wave 2.
        let updated_c0 = AccountState {
            nonce: 100 + blk,
            balance: U256::from_u64(50_000 + blk),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let s0_a = test_slot("m29-c-0-0");
        let s0_b = test_slot("m29-c-0-1");
        let v0_a = Some(U256::from_u64(blk * 101));
        let v0_b = Some(U256::from_u64(blk * 202));
        sess.submit_contract_update(coloc[0], Some(updated_c0), &[(s0_a, v0_a)], false);
        sess.submit_contract_storage_overlap(coloc[0], &[(s0_b, v0_b)], false);
        final_accts.push((coloc[0], Some(updated_c0)));
        final_storage.push((coloc[0], vec![(s0_a, v0_a), (s0_b, v0_b)]));

        // Case 1: Pure storage-only updates on coloc[1..] and mega[0..] using off-Core-0 overlap!
        for (i, &c) in coloc.iter().enumerate().skip(1) {
            let sl = test_slot(&format!("m29-c-{i}-{}", (blk as usize + i) % 36));
            let val = Some(U256::from_u64(blk * 1000 + i as u64));
            sess.submit_contract_storage_overlap_owned(c, vec![(sl, val)], false);
            final_storage.push((c, vec![(sl, val)]));
        }
        for (i, &m) in mega.iter().enumerate() {
            let slots: Vec<(SlotHash, Option<U256>)> = (0..4usize)
                .map(|k| {
                    (
                        test_slot(&format!("m29-m-{i}-{}", (blk as usize * 7 + k * 43) % 280)),
                        Some(U256::from_u64(blk * 2000 + k as u64 + 1)),
                    )
                })
                .collect();
            sess.submit_contract_storage_overlap_owned(m, slots.clone(), false);
            final_storage.push((m, slots));
        }

        // Case 3: Wipe-only `Unchanged` on absent account must NOT fabricate a phantom account.
        sess.submit_contract_storage_overlap(absent, &[], true);

        let rec = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bh,
                accounts: final_accts.clone(),
                storage: final_storage.clone(),
                wiped_storages: vec![absent],
            })
            .unwrap();
        let rec_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: parent_ref,
                block_number: blk,
                block_hash: bh,
                accounts: final_accts,
                storage: final_storage,
                wiped_storages: vec![absent],
            })
            .unwrap();
        assert_eq!(
            rec.state_root, rec_ref.state_root,
            "blk {blk}: M29 off-Core-0 overlap root MUST match reference commit_flat_v2"
        );
        assert_eq!(
            db.begin_read(At::Head).unwrap().account(absent).unwrap(),
            None,
            "absent wipe-only contract must remain absent"
        );
    }

    let head = db.head_block();
    db.checkpoint_through(head.hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), head.state_root);
    let scrub = db.scrub_all_pages().expect("m29 scrub_all_pages");
    assert_eq!(scrub.state_root, head.state_root);
    assert_v6_anchor_invariants(&db, "m29 final");

    db.shutdown().unwrap();
    drop(db);
    db_ref.shutdown().unwrap();
    drop(db_ref);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone31_v6_merkle_leaf_pinning_branch_protection_and_clock_lru() {
    use ethrexdb::cache::{CacheKey, S3FifoPageCache};
    use ethrexdb::page::AlignedPage;
    use std::sync::Arc;

    // 1. Direct S3FifoPageCache tier-priority proof:
    //    Build a tiny single-shard cache (`16` frames -> `upper_pin_cap = 8`, `leaf = 8`).
    //    Verify:
    //    (a) Pinned Format v6 `merkle_root` leaves survive a 10x cold `physical_root` leaf flood!
    //    (b) Real `BranchPage`s (`level == 1` AND `level >= 2`) are 100% immune to `pinned_leaf`
    //        floods — `pinned_leaf` ONLY evicts colder `pinned_leaf`s!
    //    (c) Clock-LRU inside `pinned_leaf`: a hot hit `pinned_leaf` survives a wave of 1-hit
    //        cold `pinned_leaf`s.
    //    (d) When `pinned_upper` is 100% full of real branches (`level >= 1`), newly arriving
    //        `pinned_leaf`s gracefully fall back to S3-FIFO without evicting a single branch!
    let cache = S3FifoPageCache::with_options(12 * (4096 + 256), true);
    assert!(cache.capacity_frames() <= 15 && cache.capacity_frames() >= 8);
    let upper_cap = cache.upper_pin_capacity_frames();
    assert!(upper_cap >= 4, "expected upper_pin_cap >= 4, got {upper_cap}");

    let mk_key = |id: u64| CacheKey {
        instance_id: 1,
        page_id: id,
        birth_generation: 1,
    };
    let page = || Arc::new(AlignedPage::zeroed());

    // Admit 1 L2 branch + 1 L1 branch + 2 pinned merkle leaves.
    cache.insert_arc(mk_key(100), page(), 2);
    cache.insert_arc(mk_key(101), page(), 1);
    cache.insert_arc_pinned_leaf(mk_key(200), page());
    cache.insert_arc_pinned_leaf(mk_key(201), page());
    assert_eq!(cache.pinned_leaf_frames(), 2);

    // (a) Flood 64 cold regular `physical_root` flat leaves (`level == 0`).
    for i in 1_000..1_064u64 {
        cache.insert_arc(mk_key(i), page(), 0);
    }
    assert!(cache.contains(mk_key(100)), "L2 branch must survive flat-leaf flood");
    assert!(cache.contains(mk_key(101)), "L1 branch must survive flat-leaf flood");
    assert!(
        cache.contains(mk_key(200)) && cache.contains(mk_key(201)),
        "Format v6 pinned merkle_root leaves MUST survive flat-leaf scan floods!"
    );

    // (b) & (c) Hit `200` twice so its Clock frequency climbs to `3` while `201` stays at `1`.
    // Then flood `upper_cap` new cold `pinned_leaf`s: L2 & L1 branches MUST stay 100% intact,
    // and hot `200` should outlive cold `201`!
    assert!(cache.get(mk_key(200)).is_some());
    assert!(cache.get(mk_key(200)).is_some());
    let mut cold_evicted = false;
    for i in 2_000..(2_000 + (upper_cap as u64) * 2) {
        cache.insert_arc_pinned_leaf(mk_key(i), page());
        if !cache.contains(mk_key(201)) && cache.contains(mk_key(200)) {
            cold_evicted = true;
        }
    }
    assert!(cache.contains(mk_key(100)), "L2 branch must be immune to pinned_leaf flood");
    assert!(cache.contains(mk_key(101)), "L1 branch must be immune to pinned_leaf flood");
    assert!(
        cold_evicted,
        "Clock-LRU inside pinned_leaf tier must evict cold 1-hit leaf (201) before hot leaf (200)"
    );

    // (d) Retired `level == 1` branch floods MUST NOT permanently starve `pinned_leaves` below
    //     its `25%` floor (`upper_cap / 4`), while `level >= 2` branches remain 100% immune!
    let expected_floor = upper_cap / 4;
    for i in 3_000..(3_000 + (upper_cap as u64) * 3) {
        cache.insert_arc(mk_key(i), page(), 1);
    }
    assert!(
        cache.pinned_leaf_frames() >= expected_floor,
        "retired L1 branch churn must preserve pinned_leaf_floor ({expected_floor}), got {}",
        cache.pinned_leaf_frames()
    );
    assert!(cache.contains(mk_key(100)), "L2 branch must survive L1 branch churn");

    // (e) Fill `upper_pin_cap` 100% with `level >= 2` branches -> `pinned_leaves` falls back
    //     cleanly to S3-FIFO and NEVER evicts a single `level >= 2` branch!
    let l2_cache = S3FifoPageCache::with_options(12 * (4096 + 256), true);
    let l2_upper = l2_cache.upper_pin_capacity_frames();
    for i in 5_000..(5_000 + l2_upper as u64) {
        l2_cache.insert_arc(mk_key(i), page(), 2);
    }
    let l2_keys: Vec<CacheKey> = (5_000..(5_000 + l2_upper as u64))
        .filter(|&id| l2_cache.contains(mk_key(id)))
        .map(mk_key)
        .collect();
    assert_eq!(l2_keys.len(), l2_upper);
    for i in 6_000..6_032u64 {
        l2_cache.insert_arc_pinned_leaf(mk_key(i), page());
    }
    assert_eq!(
        l2_cache.pinned_leaf_frames(),
        0,
        "pinned_leaf must fall back to S3-FIFO when pinned_upper is 100% L2+ branches"
    );
    for bk in &l2_keys {
        assert!(
            l2_cache.contains(*bk),
            "pinned_leaf fallback MUST NEVER evict an L2+ BranchPage ({bk:?})"
        );
    }

    // 2. End-to-end Format v6 Database check: multi-block commits, checkpoint, cold reopen,
    //    parallel `run_unified_wave` (`n >= 16` real `merkle_root` keys!) AND `stor_deep_seeds`
    //    (`D >= 2` split storage prefixes in `merkle_root`), plus Yellow Paper parity!
    let dir = std::env::temp_dir().join(format!("ethrexdb-m31-v6-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_v6 = dir.join("m31_v6.dat");
    let cfg = Config::default()
        .cache_bytes(2 * 1024 * 1024)
        .auto_checkpoint(false);

    let dense_slot = |p0: u8, p1: u8, idx: u64| -> SlotHash {
        let mut h = keccak256(&idx.to_le_bytes()).0;
        h[0] = (p0 << 4) | (p1 & 0x0f);
        SlotHash(H256(h))
    };

    let mut bulk_accounts: Vec<BulkFlatAccount> = Vec::new();
    let mega_contracts: Vec<AccountHash> = (0..4)
        .map(|i| test_acct(&format!("m31-mega-{i}")))
        .collect();
    // Each mega contract has >= 28 slots under 4 distinct `(p0, p1)` 2-nibble prefixes so BOTH
    // `D = 0`, `D = 1` (`merkle_root`), and `D = 2` (`CoLocatedSplitBranchAt`) are split —
    // exercising `run_unified_wave(n >= 16)` AND `stor_deep_seeds` directly!
    for (i, &c) in mega_contracts.iter().enumerate() {
        let mut slots: Vec<(SlotHash, U256)> = Vec::new();
        for p0 in 0..4u8 {
            for p1 in 0..2u8 {
                for s in 0..24u64 {
                    slots.push((
                        dense_slot(p0, p1, (i as u64) * 10_000 + (p0 as u64) * 100 + s),
                        U256::from_u64(s + 1),
                    ));
                }
            }
        }
        slots.sort_by_key(|(s, _)| *s);
        slots.dedup_by_key(|(s, _)| *s);
        bulk_accounts.push((
            c,
            AccountState {
                nonce: i as u64 + 1,
                balance: U256::from_u64(1000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: H256([0x44u8; 32]),
            },
            slots,
        ));
    }
    // 28 dense accounts per 2-byte prefix (`D=3` splits into `D=4` in `merkle_root`!) across
    // 4 prefixes so state `D=4` anchors also enter `run_unified_wave`!
    let mut dense_eoas: Vec<AccountHash> = Vec::new();
    for g in 0..4u8 {
        for i in 0..28u64 {
            let a = dense_acct([0xA0 + g, 0x10, 0x20], i);
            dense_eoas.push(a);
            bulk_accounts.push((
                a,
                AccountState {
                    nonce: 1,
                    balance: U256::from_u64(i + 10),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
                Vec::new(),
            ));
        }
    }
    bulk_accounts.sort_by_key(|a| a.0);

    let store: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::create_new(&p_v6).unwrap());
    let (db, _stats, init_root) = Database::bulk_load_v6_streaming(
        store,
        cfg,
        0,
        keccak256(b"m31-genesis"),
        BulkConfig::default(),
        bulk_accounts.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), init_root);
    db.shutdown().unwrap();
    drop(db);

    // Cold reopen + commit 4 blocks touching >= 20 dense accounts & all 4 mega contracts across
    // all 4 split `D=1` prefixes (>= 20 `merkle_root` keys in `run_unified_wave` + `stor_deep_seeds`!).
    let store2: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::open(&p_v6).unwrap());
    let db = Database::open(store2, cfg).unwrap();
    for blk in 1..=4u64 {
        let parent = db.head_block();
        let bh = keccak256(format!("m31-blk-{blk}").as_bytes());
        let mut blk_accts = Vec::new();
        for i in 0..24usize {
            let a = dense_eoas[(blk as usize * 7 + i * 3) % dense_eoas.len()];
            blk_accts.push((
                a,
                Some(AccountState {
                    nonce: blk + 1,
                    balance: U256::from_u64(blk * 100 + i as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }
        let mut blk_stor = Vec::new();
        for (i, &c) in mega_contracts.iter().enumerate() {
            let mut ups = Vec::new();
            for p0 in 0..4u8 {
                let s = dense_slot(
                    p0,
                    (blk as u8) & 1,
                    (i as u64) * 10_000 + (p0 as u64) * 100 + ((blk * 5) % 24),
                );
                ups.push((s, Some(U256::from_u64(blk * 10_000 + p0 as u64 + 1))));
            }
            blk_stor.push((c, ups));
        }
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bh,
                accounts: blk_accts,
                storage: blk_stor,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        if blk == 2 || blk == 4 {
            db.checkpoint_through(bh).unwrap();
            assert_eq!(db.verify_inline_merkle_v2().unwrap(), rec.state_root);
        }
    }
    let scrub = db.scrub_all_pages().expect("m31 scrub_all_pages");
    assert_eq!(scrub.state_root, db.head_block().state_root);
    assert_v6_anchor_invariants(&db, "m31 final");
    db.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone32_v6_deep_storage_guided_prefetch_coloc_and_hit_nibble_skip() {
    // Build a Format v6 DB with a 3-level split mega-contract (`D=0`, `D=1`, `D=2` in
    // `merkle_root`, `D=3` `CoLocatedSplitBranchAt` in `physical_root`), cold-reopen, exercise
    // `V2BlockCommitSession::prefetch_touched_with_slots` + `submit_contract_storage_overlap` +
    // partial `D=1` nibble overlap + multi-block overlay chains, and verify bit-identical Yellow
    // Paper `state_root` + Format v6 anchor invariants + zero leaks!
    let dir = std::env::temp_dir().join(format!("ethrexdb-m32-v6-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_v6 = dir.join("m32_v6.dat");
    let p_ref = dir.join("m32_ref.dat");
    let cfg = Config::default()
        .cache_bytes(4 * 1024 * 1024)
        .auto_checkpoint(false);

    let deep_slot = |p0: u8, p1: u8, p2: u8, idx: u64| -> SlotHash {
        let mut h = keccak256(&idx.to_le_bytes()).0;
        h[0] = (p0 << 4) | (p1 & 0x0f);
        h[1] = (p2 << 4) | (h[1] & 0x0f);
        SlotHash(H256(h))
    };

    let mega = test_acct("m32-usdt-mega");
    let mut slots: Vec<(SlotHash, U256)> = Vec::new();
    // Create 24 slots under `(p0, p1, p2)` for `p0 in 0..4, p1 in 0..2, p2 in 0..2`
    // so `D=0`, `D=1`, `D=2` are ALL split in `merkle_root` and `D=3` is `CoLocatedSplitBranchAt`!
    for p0 in 0..4u8 {
        for p1 in 0..2u8 {
            for p2 in 0..2u8 {
                for s in 0..24u64 {
                    slots.push((
                        deep_slot(
                            p0,
                            p1,
                            p2,
                            (p0 as u64) * 10_000 + (p1 as u64) * 1_000 + (p2 as u64) * 100 + s,
                        ),
                        U256::from_u64(s + 1),
                    ));
                }
            }
        }
    }
    slots.sort_by_key(|(s, _)| *s);
    slots.dedup_by_key(|(s, _)| *s);

    let bulk_accts = vec![(
        mega,
        AccountState {
            nonce: 1,
            balance: U256::from_u64(5000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: H256([0x77u8; 32]),
        },
        slots,
    )];

    let s1: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::create_new(&p_v6).unwrap());
    let (db, _, r0) = Database::bulk_load_v6_streaming(
        s1,
        cfg,
        0,
        keccak256(b"m32-genesis"),
        BulkConfig::default(),
        bulk_accts.clone().into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    db.shutdown().unwrap();
    drop(db);

    let s_ref: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::create_new(&p_ref).unwrap());
    let (db_ref, _, r0_ref) = Database::bulk_load_v6_streaming(
        s_ref,
        cfg,
        0,
        keccak256(b"m32-genesis"),
        BulkConfig::default(),
        bulk_accts.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(r0, r0_ref);

    // Cold reopen so `S3FifoPageCache` & `V2DeepAnchorCache` start completely empty!
    let s2: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::open(&p_v6).unwrap());
    let db = Database::open(s2, cfg).unwrap();

    for blk in 1..=5u64 {
        let parent = db.head_block();
        let parent_ref = db_ref.head_block();
        let bh = keccak256(format!("m32-blk-{blk}").as_bytes());
        let mut sess = db.begin_v2_block_session(parent, blk, bh).unwrap();

        // Wave 1: Warm slots across ALL 4 deep `D=0..=3` subtrees via `V2PrefetchActor`,
        // submit speculative storage overlap on nibbles `0..2`, then mutate nibbles `2..4` late
        // (testing BOTH partial `D=1` nibble hit skip in `v4w`/`coloc` AND deep `D=2` warming!).
        let mut all_ups = Vec::new();
        let mut wave_slots = Vec::new();
        for p0 in 0..4u8 {
            let s = deep_slot(
                p0,
                (blk as u8) & 1,
                ((blk >> 1) as u8) & 1,
                (p0 as u64) * 10_000
                    + (((blk as u8) & 1) as u64) * 1_000
                    + ((((blk >> 1) as u8) & 1) as u64) * 100
                    + ((blk * 3) % 24),
            );
            wave_slots.push((mega, s));
            all_ups.push((s, Some(U256::from_u64(blk * 1_000 + p0 as u64 + 1))));
        }
        sess.prefetch_touched_with_slots(&[mega], &wave_slots);
        // Submit partial nibbles `0..2` speculatively, leaving `2..4` for `finish()`.
        sess.submit_contract_storage_overlap(mega, &all_ups[..2], false);
        // Wait for speculative nibble workers + deep prefetcher to complete on small test DB.
        std::thread::sleep(std::time::Duration::from_millis(35));

        let rec = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bh,
                accounts: Vec::new(),
                storage: vec![(mega, all_ups.clone())],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert!(
            rec.session_telemetry.stor_nibble_hits >= 2,
            "blk {blk}: expected >= 2 speculative D=1 nibble hits (and skipped from v4w/coloc!), got {:?}",
            rec.session_telemetry
        );
        let rec_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: parent_ref,
                block_number: blk,
                block_hash: bh,
                accounts: Vec::new(),
                storage: vec![(mega, all_ups)],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(
            rec.state_root, rec_ref.state_root,
            "blk {blk}: M32 deep guided prefetch & partial hit skip root mismatch"
        );
        if blk == 3 || blk == 5 {
            db.checkpoint_through(bh).unwrap();
            assert_eq!(db.verify_inline_merkle_v2().unwrap(), rec.state_root);
        }
    }

    let scrub = db.scrub_all_pages().expect("m32 scrub_all_pages");
    assert_eq!(scrub.state_root, db.head_block().state_root);
    assert_v6_anchor_invariants(&db, "m32 final");
    db.shutdown().unwrap();
    drop(db);
    db_ref.shutdown().unwrap();
    drop(db_ref);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone33_exact_d4_hit_filter_merkle_first_prefetch_and_single_ram_map() {
    let dir = std::env::temp_dir().join(format!("ethrexdb-m33-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_v6 = dir.join("m33_v6.dat");
    let p_ref = dir.join("m33_ref.dat");

    let cfg = Config::default()
        .cache_bytes(8 * 1024 * 1024)
        .pin_upper_branches(true)
        .auto_checkpoint(false)
        .async_checkpoint(false)
        .storage_row_cache_bytes(0);

    // Construct a dense `D = 3` bucket (`0x2a0..`) with 2 split `D = 4` sub-buckets:
    // - nibble `0` (`0x2a00..`) holding 24 EOAs (including `eoa_a`),
    // - nibble `1` (`0x2a01..`) holding 24 accounts (including split `contract_b` with 40 slots).
    let make_acct = |nib3: u8, idx: u16| -> AccountHash {
        let mut h = [0u8; 32];
        h[0] = 0x2a;
        h[1] = nib3 & 0x0f;
        let tag = keccak256(&idx.to_be_bytes());
        h[2..].copy_from_slice(&tag.0[2..]);
        AccountHash(H256(h))
    };
    type BulkAcctRow = (AccountHash, AccountState, Vec<(SlotHash, U256)>);
    let mut bulk_accts: Vec<BulkAcctRow> = Vec::new();
    let mut eoa_a = AccountHash(H256::ZERO);
    let mut contract_b = AccountHash(H256::ZERO);
    let mut contract_b_slots: Vec<SlotHash> = Vec::new();

    for i in 0..24u16 {
        let a = make_acct(0x0, i);
        if i == 0 {
            eoa_a = a;
        }
        bulk_accts.push((
            a,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(1_000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            Vec::new(),
        ));
    }
    for i in 0..24u16 {
        let a = make_acct(0x1, 100 + i);
        let mut slots = Vec::new();
        if i == 0 {
            contract_b = a;
            for s in 0..48u64 {
                let sh = SlotHash(keccak256(format!("m33-b-slot-{s}").as_bytes()));
                contract_b_slots.push(sh);
                slots.push((sh, U256::from_u64(s + 1)));
            }
            slots.sort_by_key(|(s, _)| *s);
            slots.dedup_by_key(|(s, _)| *s);
        }
        bulk_accts.push((
            a,
            AccountState {
                nonce: 2,
                balance: U256::from_u64(5_000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: if i == 0 {
                    H256([0x88u8; 32])
                } else {
                    EMPTY_KECCAK_HASH
                },
            },
            slots,
        ));
    }
    bulk_accts.sort_by_key(|(a, _, _)| *a);

    let s1: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::create_new(&p_v6).unwrap());
    let (db, _, r0) = Database::bulk_load_v6_streaming(
        s1,
        cfg,
        0,
        keccak256(b"m33-genesis"),
        BulkConfig::default(),
        bulk_accts.clone().into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    db.shutdown().unwrap();
    drop(db);

    let s_ref: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::create_new(&p_ref).unwrap());
    let (db_ref, _, r0_ref) = Database::bulk_load_v6_streaming(
        s_ref,
        cfg,
        0,
        keccak256(b"m33-genesis"),
        BulkConfig::default(),
        bulk_accts.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(r0, r0_ref);

    // Cold reopen so caches start completely empty.
    let s2: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::open(&p_v6).unwrap());
    let db = Database::open(s2, cfg).unwrap();

    let mut total_partial_hits = 0usize;
    for blk in 1..=4u64 {
        let parent = db.head_block();
        let parent_ref = db_ref.head_block();
        let bh = keccak256(format!("m33-blk-{blk}").as_bytes());
        let mut sess = db.begin_v2_block_session(parent, blk, bh).unwrap();

        let new_eoa = AccountState {
            nonce: 1 + blk,
            balance: U256::from_u64(10_000 + blk),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let slot_mut = (
            contract_b_slots[(blk as usize * 5) % contract_b_slots.len()],
            Some(U256::from_u64(777_000 + blk)),
        );

        // Speculatively hash ONLY `eoa_a` (so `D=3` bucket `0x2a0` gets precombined with `eoa_a`!),
        // while `contract_b` in the SAME `D=3` bucket (`D=4` nibble 1) arrives ONLY at `finish()`!
        sess.prefetch_touched_with_slots(&[eoa_a, contract_b], &[(contract_b, slot_mut.0)]);
        sess.submit_account_deltas(&[(eoa_a, Some(new_eoa))]);
        std::thread::sleep(std::time::Duration::from_millis(80));

        let rec = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bh,
                accounts: vec![(eoa_a, Some(new_eoa))],
                storage: vec![(contract_b, vec![slot_mut])],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let rec_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: parent_ref,
                block_number: blk,
                block_hash: bh,
                accounts: vec![(eoa_a, Some(new_eoa))],
                storage: vec![(contract_b, vec![slot_mut])],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(
            rec.state_root, rec_ref.state_root,
            "blk {blk}: M33 exact D=4 hit filter / single RAM map root mismatch"
        );
        total_partial_hits += rec.session_telemetry.b_partial_hits;
        if blk == 2 || blk == 4 {
            db.checkpoint_through(bh).unwrap();
            assert_eq!(db.verify_inline_merkle_v2().unwrap(), rec.state_root);
        }
    }
    assert!(
        total_partial_hits >= 1,
        "expected >= 1 partial D=4 hit across 4 blocks while contract_b invalidated precombined_l3"
    );

    let scrub = db.scrub_all_pages().expect("m33 scrub_all_pages");
    assert_eq!(scrub.state_root, db.head_block().state_root);
    assert_v6_anchor_invariants(&db, "m33 final");
    db.shutdown().unwrap();
    drop(db);
    db_ref.shutdown().unwrap();
    drop(db_ref);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone34_coloc_single_leaf_fusion_early_coloc_pipeline_and_d2_fanout() {
    let dir = std::env::temp_dir().join(format!("ethrexdb-m34-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_v6 = dir.join("m34_v6.dat");
    let p_ref = dir.join("m34_ref.dat");

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .pin_upper_branches(true)
        .auto_checkpoint(false)
        .async_checkpoint(false)
        .storage_row_cache_bytes(0);

    // Build a deep mega-contract whose `D = 1` nibble `0x0` is deeply split at `D = 2` (with
    // co-located leaf-splits across all 16 `D = 2` sub-nibbles `0x00..=0x0f`, each holding 24
    // slots -> guarantees `CoLocatedSplitBranchAt` at `D = 2`, testing BOTH single-leaf fused
    // co-located reads AND `SplitChildD2` fan-out when >= 32 slots in nibble `0x0` mutate!).
    let mega = test_acct("m34-mega-contract");
    let make_slot = |nib0: u8, nib1: u8, nib2: u8, idx: u64| -> SlotHash {
        let mut h = keccak256(&idx.to_be_bytes()).0;
        h[0] = ((nib0 & 0x0f) << 4) | (nib1 & 0x0f);
        h[1] = ((nib2 & 0x0f) << 4) | (h[1] & 0x0f);
        SlotHash(H256(h))
    };

    let mut mega_slots: Vec<(SlotHash, U256)> = Vec::new();
    let mut tracked_slots: Vec<SlotHash> = Vec::new();
    for n1 in 0..16u8 {
        for n2 in 0..4u8 {
            for k in 0..6u64 {
                let s = make_slot(0x0, n1, n2, (n1 as u64) * 1000 + (n2 as u64) * 100 + k);
                if k == 0 {
                    tracked_slots.push(s);
                }
                mega_slots.push((s, U256::from_u64(10 + k)));
            }
        }
    }
    // Also populate nibbles `1..=3` so `D = 0` is `SplitBranch16` in `merkle_root`.
    for n0 in 1..=3u8 {
        for k in 0..32u64 {
            let s = make_slot(n0, (k & 0x0f) as u8, 0, 100_000 + (n0 as u64) * 100 + k);
            mega_slots.push((s, U256::from_u64(500 + k)));
        }
    }
    mega_slots.sort_by_key(|(s, _)| *s);
    mega_slots.dedup_by_key(|(s, _)| *s);

    // Also create a dense `D = 4` co-located state bucket (`0x3b_0_0..`) to exercise
    // `load_colocated_state_leaf_bundle` with both disk-only and overlay-dirty runs!
    let make_state_acct = |n4: u8, idx: u16| -> AccountHash {
        let mut h = keccak256(&idx.to_be_bytes()).0;
        h[0] = 0x3b;
        h[1] = 0x00;
        h[2] = ((n4 & 0x0f) << 4) | (h[2] & 0x0f);
        AccountHash(H256(h))
    };
    type BulkRow = (AccountHash, AccountState, Vec<(SlotHash, U256)>);
    let mut bulk: Vec<BulkRow> = vec![(
        mega,
        AccountState {
            nonce: 1,
            balance: U256::from_u64(999_999),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: H256([0x44u8; 32]),
        },
        mega_slots,
    )];
    let mut state_accts = Vec::new();
    for n4 in 0..8u8 {
        for k in 0..6u16 {
            let a = make_state_acct(n4, (n4 as u16) * 100 + k);
            if k == 0 {
                state_accts.push(a);
            }
            bulk.push((
                a,
                AccountState {
                    nonce: 1,
                    balance: U256::from_u64(100 + k as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
                Vec::new(),
            ));
        }
    }
    bulk.sort_by_key(|(a, _, _)| *a);

    let s1: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::create_new(&p_v6).unwrap());
    let (db, _, r0) = Database::bulk_load_v6_streaming(
        s1,
        cfg,
        0,
        keccak256(b"m34-genesis"),
        BulkConfig::default(),
        bulk.clone().into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    db.shutdown().unwrap();
    drop(db);

    let s_ref: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::create_new(&p_ref).unwrap());
    let (db_ref, _, r0_ref) = Database::bulk_load_v6_streaming(
        s_ref,
        cfg,
        0,
        keccak256(b"m34-genesis"),
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(r0, r0_ref);

    // Cold reopen so `S3FifoPageCache` & `V2DeepAnchorCache` start empty.
    let s2: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::open(&p_v6).unwrap());
    let db = Database::open(s2, cfg).unwrap();

    // Commit 5 blocks (covering cold disk, multi-block uncheckpointed overlays, deletes,
    // inserts, and checkpoints!) mutating 48 slots in `mega` nibble `0x0` (triggering `D = 2`
    // fan-out + single-leaf co-located storage fusion + concurrent `early_coloc`) plus 6 dense
    // state accounts (triggering single-leaf co-located state fusion!).
    for blk in 1..=5u64 {
        let parent = db.head_block();
        let parent_ref = db_ref.head_block();
        let bh = keccak256(format!("m34-blk-{blk}").as_bytes());
        let mut sess = db.begin_v2_block_session(parent, blk, bh).unwrap();

        let mut slot_muts: Vec<(SlotHash, Option<U256>)> = Vec::new();
        for (idx, &sh) in tracked_slots.iter().take(48).enumerate() {
            let val = if (idx as u64 + blk).is_multiple_of(7) {
                None // delete
            } else {
                Some(U256::from_u64(blk * 10_000 + idx as u64 + 1))
            };
            slot_muts.push((sh, val));
        }
        // Also insert 8 brand-new slots into nibble `0x0` (testing insert + split transitions!).
        for k in 0..8u64 {
            slot_muts.push((
                make_slot(0x0, (k * 2) as u8, 0xf, 900_000 + blk * 100 + k),
                Some(U256::from_u64(blk * 1_000_000 + k + 1)),
            ));
        }

        let acct_muts: Vec<(AccountHash, Option<AccountState>)> = state_accts
            .iter()
            .take(6)
            .enumerate()
            .map(|(i, &a)| {
                (
                    a,
                    Some(AccountState {
                        nonce: 1 + blk,
                        balance: U256::from_u64(50_000 + blk * 100 + i as u64),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )
            })
            .collect();

        // Warm only a subset via `V2PrefetchActor` so `v4_wave` has BOTH RAM-cached `early_coloc`
        // keys AND cold `unified_keys` (exercising M34 #2 concurrent `early_coloc` + `v4_wave`!).
        let warm_slots: Vec<(AccountHash, SlotHash)> =
            slot_muts.iter().take(8).map(|&(s, _)| (mega, s)).collect();
        sess.prefetch_touched_with_slots(&[mega], &warm_slots);

        let rec = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bh,
                accounts: acct_muts.clone(),
                storage: vec![(mega, slot_muts.clone())],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let rec_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: parent_ref,
                block_number: blk,
                block_hash: bh,
                accounts: acct_muts,
                storage: vec![(mega, slot_muts)],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(
            rec.state_root, rec_ref.state_root,
            "blk {blk}: M34 coloc single-leaf fusion / early_coloc / D=2 fanout root mismatch"
        );
        if blk == 3 || blk == 5 {
            db.checkpoint_through(bh).unwrap();
            assert_eq!(db.verify_inline_merkle_v2().unwrap(), rec.state_root);
        }
    }

    let scrub = db.scrub_all_pages().expect("m34 scrub_all_pages");
    assert_eq!(scrub.state_root, db.head_block().state_root);
    assert_v6_anchor_invariants(&db, "m34 final");
    db.shutdown().unwrap();
    drop(db);
    db_ref.shutdown().unwrap();
    drop(db_ref);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Milestone 35: Verifies:
/// 1. O(1) `HotContractPinTable` lower-bound eviction parity (filling `max_pinned` and proving
///    hot newcomers still evict cold pinned contracts once `count >= 2 * victim_touches`, plus
///    cold SIEVE flood survival).
/// 2. Format v6 `CoLocated` `D = 0` small-contract (`<= 2` slots) single-descent fusion
///    (`root_anchor_known = false`) + `coloc_covered_no_straddle` `stor_ranges` skip across
///    multi-block mutations, deletes, wipes, checkpoints, and cold reopen against a v4 oracle!
#[test]
fn milestone35_o1_pin_table_coloc_skip_d0_fusion_and_state_first_drain() {
    use ethrexdb::merkle_v2::{SubtreeSummary, V2DeepAnchorCache};

    // 1. O(1) HotContractPinTable lower-bound eviction correctness on small (`max_pinned = 16`)
    //    cache: fill all 16 pinned slots at 4 touches each, verify a 5-touch newcomer does NOT
    //    evict (fast-path O(1) skip), then verify an 8-touch newcomer DOES evict cleanly!
    let deep = V2DeepAnchorCache::new_for_cache_bytes_with_pin_cap(4 * 1024 * 1024, 2_048)
        .expect("deep anchor cache");
    let p0 = NibblePath::empty();
    let dummy_sum = SubtreeSummary::SingleLeaf {
        key: ethrexdb::CompactPath::from_account(test_acct("m35-leaf")),
        value_rlp: ethrexdb::merkle_v2::SmallRlp::from_slice(&[0x81, 0x42]),
    };
    let initial_pinned: Vec<AccountHash> = (0..16)
        .map(|i| test_acct(&format!("m35-pin-{i}")))
        .collect();
    for &acct in &initial_pinned {
        for _ in 0..4 {
            deep.insert_storage(acct, p0, 1, dummy_sum.clone());
        }
    }
    assert_eq!(deep.stats().pinned_contracts, 16);

    let lukewarm = test_acct("m35-lukewarm");
    for _ in 0..5 {
        deep.insert_storage(lukewarm, p0, 1, dummy_sum.clone());
    }
    assert_eq!(deep.stats().pinned_contracts, 16);
    // All 16 initial pinned contracts remain pinned (lukewarm < 2 * 4 = 8).
    let hits_before = deep.stats().pinned_contract_hits;
    for &acct in &initial_pinned {
        assert!(deep.get_storage(acct, p0).is_some());
    }
    assert_eq!(
        deep.stats().pinned_contract_hits - hits_before,
        16,
        "all 16 initial contracts must stay pinned while newcomer has < 2*victim touches"
    );

    // Now push a hot newcomer to 8 touches (>= 2 * 4) -> MUST evict one cold pinned contract and
    // serve directly from `pinned_shards`!
    let superhot = test_acct("m35-superhot");
    for _ in 0..8 {
        deep.insert_storage(superhot, p0, 1, dummy_sum.clone());
    }
    let hits_before_hot = deep.stats().pinned_contract_hits;
    assert!(deep.get_storage(superhot, p0).is_some());
    assert_eq!(
        deep.stats().pinned_contract_hits - hits_before_hot,
        1,
        "8-touch hot newcomer must evict 4-touch victim under O(1) min_pinned_touches guard"
    );

    // 2. End-to-end Format v6 `CoLocated` D=0 small-contract (1-2 slot) fusion +
    //    `coloc_covered_no_straddle` + state-first `promote_speculative_queue_for` parity vs v4!
    let dir = std::env::temp_dir().join(format!("ethrexdb-m35-v6-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_v6 = dir.join("m35_v6.dat");
    let p_v4 = dir.join("m35_v4.dat");
    let cfg = Config::default()
        .cache_bytes(4 * 1024 * 1024)
        .auto_checkpoint(false);

    // Build 12 `CoLocated` D=0 contracts (each with 24 slots -> split at D=0, all children
    // unsplit -> `StorageAnchorLoc::CoLocated`!) + 1 deep `MerkleTree` mega-contract (`D=1`
    // co-located leaves) + 32 EOAs.
    let coloc_contracts: Vec<AccountHash> = (0..12)
        .map(|i| test_acct(&format!("m35-coloc-d0-{i}")))
        .collect();
    let mega = test_acct("m35-mega");
    let eoas: Vec<AccountHash> = (0..32)
        .map(|i| test_acct(&format!("m35-eoa-{i}")))
        .collect();

    let mut bulk_accounts: Vec<BulkFlatAccount> = Vec::new();
    let mut coloc_slots: Vec<Vec<SlotHash>> = Vec::new();
    for (ci, &c) in coloc_contracts.iter().enumerate() {
        let mut slots = Vec::new();
        let mut tracked = Vec::new();
        for s in 0..24u64 {
            let mut h = keccak256(format!("m35-c{ci}-s{s}").as_bytes()).0;
            // Spread across all 16 top nibbles (1-2 slots per nibble -> stays CoLocated at D=0!).
            h[0] = ((s % 16) as u8) << 4 | ((s / 16) as u8);
            let sh = SlotHash(H256(h));
            slots.push((sh, U256::from_u64(100 + s)));
            tracked.push(sh);
        }
        coloc_slots.push(tracked);
        bulk_accounts.push((
            c,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(1000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: keccak256(b"coloc-d0"),
            },
            slots,
        ));
    }
    let mut mega_slots = Vec::new();
    let mut mega_tracked = Vec::new();
    for p0_n in 0..4u8 {
        for p1_n in 0..16u8 {
            for k in 0..2u64 {
                let mut h = keccak256(format!("m35-mega-{p0_n}-{p1_n}-{k}").as_bytes()).0;
                h[0] = (p0_n << 4) | p1_n;
                let sh = SlotHash(H256(h));
                mega_slots.push((sh, U256::from_u64(5000 + k)));
                if k == 0 {
                    mega_tracked.push(sh);
                }
            }
        }
    }
    bulk_accounts.push((
        mega,
        AccountState {
            nonce: 2,
            balance: U256::from_u64(9999),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: keccak256(b"mega"),
        },
        mega_slots,
    ));
    for &eoa in &eoas {
        bulk_accounts.push((
            eoa,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(777),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            Vec::new(),
        ));
    }
    bulk_accounts.sort_by_key(|(a, _, _)| *a);
    for (_, _, slots) in &mut bulk_accounts {
        slots.sort_by_key(|(s, _)| *s);
    }

    let s_v6: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::create_new(&p_v6).unwrap());
    let (db, _, r_v6) = Database::bulk_load_v6_streaming(
        s_v6,
        cfg,
        0,
        keccak256(b"m35-genesis"),
        BulkConfig::default(),
        bulk_accounts.clone().into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    let s_v4: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::create_new(&p_v4).unwrap());
    let (db_ref, _, r_v4) = Database::bulk_load_v4_streaming(
        s_v4,
        cfg,
        0,
        keccak256(b"m35-genesis"),
        BulkConfig::default(),
        bulk_accounts.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(r_v6, r_v4);
    assert_eq!(db.head_block().state_root, db_ref.head_block().state_root);

    // Commit 5 blocks mutating 1-2 slots on `CoLocated` D=0 contracts (triggering
    // `root_anchor_known = false` single-descent fusion!), 12 slots on `mega` (triggering
    // `coloc_covered_no_straddle`), plus EOA account updates & a storage wipe on blk 4.
    for blk in 1..=5u64 {
        let parent = db.head_block();
        let parent_ref = db_ref.head_block();
        let bh = keccak256(format!("m35-blk-{blk}").as_bytes());
        let mut sess = db.begin_v2_block_session(parent, blk, bh).unwrap();

        let mut storage_updates = Vec::new();
        for (ci, &c) in coloc_contracts.iter().enumerate() {
            let mut muts = vec![(
                coloc_slots[ci][(blk as usize + ci) % 24],
                if (blk + ci as u64).is_multiple_of(5) {
                    None
                } else {
                    Some(U256::from_u64(blk * 10_000 + ci as u64 + 1))
                },
            )];
            if ci % 2 == 0 {
                muts.push((
                    coloc_slots[ci][(blk as usize + ci + 7) % 24],
                    Some(U256::from_u64(blk * 20_000 + ci as u64 + 2)),
                ));
            }
            storage_updates.push((c, muts));
        }
        let mega_muts: Vec<(SlotHash, Option<U256>)> = mega_tracked
            .iter()
            .take(12)
            .enumerate()
            .map(|(i, &sh)| (sh, Some(U256::from_u64(blk * 30_000 + i as u64 + 1))))
            .collect();
        storage_updates.push((mega, mega_muts));

        let acct_updates: Vec<(AccountHash, Option<AccountState>)> = eoas
            .iter()
            .take(16)
            .enumerate()
            .map(|(i, &a)| {
                (
                    a,
                    Some(AccountState {
                        nonce: 1 + blk,
                        balance: U256::from_u64(10_000 + blk * 50 + i as u64),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )
            })
            .collect();
        sess.submit_account_deltas(&acct_updates[..8]);
        let wiped = if blk == 4 {
            vec![coloc_contracts[11]]
        } else {
            Vec::new()
        };

        let rec = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bh,
                accounts: acct_updates.clone(),
                storage: storage_updates.clone(),
                wiped_storages: wiped.clone(),
            })
            .unwrap();
        let rec_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: parent_ref,
                block_number: blk,
                block_hash: bh,
                accounts: acct_updates,
                storage: storage_updates,
                wiped_storages: wiped,
            })
            .unwrap();
        assert_eq!(
            rec.state_root, rec_ref.state_root,
            "blk {blk}: M35 root mismatch vs Format v4 oracle"
        );
        if blk == 2 || blk == 5 {
            db.checkpoint_through(bh).unwrap();
            assert_eq!(db.verify_inline_merkle_v2().unwrap(), rec.state_root);
        }
    }

    let final_root = db.head_block().state_root;
    let scrub = db.scrub_all_pages().expect("m35 scrub_all_pages");
    assert_eq!(scrub.state_root, final_root);
    assert_v6_anchor_invariants(&db, "m35 final");
    db.shutdown().unwrap();
    drop(db);
    db_ref.shutdown().unwrap();
    drop(db_ref);

    // Cold reopen verification!
    let s_reopen: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::open(&p_v6).unwrap());
    let db_reopen = Database::open(s_reopen, cfg).unwrap();
    assert_eq!(db_reopen.head_block().state_root, final_root);
    assert_eq!(db_reopen.verify_inline_merkle_v2().unwrap(), final_root);
    db_reopen.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Milestone 37: Verifies:
/// 1. `V2DeepAnchorCache` `pinned_tier_full` / `deep_pinned_tier_full` concurrent 8-thread
///    `get_storage()` coherence + checkpoint wipe resetting tier-full flags cleanly so new
///    contracts re-promote deterministically.
/// 2. LPT-sorted `V2WorkerPool::map_batch_steal` + lowered `SplitChildD2` threshold (`>= 8` dirty
///    slots across `>= 2` `D=2` sub-nibbles) + `D >= 4`-only `state_anchors_decoded` gating across
///    multi-block Format v6 commits vs Format v4 Yellow Paper oracle!
#[test]
fn milestone37_steal_lpt_d2_threshold8_and_tier_full_pin_cache() {
    use ethrexdb::merkle_v2::{SubtreeSummary, V2DeepAnchorCache};
    use std::collections::HashSet;

    // 1. Concurrent `get_storage()` with full `pinned` & `deep_pinned` tiers + wipe reset!
    let deep = Arc::new(
        V2DeepAnchorCache::new_for_cache_bytes(4 * 1024 * 1024).expect("deep anchor cache"),
    );
    let p0 = NibblePath::empty();
    let p3 = NibblePath::from_nibbles(&[1, 2, 3]).unwrap();
    let dummy_sum = SubtreeSummary::SingleLeaf {
        key: ethrexdb::CompactPath::from_account(test_acct("m37-leaf")),
        value_rlp: ethrexdb::merkle_v2::SmallRlp::from_slice(&[0x81, 0x77]),
    };
    let accts: Vec<AccountHash> = (0..20)
        .map(|i| test_acct(&format!("m37-acct-{i}")))
        .collect();
    // Fill all 16 pinned + 4 deep_pinned slots.
    for (i, &a) in accts.iter().take(16).enumerate() {
        let touches = if i < 4 { 10 } else { 4 };
        for _ in 0..touches {
            deep.insert_storage(a, p0, 1, dummy_sum.clone());
            deep.insert_storage(a, p3, 1, dummy_sum.clone());
        }
    }
    // Insert unpinned contracts 16..20 into SIEVE and hammer `get_storage` from 8 threads.
    for &a in &accts[16..] {
        deep.insert_storage(a, p0, 1, dummy_sum.clone());
        deep.insert_storage(a, p3, 1, dummy_sum.clone());
    }
    std::thread::scope(|s| {
        for tid in 0..8usize {
            let d = Arc::clone(&deep);
            let accts_ref = &accts;
            let expected = &dummy_sum;
            s.spawn(move || {
                for r in 0..64usize {
                    let a = accts_ref[(tid + r) % accts_ref.len()];
                    assert_eq!(d.get_storage(a, p0).unwrap().1, *expected);
                    assert_eq!(d.get_storage(a, p3).unwrap().1, *expected);
                }
            });
        }
    });
    // Wipe 2 deep-pinned contracts at checkpoint -> tier-full flags MUST clear so pre-seeded
    // SIEVE newcomers re-promote deterministically via `get_storage()` alone (catching stale flags!).
    let mut wiped = HashSet::new();
    wiped.insert(accts[0]);
    wiped.insert(accts[1]);
    let deep_next = deep.clone_with_checkpoint_updates(&[], &[], &wiped, &[]);
    assert_eq!(deep_next.stats().pinned_contracts, 14);
    for &a in &accts[16..18] {
        for _ in 0..10 {
            assert_eq!(deep_next.get_storage(a, p0).unwrap().1, dummy_sum);
            assert_eq!(deep_next.get_storage(a, p3).unwrap().1, dummy_sum);
        }
    }
    assert_eq!(deep_next.stats().pinned_contracts, 16);
    let hits_before = deep_next.stats().pinned_contract_hits;
    assert_eq!(deep_next.get_storage(accts[16], p3).unwrap().1, dummy_sum);
    assert_eq!(
        deep_next.stats().pinned_contract_hits - hits_before,
        1,
        "newcomer must promote to D=3 deep_pinned via get_storage after checkpoint wipe clears tier_full"
    );

    // 2. End-to-end Format v6 `map_batch_steal` + `SplitChildD2` (`8..15` dirty slots per `D=1`
    //    nibble!) + `D >= 4` `state_anchors_decoded` parity vs Format v4 Yellow Paper oracle!
    let dir = std::env::temp_dir().join(format!("ethrexdb-m37-v6-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_v6 = dir.join("m37_v6.dat");
    let p_v4 = dir.join("m37_v4.dat");
    let cfg = Config::default()
        .cache_bytes(4 * 1024 * 1024)
        .auto_checkpoint(false);

    let mega = test_acct("m37-mega");
    let mut init_slots = Vec::new();
    // Seed `D=1=0x0` with 12 slots in EACH `D=2` sub-nibble (`0x00..0x0F`, 192 slots) plus slots
    // across `D=1=0x1..0xF` so `D=1=0x0` is a real non-colocated `SplitBranch16` in `merkle_root`
    // (exceeding `ADAPTIVE_STORAGE_SPLIT_THRESHOLD` inside `D=2` -> exercises `SplitChildD2`!).
    for sub in 0..16u8 {
        for k in 0..12u64 {
            let mut raw = keccak256(format!("m37-d2-{sub}-{k}").as_bytes()).0;
            raw[0] = sub; // D=1=0, D=2=sub
            init_slots.push((SlotHash(H256(raw)), U256::from_u64(100 + k)));
        }
    }
    for d1 in 1..16u8 {
        for k in 0..24u64 {
            let mut raw = keccak256(format!("m37-other-{d1}-{k}").as_bytes()).0;
            raw[0] = (d1 << 4) | ((k % 16) as u8);
            init_slots.push((SlotHash(H256(raw)), U256::from_u64(500 + k)));
        }
    }
    init_slots.sort_by_key(|(s, _)| *s);

    // Pack 40 EOAs into a SINGLE `D=3` bucket (`0xAA_A*`) so `D=3` splits into `D=4` state
    // anchors (exercising `overlay_state_anchors_decoded` `D >= 4` gating + `state_deep_seeds`!).
    let mut dense_eoas: Vec<AccountHash> = Vec::with_capacity(40);
    for i in 0..40u64 {
        let mut raw = keccak256(format!("m37-dense-eoa-{i}").as_bytes()).0;
        raw[0] = 0xAA;
        raw[1] = 0xA0 | ((i % 16) as u8);
        dense_eoas.push(AccountHash(H256(raw)));
    }

    let mut bulk_accounts: Vec<BulkFlatAccount> = Vec::new();
    bulk_accounts.push((
        mega,
        AccountState {
            nonce: 1,
            balance: U256::from_u64(99_999),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: keccak256(b"m37-mega"),
        },
        init_slots,
    ));
    for (i, &eoa) in dense_eoas.iter().enumerate() {
        bulk_accounts.push((
            eoa,
            AccountState {
                nonce: (i + 1) as u64,
                balance: U256::from_u64(((i + 1) as u64) * 100),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            Vec::new(),
        ));
    }
    bulk_accounts.sort_by_key(|(a, _, _)| *a);

    let s_v6: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::create_new(&p_v6).unwrap());
    let (db, _, r_v6) = Database::bulk_load_v6_streaming(
        s_v6,
        cfg,
        0,
        keccak256(b"m37-genesis"),
        BulkConfig::default(),
        bulk_accounts.clone().into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    let s_v4: Arc<dyn PageStore> = Arc::new(ethrexdb::PosixFileStore::create_new(&p_v4).unwrap());
    let (db_ref, _, r_v4) = Database::bulk_load_v4_streaming(
        s_v4,
        cfg,
        0,
        keccak256(b"m37-genesis"),
        BulkConfig::default(),
        bulk_accounts.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(r_v6, r_v4);
    assert_eq!(db.head_block().state_root, db_ref.head_block().state_root);

    // Mutate 10 slots inside `D=1=0x0` (triggering M37 `SplitChildD2` `8..15`-slot fan-out) PLUS
    // 45 slots across `D=1=0x1..0xF` (55 total >= 48 parallel `v4_prep` gate!) AND 16 dense EOAs
    // inside the split `D=3` bucket (`0xAAA*` -> `D=4` `state_anchors_decoded`) across 6 blocks!
    for blk in 1..=6u64 {
        let parent = db.head_block();
        let parent_ref = db_ref.head_block();
        let bh = keccak256(format!("m37-blk-{blk}").as_bytes());
        let mut stor_muts = Vec::new();
        for sub_nib in 0..10u8 {
            let mut raw = keccak256(format!("m37-mut-{blk}-{sub_nib}").as_bytes()).0;
            raw[0] = sub_nib; // D=1=0, D=2=sub_nib
            let val = if blk % 3 == 0 && sub_nib % 4 == 0 {
                None
            } else {
                Some(U256::from_u64(blk * 1_000 + sub_nib as u64))
            };
            stor_muts.push((SlotHash(H256(raw)), val));
        }
        for d1 in 1..16u8 {
            for k in 0..3u64 {
                let mut raw = keccak256(format!("m37-extra-{blk}-{d1}-{k}").as_bytes()).0;
                raw[0] = (d1 << 4) | (((blk + k) % 16) as u8);
                stor_muts.push((
                    SlotHash(H256(raw)),
                    Some(U256::from_u64(blk * 50 + (d1 as u64) * 7 + k)),
                ));
            }
        }
        let storage_updates = vec![(mega, stor_muts)];
        let acct_muts: Vec<(AccountHash, Option<AccountState>)> = (0..16usize)
            .map(|i| {
                (
                    dense_eoas[(i + blk as usize * 3) % dense_eoas.len()],
                    Some(AccountState {
                        nonce: blk + i as u64,
                        balance: U256::from_u64(blk * 10_000 + i as u64),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )
            })
            .collect();

        let mut sess = db.begin_v2_block_session(parent, blk, bh).unwrap();
        sess.submit_account_deltas(&acct_muts[..6]);
        let rec = sess
            .finish(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bh,
                accounts: acct_muts.clone(),
                storage: storage_updates.clone(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let rec_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: parent_ref,
                block_number: blk,
                block_hash: bh,
                accounts: acct_muts,
                storage: storage_updates,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(
            rec.state_root, rec_ref.state_root,
            "blk {blk}: M37 root mismatch vs Format v4 oracle"
        );
        if blk == 3 || blk == 6 {
            db.checkpoint_through(bh).unwrap();
            assert_eq!(db.verify_inline_merkle_v2().unwrap(), rec.state_root);
        }
    }

    let final_root = db.head_block().state_root;
    assert_eq!(db.scrub_all_pages().unwrap().state_root, final_root);
    assert_v6_anchor_invariants(&db, "m37 final");
    db.shutdown().unwrap();
    drop(db);
    db_ref.shutdown().unwrap();
    drop(db_ref);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone39_early_wave_eoa_parallel_stor_deep_seeds_and_layered_root() {
    use ethrexdb::merkle_v2::{V2StateAnchorCache, compute_root_from_sorted_accounts};
    use std::collections::HashMap;

    // 1. Direct unit check of flattened `[Option<&SubtreeSummary>; 4096]` in
    //    `V2StateAnchorCache::compute_root_with_layered_overrides` (base_overrides + overlapping
    //    delta_updates including explicit `SubtreeSummary::Empty` override!).
    let mut base_l3 = vec![SubtreeSummary::Empty; 4096];
    let mut expected_accts: Vec<(NibblePath, AccountState)> = Vec::new();
    let make_acct = |tag: &str, nib0: u8, nib1: u8, nib2: u8, bal: u64| -> (NibblePath, AccountState) {
        let mut raw = keccak256(tag.as_bytes()).0;
        raw[0] = (nib0 << 4) | nib1;
        raw[1] = (nib2 << 4) | (raw[1] & 0x0F);
        let p = NibblePath::from_account(AccountHash(H256(raw)));
        let st = AccountState {
            nonce: bal,
            balance: U256::from_u64(bal * 1000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        (p, st)
    };
    let (p_keep, s_keep) = make_acct("m39-keep", 0x1, 0x2, 0x3, 1);
    let (p_base, s_base) = make_acct("m39-base", 0x4, 0x5, 0x6, 2);
    let (p_over_old, s_over_old) = make_acct("m39-over-old", 0x7, 0x8, 0x9, 3);
    let (p_over_new, s_over_new) = make_acct("m39-over-new", 0x7, 0x8, 0x9, 4);
    let (p_del, s_del) = make_acct("m39-del", 0xA, 0xB, 0xC, 5);
    let single = |p: NibblePath, st: AccountState| SubtreeSummary::SingleLeaf {
        key: ethrexdb::CompactPath::from_mpt_path(p),
        value_rlp: ethrexdb::merkle_v2::SmallRlp::from_vec(st.encode_rlp()),
    };
    base_l3[0x123] = single(p_keep, s_keep);
    base_l3[0xABC] = single(p_del, s_del);
    let cache = V2StateAnchorCache::from_level3(ethrexdb::PageRef::new(0, 0), base_l3);

    let mut base_overrides: HashMap<usize, SubtreeSummary, ethrexdb::cache::FastBuildHasher> =
        HashMap::with_hasher(ethrexdb::cache::FastBuildHasher);
    base_overrides.insert(0x456, single(p_base, s_base));
    base_overrides.insert(0x789, single(p_over_old, s_over_old));

    let delta_updates = vec![
        (0x789usize, single(p_over_new, s_over_new)),
        (0xABCusize, SubtreeSummary::Empty),
    ];
    let layered_root = cache.compute_root_with_layered_overrides(&base_overrides, &delta_updates);
    expected_accts.push((p_keep, s_keep));
    expected_accts.push((p_base, s_base));
    expected_accts.push((p_over_new, s_over_new));
    expected_accts.sort_unstable_by_key(|(p, _)| *p);
    assert_eq!(
        layered_root,
        compute_root_from_sorted_accounts(&expected_accts),
        "compute_root_with_layered_overrides mismatch with delta overriding base & Empty deletion"
    );

    // 2. End-to-end Format v6 test exercising:
    //    - EarlyWaveEoaJoinGuard overlapping RAM-ready independent EOA buckets with `v4_wave`,
    //    - 3-way disjointness across `storage_work_b3`, `v4_state_wait_b3`, and `wave_eoa_b3_done`,
    //    - `>= 128` parallel `stor_deep_seeds` on a mega-contract with D=2 splits,
    //    - BOTH mixed storage+EOA blocks AND EOA-only blocks (`has_wave_eoa_done` branch)
    //    matching Format v4 Yellow Paper oracle bit-for-bit!
    let dir = std::env::temp_dir().join(format!("ethrexdb-m39-v6-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_v6 = dir.join("m39_v6.dat");
    let p_v4 = dir.join("m39_v4.dat");
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .auto_checkpoint(false);

    let mega = {
        let mut raw = keccak256(b"m39-mega-contract").0;
        raw[0] = 0x10;
        raw[1] = 0x10 | (raw[1] & 0x0F); // D=3 bucket 0x101
        AccountHash(H256(raw))
    };
    // Seed 1,600 slots across all 16 D=1 nibbles x 16 D=2 sub-nibbles so D=1..2 split deeply!
    let mut init_slots = Vec::with_capacity(1600);
    for d1 in 0..16u8 {
        for d2 in 0..16u8 {
            for k in 0..6u64 {
                let mut raw = keccak256(format!("m39-s-{d1}-{d2}-{k}").as_bytes()).0;
                raw[0] = (d1 << 4) | d2;
                init_slots.push((SlotHash(H256(raw)), U256::from_u64(1000 + k)));
            }
        }
    }
    init_slots.sort_by_key(|(s, _)| *s);

    // Independent EOAs across 64 distinct D=3 buckets (`0x200..0x23F` -> eligible for `wave_eoa`!)
    // + EOAs sharing `mega`'s D=3 bucket `0x101` (`storage_work_b3` -> must wait for late pass!)
    // + 48 dense EOAs in split D=3 bucket `0x300` (`v4_state_wait_b3` when D=4 misses RAM!)
    let mut indep_eoas = Vec::with_capacity(64);
    for i in 0..64u16 {
        let b = 0x200u16 + i;
        let mut raw = keccak256(format!("m39-indep-{i}").as_bytes()).0;
        raw[0] = (b >> 4) as u8;
        raw[1] = (((b & 0xF) as u8) << 4) | (raw[1] & 0x0F);
        indep_eoas.push(AccountHash(H256(raw)));
    }
    let mut shared_b3_eoas = Vec::with_capacity(4);
    for i in 0..4u8 {
        let mut raw = keccak256(format!("m39-shared-{i}").as_bytes()).0;
        raw[0] = 0x10;
        raw[1] = 0x10 | ((i + 1) & 0x0F); // same D=3 bucket 0x101 as `mega`
        shared_b3_eoas.push(AccountHash(H256(raw)));
    }
    let mut dense_wait_eoas = Vec::with_capacity(48);
    for i in 0..48u8 {
        let mut raw = keccak256(format!("m39-dense-{i}").as_bytes()).0;
        raw[0] = 0x30;
        raw[1] = i % 16; // D=3 bucket 0x300, spread across all 16 D=4 nibbles
        dense_wait_eoas.push(AccountHash(H256(raw)));
    }

    let mut bulk: Vec<BulkFlatAccount> = Vec::new();
    bulk.push((
        mega,
        AccountState {
            nonce: 1,
            balance: U256::from_u64(50_000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: keccak256(b"m39-code"),
        },
        init_slots,
    ));
    for (idx, &a) in indep_eoas
        .iter()
        .chain(shared_b3_eoas.iter())
        .chain(dense_wait_eoas.iter())
        .enumerate()
    {
        bulk.push((
            a,
            AccountState {
                nonce: (idx + 1) as u64,
                balance: U256::from_u64(((idx + 1) as u64) * 77),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            Vec::new(),
        ));
    }
    bulk.sort_by_key(|(a, _, _)| *a);

    let (db, _, r6) = Database::bulk_load_v6_streaming(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_v6).unwrap()),
        cfg,
        0,
        keccak256(b"m39-genesis"),
        BulkConfig::default(),
        bulk.clone().into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    let (db_ref, _, r4) = Database::bulk_load_v4_streaming(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_v4).unwrap()),
        cfg,
        0,
        keccak256(b"m39-genesis"),
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(r6, r4);

    // Block 1..=4: Mix heavy `>= 160` storage mutations (triggering `stor_deep_seeds.len() >= 128`
    // parallel `map_batch` + `unified_keys.len() >= 8` + `wave_eoa` overlap) with an EOA-only
    // block (`blk == 3`: empty `storage_work` + `v4_state_wait_b3` via `dense_wait_eoas` ->
    // exercises `has_wave_eoa_done` complement path!).
    for blk in 1..=4u64 {
        let p = db.head_block();
        let pr = db_ref.head_block();
        let bh = keccak256(format!("m39-blk-{blk}").as_bytes());
        let storage_updates = if blk == 3 {
            Vec::new()
        } else {
            let mut sm = Vec::with_capacity(160);
            for d1 in 0..16u8 {
                for d2 in 0..10u8 {
                    let mut raw = keccak256(format!("m39-mut-{blk}-{d1}-{d2}").as_bytes()).0;
                    raw[0] = (d1 << 4) | d2;
                    let val = if blk == 2 && d2 == 0 {
                        None
                    } else {
                        Some(U256::from_u64(blk * 10_000 + (d1 as u64) * 32 + d2 as u64))
                    };
                    sm.push((SlotHash(H256(raw)), val));
                }
            }
            vec![(mega, sm)]
        };

        let mut accts = Vec::new();
        for (i, &a) in indep_eoas.iter().enumerate() {
            accts.push((
                a,
                Some(AccountState {
                    nonce: blk * 10 + i as u64,
                    balance: U256::from_u64(blk * 1000 + i as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }
        for (i, &a) in shared_b3_eoas.iter().enumerate() {
            accts.push((
                a,
                Some(AccountState {
                    nonce: blk * 20 + i as u64,
                    balance: U256::from_u64(blk * 2000 + i as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }
        for (i, &a) in dense_wait_eoas.iter().take(16).enumerate() {
            accts.push((
                a,
                Some(AccountState {
                    nonce: blk * 30 + i as u64,
                    balance: U256::from_u64(blk * 3000 + i as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }

        let mut sess = db.begin_v2_block_session(p, blk, bh).unwrap();
        sess.submit_account_deltas(&accts[..12]);
        let rec = sess
            .finish(FlatBlockUpdate {
                parent: p,
                block_number: blk,
                block_hash: bh,
                accounts: accts.clone(),
                storage: storage_updates.clone(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let rec_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: pr,
                block_number: blk,
                block_hash: bh,
                accounts: accts,
                storage: storage_updates,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(
            rec.state_root, rec_ref.state_root,
            "blk {blk}: M39 root mismatch vs Format v4 oracle"
        );
        if blk == 2 || blk == 4 {
            db.checkpoint_through(bh).unwrap();
            assert_eq!(db.verify_inline_merkle_v2().unwrap(), rec.state_root);
        }
    }
    let final_root = db.head_block().state_root;
    assert_eq!(db.scrub_all_pages().unwrap().state_root, final_root);
    assert_v6_anchor_invariants(&db, "m39 final");
    db.shutdown().unwrap();
    drop(db);
    db_ref.shutdown().unwrap();
    drop(db_ref);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone40_l2_overlay_caching_reorg_checkpoint_and_d2_threshold4() {
    // End-to-end Format v6 multi-block uncheckpointed chain + rollback + fork + partial
    // checkpoint + `SplitChildD2` threshold=4 (BOTH multi-D1-nibble AND single-D1-nibble
    // `single_nib_can_d2_split` 5-slot mutations!) vs Format v4 Yellow Paper oracle!
    let dir = std::env::temp_dir().join(format!("ethrexdb-m40-v6-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_v6 = dir.join("m40_v6.dat");
    let p_v4 = dir.join("m40_v4.dat");
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .auto_checkpoint(false);

    let mega = test_acct("m40-mega");
    let mut init_slots = Vec::new();
    for d1 in 0..8u8 {
        for d2 in 0..8u8 {
            for k in 0..5u64 {
                let mut raw = keccak256(format!("m40-s-{d1}-{d2}-{k}").as_bytes()).0;
                raw[0] = (d1 << 4) | d2;
                init_slots.push((SlotHash(H256(raw)), U256::from_u64(100 + k)));
            }
        }
    }
    init_slots.sort_by_key(|(s, _)| *s);
    let eoas: Vec<AccountHash> = (0..32u64)
        .map(|i| test_acct(&format!("m40-eoa-{i}")))
        .collect();
    let mut bulk: Vec<BulkFlatAccount> = Vec::new();
    bulk.push((
        mega,
        AccountState {
            nonce: 1,
            balance: U256::from_u64(10_000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: keccak256(b"m40-code"),
        },
        init_slots,
    ));
    for (i, &a) in eoas.iter().enumerate() {
        bulk.push((
            a,
            AccountState {
                nonce: i as u64 + 1,
                balance: U256::from_u64((i as u64 + 1) * 50),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            Vec::new(),
        ));
    }
    bulk.sort_by_key(|(a, _, _)| *a);

    let (db, _, r6) = Database::bulk_load_v6_streaming(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_v6).unwrap()),
        cfg,
        0,
        keccak256(b"m40-genesis"),
        BulkConfig::default(),
        bulk.clone().into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    let (db_ref, _, r4) = Database::bulk_load_v4_streaming(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_v4).unwrap()),
        cfg,
        0,
        keccak256(b"m40-genesis"),
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(r6, r4);

    let commit_step = |blk: u64, tag: &str| -> H256 {
        let p = db.head_block();
        let pr = db_ref.head_block();
        let bh = keccak256(format!("m40-{tag}-{blk}").as_bytes());
        // Odd blocks touch ONLY 1 D=1 nibble with 5 slots (exercising `single_nib_can_d2_split`
        // threshold=4!); even blocks touch 4 D=1 nibbles with 5 slots each!
        let d1_end = if !blk.is_multiple_of(2) { 1u8 } else { 4u8 };
        let mut sm = Vec::new();
        for d1 in 0..d1_end {
            for d2 in 0..5u8 {
                let mut raw = keccak256(format!("m40-mut-{tag}-{blk}-{d1}-{d2}").as_bytes()).0;
                raw[0] = (d1 << 4) | d2;
                let val = if blk.is_multiple_of(3) && d2 == 0 {
                    None
                } else {
                    Some(U256::from_u64(blk * 1000 + (d1 as u64) * 16 + d2 as u64))
                };
                sm.push((SlotHash(H256(raw)), val));
            }
        }
        let accts: Vec<(AccountHash, Option<AccountState>)> = (0..6usize)
            .map(|k| {
                let idx = ((blk as usize) * 5 + k) % eoas.len();
                let st = if blk == 5 && k == 0 {
                    None
                } else {
                    Some(AccountState {
                        nonce: blk * 10 + k as u64,
                        balance: U256::from_u64(blk * 500 + k as u64),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    })
                };
                (eoas[idx], st)
            })
            .collect();
        let mut sess = db.begin_v2_block_session(p, blk, bh).unwrap();
        sess.submit_account_deltas(&accts[..3]);
        let rec = sess
            .finish(FlatBlockUpdate {
                parent: p,
                block_number: blk,
                block_hash: bh,
                accounts: accts.clone(),
                storage: vec![(mega, sm.clone())],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let rec_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: pr,
                block_number: blk,
                block_hash: bh,
                accounts: accts,
                storage: vec![(mega, sm)],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(rec.state_root, rec_ref.state_root, "m40 {tag}-{blk} root mismatch");
        bh
    };

    // 6 uncheckpointed blocks -> rollback 3 -> fork 4 -> partial checkpoint -> 2 more -> full ckpt!
    let mut hashes = Vec::new();
    for blk in 1..=6u64 {
        hashes.push(commit_step(blk, "a"));
    }
    db.rollback(3).unwrap();
    db_ref.rollback(3).unwrap();
    assert_eq!(db.state_root(), db_ref.state_root());

    let mut fork_hashes = Vec::new();
    for blk in 4..=7u64 {
        fork_hashes.push(commit_step(blk, "b"));
    }
    // Partial checkpoint through blk 5 (leaving overlays 6 & 7 uncheckpointed!).
    db.checkpoint_through(fork_hashes[1]).unwrap();
    assert_eq!(db.state_root(), db_ref.state_root());

    let bh8 = commit_step(8, "b");
    let bh9 = commit_step(9, "b");
    db.checkpoint_through(bh8).unwrap();
    db.checkpoint_through(bh9).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), db.state_root());
    assert_eq!(db.scrub_all_pages().unwrap().state_root, db.state_root());
    assert_v6_anchor_invariants(&db, "m40 final");
    db.shutdown().unwrap();
    drop(db);
    db_ref.shutdown().unwrap();
    drop(db_ref);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone41_preindexed_edge_cases_and_backpressure_parity() {
    let dir = std::env::temp_dir().join(format!("ethrexdb-m41-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_v6 = dir.join("v6_m41.dat");
    let p_ref = dir.join("v4_m41_ref.dat");
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .auto_checkpoint(true)
        .async_checkpoint(true)
        .checkpoint_lag(2)
        .max_pending_sealed(2);
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"m41-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_v6).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    let db_ref = Database::create_v4(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_ref).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();

    let a_dup = test_acct("m41-dup");
    let a_del = test_acct("m41-del");
    let a_recreate = test_acct("m41-recreate");
    let a_absent_wipe = test_acct("m41-absent-wipe");
    let a_empty_slice = test_acct("m41-empty-slice");
    let s1 = test_slot("m41-slot-1");
    let s2 = test_slot("m41-slot-2");
    let s3 = test_slot("m41-slot-3");

    let mk_acct = |nonce: u64, bal: u64| AccountState {
        nonce,
        balance: U256::from_u64(bal),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };

    // Block 1: seed accounts and storage.
    let bh1 = keccak256(b"m41-blk-1");
    let u1 = FlatBlockUpdate {
        parent: genesis,
        block_number: 1,
        block_hash: bh1,
        accounts: vec![
            (a_dup, Some(mk_acct(1, 100))),
            (a_del, Some(mk_acct(2, 200))),
            (a_recreate, Some(mk_acct(3, 300))),
        ],
        storage: vec![
            (
                a_dup,
                vec![
                    (s1, Some(U256::from_u64(10))),
                    (s2, Some(U256::from_u64(20))),
                ],
            ),
            (a_del, vec![(s1, Some(U256::from_u64(30)))]),
            (a_recreate, vec![(s1, Some(U256::from_u64(40)))]),
        ],
        wiped_storages: Vec::new(),
    };
    let r1 = db.commit_flat_v2(u1.clone()).unwrap();
    let r1_ref = db_ref.commit_flat_v2(u1).unwrap();
    assert_eq!(r1.state_root, r1_ref.state_root);

    // Blocks 2..=7: exercise every PreIndexedBlockUpdate edge case + count backpressure (`max_pending_sealed=2`):
    // - duplicate accounts (update -> delete -> recreate, and recreate -> delete)
    // - duplicate/zeroed/overwritten storage slots across multiple slices for same contract
    // - deleted account with non-empty storage writes
    // - wiped-only absent account + empty slot slices
    for blk in 2..=7u64 {
        let p = db.head_block();
        let pr = db_ref.head_block();
        let bh = keccak256(format!("m41-blk-{blk}").as_bytes());
        let accounts = vec![
            (a_dup, Some(mk_acct(blk, blk * 10))),
            (a_dup, Some(mk_acct(blk + 100, blk * 20))),
            (a_del, Some(mk_acct(blk, 5))),
            (a_del, None),
            (a_recreate, None),
            (a_recreate, Some(mk_acct(blk + 1, blk * 33))),
        ];
        let storage = vec![
            (
                a_dup,
                vec![
                    (s1, Some(U256::from_u64(blk * 100))),
                    (s2, Some(U256::ZERO)),
                    (s1, None),
                    (s3, Some(U256::from_u64(blk + 1))),
                ],
            ),
            (a_dup, Vec::new()),
            (
                a_dup,
                vec![
                    (s1, Some(U256::from_u64(blk * 200))),
                    (s3, Some(U256::ZERO)),
                ],
            ),
            (a_del, vec![(s2, Some(U256::from_u64(999)))]),
            (a_recreate, vec![(s2, Some(U256::from_u64(blk * 7)))]),
            (a_absent_wipe, Vec::new()),
            (a_empty_slice, Vec::new()),
        ];
        let wiped = vec![a_recreate, a_absent_wipe, a_absent_wipe];

        let mut sess = db.begin_v2_block_session(p, blk, bh).unwrap();
        sess.submit_storage_deltas(a_dup, &[(s1, Some(U256::from_u64(blk * 200)))], false);
        let rec = sess
            .finish(FlatBlockUpdate {
                parent: p,
                block_number: blk,
                block_hash: bh,
                accounts: accounts.clone(),
                storage: storage.clone(),
                wiped_storages: wiped.clone(),
            })
            .unwrap();
        let rec_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: pr,
                block_number: blk,
                block_hash: bh,
                accounts,
                storage,
                wiped_storages: wiped,
            })
            .unwrap();
        assert_eq!(rec.state_root, rec_ref.state_root, "m41 blk {blk} root mismatch");
    }

    let head = db.head_block();
    db.checkpoint_through(head.hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), head.state_root);
    assert_eq!(db.scrub_all_pages().unwrap().state_root, head.state_root);
    assert_v6_anchor_invariants(&db, "m41 final");
    db.shutdown().unwrap();
    drop(db);
    db_ref.shutdown().unwrap();
    drop(db_ref);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone42_total_parallelism_owned_split16_and_parallel_state_prep() {
    let dir = std::env::temp_dir().join(format!("ethrexdb-m42-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_v6 = dir.join("v6_m42.dat");
    let p_v4 = dir.join("v4_m42_ref.dat");
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .auto_checkpoint(true)
        .async_checkpoint(true)
        .checkpoint_lag(3);

    // Seed 600 accounts sharing D=4 prefix `0x1230` (37+ accounts per D=5 nibble -> forces
    // D=3 -> D=4 -> D=5 splits in BOTH v4 AND v6 so `c3.is_split() && !c3.is_colocated_split()`
    // produces >= 96 deep `state_d4_seeds`, firing Milestone 42's parallel `state_d4_seeds >= 48`,
    // `total_parallelism()`, sharded `>= 16` range prefetch, and zero-clone `into_split16_v6_owned`!).
    let mut bulk = Vec::new();
    let mut deep_accts = Vec::with_capacity(600);
    for i in 0..600usize {
        let mut raw = keccak256(format!("m42-deep-acct-{i}").as_bytes()).0;
        raw[0] = 0x12;
        raw[1] = 0x30;
        raw[2] = (((i & 0x0F) as u8) << 4) | (((i >> 4) & 0x0F) as u8);
        let a = AccountHash(H256(raw));
        deep_accts.push(a);
        let slots = if i < 20 {
            (0..28usize)
                .map(|s| {
                    (
                        test_slot(&format!("m42-s-{i}-{s}")),
                        U256::from_u64((i as u64 + 1) * 100 + s as u64),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        bulk.push((
            a,
            AccountState {
                nonce: i as u64 + 1,
                balance: U256::from_u64((i as u64 + 1) * 777),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            slots,
        ));
    }
    let mut shard_accts = Vec::with_capacity(4);
    for shard_id in 0..4u8 {
        let mut raw = keccak256(format!("m42-shard-acct-{shard_id}").as_bytes()).0;
        raw[0] = (raw[0] & 0xF0) | shard_id;
        let a = AccountHash(H256(raw));
        shard_accts.push(a);
        bulk.push((
            a,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(1000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            Vec::new(),
        ));
    }
    bulk.sort_by_key(|(a, _, _)| *a);

    let (db, _, r6) = Database::bulk_load_v6_streaming(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_v6).unwrap()),
        cfg,
        0,
        keccak256(b"m42-genesis"),
        BulkConfig::default(),
        bulk.clone().into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    let (db_ref, _, r4) = Database::bulk_load_v4_streaming(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_v4).unwrap()),
        cfg,
        0,
        keccak256(b"m42-genesis"),
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(r6, r4);

    // Commit 5 blocks mutating 96 deep D=4/5 accounts + 20 contracts each (triggers parallel
    // `state_d4_seeds >= 48` + `parallel_prefetch_mixed_ranges_v2` + owned `SplitBranch16`!).
    for blk in 1..=5u64 {
        let p = db.head_block();
        let pr = db_ref.head_block();
        let bh = keccak256(format!("m42-blk-{blk}").as_bytes());
        let mut accts = Vec::with_capacity(96);
        let mut stor = Vec::with_capacity(20);
        for i in 0..96usize {
            let idx = (i * 2 + blk as usize) % deep_accts.len();
            let a = deep_accts[idx];
            let st = if blk == 3 && i == 50 {
                None
            } else {
                Some(AccountState {
                    nonce: blk * 100 + i as u64,
                    balance: U256::from_u64(blk * 10_000 + i as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                })
            };
            accts.push((a, st));
        }
        for (i, &a) in deep_accts.iter().enumerate().take(20) {
            let s = test_slot(&format!("m42-s-{i}-{}", (blk as usize * 3 + i) % 28));
            let val = if blk == 4 && i % 2 == 0 {
                None
            } else {
                Some(U256::from_u64(blk * 555 + i as u64))
            };
            stor.push((a, vec![(s, val)]));
        }

        let mut sess = db.begin_v2_block_session(p, blk, bh).unwrap();
        sess.submit_account_deltas(&accts[..16]);
        let rec = sess
            .finish(FlatBlockUpdate {
                parent: p,
                block_number: blk,
                block_hash: bh,
                accounts: accts.clone(),
                storage: stor.clone(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let rec_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: pr,
                block_number: blk,
                block_hash: bh,
                accounts: accts,
                storage: stor,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(rec.state_root, rec_ref.state_root, "m42 blk {blk} root mismatch");
    }

    // Exercise PaddedEmptySloadShard concurrently across 4 threads spanning distinct shards +
    // verify exact total & reset.
    db.reset_empty_sload_tracker();
    std::thread::scope(|sc| {
        for (t, &acct) in shard_accts.iter().enumerate() {
            let db_ref_t = &db;
            sc.spawn(move || {
                let snap = db_ref_t.begin_read(At::Head).unwrap();
                for k in 0..64u64 {
                    let missing = test_slot(&format!("m42-absent-{t}-{k}"));
                    assert_eq!(snap.get_storage_direct(acct, missing).unwrap(), None);
                }
            });
        }
    });
    assert_eq!(db.empty_sload_total_misses(), 256);
    db.reset_empty_sload_tracker();
    assert_eq!(db.empty_sload_total_misses(), 0);

    let head = db.head_block();
    db.checkpoint_through(head.hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), head.state_root);
    assert_eq!(db.scrub_all_pages().unwrap().state_root, head.state_root);
    assert_v6_anchor_invariants(&db, "m42 final");
    db.shutdown().unwrap();
    drop(db);
    db_ref.shutdown().unwrap();
    drop(db_ref);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone43_bloom_gated_prefix_merges_and_coloc_lower_bound() {
    let dir = std::env::temp_dir().join(format!("ethrexdb-m43-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_v6 = dir.join("v6_m43.dat");
    let p_v4 = dir.join("v4_m43_ref.dat");
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .auto_checkpoint(false)
        .async_checkpoint(false);

    // Seed:
    //  - 2 co-located contracts (`c_coloc_a`, `c_coloc_b`) each with slots across ALL 16 nibbles
    //    (32 slots each -> CoLocated D=0 SplitBranch16 on 1 leaf page!) so non-contiguous dirty
    //    nibble jumps (`0x1`, `0x7`, `0xE`) skip untouched nibbles `0x0`, `0x2..0x6`, `0x8..0xD`, `0xF`!
    //  - 48 accounts under D=3 prefix `0x456` (CoLocated D=4 SplitBranch16 on 1 leaf page!)
    //  - 16 untouched accounts under `0x789` (exercising Bloom-gated overlay skip!).
    let c_coloc_a = test_acct("m43-coloc-a");
    let c_coloc_b = test_acct("m43-coloc-b");
    let mut bulk = Vec::new();
    let mk_slots = |tag: &str| -> Vec<(SlotHash, U256)> {
        let mut out = Vec::with_capacity(32);
        for nib in 0..16u8 {
            for k in 0..2u8 {
                let mut raw = keccak256(format!("{tag}-{nib}-{k}").as_bytes()).0;
                raw[0] = (nib << 4) | (k & 0x0F);
                out.push((
                    SlotHash(H256(raw)),
                    U256::from_u64((nib as u64 + 1) * 100 + k as u64 + 1),
                ));
            }
        }
        out
    };
    let slots_a = mk_slots("m43-a");
    let slots_b = mk_slots("m43-b");
    for (a, sl) in [(c_coloc_a, slots_a.clone()), (c_coloc_b, slots_b.clone())] {
        bulk.push((
            a,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(5000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            sl,
        ));
    }
    let mut state_coloc = Vec::with_capacity(48);
    for i in 0..48usize {
        let mut raw = keccak256(format!("m43-state-coloc-{i}").as_bytes()).0;
        raw[0] = 0x45;
        raw[1] = 0x60;
        raw[2] = (((i % 16) as u8) << 4) | (raw[2] & 0x0F);
        let a = AccountHash(H256(raw));
        state_coloc.push(a);
        bulk.push((
            a,
            AccountState {
                nonce: i as u64 + 1,
                balance: U256::from_u64((i as u64 + 1) * 100),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            Vec::new(),
        ));
    }
    let mut untouched = Vec::with_capacity(16);
    for i in 0..16usize {
        let mut raw = keccak256(format!("m43-untouched-{i}").as_bytes()).0;
        raw[0] = 0x78;
        raw[1] = 0x90 | ((i % 16) as u8);
        let a = AccountHash(H256(raw));
        untouched.push(a);
        bulk.push((
            a,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(999),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            Vec::new(),
        ));
    }
    bulk.sort_by_key(|(a, _, _)| *a);

    let (db, _, r6) = Database::bulk_load_v6_streaming(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_v6).unwrap()),
        cfg,
        0,
        keccak256(b"m43-genesis"),
        BulkConfig::default(),
        bulk.clone().into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    let (db_ref, _, r4) = Database::bulk_load_v4_streaming(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_v4).unwrap()),
        cfg,
        0,
        keccak256(b"m43-genesis"),
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    assert_eq!(r6, r4);

    // Commit 10 uncheckpointed blocks building deep overlay stacks:
    //  - non-contiguous dirty nibbles (0x1, 0x7, 0xE) on co-located contracts & state bucket
    //  - wipe + recreate on `c_coloc_b` at blk 5, delete + recreate at blk 7
    //  - historical `At::Block` proof check at blk 4 while tip is at blk 10 (tests `overlay_end < tip`!)
    let mut blk4_hash = H256::ZERO;
    for blk in 1..=10u64 {
        let p = db.head_block();
        let pr = db_ref.head_block();
        let bh = keccak256(format!("m43-blk-{blk}").as_bytes());
        if blk == 4 {
            blk4_hash = bh;
        }
        let mut accts = Vec::new();
        let mut stor = Vec::new();
        let mut wiped = Vec::new();

        // Non-contiguous nibbles 0x1 & 0xE on `c_coloc_a` (`len <= 2` triggers `D=0` co-located
        // single-descent `load_colocated_storage_leaf_bundle` lower_bound jump!):
        let a_muts: Vec<(SlotHash, Option<U256>)> = [1usize, 14]
            .into_iter()
            .map(|nib| {
                let (sh, _) = slots_a[nib * 2];
                let v = if blk % 4 == 0 && nib == 1 {
                    None
                } else {
                    Some(U256::from_u64(blk * 10_000 + nib as u64))
                };
                (sh, v)
            })
            .collect();
        stor.push((c_coloc_a, a_muts));

        if blk == 5 {
            wiped.push(c_coloc_b);
            stor.push((c_coloc_b, vec![(slots_b[4].0, Some(U256::from_u64(5555)))]));
        } else if blk == 7 {
            accts.push((c_coloc_b, None));
        } else if blk == 8 {
            accts.push((
                c_coloc_b,
                Some(AccountState {
                    nonce: 88,
                    balance: U256::from_u64(8888),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
            stor.push((c_coloc_b, vec![(slots_b[20].0, Some(U256::from_u64(8888)))]));
        } else if blk >= 9 {
            stor.push((
                c_coloc_b,
                vec![(slots_b[2].0, Some(U256::from_u64(blk * 99)))],
            ));
        }

        // Non-contiguous nibbles 0x1, 0x7, 0xE on `state_coloc` (D=3 bucket 0x456):
        for nib in [1usize, 7, 14] {
            accts.push((
                state_coloc[nib],
                Some(AccountState {
                    nonce: blk * 10 + nib as u64,
                    balance: U256::from_u64(blk * 1000 + nib as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }
        // Touch `untouched[0]` only on blk 10 (after 9 overlays with zero touches in `0x789`!).
        if blk == 10 {
            accts.push((
                untouched[0],
                Some(AccountState {
                    nonce: 99,
                    balance: U256::from_u64(12345),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }

        let mut sess = db.begin_v2_block_session(p, blk, bh).unwrap();
        sess.submit_account_deltas(&accts);
        let rec = sess
            .finish(FlatBlockUpdate {
                parent: p,
                block_number: blk,
                block_hash: bh,
                accounts: accts.clone(),
                storage: stor.clone(),
                wiped_storages: wiped.clone(),
            })
            .unwrap();
        let rec_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: pr,
                block_number: blk,
                block_hash: bh,
                accounts: accts,
                storage: stor,
                wiped_storages: wiped,
            })
            .unwrap();
        assert_eq!(rec.state_root, rec_ref.state_root, "m43 blk {blk} root mismatch");
    }

    // Historical `At::BlockHash(blk4_hash)` snapshot (`overlay_end < published.tip`) proof parity!
    let snap4_v6 = db.begin_read(At::BlockHash(blk4_hash)).unwrap();
    let snap4_v4 = db_ref.begin_read(At::BlockHash(blk4_hash)).unwrap();
    let proof4_v6 = snap4_v6
        .get_proof_v6(c_coloc_b, &[slots_b[4].0, slots_b[20].0])
        .unwrap();
    let proof4_v4 = snap4_v4
        .get_proof_v4(c_coloc_b, &[slots_b[4].0, slots_b[20].0])
        .unwrap();
    assert_eq!(proof4_v6.account, proof4_v4.account);
    assert_eq!(proof4_v6.storage_proofs, proof4_v4.storage_proofs);
    drop(snap4_v6);
    drop(snap4_v4);

    let head = db.head_block();
    db.checkpoint_through(head.hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), head.state_root);
    assert_eq!(db.scrub_all_pages().unwrap().state_root, head.state_root);
    assert_v6_anchor_invariants(&db, "m43 final");
    db.shutdown().unwrap();
    drop(db);
    db_ref.shutdown().unwrap();
    drop(db_ref);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone44_lockfree_upper_pin_and_zero_alloc_single_child_range_scan() {
    use ethrexdb::H256;
    use ethrexdb::cache::S3FifoPageCache;
    use ethrexdb::io::PageStore;
    use ethrexdb::io::fault::FaultInjectingMemoryStore;
    use ethrexdb::key::{DbKey, KeyTag, NibblePath};
    use ethrexdb::page::PageId;
    use ethrexdb::tree::{
        self, TreeOp, collect_keys_leaves_frontier, collect_range_leaves_frontier,
        prefetch_keys_with_jump, scan_accounts_in_range, scan_range_with_jump,
    };

    // 1. Direct tree walker parity across H=1 single-leaf root AND multi-level FanOut+BranchV3+DataV5!
    // (a) H=1 single-leaf root:
    {
        let store = FaultInjectingMemoryStore::new();
        let cache = S3FifoPageCache::new(1024 * 1024);
        let mut alloc = ethrexdb::alloc::EpochAllocator::new(2);
        let a1 = test_acct("m44-h1-a1");
        let a2 = test_acct("m44-h1-a2");
        let k1 = DbKey::flat_account(a1);
        let k2 = DbKey::flat_storage(a1, test_slot("m44-h1-s1"));
        let k3 = DbKey::flat_account(a2);
        let mut ops = vec![
            (k1, TreeOp::Put(vec![1u8; 16])),
            (k2, TreeOp::Put(vec![2u8; 32])),
            (k3, TreeOp::Put(vec![3u8; 16])),
        ];
        ops.sort_by_key(|(k, _)| *k);
        let empty = ethrexdb::page::encode_data_page_for_format(
            true,
            ethrexdb::page::PageRef::new(alloc.alloc_one(0), 0),
            &[],
        )
        .unwrap();
        let empty_ref = ethrexdb::page::PageRef::new(2, 0);
        store
            .write_pages(&[ethrexdb::WritePage {
                id: empty_ref.id,
                data: &empty,
            }])
            .unwrap();
        let out = tree::apply_mutations_for_format(
            empty_ref,
            alloc.next_id(),
            &[],
            &ops,
            &store,
            &cache,
            &mut alloc,
            1,
            0,
            true,
        )
        .unwrap();
        let w_dirty: Vec<ethrexdb::WritePage<'_>> = out
            .dirty_pages
            .iter()
            .map(|(id, data)| ethrexdb::WritePage { id: *id, data })
            .collect();
        store.write_pages(&w_dirty).unwrap();
        let root = out.new_root;
        let max_id: PageId = alloc.next_id();

        let lo = DbKey {
            path: NibblePath::from_h256(&H256([0x00; 32])),
            tag: KeyTag::FlatAccount,
        };
        let hi = DbKey {
            path: NibblePath::from_h256(&H256([0xFF; 32])),
            tag: KeyTag::StorageMerkleAnchor,
        };
        // Cold H=1 scan_range_with_jump + verify cache population!
        let mut got_all = Vec::new();
        scan_range_with_jump(root, max_id, lo, hi, &store, &cache, None, |k, v| {
            got_all.push((k, v.to_vec()));
        })
        .unwrap();
        assert_eq!(got_all.len(), 3);
        let mut got_accts = Vec::new();
        scan_accounts_in_range(root, max_id, lo, hi, &store, &cache, None, |k, v| {
            got_accts.push((k, v.to_vec()));
        })
        .unwrap();
        assert_eq!(got_accts.len(), 2);
        assert!(got_accts.iter().all(|(k, _)| k.tag == KeyTag::FlatAccount));
    }

    // (b) Multi-level Format v6 tree (FanOut + L2/L1 BranchV3 + DataV5) with a 700-slot mega-contract
    //     for `SingleAccountChild::Empty` pruning + single-child fast path + multi-child fallback
    //     + empty FanOut bucket + `UpperTreePinSnapshot` lock-free reads!
    let store = FaultInjectingMemoryStore::new();
    let cache = S3FifoPageCache::new(16 * 1024 * 1024);
    let mut alloc = ethrexdb::alloc::EpochAllocator::new(2);
    let mut oracle: BTreeMap<DbKey, Vec<u8>> = BTreeMap::new();

    // Populate buckets 0x10..=0x13 (leaving bucket 0xFE completely empty for FastRangeResult::Empty).
    let mut mega_acct = [0u8; 32];
    mega_acct[0] = 0x11;
    mega_acct[1] = 0x50;
    let mega_hash = AccountHash(H256(mega_acct));
    oracle.insert(DbKey::flat_account(mega_hash), vec![0xAA; 48]);
    for s in 0..700u32 {
        let mut sb = [0u8; 32];
        sb[0] = (s >> 8) as u8;
        sb[1] = (s & 0xFF) as u8;
        sb[31] = 0x42;
        oracle.insert(
            DbKey::flat_storage(mega_hash, SlotHash(H256(sb))),
            vec![(s & 0xFF) as u8; 32],
        );
    }
    // Add 360 accounts across buckets 0x10, 0x11 (before & after mega_acct), 0x12, 0x13
    for bucket in [0x10u8, 0x11, 0x12, 0x13] {
        for i in 0..90u16 {
            let mut ab = [0u8; 32];
            ab[0] = bucket;
            ab[1] = if i < 45 {
                0x10 + (i as u8)
            } else {
                0x80 + ((i - 45) as u8)
            };
            ab[2] = (i & 0xFF) as u8;
            let ah = AccountHash(H256(ab));
            oracle.insert(DbKey::flat_account(ah), vec![bucket; 36]);
            for j in 0..3u8 {
                let mut sb = [0u8; 32];
                sb[0] = j;
                sb[31] = (i & 0xFF) as u8;
                oracle.insert(DbKey::flat_storage(ah, SlotHash(H256(sb))), vec![j + 1; 24]);
            }
        }
    }

    let init = tree::build_initial_fanout_tree(&mut alloc, 0).unwrap();
    let w_init: Vec<ethrexdb::WritePage<'_>> = init
        .dirty_pages
        .iter()
        .map(|(id, data)| ethrexdb::WritePage { id: *id, data })
        .collect();
    store.write_pages(&w_init).unwrap();
    let ops: Vec<(DbKey, TreeOp)> = oracle
        .iter()
        .map(|(k, v)| (*k, TreeOp::Put(v.clone())))
        .collect();
    let out = tree::apply_mutations_for_format(
        init.new_root,
        alloc.next_id(),
        &[],
        &ops,
        &store,
        &cache,
        &mut alloc,
        1,
        0,
        true,
    )
    .unwrap();
    let w_out: Vec<ethrexdb::WritePage<'_>> = out
        .dirty_pages
        .iter()
        .map(|(id, data)| ethrexdb::WritePage { id: *id, data })
        .collect();
    store.write_pages(&w_out).unwrap();
    let root = out.new_root;
    let max_id: PageId = alloc.next_id();

    // Build PrefixJumpTable + warm ALL upper branches into `UpperTreePinSnapshot`!
    let jt = tree::build_prefix_jump_table(root, max_id, &store, &cache).unwrap();
    cache.refresh_upper_pin_snapshot();
    assert!(
        cache.upper_pin_snapshot_len() > 0,
        "expected FanOut / level>=2 branches pinned in UpperTreePinSnapshot"
    );

    // Helper verifying `scan_range_with_jump` and `scan_accounts_in_range` match `oracle`!
    let verify_range = |lo: DbKey, hi: DbKey, use_jt: bool, c: &S3FifoPageCache| {
        let j = if use_jt { Some(&jt) } else { None };
        let exp_all: Vec<(DbKey, Vec<u8>)> = oracle
            .range(lo..=hi)
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        let mut got_all = Vec::new();
        scan_range_with_jump(root, max_id, lo, hi, &store, c, j, |k, v| {
            got_all.push((k, v.to_vec()));
        })
        .unwrap();
        assert_eq!(got_all, exp_all, "scan_range_with_jump mismatch");

        let exp_accts: Vec<(DbKey, Vec<u8>)> = oracle
            .range(lo..=hi)
            .filter(|(k, _)| k.tag == KeyTag::FlatAccount)
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        let mut got_accts = Vec::new();
        scan_accounts_in_range(root, max_id, lo, hi, &store, c, j, |k, v| {
            got_accts.push((k, v.to_vec()));
        })
        .unwrap();
        assert_eq!(got_accts, exp_accts, "scan_accounts_in_range mismatch");
    };

    // Case 1: Empty FanOut bucket (0xFE) -> FastRangeResult::Empty!
    verify_range(
        DbKey::flat_account(AccountHash(H256([0xFE; 32]))),
        DbKey::flat_storage(AccountHash(H256([0xFE; 32])), SlotHash(H256([0xFF; 32]))),
        false,
        &cache,
    );

    // Case 2: Narrow single-leaf storage range inside mega-contract -> FastRangeResult::Leaf (0 Vecs)
    //         AND `scan_accounts_in_range` triggers `SingleAccountChild::Empty` pruning!
    {
        let mut s_lo = [0u8; 32];
        s_lo[0] = 0x01;
        s_lo[1] = 0x20;
        let mut s_hi = [0u8; 32];
        s_hi[0] = 0x01;
        s_hi[1] = 0x25;
        let lo = DbKey::flat_storage(mega_hash, SlotHash(H256(s_lo)));
        let hi = DbKey::flat_storage(mega_hash, SlotHash(H256(s_hi)));
        // Cold cache first to confirm cold single-leaf miss populates the exact leaf `CacheKey`!
        let expected_leaf =
            collect_keys_leaves_frontier(root, max_id, &[lo], &store, &cache, Some(&jt)).unwrap()
                [0]
            .expect("target leaf must exist");
        let expected_leaf_ckey = ethrexdb::cache::CacheKey {
            instance_id: store.instance_id(),
            page_id: expected_leaf.id,
            birth_generation: expected_leaf.birth_generation,
        };
        let cold_cache = S3FifoPageCache::new(16 * 1024 * 1024);
        assert!(!cold_cache.contains(expected_leaf_ckey));
        verify_range(lo, hi, false, &cold_cache);
        assert!(
            cold_cache.contains(expected_leaf_ckey),
            "cold single-leaf miss must admit the target leaf into cache"
        );
        // Now hot UpperTreePinSnapshot + hot leaf!
        verify_range(lo, hi, false, &cache);
        verify_range(lo, hi, true, &cache);
    }

    // Case 3: Bucket 0x11 full range crossing mega_acct (multi-child fallback + mega storage pruning!)
    {
        let mut lo_a = [0u8; 32];
        lo_a[0] = 0x11;
        let mut hi_a = [0xFFu8; 32];
        hi_a[0] = 0x11;
        let lo = DbKey::flat_account(AccountHash(H256(lo_a)));
        let hi = DbKey::flat_storage(AccountHash(H256(hi_a)), SlotHash(H256([0xFF; 32])));
        verify_range(lo, hi, false, &cache);
        verify_range(lo, hi, true, &cache);
    }

    // Case 4: Multi-bucket range crossing 0x10..=0x13 (FanOut multi-bucket fallback!)
    {
        let mut lo_a = [0u8; 32];
        lo_a[0] = 0x10;
        let mut hi_a = [0xFFu8; 32];
        hi_a[0] = 0x13;
        let lo = DbKey::flat_account(AccountHash(H256(lo_a)));
        let hi = DbKey::flat_storage(AccountHash(H256(hi_a)), SlotHash(H256([0xFF; 32])));
        verify_range(lo, hi, false, &cache);
        verify_range(lo, hi, true, &cache);
    }

    // Case 5: `collect_range_leaves_frontier`, `collect_keys_leaves_frontier`, and
    //         `prefetch_keys_with_jump` parity with `UpperTreePinSnapshot` vs cold cache!
    let ranges = vec![
        (
            DbKey::flat_account(AccountHash(H256([0x10; 32]))),
            DbKey::flat_storage(AccountHash(H256([0x11; 32])), SlotHash(H256([0xFF; 32]))),
        ),
        (
            DbKey::flat_account(mega_hash),
            DbKey::flat_storage(mega_hash, SlotHash(H256([0xFF; 32]))),
        ),
        (
            DbKey::flat_account(AccountHash(H256([0xFE; 32]))),
            DbKey::flat_storage(AccountHash(H256([0xFE; 32])), SlotHash(H256([0xFF; 32]))),
        ),
    ];
    let cold_c2 = S3FifoPageCache::new(16 * 1024 * 1024);
    for acct_only in [false, true] {
        let mut l_hot = collect_range_leaves_frontier(
            root,
            max_id,
            &ranges,
            &store,
            &cache,
            Some(&jt),
            acct_only,
        )
        .unwrap();
        let mut l_cold = collect_range_leaves_frontier(
            root,
            max_id,
            &ranges,
            &store,
            &cold_c2,
            None,
            acct_only,
        )
        .unwrap();
        l_hot.sort_unstable_by_key(|r| r.id);
        l_hot.dedup();
        l_cold.sort_unstable_by_key(|r| r.id);
        l_cold.dedup();
        assert_eq!(
            l_hot, l_cold,
            "collect_range_leaves_frontier mismatch (acct_only={acct_only})"
        );
    }

    let sample_keys: Vec<DbKey> = oracle
        .keys()
        .step_by(17)
        .copied()
        .chain(std::iter::once(DbKey::flat_account(AccountHash(H256([
            0xFE; 32
        ])))))
        .collect();
    let k_hot =
        collect_keys_leaves_frontier(root, max_id, &sample_keys, &store, &cache, Some(&jt))
            .unwrap();
    let k_cold =
        collect_keys_leaves_frontier(root, max_id, &sample_keys, &store, &cold_c2, None).unwrap();
    assert_eq!(k_hot, k_cold, "collect_keys_leaves_frontier mismatch");
    assert!(
        k_hot.last().unwrap().is_none(),
        "empty FanOut bucket must yield None"
    );

    let pf_stats = prefetch_keys_with_jump(root, max_id, &sample_keys, &store, &cache, Some(&jt));
    assert!(pf_stats.cache_hits > 0);

    // Case 6: Corrupt FanOutPage with child level == 255 must be rejected at decode time
    // (preventing Byzantine parent=255 -> child=255 self-cycles in every walker).
    let mut bad_fanout = ethrexdb::page::FanOutPage::empty(ethrexdb::page::PageRef::new(99, 1));
    bad_fanout.children[0x11] = ethrexdb::page::PageRef::new(99, 1);
    bad_fanout.child_levels[0x11] = u8::MAX;
    let bad_page = bad_fanout.encode().unwrap();
    let dec = ethrexdb::page::FanOutPageView::decode(
        &bad_page,
        Some(ethrexdb::page::PageRef::new(99, 1)),
        Some(100),
    );
    assert!(
        matches!(dec, Err(ethrexdb::page::PageError::InvalidTreeLevel(u8::MAX))),
        "FanOutPageView::decode must reject u8::MAX child level, got {dec:?}"
    );
}

#[test]
fn milestone45_small_rlp_stack_decode_owned_unwrap_and_v5_key_at() {
    use ethrexdb::merkle_v2::{SmallRlp, SubtreeSummary, compute_summary_from_sorted_slots};
    use ethrexdb::page::{KvPageView, PageRef, encode_data_page_for_format};
    use ethrexdb::key::{DbKey, NibblePath};

    // 1. SmallRlp inline/heap boundary (0, 33, 38 -> inline; 39, 96 -> heap) & SubtreeSummary size!
    assert!(std::mem::size_of::<SubtreeSummary>() <= 112);
    for len in [0usize, 1, 33, 38] {
        let bytes: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(7)).collect();
        let s = SmallRlp::from_slice(&bytes);
        assert!(s.is_inline(), "len={len} must be inline");
        assert_eq!(s.heap_bytes(), 0);
        assert_eq!(s.as_slice(), bytes.as_slice());
        assert_eq!(s, SmallRlp::from_vec(bytes.clone()));
    }
    for len in [39usize, 70, 110] {
        let bytes: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(13)).collect();
        let s = SmallRlp::from_slice(&bytes);
        assert!(!s.is_inline(), "len={len} must spill to Heap");
        assert_eq!(s.heap_bytes(), len);
        assert_eq!(s.as_slice(), bytes.as_slice());
        assert_eq!(s, SmallRlp::from_vec(bytes.clone()));
    }

    // 2. Storage SingleLeaf is 100% inline for max U256 (U256::MAX = 33-byte RLP!) & roundtrips
    //    through wire tag 4 and wire tag 5 stack-decoded SplitBranch16 + into_inline_children_owned!
    let slot_p = NibblePath::from_h256(&keccak256(b"m45-max-u256-slot"));
    let max_u256 = U256([0xFF; 32]);
    let s_leaf = compute_summary_from_sorted_slots(&[(slot_p, max_u256)]);
    match &s_leaf {
        SubtreeSummary::SingleLeaf { value_rlp, .. } => {
            assert!(value_rlp.is_inline(), "max U256 storage RLP must stay inline");
            assert_eq!(value_rlp.len(), 33);
        }
        other => panic!("expected SingleLeaf, got {other:?}"),
    }
    let mut children = [const { SubtreeSummary::Empty }; 16];
    children[0] = s_leaf.clone();
    children[1] = SubtreeSummary::SingleLeaf {
        key: ethrexdb::CompactPath::from_h256(&keccak256(b"m45-acct-leaf")),
        value_rlp: SmallRlp::from_vec(vec![0xF8; 88]),
    };
    let children = ethrexdb::merkle_v2::SplitChildren16::from_array(children);
    let child_heap_bytes = SubtreeSummary::compute_children_heap_bytes(&children);
    let s16 = SubtreeSummary::SplitBranch16 {
        branch_path: ethrexdb::CompactPath::empty(),
        branch_ref: ethrexdb::merkle_v2::MptChildRef::Hash(keccak256(b"m45-s16")),
        child_heap_bytes,
        children: Arc::new(children),
    };
    for enc in [s16.encode(), s16.encode_v4()] {
        let dec = SubtreeSummary::decode_for_format(&enc, true).unwrap();
        assert_eq!(dec, s16);
        let unwrapped = dec.into_inline_children_owned().expect("SplitBranch16 children");
        assert_eq!(unwrapped[0], s_leaf);
        assert_eq!(
            unwrapped[1].encode(),
            s16.inline_children().unwrap().get_summary(1).encode()
        );
    }

    // 3. DataV5 `key_at` exact parity across BOTH even-prefix (owner_dict + non-dict) AND
    //    odd-prefix (owner_dict + non-dict) pages!
    for odd_prefix in [false, true] {
        let mut a1 = [0x42u8; 32];
        let mut a2 = [0x42u8; 32];
        if odd_prefix {
            // Differ at nibble 5 (low nibble of byte 2) -> prefix_len = 5 (odd)!
            a1[2] = 0x31;
            a2[2] = 0x39;
        } else {
            // Differ at nibble 4 (high nibble of byte 2) -> prefix_len = 4 (even)!
            a1[2] = 0x10;
            a2[2] = 0x90;
        }
        let h1 = AccountHash(ethrexdb::H256(a1));
        let h2 = AccountHash(ethrexdb::H256(a2));
        let mut rows: Vec<(DbKey, Vec<u8>)> = vec![
            (DbKey::flat_account(h1), vec![1u8; 40]),
            (DbKey::flat_storage(h1, test_slot("m45-s1")), vec![2u8; 40]),
            (DbKey::flat_storage(h1, test_slot("m45-s2")), vec![3u8; 40]),
            (DbKey::flat_account(h2), vec![4u8; 40]),
        ];
        rows.sort_by_key(|(k, _)| *k);
        let refs: Vec<(DbKey, &[u8])> = rows.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let pref = PageRef::new(7, 1);
        let page = encode_data_page_for_format(true, pref, &refs).unwrap();
        let view = KvPageView::decode(&page, Some(pref), None, Some(10)).unwrap();
        assert_eq!(view.len(), rows.len());
        for (i, (exp_k, _)) in rows.iter().enumerate() {
            assert_eq!(view.key_at(i), *exp_k, "odd_prefix={odd_prefix} idx={i}");
        }
    }

    // 4. Nested SplitBranch16 children (wire tag 4 or 5 inside a SplitBranch16 child) must fail
    //    closed with `CodecError::MalformedRlp` without stack recursion!
    let inner_tag5 = s16.encode_v4();
    let mut nested_tag5 = vec![5u8, 0u8, 0u8];
    nested_tag5.extend_from_slice(&[0xAB; 32]); // branch_ref Hash
    nested_tag5.push(3u8); // ctag 3 = general child
    nested_tag5.extend_from_slice(&(inner_tag5.len() as u16).to_le_bytes());
    nested_tag5.extend_from_slice(&inner_tag5);
    nested_tag5.extend(std::iter::repeat_n(0u8, 15));
    assert!(SubtreeSummary::decode_for_format(&nested_tag5, true).is_err());

    let inner_tag4 = s16.encode();
    let mut nested_tag4 = vec![4u8, 0u8, 0u8];
    nested_tag4.extend_from_slice(&[0xCD; 32]);
    nested_tag4.extend_from_slice(&(inner_tag4.len() as u16).to_le_bytes());
    nested_tag4.extend_from_slice(&inner_tag4);
    for _ in 0..15 {
        nested_tag4.extend_from_slice(&1u16.to_le_bytes());
        nested_tag4.push(0u8);
    }
    assert!(SubtreeSummary::decode_for_format(&nested_tag4, true).is_err());
}

#[test]
fn milestone46_compact_path_80b_summary_exact_overlay_accounting_and_incremental_tip_l2() {
    use std::collections::HashMap;
    use ethrexdb::CompactPath;
    use ethrexdb::merkle_v2::{SmallRlp, SubtreeSummary, V2StateAnchorCache};

    // 1. Verify CompactPath (33 B) & SubtreeSummary (<= 80 B, [SubtreeSummary; 16] <= 1,280 B)!
    assert_eq!(std::mem::size_of::<CompactPath>(), 33);
    assert!(std::mem::size_of::<SubtreeSummary>() <= 80);
    assert!(std::mem::size_of::<[SubtreeSummary; 16]>() <= 1280);

    // 2. Verify CompactPath even/odd slice, ordering, LCP, and >64-nibble rejection!
    let full = CompactPath::from_h256(&keccak256(b"m46-path-a"));
    let full_np = full.to_nibble_path();
    assert_eq!(CompactPath::from_nibble_path(&full_np).unwrap(), full);
    for start in [0usize, 1, 2, 3, 5, 16, 63] {
        for end in [start, (start + 1).min(64), (start + 7).min(64), 64] {
            assert_eq!(
                full.slice(start, end).to_nibble_path(),
                full_np.slice(start, end)
            );
        }
    }
    let long_128 = NibblePath::from_account_and_slot(test_acct("m46-a"), test_slot("m46-s"));
    assert!(CompactPath::from_nibble_path(&long_128).is_err());

    // 3. Direct unit parity of `V2StateAnchorCache::compute_root_and_l2_with_parent` across
    //    linear blocks, empty-delta blocks, overwrites, and deletions!
    let mut base_l3 = vec![SubtreeSummary::Empty; 4096];
    let mk = |tag: &str, b: usize, nonce: u64| -> (usize, SubtreeSummary) {
        let mut h = keccak256(tag.as_bytes()).0;
        h[0] = (b >> 4) as u8;
        h[1] = (((b & 0x0f) as u8) << 4) | (h[1] & 0x0f);
        let st = AccountState {
            nonce,
            balance: U256::from_u64(nonce * 100 + 7),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        (
            b,
            SubtreeSummary::SingleLeaf {
                key: CompactPath::from_h256(&ethrexdb::H256(h)),
                value_rlp: SmallRlp::from_vec(st.encode_rlp()),
            },
        )
    };
    for (b, s) in [mk("b0", 0x012, 1), mk("b1", 0x345, 2), mk("b2", 0xABC, 3)] {
        base_l3[b] = s;
    }
    let cache = V2StateAnchorCache::from_level3(ethrexdb::PageRef::new(0, 0), base_l3);
    let mut base_ov: HashMap<usize, SubtreeSummary, ethrexdb::cache::FastBuildHasher> =
        HashMap::with_hasher(ethrexdb::cache::FastBuildHasher);
    let mut tip_l2: Option<(ethrexdb::H256, Arc<[SubtreeSummary; 256]>)> = None;

    let steps: Vec<Vec<(usize, SubtreeSummary)>> = vec![
        vec![mk("s1a", 0x013, 10), mk("s1b", 0x789, 11)],
        vec![], // empty-delta block!
        vec![mk("s3a", 0x012, 20), (0x345, SubtreeSummary::Empty)], // overwrite + delete
        vec![mk("s4a", 0xFFF, 30), mk("s4b", 0x78A, 31)],
        vec![(0x013, SubtreeSummary::Empty), (0x789, SubtreeSummary::Empty)],
    ];
    for (idx, delta) in steps.into_iter().enumerate() {
        let exp_root = cache.compute_root_with_layered_overrides(&base_ov, &delta);
        let (got_root, next_l2) = cache.compute_root_and_l2_with_parent(
            &base_ov,
            &delta,
            tip_l2.as_ref().map(|(r, l)| (*r, l)),
        );
        assert_eq!(got_root, exp_root, "incremental tip_l2 mismatch at step {idx}");
        if delta.is_empty()
            && let Some((_, ref prev_arc)) = tip_l2
        {
            assert!(
                Arc::ptr_eq(&next_l2, prev_arc),
                "empty-delta block must reuse parent Arc<[SubtreeSummary; 256]> without cloning"
            );
        }
        for (b, s) in delta {
            base_ov.insert(b, s);
        }
        tip_l2 = Some((got_root, next_l2));
    }

    // 4. End-to-end Format v6 DB parity across linear blocks, rollback/reorg, and checkpoints!
    let dir = std::env::temp_dir().join(format!("ethrexdb-m46-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .auto_checkpoint(true)
        .async_checkpoint(false)
        .checkpoint_lag(4);
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"m46-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db_v6 = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(dir.join("v6.dat")).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    let db_v4 = Database::create_v4(
        Arc::new(ethrexdb::PosixFileStore::create_new(dir.join("v4.dat")).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();

    for blk in 1..=12u64 {
        let p6 = db_v6.head_block();
        let p4 = db_v4.head_block();
        let bh = keccak256(&format!("m46-blk-{blk}").into_bytes());
        let accts: Vec<(AccountHash, Option<AccountState>)> = (0..12u64)
            .map(|i| {
                (
                    test_acct(&format!("m46-acct-{}", (blk * 7 + i) % 40)),
                    if blk % 5 == 0 && i == 0 {
                        None
                    } else {
                        Some(AccountState {
                            nonce: blk * 10 + i,
                            balance: U256::from_u64(blk * 1000 + i),
                            storage_root: EMPTY_TRIE_HASH,
                            code_hash: EMPTY_KECCAK_HASH,
                        })
                    },
                )
            })
            .collect();
        let r6 = db_v6
            .commit_flat_v2(FlatBlockUpdate {
                parent: p6,
                block_number: blk,
                block_hash: bh,
                accounts: accts.clone(),
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let r4 = db_v4
            .commit_flat_v2(FlatBlockUpdate {
                parent: p4,
                block_number: blk,
                block_hash: bh,
                accounts: accts,
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(r6.state_root, r4.state_root, "m46 blk {blk} mismatch");
        if blk == 7 {
            // Reorg/rollback 2 blocks (invalidating tip_l2_cache!) and fork a different chain!
            assert_eq!(db_v6.rollback(2).unwrap(), db_v4.rollback(2).unwrap());
        }
    }
    let head = db_v6.head_block();
    assert_eq!(head.state_root, db_v4.head_block().state_root);
    db_v6.checkpoint_through(head.hash).unwrap();
    assert_eq!(db_v6.verify_inline_merkle_v2().unwrap(), head.state_root);
    db_v6.shutdown().unwrap();
    db_v4.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone47_direct_storage_decode_upper_bound_and_fused_prep() {
    use ethrexdb::codec::{FlatAccountRow, FlatStorageRow};
    use ethrexdb::key::{DbKey, NibblePath};
    use ethrexdb::page::{KvPageView, PageRef, encode_data_page, encode_data_v5_page};

    // 1. Exhaustive parity of `KvPageView::upper_bound_from` and `decode_flat_storage_at`
    //    across ALL DataV5 compression shapes (prefix < 64 even/odd, == 64, > 64 even/odd, == 128,
    //    owner_dict > 0, gen == 1 / varint gen > 1, trailing-zero wei / non-TZ / MAX U256) + Data!
    let make_u256 = |hi: u64, tz_bytes: usize| -> U256 {
        let mut b = [0u8; 32];
        let src = hi.to_be_bytes();
        let end = 32 - tz_bytes;
        let start = end - 8;
        b[start..end].copy_from_slice(&src);
        U256(b)
    };

    let acct_a = AccountHash(H256([0x12u8; 32]));
    let mut acct_b_bytes = [0x12u8; 32];
    acct_b_bytes[1] = 0x13;
    let acct_b = AccountHash(H256(acct_b_bytes));
    let mut acct_odd_bytes = [0x12u8; 32];
    acct_odd_bytes[0] = 0x15; // shares 1 nibble (0x1) with acct_a -> odd prefix_len = 1!
    let acct_odd = AccountHash(H256(acct_odd_bytes));

    let make_slot = |prefix_byte: u8, tag: u8| -> SlotHash {
        let mut b = [prefix_byte; 32];
        b[31] = tag;
        SlotHash(H256(b))
    };

    // Shape A: Mixed owners with Owner Dictionary (`owner_count > 0`) + FlatAccount + Anchor + Storage
    let mut shape_a: Vec<(DbKey, Vec<u8>)> = Vec::new();
    for (idx, &acct) in [acct_a, acct_b].iter().enumerate() {
        shape_a.push((
            DbKey::flat_account(acct),
            FlatAccountRow {
                storage_generation: 1 + idx as u64,
                account: AccountState {
                    nonce: 10 + idx as u64,
                    balance: U256::from_u64(500),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
            }
            .encode(),
        ));
        shape_a.push((
            DbKey::storage_merkle_anchor(acct, NibblePath::empty()).unwrap(),
            SubtreeSummary::Empty.encode_storage(1 + idx as u64),
        ));
        for j in 1..=6u8 {
            let sgen = if j % 2 == 0 { 1 } else { 7 };
            let val = match j {
                1 => U256::from_u64(1),
                2 => make_u256(0x0102_0304_0506_0708, 12), // trailing zeros -> FLAG_VAL_TZ!
                3 => U256([0xff; 32]),
                4 => make_u256(0x0000_0000_0000_00ab, 2), // tz == 2 boundary
                5 => make_u256(0xdead_beef_cafe_babe, 18),
                _ => U256::from_u64(0x1234_5678_9abc_def0),
            };
            shape_a.push((
                DbKey::flat_storage(acct, make_slot(j * 0x11, j)),
                FlatStorageRow {
                    storage_generation: sgen,
                    value: val,
                }
                .encode()
                .unwrap(),
            ));
        }
    }

    // Shape B: Odd prefix_len < 64 (`acct_a` vs `acct_odd`, prefix_len == 1)
    let mut shape_b: Vec<(DbKey, Vec<u8>)> = Vec::new();
    for (acct, s) in [
        (acct_a, make_slot(0xaa, 1)),
        (acct_odd, make_slot(0xbb, 2)),
    ] {
        shape_b.push((
            DbKey::flat_storage(acct, s),
            FlatStorageRow {
                storage_generation: 1,
                value: make_u256(0x42, 6),
            }
            .encode()
            .unwrap(),
        ));
    }

    // Shape C: Exact `prefix_len == 64` (single contract, diverse first slot nibbles)
    let shape_c: Vec<(DbKey, Vec<u8>)> = (0..12u8)
        .map(|i| {
            let mut sb = [0u8; 32];
            sb[0] = i << 4;
            sb[31] = i + 1;
            (
                DbKey::flat_storage(acct_a, SlotHash(H256(sb))),
                FlatStorageRow {
                    storage_generation: if i % 3 == 0 { 1 } else { 42 },
                    value: if i % 2 == 0 {
                        make_u256(u64::from(i + 1), 8)
                    } else {
                        U256::from_u64(u64::from(i + 1) * 997)
                    },
                }
                .encode()
                .unwrap(),
            )
        })
        .collect();

    // Shape D: Even `prefix_len > 64` (e.g. prefix_len == 72: 4 shared slot bytes)
    let shape_d: Vec<(DbKey, Vec<u8>)> = (0..8u8)
        .map(|i| {
            let mut sb = [0xab; 32];
            sb[4] = i << 4;
            sb[31] = i + 3;
            (
                DbKey::flat_storage(acct_a, SlotHash(H256(sb))),
                FlatStorageRow {
                    storage_generation: 1,
                    value: make_u256(0x9999 + u64::from(i), 4),
                }
                .encode()
                .unwrap(),
            )
        })
        .collect();

    // Shape E: Odd `prefix_len > 64` (e.g. prefix_len == 73: 4 bytes + 1 nibble)
    let shape_e: Vec<(DbKey, Vec<u8>)> = (0..6u8)
        .map(|i| {
            let mut sb = [0xab; 32];
            sb[4] = 0x50 | i;
            sb[31] = i + 1;
            (
                DbKey::flat_storage(acct_a, SlotHash(H256(sb))),
                FlatStorageRow {
                    storage_generation: 5,
                    value: U256::from_u64(1000 + u64::from(i)),
                }
                .encode()
                .unwrap(),
            )
        })
        .collect();

    // Shape F: Single-entry `prefix_len == 128`!
    let shape_f: Vec<(DbKey, Vec<u8>)> = vec![(
        DbKey::flat_storage(acct_a, make_slot(0x77, 9)),
        FlatStorageRow {
            storage_generation: 1,
            value: make_u256(0x7777, 10),
        }
        .encode()
        .unwrap(),
    )];

    // Shape G: Two distinct owners with NO Owner Dictionary (`owner_count == 0`) & even `prefix_len < 64`!
    let shape_g: Vec<(DbKey, Vec<u8>)> = vec![
        (
            DbKey::flat_storage(acct_a, make_slot(0x11, 1)),
            FlatStorageRow {
                storage_generation: 1,
                value: make_u256(0x1111, 4),
            }
            .encode()
            .unwrap(),
        ),
        (
            DbKey::flat_storage(acct_b, make_slot(0x22, 2)),
            FlatStorageRow {
                storage_generation: 9,
                value: U256::from_u64(0x2222),
            }
            .encode()
            .unwrap(),
        ),
    ];

    // Negative test 1: Malformed long-string RLP length (`usize::MAX`) MUST return `Err` (no overflow panic)!
    assert!(ethrexdb::codec::rlp_decode_u256(&[0xbf, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]).is_err());

    // Negative test 2: `decode_flat_storage_at` on a verified `Branch` page MUST return `Ok(None)`!
    let branch_pref = PageRef { id: 3, birth_generation: 1 };
    let child_a = PageRef { id: 10, birth_generation: 1 };
    let child_b = PageRef { id: 11, birth_generation: 1 };
    let sep_key = DbKey::flat_storage(acct_a, make_slot(0x55, 1));
    let branch_page = ethrexdb::page::encode_branch_page(
        1,
        branch_pref,
        child_a,
        &[(sep_key, child_b)],
    )
    .unwrap();
    let branch_view = KvPageView::decode(
        &branch_page,
        Some(branch_pref),
        Some(ethrexdb::page::PageKind::Branch),
        None,
    )
    .unwrap();
    assert_eq!(branch_view.decode_flat_storage_at(0, 10).unwrap(), None);
    assert_eq!(branch_view.decode_flat_storage_at(0, 11).unwrap(), None);

    let pref = PageRef {
        id: 2,
        birth_generation: 1,
    };
    for (name, mut entries) in [
        ("shape_a_owner_dict", shape_a),
        ("shape_b_odd_lt64", shape_b),
        ("shape_c_eq64", shape_c),
        ("shape_d_even_gt64", shape_d),
        ("shape_e_odd_gt64", shape_e),
        ("shape_f_eq128", shape_f),
        ("shape_g_no_dict_even_lt64", shape_g),
    ] {
        entries.sort_by_key(|a| a.0);
        let refs: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let page_v5 = encode_data_v5_page(pref, &refs).unwrap();
        let page_v1 = encode_data_page(pref, &refs).unwrap();
        for (kind_name, page) in [("v5", &page_v5), ("v1", &page_v1)] {
            let view = KvPageView::decode(page, Some(pref), None, None).unwrap();
            // Verify `decode_flat_storage_at` parity for EVERY entry and multiple expected_gens!
            for expected_gen in [1u64, 2, 5, 7, 42, 999] {
                for i in 0..view.len() {
                    let got = view.decode_flat_storage_at(i, expected_gen).unwrap();
                    let k = view.key_at(i);
                    let exp = if k.tag == ethrexdb::KeyTag::FlatStorage {
                        view.with_value_at(i, |v| {
                            let row = FlatStorageRow::decode(v).unwrap();
                            (row.storage_generation == expected_gen)
                                .then(|| (k.path.slice(64, 128), row.value))
                        })
                    } else {
                        None
                    };
                    assert_eq!(
                        got, exp,
                        "{name}/{kind_name} idx={i} gen={expected_gen} decode_flat_storage_at mismatch"
                    );
                }
            }
            // Verify `upper_bound_from` parity for EVERY entry + short/prefix/out-of-range probes!
            let mut probes: Vec<DbKey> = entries.iter().map(|(k, _)| *k).collect();
            probes.push(DbKey::flat_account(AccountHash(H256([0x00; 32]))));
            probes.push(DbKey::flat_account(AccountHash(H256([0xff; 32]))));
            probes.push(DbKey::state_merkle_anchor(NibblePath::from_nibbles(&[1]).unwrap()).unwrap());
            probes.push(DbKey::storage_merkle_anchor(acct_a, NibblePath::from_nibbles(&[0xa]).unwrap()).unwrap());
            for probe in &probes {
                for start in [0usize, 1, view.len() / 2, view.len()] {
                    let got = view.upper_bound_from(start, probe);
                    let start_c = start.min(view.len());
                    let exp = (start_c..view.len())
                        .find(|&i| view.key_at(i) > *probe)
                        .unwrap_or(view.len());
                    assert_eq!(
                        got, exp,
                        "{name}/{kind_name} start={start} upper_bound_from mismatch"
                    );
                }
            }
        }
    }

    // 2. End-to-end Format v6 `V2BlockCommitSession` covering:
    //    - Fused `hit_b4` speculative state filter (multi-account shared `b4`, partial matches,
    //      and storage-only contracts),
    //    - Zero-alloc `Empty` and `SingleLeaf` stack direct deltas,
    //    - Parallel `coloc_disk_keys` (`>= 20` co-located contracts),
    //    - `SPLIT_CHILD_D2_MIN_SLOTS = 4` mega-contract fan-out,
    //    - Exact Yellow Paper `state_root` + `get_proof_v6` parity against Format v4!
    let dir = std::env::temp_dir().join(format!("ethrexdb-m47-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .auto_checkpoint(true)
        .async_checkpoint(false)
        .checkpoint_lag(4);
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"m47-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db_v6 = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(dir.join("v6.dat")).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    let db_v4 = Database::create_v4(
        Arc::new(ethrexdb::PosixFileStore::create_new(dir.join("v4.dat")).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();

    // Seed 24 co-located contracts (25 slots each -> CoLocated) + 1 mega-contract (180 slots -> MerkleTree)
    // + 6 accounts sharing the same `b4` prefix (`0xaa, 0xbb`)!
    let mut seed_accts = Vec::new();
    let mut seed_stor = Vec::new();
    let coloc_contracts: Vec<AccountHash> = (0..24u64)
        .map(|i| test_acct(&format!("m47-coloc-{i}")))
        .collect();
    for (ci, &c) in coloc_contracts.iter().enumerate() {
        seed_accts.push((
            c,
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(100 + ci as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
        let slots: Vec<(SlotHash, Option<U256>)> = (0..25u64)
            .map(|s| {
                (
                    test_slot(&format!("m47-c{ci}-s{s}")),
                    Some(make_u256(1000 + s, if s % 2 == 0 { 8 } else { 0 })),
                )
            })
            .collect();
        seed_stor.push((c, slots));
    }
    let mega = test_acct("m47-mega-contract");
    seed_accts.push((
        mega,
        Some(AccountState {
            nonce: 1,
            balance: U256::from_u64(9999),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        }),
    ));
    let mega_slots: Vec<(SlotHash, Option<U256>)> = (0..180u64)
        .map(|s| (test_slot(&format!("m47-mega-s{s}")), Some(U256::from_u64(s + 1))))
        .collect();
    seed_stor.push((mega, mega_slots));

    // Seed 24 accounts sharing the same `b4` prefix (`0xaa, 0xbb`) so `D = 3` (`0xaab`) genuinely
    // splits (`> V6_STATE_SPLIT_THRESHOLD = 16`) and exercises D=4 pending-hit invalidation!
    let shared_b4_accts: Vec<AccountHash> = (0..24u8)
        .map(|i| {
            let mut b = [0u8; 32];
            b[0] = 0xaa;
            b[1] = 0xbb;
            b[31] = i + 1;
            AccountHash(H256(b))
        })
        .collect();
    for (i, &a) in shared_b4_accts.iter().enumerate() {
        seed_accts.push((
            a,
            Some(AccountState {
                nonce: 1 + i as u64,
                balance: U256::from_u64(777 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }

    let bh1 = keccak256(b"m47-blk1");
    let r6_1 = db_v6
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_v6.head_block(),
            block_number: 1,
            block_hash: bh1,
            accounts: seed_accts.clone(),
            storage: seed_stor.clone(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let r4_1 = db_v4
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_v4.head_block(),
            block_number: 1,
            block_hash: bh1,
            accounts: seed_accts,
            storage: seed_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(r6_1.state_root, r4_1.state_root);
    db_v6.checkpoint_through(bh1).unwrap();
    db_v4.checkpoint_through(bh1).unwrap();

    // Block 2 via `V2BlockCommitSession`: mutate ALL 24 co-located contracts (triggers parallel
    // `coloc_disk_keys` >= 16!), mutate 6 slots in the same D=1 nibble on `mega` (triggers
    // `SPLIT_CHILD_D2_MIN_SLOTS = 4`!), mutate `shared_b4_accts` with partial speculative mismatch!
    let bh2 = keccak256(b"m47-blk2");
    let mut sess = db_v6
        .begin_v2_block_session(db_v6.head_block(), 2, bh2)
        .unwrap();
    let mut blk2_accts = Vec::new();
    let mut blk2_stor = Vec::new();
    for (ci, &c) in coloc_contracts.iter().enumerate() {
        let mut s_muts = Vec::new();
        // 3 slot writes per coloc contract (`> 2` so `coloc_disk_keys` is populated!)
        for j in 0..3u64 {
            s_muts.push((
                test_slot(&format!("m47-c{ci}-new-{j}")),
                Some(U256::from_u64(5000 + j)),
            ));
        }
        blk2_stor.push((c, s_muts));
    }
    let mega_d1_muts: Vec<(SlotHash, Option<U256>)> = (0..6u8)
        .map(|i| {
            let mut sb = [0u8; 32];
            sb[0] = 0x30 | (i % 6); // same D=1 nibble `3`, 6 distinct D=2 nibbles!
            sb[31] = 0xfe;
            (SlotHash(H256(sb)), Some(U256::from_u64(9000 + u64::from(i))))
        })
        .collect();
    blk2_stor.push((mega, mega_d1_muts));

    // Speculatively submit 2 of the shared_b4_accts, then finalize with 3 (mismatch!)
    let mut spec_deltas = Vec::new();
    for (i, &a) in shared_b4_accts[..3].iter().enumerate() {
        let st = AccountState {
            nonce: 100 + i as u64,
            balance: U256::from_u64(8888 + i as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        if i < 2 {
            spec_deltas.push((a, Some(st)));
        }
        blk2_accts.push((a, Some(st)));
    }
    sess.submit_account_deltas(&spec_deltas);
    let r6_2 = sess
        .finish(FlatBlockUpdate {
            parent: db_v6.head_block(),
            block_number: 2,
            block_hash: bh2,
            accounts: blk2_accts.clone(),
            storage: blk2_stor.clone(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let r4_2 = db_v4
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_v4.head_block(),
            block_number: 2,
            block_hash: bh2,
            accounts: blk2_accts,
            storage: blk2_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(r6_2.state_root, r4_2.state_root, "m47 blk2 state_root mismatch");
    db_v6.checkpoint_through(bh2).unwrap();
    assert_eq!(db_v6.verify_inline_merkle_v2().unwrap(), r6_2.state_root);
    assert_v6_anchor_invariants(&db_v6, "m47 final");
    db_v6.shutdown().unwrap();
    db_v4.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone48_pool_admit_straddling_coloc_and_parallel_pub() {
    let dir = std::env::temp_dir().join(format!("ethrexdb-m48-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .auto_checkpoint(true)
        .async_checkpoint(false)
        .checkpoint_lag(4);
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"m48-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let v6_path = dir.join("v6.dat");
    let v4_path = dir.join("v4.dat");
    let db_v6 = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&v6_path).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    let db_v4 = Database::create_v4(
        Arc::new(ethrexdb::PosixFileStore::create_new(&v4_path).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();

    // Seed:
    // - 1 contract with 160 slots concentrated in D=1 nibble `0x4` (straddling multiple 4 KiB
    //   DataV5 leaves -> exercises straddling D=1 CoLocatedSplit leaf prefetch!),
    // - 160 diverse EOAs across >= 80 distinct D=3 buckets (exercises `total_state_anchor_deltas >= 64`
    //   parallel `pub_us` background state-anchor HashMap + OverlayBloom construction!),
    // - 32 additional contracts (exercising `admit_missing_leaves_on_pool` >= 16 leaves on cold reopen!).
    let straddle_contract = test_acct("m48-straddle-d1-coloc");
    let mut seed_accts: Vec<(AccountHash, Option<AccountState>)> = Vec::new();
    let mut seed_stor = Vec::new();

    let st0 = AccountState {
        nonce: 1,
        balance: U256::from_u64(1000),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    seed_accts.push((straddle_contract, Some(st0)));
    let mut straddle_slots = Vec::new();
    // 120 slots in nibble 0x4 (spread across D=2 nibbles 0..15) + 40 slots in other D=1 nibbles
    for i in 0..120u16 {
        let mut sb = [0u8; 32];
        sb[0] = 0x40 | ((i % 16) as u8);
        sb[1] = (i >> 4) as u8;
        sb[31] = (i & 0xff) as u8;
        straddle_slots.push((
            SlotHash(H256(sb)),
            Some(U256([0x11u8.wrapping_add(i as u8); 32])),
        ));
    }
    for i in 0..40u16 {
        let mut sb = [0u8; 32];
        sb[0] = (((i % 15) + 1) as u8) << 4;
        if sb[0] == 0x40 {
            sb[0] = 0x50;
        }
        sb[31] = i as u8;
        straddle_slots.push((SlotHash(H256(sb)), Some(U256::from_u64(100 + u64::from(i)))));
    }
    seed_stor.push((straddle_contract, straddle_slots));

    let extra_contracts: Vec<AccountHash> = (0..32u64)
        .map(|i| test_acct(&format!("m48-extra-c-{i}")))
        .collect();
    for (ci, &c) in extra_contracts.iter().enumerate() {
        seed_accts.push((c, Some(st0)));
        let slots: Vec<(SlotHash, Option<U256>)> = (0..28u64)
            .map(|s| {
                (
                    test_slot(&format!("m48-ec{ci}-s{s}")),
                    Some(U256::from_u64(1000 + s)),
                )
            })
            .collect();
        seed_stor.push((c, slots));
    }
    let eoas: Vec<AccountHash> = (0..160u64)
        .map(|i| test_acct(&format!("m48-eoa-{i}")))
        .collect();
    for (i, &a) in eoas.iter().enumerate() {
        seed_accts.push((
            a,
            Some(AccountState {
                nonce: 1 + i as u64,
                balance: U256::from_u64(5000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }

    let bh1 = keccak256(b"m48-blk1");
    let r6_1 = db_v6
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_v6.head_block(),
            block_number: 1,
            block_hash: bh1,
            accounts: seed_accts.clone(),
            storage: seed_stor.clone(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let r4_1 = db_v4
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_v4.head_block(),
            block_number: 1,
            block_hash: bh1,
            accounts: seed_accts,
            storage: seed_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(r6_1.state_root, r4_1.state_root);
    db_v6.checkpoint_through(bh1).unwrap();
    db_v4.checkpoint_through(bh1).unwrap();

    // Cold reopen v6 so `S3FifoPageCache` starts 100% cold (forces `admit_missing_leaves_on_pool`
    // to fetch & verify >= 20 cold leaves in parallel across `V2WorkerPool`!).
    db_v6.shutdown().unwrap();
    drop(db_v6);
    let db_v6 = Database::open(
        Arc::new(ethrexdb::PosixFileStore::open(&v6_path).unwrap()),
        cfg,
    )
    .unwrap();

    let bh2 = keccak256(b"m48-blk2");
    let mut blk2_accts: Vec<(AccountHash, Option<AccountState>)> = Vec::new();
    let mut blk2_stor = Vec::new();
    for (i, &a) in eoas.iter().enumerate() {
        blk2_accts.push((
            a,
            Some(AccountState {
                nonce: 50 + i as u64,
                balance: U256::from_u64(9999 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }
    let mut s_muts = Vec::new();
    for j in 0..8u8 {
        let mut sb = [0u8; 32];
        sb[0] = 0x40 | (j * 2);
        sb[1] = 0x77;
        sb[31] = 0xaa + j;
        s_muts.push((SlotHash(H256(sb)), Some(U256::from_u64(7000 + u64::from(j)))));
    }
    // Also mutate a second D=1 nibble (`0x5`) so `straddle_contract` enters the split-contract path!
    let mut sb2 = [0u8; 32];
    sb2[0] = 0x51;
    sb2[31] = 0xef;
    s_muts.push((SlotHash(H256(sb2)), Some(U256::from_u64(9999))));
    blk2_stor.push((straddle_contract, s_muts));
    for (ci, &c) in extra_contracts.iter().enumerate() {
        blk2_stor.push((
            c,
            vec![(
                test_slot(&format!("m48-ec{ci}-cold-upd")),
                Some(U256::from_u64(4242 + ci as u64)),
            )],
        ));
    }

    let mut sess = db_v6
        .begin_v2_block_session(db_v6.head_block(), 2, bh2)
        .unwrap();
    sess.submit_account_deltas(&blk2_accts[..32]);
    let r6_2 = sess
        .finish(FlatBlockUpdate {
            parent: db_v6.head_block(),
            block_number: 2,
            block_hash: bh2,
            accounts: blk2_accts.clone(),
            storage: blk2_stor.clone(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let r4_2 = db_v4
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_v4.head_block(),
            block_number: 2,
            block_hash: bh2,
            accounts: blk2_accts,
            storage: blk2_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(r6_2.state_root, r4_2.state_root, "m48 blk2 state_root mismatch");
    db_v6.checkpoint_through(bh2).unwrap();
    assert_eq!(db_v6.verify_inline_merkle_v2().unwrap(), r6_2.state_root);
    assert_v6_anchor_invariants(&db_v6, "m48 final");
    db_v6.shutdown().unwrap();
    db_v4.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone49_parallel_stor_maps_precomputed_bytes_and_sized_slabs() {
    use ethrexdb::codec::rlp_encode_u256_stack;
    use ethrexdb::key::NibblePath;
    use ethrexdb::merkle_v2::{
        compute_summary_from_sorted_accounts, compute_summary_from_sorted_flat,
        compute_summary_from_sorted_slots,
    };

    // 1. Exhaustive parity of right-sized stack slabs across ALL CAP boundaries:
    //    `n in [0, 1, 2, 3, 8, 9, 16, 20, 24, 25, 48, 64]` for BOTH accounts & storage slots!
    for n in [0usize, 1, 2, 3, 8, 9, 16, 20, 24, 25, 48, 64] {
        let mut slots: Vec<(NibblePath, U256)> = (0..n)
            .map(|i| {
                let mut sb = [0u8; 32];
                // Force pure-leaf child branches across 1..=16 nibbles!
                sb[0] = ((i % 16) as u8) << 4 | ((i / 16) as u8);
                sb[1] = (i as u8).wrapping_mul(37);
                sb[31] = i as u8;
                (NibblePath::from_h256(&H256(sb)), U256::from_u64(i as u64 + 1))
            })
            .collect();
        slots.sort_by_key(|(p, _)| *p);
        let flat_slots: Vec<(NibblePath, Vec<u8>)> = slots
            .iter()
            .map(|(p, v)| {
                let mut buf = [0u8; 33];
                (*p, rlp_encode_u256_stack(v, &mut buf).to_vec())
            })
            .collect();
        assert_eq!(
            compute_summary_from_sorted_slots(&slots),
            compute_summary_from_sorted_flat(&flat_slots),
            "m49 slot slab mismatch at n={n}"
        );

        let mut accts: Vec<(NibblePath, AccountState)> = (0..n)
            .map(|i| {
                let mut ab = [0u8; 32];
                ab[0] = ((i % 16) as u8) << 4 | ((i / 16) as u8);
                ab[1] = (i as u8).wrapping_mul(53);
                ab[31] = i as u8;
                (
                    NibblePath::from_h256(&H256(ab)),
                    AccountState {
                        nonce: i as u64 + 1,
                        balance: U256::from_u64((i as u64 + 1) * 1000),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    },
                )
            })
            .collect();
        accts.sort_by_key(|(p, _)| *p);
        let flat_accts: Vec<(NibblePath, Vec<u8>)> = accts
            .iter()
            .map(|(p, a)| (*p, a.encode_rlp()))
            .collect();
        assert_eq!(
            compute_summary_from_sorted_accounts(&accts),
            compute_summary_from_sorted_flat(&flat_accts),
            "m49 account slab mismatch at n={n}"
        );
    }

    // 2. End-to-end Format v6 `V2BlockCommitSession` triggering BOTH `StorMapsJoinGuard`
    //    (`total_stor_anchor_deltas >= 32` across spec hits, SplitChild, SplitChildD2, Whole)
    //    AND `PubMapsJoinGuard` (`total_state_anchor_deltas >= 64`) concurrently with `state_m`!
    let dir = std::env::temp_dir().join(format!("ethrexdb-m49-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .auto_checkpoint(true)
        .async_checkpoint(false)
        .checkpoint_lag(4);
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"m49-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db_v6 = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(dir.join("v6.dat")).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    let db_v4 = Database::create_v4(
        Arc::new(ethrexdb::PosixFileStore::create_new(dir.join("v4.dat")).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();

    let st0 = AccountState {
        nonce: 1,
        balance: U256::from_u64(500),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let contracts: Vec<AccountHash> = (0..20u64)
        .map(|i| test_acct(&format!("m49-c-{i}")))
        .collect();
    let eoas: Vec<AccountHash> = (0..120u64)
        .map(|i| test_acct(&format!("m49-eoa-{i}")))
        .collect();

    let mut seed_accts = Vec::new();
    let mut seed_stor = Vec::new();
    for (ci, &c) in contracts.iter().enumerate() {
        seed_accts.push((c, Some(st0)));
        let slot_cnt = if ci == 0 { 260u64 } else { 40u64 };
        let slots: Vec<(SlotHash, Option<U256>)> = (0..slot_cnt)
            .map(|s| {
                (
                    test_slot(&format!("m49-c{ci}-s{s}")),
                    Some(U256::from_u64(100 + s)),
                )
            })
            .collect();
        seed_stor.push((c, slots));
    }
    for (i, &a) in eoas.iter().enumerate() {
        seed_accts.push((
            a,
            Some(AccountState {
                nonce: 1 + i as u64,
                balance: U256::from_u64(1000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }

    let bh1 = keccak256(b"m49-blk1");
    let r6_1 = db_v6
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_v6.head_block(),
            block_number: 1,
            block_hash: bh1,
            accounts: seed_accts.clone(),
            storage: seed_stor.clone(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let r4_1 = db_v4
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_v4.head_block(),
            block_number: 1,
            block_hash: bh1,
            accounts: seed_accts,
            storage: seed_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(r6_1.state_root, r4_1.state_root);
    db_v6.checkpoint_through(bh1).unwrap();
    db_v4.checkpoint_through(bh1).unwrap();

    // Block 2: Mutate ALL 20 contracts (multiple nibbles on contract 0 + spec hits on contracts 1..4)
    // AND 120 EOAs -> triggers BOTH `StorMapsJoinGuard` AND `PubMapsJoinGuard` concurrently!
    let bh2 = keccak256(b"m49-blk2");
    let mut sess = db_v6
        .begin_v2_block_session(db_v6.head_block(), 2, bh2)
        .unwrap();
    let mut blk2_accts = Vec::new();
    let mut blk2_stor = Vec::new();
    for (ci, &c) in contracts.iter().enumerate() {
        let mut muts = Vec::new();
        let n_muts = if ci == 0 { 24u64 } else { 4u64 };
        for j in 0..n_muts {
            muts.push((
                test_slot(&format!("m49-c{ci}-upd-{j}")),
                Some(U256::from_u64(9000 + j)),
            ));
        }
        if (1..=4).contains(&ci) {
            sess.submit_contract_update(c, None, &muts, false);
        }
        blk2_stor.push((c, muts));
    }
    for (i, &a) in eoas.iter().enumerate() {
        blk2_accts.push((
            a,
            Some(AccountState {
                nonce: 20 + i as u64,
                balance: U256::from_u64(8000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }
    sess.submit_account_deltas(&blk2_accts[..20]);
    let r6_2 = sess
        .finish(FlatBlockUpdate {
            parent: db_v6.head_block(),
            block_number: 2,
            block_hash: bh2,
            accounts: blk2_accts.clone(),
            storage: blk2_stor.clone(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let r4_2 = db_v4
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_v4.head_block(),
            block_number: 2,
            block_hash: bh2,
            accounts: blk2_accts,
            storage: blk2_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(r6_2.state_root, r4_2.state_root, "m49 blk2 state_root mismatch");
    // Verify bloom + overlay reads immediately before checkpoint!
    let snap = db_v6.begin_read(At::Head).unwrap();
    for (ci, &c) in contracts.iter().enumerate() {
        assert_eq!(
            snap.storage(c, test_slot(&format!("m49-c{ci}-upd-0"))).unwrap(),
            Some(U256::from_u64(9000))
        );
    }
    drop(snap);
    db_v6.checkpoint_through(bh2).unwrap();
    assert_eq!(db_v6.verify_inline_merkle_v2().unwrap(), r6_2.state_root);
    assert_v6_anchor_invariants(&db_v6, "m49 final");
    db_v6.shutdown().unwrap();
    db_v4.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone50_zero_encode_overlays_deferred_checkpoint_parity() {
    // Milestone 50: Zero-encode `SubtreeSummary` overlays + deferred single-encode checkpoint
    // folding (`fold_overlays_for_checkpoint_v6`, `fold_overlays_for_checkpoint(..., true)` for
    // v4/v5, and `fold_overlays_for_checkpoint(..., false)` for v2/v3).
    //
    // Exercises:
    // 1. 18 consecutive blocks with `checkpoint_lag = 16` mutating the same mega-contract & state
    //    buckets across multiple uncheckpointed overlays (multi-overlay deduplication + zero-decode
    //    colocated & upper overlay lookups),
    // 2. Co-located <-> `merkle_root` transitions (contract growing 4 -> 36 -> 90 -> 6 slots),
    // 3. `SELFDESTRUCT` + recreate + account deletion inside the SAME 16-block checkpoint window
    //    (verifying wipe/delete barriers discard pre-wipe staged anchors & preserve post-wipe ones),
    // 4. Bit-identical Yellow Paper roots, `get_proof_v2` proofs, `verify_inline_merkle_v2`, and
    //    full disk reopen across Format v6, Format v4 (`use_v4_encoding = true`), and Format v3
    //    (`use_v4_encoding = false`)!
    let dir = std::env::temp_dir().join(format!("ethrexdb-m50-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_v6 = dir.join("v6.dat");
    let p_v4 = dir.join("v4.dat");
    let p_v3 = dir.join("v3.dat");
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .auto_checkpoint(false)
        .async_checkpoint(false);
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"m50-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db_v6 = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_v6).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    let db_v4 = Database::create_v4(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_v4).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    let db_v3 = Database::create_v3(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_v3).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();

    let mega = test_acct("m50-mega");
    let trans = test_acct("m50-transition");
    let wiped = test_acct("m50-wiped-recreated");
    let deleted = test_acct("m50-deleted");
    // 40 accounts sharing the same D=3 prefix (`0x555*`) so state bucket splits & collapses!
    let mut clustered_accts = Vec::new();
    for i in 0..40u64 {
        let mut h = keccak256(format!("m50-cluster-{i}").as_bytes()).0;
        h[0] = 0x55;
        h[1] = 0x50 | ((i as u8) & 0x0f);
        clustered_accts.push(AccountHash(ethrexdb::H256(h)));
    }

    let mk_acct = |nonce: u64| AccountState {
        nonce,
        balance: U256::from_u64(10_000 + nonce * 17),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };

    for blk in 1..=18u64 {
        let bh = keccak256(format!("m50-blk-{blk}").as_bytes());
        type StorUpdate = (AccountHash, Vec<(SlotHash, Option<U256>)>);
        let mut accts: Vec<(AccountHash, Option<AccountState>)> = Vec::new();
        let mut stor: Vec<StorUpdate> = Vec::new();
        let mut wipes: Vec<AccountHash> = Vec::new();

        // Mega contract: seeded with 80 slots on blk 1 (deep MerkleTree), overwritten every block!
        let mut mega_muts = Vec::new();
        if blk == 1 {
            for j in 0..80u64 {
                mega_muts.push((test_slot(&format!("m50-mega-{j}")), Some(U256::from_u64(j + 1))));
            }
            accts.push((mega, Some(mk_acct(1))));
        } else {
            for j in 0..6u64 {
                let idx = (blk * 5 + j) % 80;
                mega_muts.push((
                    test_slot(&format!("m50-mega-{idx}")),
                    Some(U256::from_u64(blk * 100 + j + 1)),
                ));
            }
        }
        stor.push((mega, mega_muts));

        // Transition contract: Inline (4 slots, blk 1) -> CoLocated (24 spread slots, blk 3) ->
        // MerkleTree (24 slots concentrated under nibble 0x0* so D=1 splits & D=0 moves
        // physical_root -> merkle_root on blk 6!) -> Inline collapse (delete clustered slots, blk 10)!
        let clustered_slot = |j: u64| -> SlotHash {
            let mut h = keccak256(format!("m50-tr-n0-{j}").as_bytes()).0;
            h[0] &= 0x0f; // force nibble 0 == 0x0 so >= 21 slots split D=1!
            SlotHash(ethrexdb::H256(h))
        };
        if blk == 1 {
            accts.push((trans, Some(mk_acct(1))));
            stor.push((
                trans,
                (0..4u64)
                    .map(|j| (test_slot(&format!("m50-tr-{j}")), Some(U256::from_u64(j + 10))))
                    .collect(),
            ));
        } else if blk == 3 {
            stor.push((
                trans,
                (4..24u64)
                    .map(|j| (test_slot(&format!("m50-tr-{j}")), Some(U256::from_u64(j + 30))))
                    .collect(),
            ));
        } else if blk == 6 {
            stor.push((
                trans,
                (0..24u64)
                    .map(|j| (clustered_slot(j), Some(U256::from_u64(j + 60))))
                    .collect(),
            ));
        } else if blk == 10 {
            let mut dels: Vec<(SlotHash, Option<U256>)> = (0..24u64)
                .map(|j| (clustered_slot(j), None))
                .collect();
            for j in 6..24u64 {
                dels.push((test_slot(&format!("m50-tr-{j}")), None));
            }
            stor.push((trans, dels));
        } else if blk > 10 {
            stor.push((
                trans,
                vec![(
                    test_slot(&format!("m50-tr-{}", blk % 6)),
                    Some(U256::from_u64(blk * 77)),
                )],
            ));
        }

        // Wiped + recreated & deleted contracts inside the SAME uncheckpointed 18-block window:
        // blk 2: 24 slots under nibble 0x1* (deep MerkleTree + CoLocated anchors staged),
        // blk 5: SELFDESTRUCT + recreate `wiped` with 4 slots (discards staged pre-wipe anchors!),
        // blk 8: grow `wiped` back to 28 slots under nibble 0x2*, blk 12: delete `deleted`!
        let wiped_slot_pre = |j: u64| -> SlotHash {
            let mut h = keccak256(format!("m50-w1-{j}").as_bytes()).0;
            h[0] = 0x10 | (h[0] & 0x0f);
            SlotHash(ethrexdb::H256(h))
        };
        let wiped_slot_post = |j: u64| -> SlotHash {
            let mut h = keccak256(format!("m50-w2-{j}").as_bytes()).0;
            h[0] = 0x20 | (h[0] & 0x0f);
            SlotHash(ethrexdb::H256(h))
        };
        if blk == 2 {
            accts.push((wiped, Some(mk_acct(2))));
            stor.push((
                wiped,
                (0..24u64)
                    .map(|j| (wiped_slot_pre(j), Some(U256::from_u64(j + 200))))
                    .collect(),
            ));
            accts.push((deleted, Some(mk_acct(2))));
            stor.push((
                deleted,
                (0..24u64)
                    .map(|j| (wiped_slot_pre(100 + j), Some(U256::from_u64(j + 300))))
                    .collect(),
            ));
        } else if blk == 5 {
            wipes.push(wiped);
            accts.push((wiped, Some(mk_acct(5))));
            stor.push((
                wiped,
                (0..4u64)
                    .map(|j| (wiped_slot_post(j), Some(U256::from_u64(j + 500))))
                    .collect(),
            ));
        } else if blk == 8 {
            stor.push((
                wiped,
                (4..28u64)
                    .map(|j| (wiped_slot_post(j), Some(U256::from_u64(j + 800))))
                    .collect(),
            ));
        } else if blk == 12 {
            accts.push((deleted, None));
        }

        // Clustered state bucket (`0x555*`): split across D=3/D=4 on blk 1, mutate on odd blocks,
        // delete half on blk 14!
        if blk == 1 {
            for (i, &a) in clustered_accts.iter().enumerate() {
                accts.push((a, Some(mk_acct(i as u64 + 1))));
            }
        } else if blk == 14 {
            for &a in &clustered_accts[..24] {
                accts.push((a, None));
            }
        } else if blk % 2 == 1 {
            let a = clustered_accts[(blk as usize * 3) % clustered_accts.len()];
            accts.push((a, Some(mk_acct(blk * 10))));
        }

        let mut sess = db_v6
            .begin_v2_block_session(db_v6.head_block(), blk, bh)
            .unwrap();
        if !accts.is_empty() {
            sess.submit_account_deltas(&accts[..accts.len().min(8)]);
        }
        for (c, muts) in &stor {
            let is_w = wipes.contains(c);
            sess.submit_contract_update(*c, None, muts, is_w);
        }
        let r6 = sess
            .finish(FlatBlockUpdate {
                parent: db_v6.head_block(),
                block_number: blk,
                block_hash: bh,
                accounts: accts.clone(),
                storage: stor.clone(),
                wiped_storages: wipes.clone(),
            })
            .unwrap();
        let r4 = db_v4
            .commit_flat_v2(FlatBlockUpdate {
                parent: db_v4.head_block(),
                block_number: blk,
                block_hash: bh,
                accounts: accts.clone(),
                storage: stor.clone(),
                wiped_storages: wipes.clone(),
            })
            .unwrap();
        let r3 = db_v3
            .commit_flat_v2(FlatBlockUpdate {
                parent: db_v3.head_block(),
                block_number: blk,
                block_hash: bh,
                accounts: accts,
                storage: stor,
                wiped_storages: wipes,
            })
            .unwrap();
        assert_eq!(r6.state_root, r4.state_root, "m50 v6 vs v4 root mismatch blk {blk}");
        assert_eq!(r6.state_root, r3.state_root, "m50 v6 vs v3 root mismatch blk {blk}");

        // Verify cross-tree promotion (`CoLocated` blk 3 -> `MerkleTree` blk 6) and
        // cryptographic proofs BEFORE checkpoint (blk 6 & blk 11) and at tip (blk 18)!
        if blk == 6 || blk == 11 || blk == 18 {
            let snap = db_v6.begin_read(At::Head).unwrap();
            let slots_to_prove = [
                test_slot("m50-mega-0"),
                wiped_slot_pre(0),
                wiped_slot_post(0),
            ];
            for acct in [mega, trans, wiped, deleted, clustered_accts[30]] {
                let proof = snap.get_proof_v6(acct, &slots_to_prove).unwrap();
                let exp_acct = proof.state.map(|a| a.encode_rlp());
                assert_eq!(
                    verify_mpt_proof(
                        r6.state_root,
                        &NibblePath::from_account(acct),
                        &proof.account_proof,
                    )
                    .unwrap(),
                    exp_acct,
                    "m50 blk {blk} account proof mismatch"
                );
                if let Some(st) = proof.state {
                    for sp in &proof.storage_proofs {
                        let exp_slot = if sp.value.is_zero() {
                            None
                        } else {
                            let mut buf = Vec::new();
                            ethrexdb::codec::rlp_encode_u256(&sp.value, &mut buf);
                            Some(buf)
                        };
                        assert_eq!(
                            verify_mpt_proof(
                                st.storage_root,
                                &NibblePath::from_h256(&sp.slot.0),
                                &sp.proof,
                            )
                            .unwrap(),
                            exp_slot,
                            "m50 blk {blk} storage proof mismatch"
                        );
                    }
                }
            }
        }
    }

    // Force ONE 18-block checkpoint fold on all 3 formats, verify exact wire codecs
    // (wire tag 5 on v6/v4 vs legacy wire tag 4 on v3!), zero zombie anchors for `deleted`,
    // `trans`, and `wiped` pre-wipe nibble 0x1, plus full disk reopen!
    let head_hash = db_v6.head_block().hash;
    let final_root = db_v6.head_block().state_root;
    db_v6.checkpoint_through(head_hash).unwrap();
    db_v4.checkpoint_through(head_hash).unwrap();
    db_v3.checkpoint_through(head_hash).unwrap();
    assert_eq!(db_v6.verify_inline_merkle_v2().unwrap(), final_root);
    assert_eq!(db_v4.verify_inline_merkle_v2().unwrap(), final_root);
    assert_eq!(db_v3.verify_inline_merkle_v2().unwrap(), final_root);
    assert_v6_anchor_invariants(&db_v6, "m50 post-checkpoint");

    // Verify exact durable wire codec tags AND staged wipe/delete barrier cleanup!
    let check_wire_tags = |db: &Database, expect_v4_tag: bool, label: &str| {
        let mut saw_split_state = 0usize;
        let mut saw_split_stor = 0usize;
        let mut inspect = |key: DbKey, val: &[u8]| -> ethrexdb::Result<()> {
            match key.tag {
                KeyTag::StateMerkleAnchor => {
                    let wire_tag = val[0];
                    if wire_tag == 4 || wire_tag == 5 {
                        assert_eq!(
                            wire_tag,
                            if expect_v4_tag { 5 } else { 4 },
                            "{label}: wrong state SplitBranch16 wire tag on {:?}",
                            key.path
                        );
                        saw_split_state += 1;
                    }
                }
                KeyTag::StorageMerkleAnchor => {
                    assert!(val.len() >= 9, "{label}: truncated storage anchor");
                    let wire_tag = val[8];
                    if wire_tag == 4 || wire_tag == 5 {
                        assert_eq!(
                            wire_tag,
                            if expect_v4_tag { 5 } else { 4 },
                            "{label}: wrong storage SplitBranch16 wire tag on {:?}",
                            key.path
                        );
                        saw_split_stor += 1;
                    }
                    // Deleted owner must have ZERO surviving storage anchors on disk!
                    let del_prefix = NibblePath::from_account(deleted);
                    assert!(
                        !key.path.starts_with(&del_prefix),
                        "{label}: zombie storage anchor for deleted account!"
                    );
                    // Wiped owner's pre-wipe nibble `0x1` D=1 anchor must NOT survive!
                    let wiped_pre_d1 = DbKey::storage_merkle_anchor(
                        wiped,
                        NibblePath::from_nibbles(&[1]).unwrap(),
                    )
                    .unwrap();
                    assert_ne!(
                        key, wiped_pre_d1,
                        "{label}: pre-wipe staged D=1 anchor survived wipe barrier!"
                    );
                    // Demoted `trans` contract (`MerkleTree` on blk 6 -> `CoLocated` on blk 10):
                    // its `D=1` `0x0` child anchor must be deleted on BOTH trees!
                    let tr_d1 = DbKey::storage_merkle_anchor(
                        trans,
                        NibblePath::from_nibbles(&[0]).unwrap(),
                    )
                    .unwrap();
                    assert_ne!(
                        key, tr_d1,
                        "{label}: collapsed trans D=1 0x0 anchor survived!"
                    );
                }
                _ => {}
            }
            Ok(())
        };
        db.visit_durable_entries_streaming(&mut inspect).unwrap();
        if db.is_format_v4() || db.is_format_v5() || db.is_format_v6() {
            db.visit_durable_merkle_entries_streaming(&mut inspect)
                .unwrap();
        }
        assert!(saw_split_state > 0, "{label}: expected split state anchors");
        assert!(saw_split_stor > 0, "{label}: expected split storage anchors");
    };
    check_wire_tags(&db_v6, true, "v6");
    check_wire_tags(&db_v4, true, "v4");
    check_wire_tags(&db_v3, false, "v3");

    db_v6.shutdown().unwrap();
    db_v4.shutdown().unwrap();
    db_v3.shutdown().unwrap();
    drop(db_v6);
    drop(db_v4);
    drop(db_v3);

    let wiped_pre0 = {
        let mut h = keccak256(b"m50-w1-0").0;
        h[0] = 0x10 | (h[0] & 0x0f);
        SlotHash(ethrexdb::H256(h))
    };
    let wiped_post0 = {
        let mut h = keccak256(b"m50-w2-0").0;
        h[0] = 0x20 | (h[0] & 0x0f);
        SlotHash(ethrexdb::H256(h))
    };
    for (label, path) in [("v6", &p_v6), ("v4", &p_v4), ("v3", &p_v3)] {
        let reopened = Database::open(
            Arc::new(ethrexdb::PosixFileStore::open(path).unwrap()),
            cfg,
        )
        .unwrap();
        assert_eq!(reopened.head_block().state_root, final_root, "reopen {label} root");
        assert_eq!(reopened.verify_inline_merkle_v2().unwrap(), final_root, "reopen {label} verify");
        let snap = reopened.begin_read(At::Head).unwrap();
        assert_eq!(snap.storage(wiped, wiped_pre0).unwrap(), None);
        assert_eq!(snap.storage(wiped, wiped_post0).unwrap(), Some(U256::from_u64(500)));
        assert_eq!(snap.account(deleted).unwrap(), None);
        drop(snap);
        reopened.shutdown().unwrap();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone51_compact_anchor_prefix_and_o1_heap_bytes() {
    use ethrexdb::merkle_v2::{MptChildRef, SmallRlp, SubtreeSummary};
    use ethrexdb::{
        AccountHash, AccountState, At, BlockId, CompactAnchorPrefix, Config, Database,
        FlatBlockUpdate, NibblePath, SlotHash, U256,
    };

    // 1. Compile-time & runtime layout invariants: 4-byte `CompactAnchorPrefix`, 36-byte storage
    //    anchor key, and zero-bloat `<= 80 B` `SubtreeSummary`!
    assert_eq!(std::mem::size_of::<CompactAnchorPrefix>(), 4);
    assert_eq!(std::mem::size_of::<(AccountHash, CompactAnchorPrefix)>(), 36);
    assert!(std::mem::size_of::<SubtreeSummary>() <= 80);

    // 2. Exhaustive `CompactAnchorPrefix` roundtrip across depths 0..=7 + overflow rejection at 8.
    assert!(CompactAnchorPrefix::EMPTY.is_empty());
    assert_eq!(CompactAnchorPrefix::EMPTY.len(), 0);
    assert_eq!(CompactAnchorPrefix::EMPTY.bucket_index(), 0);
    assert_eq!(CompactAnchorPrefix::EMPTY.to_nibble_path(), NibblePath::empty());
    let full = NibblePath::from_h256(&keccak256(b"m51-full-key"));
    let mut built = CompactAnchorPrefix::EMPTY;
    for d in 0..=CompactAnchorPrefix::MAX_LEN {
        let np = full.slice(0, d);
        let cp = CompactAnchorPrefix::from_path_prefix(&full, d);
        assert_eq!(cp, built);
        assert_eq!(CompactAnchorPrefix::from_nibble_path(&np), Some(cp));
        assert_eq!(cp.len(), d);
        assert_eq!(cp.to_nibble_path(), np);
        for i in 0..d {
            assert_eq!(cp.get(i), np.get(i));
        }
        let b_idx = cp.bucket_index();
        assert_eq!(CompactAnchorPrefix::from_bucket_index(b_idx, d), cp);
        if d < CompactAnchorPrefix::MAX_LEN {
            built = built.push(full.get(d)).expect("push within MAX_LEN");
        } else {
            assert_eq!(built.push(0xA), None, "push past MAX_LEN=7 must return None");
        }
    }
    assert_eq!(
        CompactAnchorPrefix::from_nibble_path(&full.slice(0, 8)),
        None,
        "len=8 path must return None"
    );

    // 3. O(1) `child_heap_bytes` parity across `into_split16[_v6]_owned`, `encode` (tag 4), and
    //    `encode_v4` (tag 5) with both inline (<=33 B) and heap (>33 B) `SingleLeaf` children!
    let mut children: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
    children[0] = SubtreeSummary::SingleLeaf {
        key: ethrexdb::CompactPath::from_h256(&keccak256(b"m51-inline")),
        value_rlp: SmallRlp::from_slice(&[0xAA; 33]),
    };
    children[1] = SubtreeSummary::SingleLeaf {
        key: ethrexdb::CompactPath::from_h256(&keccak256(b"m51-heap-1")),
        value_rlp: SmallRlp::from_vec(vec![0xBB; 72]),
    };
    children[15] = SubtreeSummary::SingleLeaf {
        key: ethrexdb::CompactPath::from_h256(&keccak256(b"m51-heap-15")),
        value_rlp: SmallRlp::from_vec(vec![0xCC; 96]),
    };
    let heap_box_bytes = std::mem::size_of::<[Option<Arc<[u8]>>; 16]>();
    let expected_child_heap = heap_box_bytes + 72 + 96;
    let children16 = ethrexdb::merkle_v2::SplitChildren16::from_array(children.clone());
    assert_eq!(
        SubtreeSummary::compute_children_heap_bytes(&children16),
        expected_child_heap as u16
    );
    let expected_total_heap =
        16 + std::mem::size_of::<ethrexdb::merkle_v2::SplitChildren16>() + expected_child_heap;
    let base_branch = SubtreeSummary::BranchAt {
        branch_path: ethrexdb::CompactPath::from_nibbles(&[0x1, 0x2, 0x3]).unwrap(),
        branch_ref: MptChildRef::Hash(keccak256(b"m51-branch")),
    };
    for s16 in [
        base_branch.clone().into_split16_owned(children.clone()),
        base_branch.clone().into_split16_v6_owned(children.clone()),
    ] {
        assert_eq!(s16.heap_bytes(), expected_total_heap);
        for (tag, bytes) in [("tag4", s16.encode()), ("tag5", s16.encode_v4())] {
            let dec = SubtreeSummary::decode_for_format(&bytes, true).unwrap();
            assert_eq!(dec, s16, "{tag} equality");
            assert_eq!(
                dec.heap_bytes(),
                expected_total_heap,
                "{tag} decoded O(1) heap_bytes parity"
            );
        }
    }

    // Overflow sentinel parity: two 40,000-byte synthetic leaves (> u16::MAX) still report
    // exact 80,000 child bytes + heap_rlps Box via `u16::MAX` sentinel fallback!
    let mut big_children: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
    big_children[0] = SubtreeSummary::SingleLeaf {
        key: ethrexdb::CompactPath::from_h256(&keccak256(b"m51-big-0")),
        value_rlp: SmallRlp::from_vec(vec![0x11; 40_000]),
    };
    big_children[1] = SubtreeSummary::SingleLeaf {
        key: ethrexdb::CompactPath::from_h256(&keccak256(b"m51-big-1")),
        value_rlp: SmallRlp::from_vec(vec![0x22; 40_000]),
    };
    let big_s16 = base_branch.into_split16_owned(big_children);
    assert_eq!(
        big_s16.heap_bytes(),
        16 + std::mem::size_of::<ethrexdb::merkle_v2::SplitChildren16>() + heap_box_bytes + 80_000
    );

    // 4. End-to-end Format v6 + v4 session/overlay/checkpoint/reopen parity exercising
    //    `CompactAnchorPrefix` overlays, `V2DeepAnchorCache`, and `early_coloc` on small waves
    //    (`1 <= unified_keys.len() < 8`).
    let dir = std::env::temp_dir().join(format!("ethrexdb-m51-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = Config::default()
        .cache_bytes(4 * 1024 * 1024)
        .auto_checkpoint(false);
    let p_v6 = dir.join("v6.dat");
    let p_v4 = dir.join("v4.dat");
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"m51-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db_v6 = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_v6).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    let db_v4 = Database::create_v4(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_v4).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();

    let mega = AccountHash(keccak256(b"m51-mega"));
    let coloc_c = AccountHash(keccak256(b"m51-coloc"));
    let bh1 = keccak256(b"m51-b1");
    let accts1 = vec![
        (mega, Some(AccountState { nonce: 1, ..Default::default() })),
        (coloc_c, Some(AccountState { nonce: 1, ..Default::default() })),
    ];
    // Cluster 24 slots under nibble `0x0*` so `mega` creates an interior `MerkleTree` root (`D=0`)
    // + co-located `D=1 0x0` child, ensuring `unified_keys.len() == 1` (< 8) on cold block 2
    // while `coloc_c` puts a co-located key into `v6_coloc_phys_keys` (`early_coloc` overlap)!
    let mega_slot = |i: u64| {
        let mut h = keccak256(&i.to_le_bytes()).0;
        if i < 24 {
            h[0] &= 0x0f;
        }
        SlotHash(ethrexdb::H256(h))
    };
    let mega_slots: Vec<(SlotHash, Option<U256>)> = (0..40u64)
        .map(|i| (mega_slot(i), Some(U256::from_u64(i + 1))))
        .collect();
    let coloc_slots: Vec<(SlotHash, Option<U256>)> = (0..24u64)
        .map(|i| {
            (
                SlotHash(keccak256(&(10_000 + i).to_le_bytes())),
                Some(U256::from_u64(i + 10)),
            )
        })
        .collect();
    let stor1 = vec![(mega, mega_slots), (coloc_c, coloc_slots)];
    let r1_v6 = db_v6
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_v6.head_block(),
            block_number: 1,
            block_hash: bh1,
            accounts: accts1.clone(),
            storage: stor1.clone(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let r1_v4 = db_v4
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_v4.head_block(),
            block_number: 1,
            block_hash: bh1,
            accounts: accts1,
            storage: stor1,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(r1_v6.state_root, r1_v4.state_root);
    db_v6.checkpoint_through(bh1).unwrap();
    db_v4.checkpoint_through(bh1).unwrap();

    // Cold reopen so block 2 triggers a small `v4_wave` (`unified_keys.len() < 8`) concurrently
    // with `early_coloc` on `coloc_c`!
    db_v6.shutdown().unwrap();
    db_v4.shutdown().unwrap();
    drop(db_v6);
    drop(db_v4);
    let db_v6 = Database::open(Arc::new(ethrexdb::PosixFileStore::open(&p_v6).unwrap()), cfg).unwrap();
    let db_v4 = Database::open(Arc::new(ethrexdb::PosixFileStore::open(&p_v4).unwrap()), cfg).unwrap();

    let bh2 = keccak256(b"m51-b2");
    let accts2 = vec![
        (mega, Some(AccountState { nonce: 2, ..Default::default() })),
        (coloc_c, Some(AccountState { nonce: 2, ..Default::default() })),
    ];
    let s0 = mega_slot(0);
    let c0 = SlotHash(keccak256(&10_000u64.to_le_bytes()));
    let c1 = SlotHash(keccak256(&10_001u64.to_le_bytes()));
    let stor2 = vec![
        (mega, vec![(s0, Some(U256::from_u64(999)))]),
        (coloc_c, vec![(c0, Some(U256::from_u64(888))), (c1, None)]),
    ];
    let sess_v6 = db_v6
        .begin_v2_block_session(db_v6.head_block(), 2, bh2)
        .unwrap();
    let r2_v6 = sess_v6
        .finish(FlatBlockUpdate {
            parent: db_v6.head_block(),
            block_number: 2,
            block_hash: bh2,
            accounts: accts2.clone(),
            storage: stor2.clone(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert!(
        r2_v6.session_telemetry.v4_wave_keys > 0 && r2_v6.session_telemetry.v4_wave_keys < 8,
        "expected small merkle_root wave (1..7 keys) to trigger lowered early_coloc guard, got {}",
        r2_v6.session_telemetry.v4_wave_keys
    );
    assert!(
        r2_v6.session_telemetry.coloc_keys > 0,
        "expected early_coloc to queue co-located keys concurrently with small v4_wave"
    );
    let r2_v4 = db_v4
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_v4.head_block(),
            block_number: 2,
            block_hash: bh2,
            accounts: accts2,
            storage: stor2,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(r2_v6.state_root, r2_v4.state_root, "block 2 v6 vs v4 parity");
    db_v6.checkpoint_through(bh2).unwrap();
    db_v4.checkpoint_through(bh2).unwrap();
    assert_eq!(db_v6.verify_inline_merkle_v2().unwrap(), r2_v6.state_root);
    assert_eq!(db_v4.verify_inline_merkle_v2().unwrap(), r2_v4.state_root);
    assert_eq!(db_v6.begin_read(At::Head).unwrap().storage(coloc_c, c1).unwrap(), None);

    db_v6.shutdown().unwrap();
    db_v4.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bftree_hot_storage_bucket_cache_soundness_reorg_wipe_and_hit_parity() {
    let dir = std::env::temp_dir().join(format!(
        "ethrexdb-bftree-hot-subtrees-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let p_hot = dir.join("hot.db");
    let p_ref = dir.join("ref.db");
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"bftree-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let base_cfg = Config {
        cache_bytes: 2 * 1024 * 1024,
        row_cache_bytes: 0,
        owner_gen_cache_bytes: 0,
        hot_subtree_cache_bytes: 0,
        auto_hot_subtree_cache: false,
        auto_checkpoint: false,
        async_checkpoint: false,
        ring_capacity: 16,
        ..Default::default()
    };
    let hot_cfg = base_cfg.hot_subtree_cache_bytes_strict(256 * 1024);

    let db_hot = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_hot).unwrap()),
        hot_cfg,
        genesis,
    )
    .unwrap();
    let db_ref = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_ref).unwrap()),
        base_cfg,
        genesis,
    )
    .unwrap();

    // 1. Seed three distinct contracts:
    //    - `unsplit_c`: 8 slots (unsplit D = 0 multi-slot bucket)
    //    - `mega_c`: 128 slots across 16 D = 1 buckets (~8 slots each -> unsplit D = 1 buckets!)
    //    - `wipe_c`: 10 slots (will be SELFDESTRUCT / wiped + recreated with bumped generation)
    let unsplit_c = test_acct("bftree-unsplit-c");
    let mega_c = test_acct("bftree-mega-c");
    let wipe_c = test_acct("bftree-wipe-c");

    let unsplit_slots: Vec<SlotHash> = (0..8u64)
        .map(|i| SlotHash(keccak256(&[b"u".as_slice(), &i.to_le_bytes()].concat())))
        .collect();
    let mega_slots: Vec<SlotHash> = (0..128u64)
        .map(|i| {
            let mut h = keccak256(&[b"m".as_slice(), &i.to_le_bytes()].concat()).0;
            // Distribute deterministically: 8 slots per D = 1 nibble (0x0..0xf).
            h[0] = (((i % 16) as u8) << 4) | (h[0] & 0x0f);
            SlotHash(H256(h))
        })
        .collect();
    let wipe_slots: Vec<SlotHash> = (0..10u64)
        .map(|i| SlotHash(keccak256(&[b"w".as_slice(), &i.to_le_bytes()].concat())))
        .collect();

    type StorageUpdates = Vec<(AccountHash, Vec<(SlotHash, Option<U256>)>)>;
    let commit_both = |block_number: u64,
                       bh: H256,
                       accounts: Vec<(AccountHash, Option<AccountState>)>,
                       storage: StorageUpdates,
                       wiped_storages: Vec<AccountHash>|
     -> H256 {
        let r_hot = db_hot
            .commit_flat_v2(FlatBlockUpdate {
                parent: db_hot.head_block(),
                block_number,
                block_hash: bh,
                accounts: accounts.clone(),
                storage: storage.clone(),
                wiped_storages: wiped_storages.clone(),
            })
            .unwrap();
        let r_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: db_ref.head_block(),
                block_number,
                block_hash: bh,
                accounts,
                storage,
                wiped_storages,
            })
            .unwrap();
        assert_eq!(
            r_hot.state_root, r_ref.state_root,
            "block {block_number}: HotStorageBucketCache root diverged from uncached reference"
        );
        r_hot.state_root
    };

    let verify_proofs_parity = |label: &str, expected_root: H256, check_slots: &[(AccountHash, Vec<SlotHash>)]| {
        let s_hot = db_hot.begin_read(At::Head).unwrap();
        let s_ref = db_ref.begin_read(At::Head).unwrap();
        assert_eq!(s_hot.state_root(), expected_root, "{label}: hot root");
        assert_eq!(s_ref.state_root(), expected_root, "{label}: ref root");
        for (acct, slots) in check_slots {
            let p_hot = s_hot.get_proof_v6(*acct, slots).unwrap();
            let p_ref = s_ref.get_proof_v6(*acct, slots).unwrap();
            assert_eq!(p_hot, p_ref, "{label}: proof mismatch for {acct:?}");
            let expected_acct_rlp = p_hot.state.map(|a| a.encode_rlp());
            assert_eq!(
                verify_mpt_proof(
                    expected_root,
                    &NibblePath::from_account(*acct),
                    &p_hot.account_proof,
                )
                .unwrap_or_else(|e| panic!("{label}: account MPT proof failed: {e}")),
                expected_acct_rlp,
                "{label}: account MPT proof value mismatch"
            );
            if let Some(a) = p_hot.state {
                for sp in &p_hot.storage_proofs {
                    let expected_slot_rlp = (!sp.value.is_zero()).then(|| {
                        let mut buf = [0u8; 33];
                        ethrexdb::codec::rlp_encode_u256_stack(&sp.value, &mut buf).to_vec()
                    });
                    assert_eq!(
                        verify_mpt_proof(
                            a.storage_root,
                            &NibblePath::from_h256(&sp.slot.0),
                            &sp.proof,
                        )
                        .unwrap_or_else(|e| panic!("{label}: storage MPT proof failed: {e}")),
                        expected_slot_rlp,
                        "{label}: storage MPT proof value mismatch"
                    );
                }
            }
        }
    };

    // Block 1: Initial durable state -> checkpoint to disk.generation = 1.
    let bh1 = keccak256(b"bftree-b1");
    let r1 = commit_both(
        1,
        bh1,
        vec![
            (unsplit_c, Some(AccountState { nonce: 1, balance: u256_wei(10), ..Default::default() })),
            (mega_c, Some(AccountState { nonce: 1, balance: u256_wei(20), ..Default::default() })),
            (wipe_c, Some(AccountState { nonce: 1, balance: u256_wei(30), ..Default::default() })),
        ],
        vec![
            (
                unsplit_c,
                unsplit_slots
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| (s, Some(U256::from_u64(100 + i as u64))))
                    .collect(),
            ),
            (
                mega_c,
                mega_slots
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| (s, Some(U256::from_u64(1_000 + i as u64))))
                    .collect(),
            ),
            (
                wipe_c,
                wipe_slots
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| (s, Some(U256::from_u64(2_000 + i as u64))))
                    .collect(),
            ),
        ],
        Vec::new(),
    );
    db_hot.checkpoint_through(bh1).unwrap();
    db_ref.checkpoint_through(bh1).unwrap();
    assert_eq!(db_hot.verify_inline_merkle_v2().unwrap(), r1);

    // Block 2 (live overlay #1): First warm miss on unsplit_c, mega_c buckets (nib 0 & 1), wipe_c -> populates cache!
    let bh2 = keccak256(b"bftree-b2");
    let r2 = commit_both(
        2,
        bh2,
        vec![
            (unsplit_c, Some(AccountState { nonce: 2, balance: u256_wei(11), ..Default::default() })),
            (mega_c, Some(AccountState { nonce: 2, balance: u256_wei(21), ..Default::default() })),
            (wipe_c, Some(AccountState { nonce: 2, balance: u256_wei(31), ..Default::default() })),
        ],
        vec![
            (unsplit_c, vec![(unsplit_slots[0], Some(U256::from_u64(999)))]),
            (
                mega_c,
                vec![
                    (mega_slots[0], Some(U256::from_u64(8_001))),
                    (mega_slots[1], Some(U256::from_u64(8_002))),
                ],
            ),
            (wipe_c, vec![(wipe_slots[0], Some(U256::from_u64(7_001)))]),
        ],
        Vec::new(),
    );
    let st_after_b2 = db_hot.hot_subtree_cache_stats();
    assert!(
        st_after_b2.inserts >= 3,
        "expected HotStorageBucketCache inserts for unsplit D=0/D=1 buckets, got {st_after_b2:?}"
    );
    assert!(st_after_b2.used_bytes <= st_after_b2.budget_bytes);

    // Block 3 (live overlay #2 on top of Block 2): Repeated updates MUST HIT cache & skip prefetch!
    let bh3 = keccak256(b"bftree-b3");
    let r3 = commit_both(
        3,
        bh3,
        vec![
            (unsplit_c, Some(AccountState { nonce: 3, balance: u256_wei(12), ..Default::default() })),
            (mega_c, Some(AccountState { nonce: 3, balance: u256_wei(22), ..Default::default() })),
        ],
        vec![
            (
                unsplit_c,
                vec![
                    (unsplit_slots[1], Some(U256::from_u64(1_111))),
                    (unsplit_slots[2], None),
                ],
            ),
            (
                mega_c,
                vec![
                    (mega_slots[16], Some(U256::from_u64(9_001))), // same D=1 nib 0 bucket as mega_slots[0]
                    (mega_slots[17], None),                         // same D=1 nib 1 bucket as mega_slots[1]
                ],
            ),
        ],
        Vec::new(),
    );
    let st_after_b3 = db_hot.hot_subtree_cache_stats();
    assert!(
        st_after_b3.hits >= 3,
        "expected measurable HotStorageBucketCache hits avoiding physical_root scans, got {st_after_b3:?}"
    );
    assert!(
        st_after_b3.prefetch_skips >= 1,
        "expected stor_ranges prefetch skips on cached unsplit buckets, got {st_after_b3:?}"
    );
    verify_proofs_parity(
        "block3",
        r3,
        &[
            (unsplit_c, vec![unsplit_slots[0], unsplit_slots[1], unsplit_slots[2]]),
            (mega_c, vec![mega_slots[0], mega_slots[16], mega_slots[17]]),
            (wipe_c, vec![wipe_slots[0], wipe_slots[1]]),
        ],
    );

    // Reorg / rollback Block 3 -> Block 2, then commit competing fork Block 3b!
    db_hot.rollback(1).unwrap();
    db_ref.rollback(1).unwrap();
    assert_eq!(db_hot.head_block().state_root, r2);
    let bh3b = keccak256(b"bftree-b3b");
    let r3b = commit_both(
        3,
        bh3b,
        vec![
            (unsplit_c, Some(AccountState { nonce: 30, balance: u256_wei(13), ..Default::default() })),
            (mega_c, Some(AccountState { nonce: 30, balance: u256_wei(23), ..Default::default() })),
        ],
        vec![
            (unsplit_c, vec![(unsplit_slots[3], Some(U256::from_u64(3_333)))]),
            (mega_c, vec![(mega_slots[32], Some(U256::from_u64(4_444)))]),
        ],
        Vec::new(),
    );
    verify_proofs_parity(
        "block3b-reorg",
        r3b,
        &[
            (unsplit_c, vec![unsplit_slots[0], unsplit_slots[2], unsplit_slots[3]]),
            (mega_c, vec![mega_slots[0], mega_slots[17], mega_slots[32]]),
        ],
    );

    // Block 4: SELFDESTRUCT / storage wipe + same-block recreate on `wipe_c` (bumps storage_generation!).
    let bh4 = keccak256(b"bftree-b4-wipe");
    let new_wipe_slots: Vec<SlotHash> = (100..104u64)
        .map(|i| SlotHash(keccak256(&[b"wn".as_slice(), &i.to_le_bytes()].concat())))
        .collect();
    let r4 = commit_both(
        4,
        bh4,
        vec![(
            wipe_c,
            Some(AccountState {
                nonce: 1,
                balance: u256_wei(99),
                ..Default::default()
            }),
        )],
        vec![(
            wipe_c,
            new_wipe_slots
                .iter()
                .enumerate()
                .map(|(i, &s)| (s, Some(U256::from_u64(50_000 + i as u64))))
                .collect(),
        )],
        vec![wipe_c],
    );

    // Block 5: Touch `wipe_c` AGAIN while the wipe is STILL in live overlays (plus `unsplit_c`).
    let bh5 = keccak256(b"bftree-b5-post-wipe-ov");
    let r5 = commit_both(
        5,
        bh5,
        vec![
            (wipe_c, Some(AccountState { nonce: 2, balance: u256_wei(100), ..Default::default() })),
            (unsplit_c, Some(AccountState { nonce: 31, balance: u256_wei(14), ..Default::default() })),
        ],
        vec![
            (wipe_c, vec![(new_wipe_slots[0], Some(U256::from_u64(55_555)))]),
            (unsplit_c, vec![(unsplit_slots[4], Some(U256::from_u64(44_444)))]),
        ],
        Vec::new(),
    );
    let _ = r4;
    verify_proofs_parity(
        "block5-post-wipe",
        r5,
        &[
            (wipe_c, vec![wipe_slots[0], wipe_slots[5], new_wipe_slots[0], new_wipe_slots[1]]),
            (unsplit_c, vec![unsplit_slots[0], unsplit_slots[3], unsplit_slots[4]]),
        ],
    );

    // Pin BOTH an MVCC read snapshot AND a `V2BlockCommitSession` at Block 5 (holding a pinned
    // pre-checkpoint `ReadSnapshot` at `disk.generation == 1`) BEFORE checkpoint #2!
    let snap_b5 = db_hot.begin_read(At::Head).unwrap();
    let bh6 = keccak256(b"bftree-b6");
    let sess_pre_ckpt = db_hot
        .begin_v2_block_session(db_hot.head_block(), 6, bh6)
        .unwrap();
    assert_eq!(snap_b5.state_root(), r5);
    assert_eq!(
        snap_b5.storage(unsplit_c, unsplit_slots[4]).unwrap(),
        Some(U256::from_u64(44_444))
    );
    assert_eq!(snap_b5.storage(wipe_c, wipe_slots[0]).unwrap(), None);
    assert_eq!(
        snap_b5.storage(wipe_c, new_wipe_slots[0]).unwrap(),
        Some(U256::from_u64(55_555))
    );

    // Checkpoint #2 through Block 5 -> advances epoch (`disk_gen: 1 -> 2`), invalidates touched
    // prefixes & wiped owner while populating `prev_epoch_dirty` for `disk_gen == 1`!
    db_hot.checkpoint_through(bh5).unwrap();
    db_ref.checkpoint_through(bh5).unwrap();
    let st_after_ckpt2 = db_hot.hot_subtree_cache_stats();
    assert!(
        st_after_ckpt2.invalidations > 0,
        "expected checkpoint epoch invalidations, got {st_after_ckpt2:?}"
    );

    // Refill `HotStorageBucketCache` at `disk_gen == 2` with post-checkpoint Block-5 durable
    // buckets for `unsplit_c` & `wipe_c` via a temporary commit + rollback, then finish the
    // pinned pre-checkpoint `sess_pre_ckpt` (`disk_gen == 1`) to directly exercise
    // `scan_and_merge_storage_prefix_with_scratch` on a pinned pre-checkpoint snapshot after
    // checkpoint + post-checkpoint cache refill!
    let bh6_refill = keccak256(b"bftree-b6-refill");
    db_hot
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_hot.head_block(),
            block_number: 6,
            block_hash: bh6_refill,
            accounts: vec![
                (unsplit_c, Some(AccountState { nonce: 99, balance: u256_wei(99), ..Default::default() })),
                (wipe_c, Some(AccountState { nonce: 99, balance: u256_wei(99), ..Default::default() })),
            ],
            storage: vec![
                (unsplit_c, vec![(unsplit_slots[7], Some(U256::from_u64(999_999)))]),
                (wipe_c, vec![(new_wipe_slots[3], Some(U256::from_u64(888_888)))]),
            ],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db_hot.rollback(1).unwrap();

    // Block 6: Finish `sess_pre_ckpt` (pinned at `disk_gen == 1`) mutating `unsplit_c`, `wipe_c`,
    // and an untouched `mega_c` bucket, and verify 100% bit-identical state root vs `db_ref`!
    let b6_accts = vec![
        (unsplit_c, Some(AccountState { nonce: 32, balance: u256_wei(15), ..Default::default() })),
        (wipe_c, Some(AccountState { nonce: 3, balance: u256_wei(101), ..Default::default() })),
        (mega_c, Some(AccountState { nonce: 31, balance: u256_wei(24), ..Default::default() })),
    ];
    let b6_stor = vec![
        (unsplit_c, vec![(unsplit_slots[4], Some(U256::from_u64(66_666)))]),
        (wipe_c, vec![(new_wipe_slots[1], Some(U256::from_u64(77_777)))]),
        (mega_c, vec![(mega_slots[2], Some(U256::from_u64(88_888)))]),
    ];
    let r6_hot = sess_pre_ckpt
        .finish(FlatBlockUpdate {
            parent: db_hot.head_block(),
            block_number: 6,
            block_hash: bh6,
            accounts: b6_accts.clone(),
            storage: b6_stor.clone(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let r6_ref = db_ref
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_ref.head_block(),
            block_number: 6,
            block_hash: bh6,
            accounts: b6_accts,
            storage: b6_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(
        r6_hot.state_root, r6_ref.state_root,
        "pinned pre-checkpoint session merge diverged after checkpoint + cache refill!"
    );
    db_hot.checkpoint_through(bh6).unwrap();
    db_ref.checkpoint_through(bh6).unwrap();

    // Block 7: Mutate again at new epoch -> warms & hits post-checkpoint buckets cleanly.
    let bh7 = keccak256(b"bftree-b7");
    let r7 = commit_both(
        7,
        bh7,
        vec![
            (unsplit_c, Some(AccountState { nonce: 33, balance: u256_wei(16), ..Default::default() })),
            (wipe_c, Some(AccountState { nonce: 4, balance: u256_wei(102), ..Default::default() })),
        ],
        vec![
            (unsplit_c, vec![(unsplit_slots[5], Some(U256::from_u64(99_999)))]),
            (wipe_c, vec![(new_wipe_slots[2], Some(U256::from_u64(11_111)))]),
        ],
        Vec::new(),
    );
    let bh8 = keccak256(b"bftree-b8");
    let hits_before_b8 = db_hot.hot_subtree_cache_stats().hits;
    let r8 = commit_both(
        8,
        bh8,
        vec![
            (unsplit_c, Some(AccountState { nonce: 34, balance: u256_wei(17), ..Default::default() })),
            (wipe_c, Some(AccountState { nonce: 5, balance: u256_wei(103), ..Default::default() })),
        ],
        vec![
            (unsplit_c, vec![(unsplit_slots[6], Some(U256::from_u64(12_345)))]),
            (wipe_c, vec![(new_wipe_slots[3], Some(U256::from_u64(54_321)))]),
        ],
        Vec::new(),
    );
    assert!(
        db_hot.hot_subtree_cache_stats().hits > hits_before_b8,
        "expected fresh post-checkpoint hits at Block 8"
    );
    let _ = r7;
    verify_proofs_parity(
        "block8",
        r8,
        &[
            (unsplit_c, vec![unsplit_slots[4], unsplit_slots[5], unsplit_slots[6]]),
            (wipe_c, vec![wipe_slots[0], new_wipe_slots[0], new_wipe_slots[1], new_wipe_slots[3]]),
            (mega_c, vec![mega_slots[0], mega_slots[2], mega_slots[32]]),
        ],
    );

    // MVCC verification: pinned pre-checkpoint snapshot `snap_b5` MUST STILL see exact Block 5
    // values & valid Block 5 MPT proofs (zero post-checkpoint contamination!).
    assert_eq!(snap_b5.state_root(), r5);
    assert_eq!(
        snap_b5.storage(unsplit_c, unsplit_slots[4]).unwrap(),
        Some(U256::from_u64(44_444))
    );
    assert_eq!(
        snap_b5.storage(wipe_c, new_wipe_slots[1]).unwrap(),
        Some(U256::from_u64(50_001))
    );
    let p_b5 = snap_b5
        .get_proof_v6(unsplit_c, &[unsplit_slots[4], unsplit_slots[6]])
        .unwrap();
    let b5_acct = p_b5.state.expect("unsplit_c existed at b5");
    assert_eq!(
        verify_mpt_proof(
            r5,
            &NibblePath::from_account(unsplit_c),
            &p_b5.account_proof,
        )
        .expect("pinned MVCC Block 5 account proof must remain valid"),
        Some(b5_acct.encode_rlp())
    );
    for sp in &p_b5.storage_proofs {
        let rlp = (!sp.value.is_zero()).then(|| {
            let mut buf = [0u8; 33];
            ethrexdb::codec::rlp_encode_u256_stack(&sp.value, &mut buf).to_vec()
        });
        assert_eq!(
            verify_mpt_proof(
                b5_acct.storage_root,
                &NibblePath::from_h256(&sp.slot.0),
                &sp.proof,
            )
            .expect("pinned MVCC Block 5 storage proof must remain valid"),
            rlp
        );
    }
    drop(snap_b5);

    // Final checkpoint + full inline-Merkle & allocator verification.
    db_hot.checkpoint_through(bh8).unwrap();
    db_ref.checkpoint_through(bh8).unwrap();
    assert_eq!(db_hot.verify_inline_merkle_v2().unwrap(), r8);
    assert_eq!(db_ref.verify_inline_merkle_v2().unwrap(), r8);
    let audit = db_hot.audit_allocator().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2,
        "zero page leaks"
    );

    // Strict byte budget enforcement under >10x oversubscription on a live Format v6 DB.
    let p_tight = dir.join("tight.db");
    let tight_budget = 16 * 1024; // 16 KiB
    let db_tight = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_tight).unwrap()),
        base_cfg.hot_subtree_cache_bytes_strict(tight_budget),
        genesis,
    )
    .unwrap();
    let mut seed_accts = Vec::with_capacity(240);
    let mut seed_stor = Vec::with_capacity(240);
    let mut touch_accts = Vec::with_capacity(240);
    let mut touch_stor = Vec::with_capacity(240);
    for c in 0..240u64 {
        let a = test_acct(&format!("tight-contract-{c}"));
        let s0 = SlotHash(keccak256(&[b"ts0".as_slice(), &c.to_le_bytes()].concat()));
        let slots: Vec<(SlotHash, Option<U256>)> = (0..8u64)
            .map(|j| {
                let s = if j == 0 {
                    s0
                } else {
                    SlotHash(keccak256(
                        &[b"ts".as_slice(), &c.to_le_bytes(), &j.to_le_bytes()].concat(),
                    ))
                };
                (s, Some(U256::from_u64(c * 100 + j + 1)))
            })
            .collect();
        seed_accts.push((a, Some(AccountState { nonce: 1, ..Default::default() })));
        seed_stor.push((a, slots));
        touch_accts.push((a, Some(AccountState { nonce: 2, ..Default::default() })));
        touch_stor.push((a, vec![(s0, Some(U256::from_u64(999_000 + c)))]));
    }
    let tbh1 = keccak256(b"tight-b1");
    db_tight
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_tight.head_block(),
            block_number: 1,
            block_hash: tbh1,
            accounts: seed_accts,
            storage: seed_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db_tight.checkpoint_through(tbh1).unwrap();
    let tbh2 = keccak256(b"tight-b2");
    let tr2 = db_tight
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_tight.head_block(),
            block_number: 2,
            block_hash: tbh2,
            accounts: touch_accts,
            storage: touch_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let tight_st = db_tight.hot_subtree_cache_stats();
    assert!(
        tight_st.used_bytes <= tight_budget,
        "tight budget violated: used={} > budget={tight_budget}",
        tight_st.used_bytes
    );
    assert!(
        tight_st.evictions > 0,
        "expected SIEVE evictions under 10x oversubscription, got {tight_st:?}"
    );
    db_tight.checkpoint_through(tbh2).unwrap();
    assert_eq!(db_tight.verify_inline_merkle_v2().unwrap(), tr2.state_root);

    db_tight.shutdown().unwrap();
    db_hot.shutdown().unwrap();
    db_ref.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone52_bftree_auto_cache_tiers_preserve_exact_total_budget() {
    const MIB: usize = 1024 * 1024;
    const GIB: usize = 1024 * MIB;

    assert_eq!(
        ethrexdb::HotStorageBucketCache::auto_budget_for_total_cache(GIB),
        64 * MIB
    );
    assert_eq!(
        ethrexdb::HotStorageBucketCache::auto_budget_for_total_cache(2 * GIB - 1),
        64 * MIB
    );
    assert_eq!(
        ethrexdb::HotStorageBucketCache::auto_budget_for_total_cache(2 * GIB),
        128 * MIB
    );
    assert_eq!(
        ethrexdb::HotStorageBucketCache::auto_budget_for_total_cache(3 * GIB),
        256 * MIB
    );
    assert_eq!(
        ethrexdb::HotStorageBucketCache::auto_budget_for_total_cache(4 * GIB),
        256 * MIB
    );

    for (total, expected_hot) in [
        (GIB - 1, 0),
        (GIB, 64 * MIB),
        (2 * GIB, 128 * MIB),
        (4 * GIB, 256 * MIB),
    ] {
        let cfg = Config::default().cache_bytes(total);
        let (p, r, og, hs) = cfg.effective_all_cache_budgets();
        assert_eq!(hs, expected_hot, "total={total}");
        assert_eq!(p + r + og + hs, total, "total RAM must stay exact");
    }

    // Strict 0 disables auto-carving regardless of total cache size.
    let cfg_strict_off = Config::default()
        .cache_bytes(4 * GIB)
        .hot_subtree_cache_bytes_strict(0);
    let (p, r, og, hs) = cfg_strict_off.effective_all_cache_budgets();
    assert_eq!(hs, 0);
    assert_eq!(p + r + og, 4 * GIB);
}

#[test]
fn milestone53_bftree_auth_subtrees_parity_all_edge_cases() {
    let dir = std::env::temp_dir().join(format!(
        "ethrexdb-m53-auth-subtrees-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"m53-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let base_cfg = Config {
        cache_bytes: 8 * 1024 * 1024,
        row_cache_bytes: 0,
        owner_gen_cache_bytes: 0,
        hot_subtree_cache_bytes: 0,
        auto_hot_subtree_cache: false,
        storage_row_cache_bytes: Some(0),
        auto_checkpoint: false,
        async_checkpoint: false,
        ring_capacity: 16,
        ..Config::default()
    };
    let db_ref = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(dir.join("ref.db")).unwrap()),
        base_cfg,
        genesis,
    )
    .unwrap();
    let db_hot = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(dir.join("hot.db")).unwrap()),
        base_cfg.hot_subtree_cache_bytes_strict(256 * 1024),
        genesis,
    )
    .unwrap();

    let mk_slot_in_nib = |tag: &str, nib0: u8, idx: u64| -> SlotHash {
        let mut h = keccak256(&[tag.as_bytes(), &idx.to_le_bytes()].concat()).0;
        h[0] = (nib0 << 4) | (h[0] & 0x0f);
        SlotHash(H256(h))
    };

    let acct_a = test_acct("m53-contract-a-multi");
    let acct_b = test_acct("m53-contract-b-thresh20");
    let acct_c = test_acct("m53-contract-c-collapse");
    let acct_d = test_acct("m53-contract-d-wipe");
    let acct_e = test_acct("m53-contract-e-coloc-split");

    // Seed Contract A: 12 slots spread across nibbles 0..12
    let a_slots: Vec<SlotHash> = (0..12u8)
        .map(|n| mk_slot_in_nib("m53-a", n, n as u64))
        .collect();
    // Seed Contract B: exact `storage_split_threshold` (20) slots!
    let b_slots: Vec<SlotHash> = (0..20u64)
        .map(|i| mk_slot_in_nib("m53-b", (i % 16) as u8, i))
        .collect();
    let b_extra_21 = mk_slot_in_nib("m53-b-extra", 0x0e, 999);
    let b_swap_slot = mk_slot_in_nib("m53-b-swap", 0x0f, 888);
    // Seed Contract C: 6 slots across nibbles 0..6 (for 1-slot clean/dirty & 0-slot collapse)
    let c_slots: Vec<SlotHash> = (0..6u8)
        .map(|n| mk_slot_in_nib("m53-c", n, n as u64))
        .collect();
    // Seed Contract D: 8 slots (for SELFDESTRUCT + recreate)
    let d_slots: Vec<SlotHash> = (0..8u8)
        .map(|n| mk_slot_in_nib("m53-d", n, n as u64))
        .collect();
    // Seed Contract E: 25 slots where nibble 0x0 has 6 slots (creates a D=0 co-located
    // SplitBranch16 whose child nibble 0x0 is an unsplit 6-slot bucket -> exercises coloc+auth!)
    let mut e_slots: Vec<SlotHash> = (0..6u64)
        .map(|i| mk_slot_in_nib("m53-e-n0", 0x0, i))
        .collect();
    for i in 0..19u64 {
        e_slots.push(mk_slot_in_nib("m53-e-rest", ((i % 15) + 1) as u8, i));
    }

    type StorUpdates = Vec<(AccountHash, Vec<(SlotHash, Option<U256>)>)>;
    let commit_both = |blk_num: u64,
                       bh_tag: u64,
                       accounts: Vec<(AccountHash, Option<AccountState>)>,
                       storage: StorUpdates,
                       wiped: Vec<AccountHash>|
     -> (H256, ethrexdb::V2CommitReceipt) {
        let bh = keccak256(&[b"m53-blk".as_slice(), &bh_tag.to_le_bytes()].concat());
        let r_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: db_ref.head_block(),
                block_number: blk_num,
                block_hash: bh,
                accounts: accounts.clone(),
                storage: storage.clone(),
                wiped_storages: wiped.clone(),
            })
            .unwrap();
        let r_hot = db_hot
            .commit_flat_v2(FlatBlockUpdate {
                parent: db_hot.head_block(),
                block_number: blk_num,
                block_hash: bh,
                accounts,
                storage,
                wiped_storages: wiped,
            })
            .unwrap();
        assert_eq!(
            r_hot.state_root, r_ref.state_root,
            "block {blk_num}: M53 Bf-Tree auth root diverged from uncached reference"
        );
        assert_eq!(
            r_hot.updated_storage_roots, r_ref.updated_storage_roots,
            "block {blk_num}: storage roots diverged"
        );
        (bh, r_hot)
    };

    // Block 1: seed all 5 contracts and checkpoint to durable disk_gen = 1.
    let (bh1, _) = commit_both(
        1,
        1,
        vec![
            (acct_a, Some(AccountState { nonce: 1, ..Default::default() })),
            (acct_b, Some(AccountState { nonce: 1, ..Default::default() })),
            (acct_c, Some(AccountState { nonce: 1, ..Default::default() })),
            (acct_d, Some(AccountState { nonce: 1, ..Default::default() })),
            (acct_e, Some(AccountState { nonce: 1, ..Default::default() })),
        ],
        vec![
            (acct_a, a_slots.iter().enumerate().map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 1)))).collect()),
            (acct_b, b_slots.iter().enumerate().map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 100)))).collect()),
            (acct_c, c_slots.iter().enumerate().map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 200)))).collect()),
            (acct_d, d_slots.iter().enumerate().map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 300)))).collect()),
            (acct_e, e_slots.iter().enumerate().map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 400)))).collect()),
        ],
        Vec::new(),
    );
    db_ref.checkpoint_through(bh1).unwrap();
    db_hot.checkpoint_through(bh1).unwrap();

    // Block 2 (warming misses): touch 1 slot in A, B, C, D, and nibble 0 of E -> populates
    // HotStorageBucketCache with precomputed StorageBucketAuth for all 5 buckets (including E's
    // co-located D=1 child bucket)!
    let _ = commit_both(
        2,
        2,
        vec![
            (acct_a, Some(AccountState { nonce: 2, ..Default::default() })),
            (acct_b, Some(AccountState { nonce: 2, ..Default::default() })),
            (acct_c, Some(AccountState { nonce: 2, ..Default::default() })),
            (acct_d, Some(AccountState { nonce: 2, ..Default::default() })),
            (acct_e, Some(AccountState { nonce: 2, ..Default::default() })),
        ],
        vec![
            (acct_a, vec![(a_slots[0], Some(U256::from_u64(10_001)))]),
            (acct_b, vec![(b_slots[0], Some(U256::from_u64(20_001)))]),
            (acct_c, vec![(c_slots[0], Some(U256::from_u64(30_001)))]),
            (acct_d, vec![(d_slots[0], Some(U256::from_u64(40_001)))]),
            (acct_e, vec![(e_slots[0], Some(U256::from_u64(50_001)))]),
        ],
        Vec::new(),
    );
    let st_b2 = db_hot.hot_subtree_cache_stats();
    assert!(
        st_b2.inserts >= 5,
        "expected HotStorageBucketCache inserts for all 5 buckets (including coloc child E), got {st_b2:?}"
    );
    assert!(
        st_b2.fast_hits >= 4,
        "M58-W3 low-fill immediate StorageBucketAuth promotion must produce fast_hits on 1st touch, got {st_b2:?}"
    );
    let used_before_b3 = st_b2.used_bytes;

    // Block 3 (warm auth fast hits WITH overlay-dirty siblings!):
    // - A: 4 dirty nibbles (<= 8 -> fast_hit!) while nibble 0 is overlay-dirty
    // - B: 20-slot bucket receiving overwrite + delete+insert (exact count = 20 -> fast_hit!)
    // - E: co-located D=1 child nibble 0x0 warm hit -> fast_hit!
    let fast_before_b3 = st_b2.fast_hits;
    let (_, rec_b3) = commit_both(
        3,
        3,
        vec![
            (acct_a, Some(AccountState { nonce: 3, ..Default::default() })),
            (acct_b, Some(AccountState { nonce: 3, ..Default::default() })),
            (acct_e, Some(AccountState { nonce: 3, ..Default::default() })),
        ],
        vec![
            (
                acct_a,
                vec![
                    (a_slots[1], Some(U256::from_u64(10_002))),
                    (a_slots[2], None), // delete sibling in overlay!
                    (a_slots[3], Some(U256::from_u64(10_004))),
                ],
            ),
            (
                acct_b,
                vec![
                    (b_slots[1], None),
                    (b_swap_slot, Some(U256::from_u64(20_999))),
                ],
            ),
            (acct_e, vec![(e_slots[1], Some(U256::from_u64(50_002)))]),
        ],
        Vec::new(),
    );
    let st_b3 = db_hot.hot_subtree_cache_stats();
    assert!(
        st_b3.used_bytes >= used_before_b3 && st_b3.used_bytes > 0,
        "expected StorageBucketAuth bytes to remain charged across warm hits: before={used_before_b3}, after={}",
        st_b3.used_bytes
    );
    assert!(
        st_b3.fast_hits >= fast_before_b3 + 3,
        "expected >= 3 O(dirty) auth fast_hits on A, B(20-slot), and E(coloc child), got before={fast_before_b3}, after={st_b3:?}"
    );
    assert!(rec_b3.session_telemetry.hot_fast_hits >= 3);

    // Block 4:
    // - A: > 8 dirty nibbles (10 nibbles dirty -> clean fallback to full SIMD merge!)
    // - C: 1-slot collapse where surviving slot is CLEAN (delete c_slots[0..5], c_slots[5] clean!)
    let _ = commit_both(
        4,
        4,
        vec![
            (acct_a, Some(AccountState { nonce: 4, ..Default::default() })),
            (acct_c, Some(AccountState { nonce: 4, ..Default::default() })),
        ],
        vec![
            (
                acct_a,
                (0..10usize)
                    .map(|i| (a_slots[i], Some(U256::from_u64(11_000 + i as u64))))
                    .collect(),
            ),
            (
                acct_c,
                c_slots[0..5].iter().map(|&s| (s, None)).collect(),
            ),
        ],
        Vec::new(),
    );

    // Block 5:
    // - C: 0-slot collapse (delete remaining c_slots[5] -> Empty!)
    // - B: cross `storage_split_threshold` (20 -> 21 split via b_extra_21!)
    // - D: SELFDESTRUCT (wipe) + recreate with 2 fresh slots!
    let (bh5, _) = commit_both(
        5,
        5,
        vec![
            (acct_b, Some(AccountState { nonce: 5, ..Default::default() })),
            (acct_c, Some(AccountState { nonce: 5, ..Default::default() })),
            (acct_d, Some(AccountState { nonce: 1, ..Default::default() })),
        ],
        vec![
            (acct_b, vec![(b_extra_21, Some(U256::from_u64(21_021)))]),
            (acct_c, vec![(c_slots[5], None)]),
            (
                acct_d,
                vec![
                    (d_slots[0], Some(U256::from_u64(777))),
                    (d_slots[7], Some(U256::from_u64(888))),
                ],
            ),
        ],
        vec![acct_d],
    );

    // Pin a pre-checkpoint snapshot AND session at disk_gen = 1 BEFORE checkpointing Block 5 -> disk_gen = 2!
    let pinned_ref = db_ref.begin_read(At::Head).unwrap();
    let pinned_hot = db_hot.begin_read(At::Head).unwrap();
    assert_eq!(pinned_hot.state_root(), pinned_ref.state_root());
    let bh6_sess = keccak256(b"m53-blk-6-pinned-sess");
    let sess_pre_ckpt = db_hot
        .begin_v2_block_session(db_hot.head_block(), 6, bh6_sess)
        .unwrap();

    db_ref.checkpoint_through(bh5).unwrap();
    db_hot.checkpoint_through(bh5).unwrap();
    assert_eq!(
        db_hot.verify_inline_merkle_v2().unwrap(),
        db_hot.head_block().state_root
    );

    // Refill HotStorageBucketCache at disk_gen = 2 via temporary commit + rollback, then finish
    // the pinned pre-checkpoint session (disk_gen = 1) to verify MVCC isolation on auth fast path!
    let bh6_refill = keccak256(b"m53-blk-6-refill");
    db_hot
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_hot.head_block(),
            block_number: 6,
            block_hash: bh6_refill,
            accounts: vec![
                (acct_a, Some(AccountState { nonce: 77, ..Default::default() })),
                (acct_e, Some(AccountState { nonce: 77, ..Default::default() })),
            ],
            storage: vec![
                (acct_a, vec![(a_slots[10], Some(U256::from_u64(777_010)))]),
                (acct_e, vec![(e_slots[2], Some(U256::from_u64(777_002)))]),
            ],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db_hot.rollback(1).unwrap();

    // Finish pinned pre-checkpoint session (disk_gen = 1) and verify 100% parity against db_ref!
    let b6_accts = vec![
        (acct_a, Some(AccountState { nonce: 6, ..Default::default() })),
        (acct_b, Some(AccountState { nonce: 6, ..Default::default() })),
        (acct_c, Some(AccountState { nonce: 6, ..Default::default() })),
        (acct_d, Some(AccountState { nonce: 2, ..Default::default() })),
        (acct_e, Some(AccountState { nonce: 6, ..Default::default() })),
    ];
    let b6_stor = vec![
        (acct_a, vec![(a_slots[11], Some(U256::from_u64(66_011)))]),
        (acct_b, vec![(b_slots[2], Some(U256::from_u64(66_002)))]),
        (
            acct_c,
            c_slots[0..4]
                .iter()
                .enumerate()
                .map(|(i, &s)| (s, Some(U256::from_u64(600 + i as u64))))
                .collect(),
        ),
        (acct_d, vec![(d_slots[0], Some(U256::from_u64(779)))]),
        (acct_e, vec![(e_slots[3], Some(U256::from_u64(66_003)))]),
    ];
    let r6_hot = sess_pre_ckpt
        .finish(FlatBlockUpdate {
            parent: db_hot.head_block(),
            block_number: 6,
            block_hash: bh6_sess,
            accounts: b6_accts.clone(),
            storage: b6_stor.clone(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let r6_ref = db_ref
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_ref.head_block(),
            block_number: 6,
            block_hash: bh6_sess,
            accounts: b6_accts,
            storage: b6_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(
        r6_hot.state_root, r6_ref.state_root,
        "block 6 (pinned pre-checkpoint session across G->G+1 + refill): root diverged"
    );
    let bh6 = bh6_sess;

    // Verify pinned pre-checkpoint snapshot (disk_gen = 1) still matches reference 100%
    // after checkpoint + post-checkpoint writes & cache inserts!
    for &(acct, slot) in &[
        (acct_a, a_slots[0]),
        (acct_a, a_slots[11]),
        (acct_b, b_extra_21),
        (acct_c, c_slots[0]),
        (acct_d, d_slots[0]),
        (acct_d, d_slots[1]),
        (acct_e, e_slots[0]),
    ] {
        assert_eq!(
            pinned_hot.storage(acct, slot).unwrap(),
            pinned_ref.storage(acct, slot).unwrap(),
            "pinned pre-checkpoint snapshot diverged on ({acct:?}, {slot:?})"
        );
    }
    drop(pinned_hot);
    drop(pinned_ref);

    db_ref.checkpoint_through(bh6).unwrap();
    db_hot.checkpoint_through(bh6).unwrap();

    // Block 7: warm C at disk_gen = 3, then Block 8: 1-slot collapse where surviving slot is DIRTY!
    let _ = commit_both(
        7,
        7,
        vec![(acct_c, Some(AccountState { nonce: 7, ..Default::default() }))],
        vec![(acct_c, vec![(c_slots[0], Some(U256::from_u64(701)))])],
        Vec::new(),
    );
    let _ = commit_both(
        8,
        8,
        vec![(acct_c, Some(AccountState { nonce: 8, ..Default::default() }))],
        vec![(
            acct_c,
            vec![
                (c_slots[0], Some(U256::from_u64(801))), // dirty survivor!
                (c_slots[1], None),
                (c_slots[2], None),
                (c_slots[3], None),
            ],
        )],
        Vec::new(),
    );

    // Rollback 2 blocks (Blocks 7 & 8) and fork onto an alternate Block 7' to verify rollback soundness!
    db_ref.rollback(2).unwrap();
    db_hot.rollback(2).unwrap();
    let (bh_fork, _) = commit_both(
        7,
        107,
        vec![
            (acct_a, Some(AccountState { nonce: 99, ..Default::default() })),
            (acct_c, Some(AccountState { nonce: 99, ..Default::default() })),
        ],
        vec![
            (acct_a, vec![(a_slots[5], Some(U256::from_u64(99_005)))]),
            (acct_c, vec![(c_slots[2], Some(U256::from_u64(99_002)))]),
        ],
        Vec::new(),
    );
    db_ref.checkpoint_through(bh_fork).unwrap();
    db_hot.checkpoint_through(bh_fork).unwrap();
    assert_eq!(
        db_hot.verify_inline_merkle_v2().unwrap(),
        db_hot.head_block().state_root
    );
    assert_eq!(
        db_hot.head_block().state_root,
        db_ref.head_block().state_root
    );
    let final_st = db_hot.hot_subtree_cache_stats();
    assert!(final_st.used_bytes <= 256 * 1024);
    assert!(final_st.fast_hits > 0);

    db_hot.shutdown().unwrap();
    db_ref.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone53_warm_leaf_prefetch_skip_streak_and_resets() {
    let dir = std::env::temp_dir().join(format!(
        "ethrexdb-m53-warm-pref-skip-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"m53-warm-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    // Small cache (< 2 GiB): streak tracks warm low-miss blocks, resets on checkpoint/rollback/
    // clear_cache, and `warm_pref_skip` MUST NEVER activate below 2 GiB (protects 1 GiB SIGMA!).
    let cfg = Config {
        cache_bytes: 8 * 1024 * 1024,
        row_cache_bytes: 0,
        owner_gen_cache_bytes: 0,
        hot_subtree_cache_bytes: 0,
        auto_hot_subtree_cache: false,
        storage_row_cache_bytes: Some(0),
        auto_checkpoint: false,
        async_checkpoint: false,
        ring_capacity: 16,
        ..Config::default()
    }
    .hot_subtree_cache_bytes_strict(256 * 1024);

    let db = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(dir.join("warm.db")).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    assert_eq!(db.warm_low_miss_streak(), 0);

    let acct = test_acct("m53-warm-acct");
    let slots: Vec<SlotHash> = (0..8u64)
        .map(|i| SlotHash(keccak256(&[b"m53-w".as_slice(), &i.to_le_bytes()].concat())))
        .collect();

    // Seed block 1 + checkpoint
    let bh1 = keccak256(b"m53-w-b1");
    db.commit_flat_v2(FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 1,
        block_hash: bh1,
        accounts: vec![(acct, Some(AccountState { nonce: 1, ..Default::default() }))],
        storage: vec![(
            acct,
            slots
                .iter()
                .enumerate()
                .map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 1))))
                .collect(),
        )],
        wiped_storages: Vec::new(),
    })
    .unwrap();
    db.checkpoint_through(bh1).unwrap();
    assert_eq!(
        db.warm_low_miss_streak(),
        0,
        "checkpoint MUST reset warm_low_miss_streak to 0"
    );

    // Commit 6 consecutive warm blocks (0 page misses once hot!)
    for b in 2..=7u64 {
        let bh = keccak256(&[b"m53-w-blk".as_slice(), &b.to_le_bytes()].concat());
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: db.head_block(),
                block_number: b,
                block_hash: bh,
                accounts: vec![(acct, Some(AccountState { nonce: b, ..Default::default() }))],
                storage: vec![(acct, vec![(slots[0], Some(U256::from_u64(1000 + b)))])],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert!(
            !rec.session_telemetry.warm_pref_skip,
            "warm_pref_skip MUST NEVER trigger when page cache < 2 GiB (block {b})"
        );
    }
    assert!(
        db.warm_low_miss_streak() >= 4,
        "expected warm_low_miss_streak >= 4 after consecutive warm blocks, got {}",
        db.warm_low_miss_streak()
    );

    // Account-only block (no storage_work) MUST still report non-zero `hot_used_bytes` (P2 #6)!
    let eoa = test_acct("m53-warm-eoa-only");
    let bh8_eoa = keccak256(b"m53-w-eoa-only");
    let rec_eoa = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 8,
            block_hash: bh8_eoa,
            accounts: vec![(eoa, Some(AccountState { nonce: 1, ..Default::default() }))],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert!(
        rec_eoa.session_telemetry.hot_used_bytes > 0,
        "account-only block must still report live HotStorageBucketCache occupancy"
    );

    // Rollback resets streak to 0
    db.rollback(1).unwrap();
    assert_eq!(
        db.warm_low_miss_streak(),
        0,
        "rollback MUST reset warm_low_miss_streak to 0"
    );

    // Rejected commit (ParentMismatch) MUST NOT advance warm_low_miss_streak (P2 #2)!
    let bad_parent = ethrexdb::BlockId {
        number: 999,
        hash: keccak256(b"m53-bad-parent"),
        state_root: EMPTY_TRIE_HASH,
    };
    let err = db.commit_flat_v2(FlatBlockUpdate {
        parent: bad_parent,
        block_number: 1000,
        block_hash: keccak256(b"m53-bad-child"),
        accounts: vec![(acct, Some(AccountState { nonce: 999, ..Default::default() }))],
        storage: vec![(acct, vec![(slots[0], Some(U256::from_u64(999)))])],
        wiped_storages: Vec::new(),
    });
    assert!(err.is_err());
    assert_eq!(
        db.warm_low_miss_streak(),
        0,
        "rejected commit must not increment warm_low_miss_streak"
    );

    // Re-accumulate streak, then verify clear_cache resets to 0
    for b in 8..=10u64 {
        let bh = keccak256(&[b"m53-w-blk2".as_slice(), &b.to_le_bytes()].concat());
        db.commit_flat_v2(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: b,
            block_hash: bh,
            accounts: vec![(acct, Some(AccountState { nonce: b, ..Default::default() }))],
            storage: vec![(acct, vec![(slots[1], Some(U256::from_u64(2000 + b)))])],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    }
    assert!(db.warm_low_miss_streak() > 0);
    db.clear_cache();
    assert_eq!(
        db.warm_low_miss_streak(),
        0,
        "clear_cache MUST reset warm_low_miss_streak to 0"
    );

    // Cold block right after clear_cache reading > 12 pure-storage leaf pages via session prefetch
    // MUST keep streak == 0 (P1 #1)! Use 8 contracts x 800 slots (6,400 slots -> ~60 pure-storage
    // DataV5 leaf pages that do NOT share pages with `FlatAccount`, >> 12-page warm threshold).
    type ColdStorUpdates = Vec<(AccountHash, Vec<(SlotHash, Option<U256>)>)>;
    let cold_accts: Vec<(AccountHash, Option<AccountState>)> = (0..8u64)
        .map(|c| {
            (
                test_acct(&format!("m53-cold-mega-{c}")),
                Some(AccountState { nonce: 1, ..Default::default() }),
            )
        })
        .collect();
    let cold_stor_seed: ColdStorUpdates = (0..8u64)
        .map(|c| {
            let a = test_acct(&format!("m53-cold-mega-{c}"));
            let s: Vec<(SlotHash, Option<U256>)> = (0..800u64)
                .map(|j| {
                    (
                        SlotHash(keccak256(
                            &[b"m53-cold-m".as_slice(), &c.to_le_bytes(), &j.to_le_bytes()].concat(),
                        )),
                        Some(U256::from_u64(c * 10_000 + j + 1)),
                    )
                })
                .collect();
            (a, s)
        })
        .collect();
    let bh_seed_cold = keccak256(b"m53-seed-cold");
    db.commit_flat_v2(FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 11,
        block_hash: bh_seed_cold,
        accounts: cold_accts,
        storage: cold_stor_seed.clone(),
        wiped_storages: Vec::new(),
    })
    .unwrap();
    db.checkpoint_through(bh_seed_cold).unwrap();
    db.clear_cache();
    let cold_touch_accts: Vec<(AccountHash, Option<AccountState>)> = (0..8u64)
        .map(|c| {
            (
                test_acct(&format!("m53-cold-mega-{c}")),
                Some(AccountState { nonce: 2, ..Default::default() }),
            )
        })
        .collect();
    let cold_touch_stor: ColdStorUpdates = cold_stor_seed
        .iter()
        .enumerate()
        .map(|(c, (a, s))| {
            // Touch 64 slots per contract spanning all 16 nibbles -> forces >12 cold leaf reads!
            let touches: Vec<(SlotHash, Option<U256>)> = s
                .iter()
                .step_by(12)
                .enumerate()
                .map(|(k, &(sh, _))| (sh, Some(U256::from_u64(777_000 + (c * 1000 + k) as u64))))
                .collect();
            (*a, touches)
        })
        .collect();
    let bh_cold_hit = keccak256(b"m53-cold-hit");
    let cold_sess = db
        .begin_v2_block_session(db.head_block(), 12, bh_cold_hit)
        .unwrap();
    cold_sess
        .finish(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 12,
            block_hash: bh_cold_hit,
            accounts: cold_touch_accts,
            storage: cold_touch_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert_eq!(
        db.warm_low_miss_streak(),
        0,
        "cold multi-page leaf reads during prefetch/merkle MUST prevent warm_low_miss_streak increment"
    );
    let last_bh = bh_cold_hit;

    db.checkpoint_through(last_bh).unwrap();
    assert_eq!(db.warm_low_miss_streak(), 0);
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        db.head_block().state_root
    );

    db.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone54_wave1_prefetch_handle_prewarms_anchors_and_auth_buckets_soundly() {
    use ethrexdb::{EthrexSessionPrefetchHandle, EthrexStateStore, hash_address, hash_slot};
    use std::time::{Duration, Instant};

    let dir = std::env::temp_dir().join(format!("ethrexdb-m54-wave1-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let v6_path = dir.join("v6_m54.dat");
    let ref_path = dir.join("v6_m54_ref.dat");
    let nocache_path = dir.join("v6_m54_nocache.dat");

    let cfg_hot = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .hot_subtree_cache_bytes_strict(16 * 1024 * 1024)
        .auto_checkpoint(false);
    let cfg_ref = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .hot_subtree_cache_bytes_strict(0)
        .auto_checkpoint(false);
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"m54-wave1-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };

    let db = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&v6_path).unwrap()),
        cfg_hot,
        genesis,
    )
    .unwrap();
    let db_ref = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&ref_path).unwrap()),
        cfg_ref,
        genesis,
    )
    .unwrap();
    let db_no_hot = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&nocache_path).unwrap()),
        cfg_ref,
        genesis,
    )
    .unwrap();

    // Seed:
    //  - 1 inline D=0 contract (10 slots),
    //  - 1 co-located D=1 contract (36 slots, multiple nibbles with >= 4 slots),
    //  - 1 deep merkle_root D=2 contract (320 slots -> Tag 5 D=0/D=1 in merkle_root + leaf auth),
    //  - 1 contract that will be SELFDESTRUCT/wiped in block 2 (for adversarial Wave-1 hints),
    //  - 1 contract that will be wiped in an uncommitted overlay (block 2) before block 3,
    //  - 1 raw-address contract for EthrexSessionPrefetchHandle testing,
    //  - 28 EOAs sharing a common D=4 prefix (bytes[0..2] = [0xAB, 0xCD]) so Tag 4 D=4 state
    //    anchors are created in merkle_root!
    let acct_inline = test_acct("m54-inline");
    let acct_coloc = test_acct("m54-coloc");
    let acct_mega = test_acct("m54-mega");
    let acct_to_wipe = test_acct("m54-wipe-in-blk2");
    let acct_overlay_wipe = test_acct("m54-wipe-overlay");
    let raw_addr: [u8; 20] = [0x42; 20];
    let acct_raw = hash_address(&raw_addr);

    let mut seed_accts: Vec<(AccountHash, Option<AccountState>)> = vec![
        (acct_inline, Some(AccountState { nonce: 1, balance: U256::from_u64(10), ..Default::default() })),
        (acct_coloc, Some(AccountState { nonce: 2, balance: U256::from_u64(20), ..Default::default() })),
        (acct_mega, Some(AccountState { nonce: 3, balance: U256::from_u64(30), ..Default::default() })),
        (acct_to_wipe, Some(AccountState { nonce: 4, balance: U256::from_u64(40), ..Default::default() })),
        (acct_overlay_wipe, Some(AccountState { nonce: 5, balance: U256::from_u64(50), ..Default::default() })),
        (acct_raw, Some(AccountState { nonce: 6, balance: U256::from_u64(60), ..Default::default() })),
    ];

    let mut shared_d4_accts = Vec::new();
    for i in 0..28u8 {
        let mut h = keccak256(&[b"m54-d4-".as_slice(), &[i]].concat());
        h.0[0] = 0xAB;
        h.0[1] = 0xCD;
        // Share 5 nibbles (`0xABCDE`) so `D = 4` (`0xABCD`) splits to `D = 5` and is stored in
        // `merkle_root` (exercising `V2DeepAnchorCache` `d4_entries` warming!).
        h.0[2] = 0xE0 | (h.0[2] & 0x0f);
        let a = AccountHash(h);
        shared_d4_accts.push(a);
        seed_accts.push((
            a,
            Some(AccountState {
                nonce: 10 + i as u64,
                balance: U256::from_u64(1000 + i as u64),
                ..Default::default()
            }),
        ));
    }

    let inline_slots: Vec<SlotHash> = (0..10u64)
        .map(|i| test_slot(&format!("m54-inl-{i}")))
        .collect();
    // Place 8 slots under nibble 0x1 so co-located child prefix `0x1` has >= 4 slots for auth.
    let mut coloc_slots: Vec<SlotHash> = (0..36u64)
        .map(|i| {
            let mut h = keccak256(&format!("m54-col-{i}").into_bytes());
            if i < 8 {
                h.0[0] = 0x10 | (h.0[0] & 0x0f);
            }
            SlotHash(h)
        })
        .collect();
    coloc_slots.sort();
    coloc_slots.dedup();
    // Place 8 slots under prefix `0x23` in mega so D=2 unsplit leaf bucket has >= 4 slots!
    let mut mega_slots: Vec<SlotHash> = (0..320u64)
        .map(|i| {
            let mut h = keccak256(&format!("m54-mega-{i}").into_bytes());
            if i < 8 {
                h.0[0] = 0x23;
            }
            SlotHash(h)
        })
        .collect();
    mega_slots.sort();
    mega_slots.dedup();

    let wipe_slots: Vec<SlotHash> = (0..12u64)
        .map(|i| test_slot(&format!("m54-wipe-{i}")))
        .collect();
    let overlay_wipe_slots: Vec<SlotHash> = (0..12u64)
        .map(|i| test_slot(&format!("m54-owipe-{i}")))
        .collect();
    let raw_slot_u256s: Vec<U256> = (0..10u64).map(|i| U256::from_u64(100 + i)).collect();
    let raw_slots: Vec<SlotHash> = raw_slot_u256s
        .iter()
        .map(|u| hash_slot(u.as_be_bytes()))
        .collect();

    let seed_storage = vec![
        (acct_inline, inline_slots.iter().enumerate().map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 1)))).collect()),
        (acct_coloc, coloc_slots.iter().enumerate().map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 100)))).collect()),
        (acct_mega, mega_slots.iter().enumerate().map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 1000)))).collect()),
        (acct_to_wipe, wipe_slots.iter().enumerate().map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 2000)))).collect()),
        (acct_overlay_wipe, overlay_wipe_slots.iter().enumerate().map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 3000)))).collect()),
        (acct_raw, raw_slots.iter().enumerate().map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 4000)))).collect()),
    ];

    let h1 = keccak256(b"m54-w1-blk1");
    let u1 = FlatBlockUpdate {
        parent: genesis,
        block_number: 1,
        block_hash: h1,
        accounts: seed_accts,
        storage: seed_storage,
        wiped_storages: Vec::new(),
    };
    let r1 = db.commit_flat_v2(u1.clone()).unwrap();
    let r1_ref = db_ref.commit_flat_v2(u1.clone()).unwrap();
    let r1_no_hot = db_no_hot.commit_flat_v2(u1).unwrap();
    assert_eq!(r1.state_root, r1_ref.state_root);
    assert_eq!(r1.state_root, r1_no_hot.state_root);
    db.checkpoint_through(h1).unwrap();
    db_ref.checkpoint_through(h1).unwrap();
    db_no_hot.checkpoint_through(h1).unwrap();
    db.clear_cache();
    db_no_hot.clear_cache();

    // Fresh post-checkpoint state: HotStorageBucketCache and V2DeepAnchorCache are empty.
    assert_eq!(db.hot_subtree_cache_stats().used_bytes, 0);
    assert_eq!(db.hot_subtree_cache_stats().fast_hits, 0);
    assert_eq!(
        db.v2_deep_anchor_stats().map_or(0, |d| d.storage_entries),
        0
    );

    // Block 2: Start V2BlockCommitSession, submit Wave-1 hints from multiple parallel threads
    // (proving Clone + Send + Sync!) BEFORE `finish()`.
    let h2 = keccak256(b"m54-w1-blk2");
    let sess = db.begin_v2_block_session(db.head_block(), 2, h2).unwrap();
    let handle = sess.prefetch_handle();
    let ethrex_handle = EthrexSessionPrefetchHandle::from(handle.clone());
    assert!(!handle.is_cancelled());
    assert!(!ethrex_handle.is_cancelled());

    let coloc_0x1_slot = coloc_slots
        .iter()
        .copied()
        .find(|s| (s.0.0[0] >> 4) == 0x1)
        .expect("coloc nibble 0x1 slot");
    let mega_0x23_slot = mega_slots
        .iter()
        .copied()
        .find(|s| s.0.0[0] == 0x23)
        .expect("mega prefix 0x23 slot");
    let nonexistent_acct = test_acct("m54-does-not-exist");
    let wrong_stale_slot = test_slot("m54-wrong-slot-never-existed");

    std::thread::scope(|s| {
        let h_a = handle.clone();
        let d4_hint = shared_d4_accts[0];
        let inl_slot = inline_slots[0];
        s.spawn(move || {
            h_a.submit_wave1_hints(
                vec![d4_hint, acct_inline, acct_coloc, acct_mega, nonexistent_acct],
                vec![
                    (acct_inline, inl_slot),
                    (acct_coloc, coloc_0x1_slot),
                    (acct_mega, mega_0x23_slot),
                    (acct_mega, wrong_stale_slot),
                    (nonexistent_acct, wrong_stale_slot),
                ],
            );
        });
        let h_b = handle.clone();
        let inl_slot_dup = inline_slots[0];
        let wipe_s0 = wipe_slots[0];
        s.spawn(move || {
            // Deliberate duplicates + contract that will be wiped in this block!
            h_b.submit_wave1_hints(
                vec![acct_inline, acct_to_wipe],
                vec![(acct_inline, inl_slot_dup), (acct_to_wipe, wipe_s0)],
            );
        });
        let eh = ethrex_handle.clone();
        let raw_u0 = raw_slot_u256s[0];
        s.spawn(move || {
            eh.submit_wave1_hints(vec![raw_addr], vec![(raw_addr, raw_u0)]);
        });
    });

    // Wait (bounded) for background Wave-1 tasks to warm BOTH V2DeepAnchorCache AND ALL 4 target
    // HotStorageBucketCache buckets (inline, coloc, mega, raw) BEFORE `finish()`!
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let hs = db.hot_subtree_cache_stats();
        let ds = db.v2_deep_anchor_stats().unwrap();
        if hs.entries >= 4 && hs.used_bytes > 0 && ds.storage_entries > 0 && ds.d4_entries > 0 {
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let hs_before_finish = db.hot_subtree_cache_stats();
    let ds_before_finish = db.v2_deep_anchor_stats().unwrap();
    assert!(
        hs_before_finish.used_bytes > 0,
        "Wave-1 MUST pre-populate HotStorageBucketCache BEFORE finish() (got {hs_before_finish:?})"
    );
    assert!(
        ds_before_finish.storage_entries > 0,
        "Wave-1 MUST pre-populate V2DeepAnchorCache storage anchors BEFORE finish() (got {ds_before_finish:?})"
    );
    assert!(
        ds_before_finish.d4_entries > 0,
        "Wave-1 MUST pre-populate V2DeepAnchorCache D=4 state anchors BEFORE finish() (got {ds_before_finish:?})"
    );
    assert_eq!(hs_before_finish.fast_hits, 0);

    // Now finish block 2 with actual mutations (including mutating DIFFERENT slots in those
    // pre-warmed buckets, wiping `acct_to_wipe`, and wiping `acct_overlay_wipe` in overlay!).
    let u2 = FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 2,
        block_hash: h2,
        accounts: vec![
            (shared_d4_accts[0], Some(AccountState { nonce: 99, balance: U256::from_u64(9999), ..Default::default() })),
            (acct_to_wipe, Some(AccountState { nonce: 1, balance: U256::from_u64(1), ..Default::default() })),
        ],
        storage: vec![
            (acct_inline, vec![(inline_slots[1], Some(U256::from_u64(777)))]),
            (acct_coloc, vec![(coloc_0x1_slot, Some(U256::from_u64(888)))]),
            (acct_mega, vec![(mega_0x23_slot, Some(U256::from_u64(999)))]),
            (acct_raw, vec![(raw_slots[2], Some(U256::from_u64(555)))]),
            (acct_to_wipe, vec![(wipe_slots[0], Some(U256::from_u64(12345)))]),
        ],
        wiped_storages: vec![acct_to_wipe, acct_overlay_wipe],
    };
    let r2 = sess.finish(u2.clone()).unwrap();
    assert!(
        handle.is_cancelled() && ethrex_handle.is_cancelled(),
        "handle MUST report cancelled immediately after finish()"
    );
    // Submitting after finish() is a fast no-op.
    handle.submit_wave1_hints(vec![acct_inline], vec![(acct_inline, inline_slots[0])]);

    let hs_after_finish = db.hot_subtree_cache_stats();
    assert!(
        hs_after_finish.fast_hits >= 3,
        "Wave-1 pre-computed StorageBucketAuth MUST yield immediate fast_hits on VERY FIRST finish()! got {hs_after_finish:?}"
    );

    let r2_ref = db_ref.commit_flat_v2(u2.clone()).unwrap();
    assert_eq!(
        r2.state_root, r2_ref.state_root,
        "Wave-1 prewarm + adversarial/wiped hints MUST produce bit-identical state_root"
    );

    // Block 3: Test Wave-1 hint on `acct_overlay_wipe` (already wiped in uncommitted overlay!)
    // + test Drop cancellation on an abandoned session.
    let abandoned = db
        .begin_v2_block_session(db.head_block(), 3, keccak256(b"m54-abandoned"))
        .unwrap();
    let abandoned_handle = abandoned.prefetch_handle();
    assert!(!abandoned_handle.is_cancelled());
    drop(abandoned);
    assert!(
        abandoned_handle.is_cancelled(),
        "Dropping V2BlockCommitSession MUST cancel prefetch_handle immediately"
    );

    let h3 = keccak256(b"m54-w1-blk3");
    let sess3 = db.begin_v2_block_session(db.head_block(), 3, h3).unwrap();
    sess3.prefetch_handle().submit_wave1_hints(
        vec![acct_overlay_wipe],
        vec![(acct_overlay_wipe, overlay_wipe_slots[0])],
    );
    let u3 = FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 3,
        block_hash: h3,
        accounts: Vec::new(),
        storage: vec![(acct_overlay_wipe, vec![(overlay_wipe_slots[1], Some(U256::from_u64(42)))])],
        wiped_storages: Vec::new(),
    };
    let r3 = sess3.finish(u3.clone()).unwrap();
    let r3_ref = db_ref.commit_flat_v2(u3).unwrap();
    assert_eq!(r3.state_root, r3_ref.state_root);
    db.checkpoint_through(h3).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), r3.state_root);

    // Verify `< 2 GiB` / disabled HotStorageBucketCache still warms V2DeepAnchorCache cleanly.
    let sess_no_hot = db_no_hot
        .begin_v2_block_session(db_no_hot.head_block(), 2, h2)
        .unwrap();
    sess_no_hot.prefetch_handle().submit_wave1_hints(
        vec![shared_d4_accts[0], acct_mega],
        vec![(acct_mega, mega_0x23_slot)],
    );
    let dl2 = Instant::now() + Duration::from_secs(3);
    loop {
        let ds = db_no_hot.v2_deep_anchor_stats().unwrap();
        if ds.storage_entries > 0 && ds.d4_entries > 0 {
            break;
        }
        if Instant::now() >= dl2 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(db_no_hot.hot_subtree_cache_stats().used_bytes, 0);
    assert!(db_no_hot.v2_deep_anchor_stats().unwrap().storage_entries > 0);
    let r2_no_hot = sess_no_hot.finish(u2).unwrap();
    assert_eq!(r2_no_hot.state_root, r2_ref.state_root);

    // Quick sanity check on EthrexStateStore::begin_v2_block_session -> EthrexSessionPrefetchHandle.
    let store_adapter = EthrexStateStore::new(Arc::new(db));
    let _ = store_adapter.hot_subtree_cache_stats();
    store_adapter.shutdown().unwrap();
    db_ref.shutdown().unwrap();
    db_no_hot.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone54_idle_mempool_prewarm_merkle_working_set_cancel_and_mvcc() {
    use ethrexdb::{At, EthrexStateStore, hash_address, hash_slot};
    use std::sync::atomic::AtomicBool;

    let dir = std::env::temp_dir().join(format!("ethrexdb-m54-idle-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let v6_path = dir.join("v6_m54_idle.dat");
    let ref_path = dir.join("v6_m54_idle_ref.dat");

    let cfg_hot = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .hot_subtree_cache_bytes_strict(16 * 1024 * 1024)
        .auto_checkpoint(false);
    let cfg_ref = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .hot_subtree_cache_bytes_strict(0)
        .auto_checkpoint(false);
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"m54-idle-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };

    let db = Arc::new(
        Database::create_v6(
            Arc::new(ethrexdb::PosixFileStore::create_new(&v6_path).unwrap()),
            cfg_hot,
            genesis,
        )
        .unwrap(),
    );
    let db_ref = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&ref_path).unwrap()),
        cfg_ref,
        genesis,
    )
    .unwrap();
    let store = EthrexStateStore::new(Arc::clone(&db));

    let raw_addr: [u8; 20] = [0x77; 20];
    let acct_raw = hash_address(&raw_addr);
    let acct_mega = test_acct("m54-idle-mega");
    let raw_slot_u256s: Vec<U256> = (0..10u64).map(|i| U256::from_u64(i + 1)).collect();
    let raw_slots: Vec<SlotHash> = raw_slot_u256s
        .iter()
        .map(|u| hash_slot(u.as_be_bytes()))
        .collect();
    let mut mega_slots: Vec<SlotHash> = (0..320u64)
        .map(|i| {
            let mut h = keccak256(&format!("m54-idle-mega-{i}").into_bytes());
            if i < 8 {
                h.0[0] = 0x55;
            }
            SlotHash(h)
        })
        .collect();
    mega_slots.sort();
    mega_slots.dedup();
    let mega_0x55 = mega_slots
        .iter()
        .copied()
        .find(|s| s.0.0[0] == 0x55)
        .unwrap();

    let h1 = keccak256(b"m54-idle-blk1");
    let u1 = FlatBlockUpdate {
        parent: genesis,
        block_number: 1,
        block_hash: h1,
        accounts: vec![
            (acct_raw, Some(AccountState { nonce: 1, balance: U256::from_u64(100), ..Default::default() })),
            (acct_mega, Some(AccountState { nonce: 2, balance: U256::from_u64(200), ..Default::default() })),
        ],
        storage: vec![
            (acct_raw, raw_slots.iter().enumerate().map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 10)))).collect()),
            (acct_mega, mega_slots.iter().enumerate().map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 1000)))).collect()),
        ],
        wiped_storages: Vec::new(),
    };
    let r1 = db.commit_flat_v2(u1.clone()).unwrap();
    let r1_ref = db_ref.commit_flat_v2(u1).unwrap();
    assert_eq!(r1.state_root, r1_ref.state_root);
    db.checkpoint_through(h1).unwrap();
    db_ref.checkpoint_through(h1).unwrap();
    db.clear_cache();

    // 1. Pre-cancelled AtomicBool MUST abort immediately with zero work.
    let pre_cancel = AtomicBool::new(true);
    let cancel_stats = db.prewarm_merkle_working_set(
        &[acct_raw, acct_mega],
        &[(acct_raw, raw_slots[0]), (acct_mega, mega_0x55)],
        Some(&pre_cancel),
    );
    assert!(cancel_stats.cancelled);
    assert_eq!(cancel_stats.accounts_warmed, 0);
    assert_eq!(cancel_stats.auth_buckets_warmed, 0);
    assert_eq!(db.hot_subtree_cache_stats().used_bytes, 0);

    let cancel_addr_stats = store.prewarm_merkle_working_set_addresses(
        &[raw_addr],
        &[(raw_addr, raw_slot_u256s[0])],
        Some(&pre_cancel),
    );
    assert!(cancel_addr_stats.cancelled);
    assert_eq!(cancel_addr_stats.accounts_warmed, 0);

    // 2. Full idle-slot prewarm via Database & EthrexStateStore warms leaves, anchors, AND auth!
    let live_cancel = AtomicBool::new(false);
    let st_hashed = store.prewarm_merkle_working_set(
        &[acct_mega],
        &[(acct_mega, mega_0x55)],
        Some(&live_cancel),
    );
    assert!(!st_hashed.cancelled);
    assert_eq!(st_hashed.accounts_warmed, 1);
    assert_eq!(st_hashed.slots_warmed, 1);
    assert!(st_hashed.storage_anchors_warmed > 0);
    assert!(st_hashed.auth_buckets_warmed > 0);

    let st_addr = store.prewarm_merkle_working_set_addresses(
        &[raw_addr],
        &[(raw_addr, raw_slot_u256s[0])],
        None,
    );
    assert!(!st_addr.cancelled);
    assert_eq!(st_addr.accounts_warmed, 1);
    assert_eq!(st_addr.slots_warmed, 1);
    assert!(st_addr.auth_buckets_warmed > 0);
    assert!(db.hot_subtree_cache_stats().used_bytes > 0);
    assert_eq!(db.hot_subtree_cache_stats().fast_hits, 0);

    // Pin pre-checkpoint MVCC snapshot at block 1 before committing block 2!
    let snap_blk1 = db.begin_read(At::BlockHash(h1)).unwrap();

    // 3. Commit block 2 -> MUST hit pre-computed StorageBucketAuth immediately!
    let h2 = keccak256(b"m54-idle-blk2");
    let u2 = FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 2,
        block_hash: h2,
        accounts: Vec::new(),
        storage: vec![
            (acct_raw, vec![(raw_slots[1], Some(U256::from_u64(9001)))]),
            (acct_mega, vec![(mega_0x55, Some(U256::from_u64(9002)))]),
        ],
        wiped_storages: Vec::new(),
    };
    let r2 = db.commit_flat_v2(u2.clone()).unwrap();
    let r2_ref = db_ref.commit_flat_v2(u2.clone()).unwrap();
    assert_eq!(r2.state_root, r2_ref.state_root);
    assert!(
        db.hot_subtree_cache_stats().fast_hits >= 2,
        "idle prewarm MUST yield immediate fast_hits on first commit"
    );

    // 4. Rollback block 2 -> re-prewarm -> re-commit a different block 2b -> checkpoint G -> G+1
    //    while `snap_blk1` is still pinned!
    db.rollback(1).unwrap();
    db_ref.rollback(1).unwrap();
    let _ = db.prewarm_merkle_working_set(
        &[acct_raw, acct_mega],
        &[(acct_raw, raw_slots[0]), (acct_mega, mega_0x55)],
        None,
    );
    let h2b = keccak256(b"m54-idle-blk2b");
    let u2b = FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 2,
        block_hash: h2b,
        accounts: Vec::new(),
        storage: vec![
            (acct_raw, vec![(raw_slots[2], Some(U256::from_u64(7777)))]),
            (acct_mega, vec![(mega_0x55, Some(U256::from_u64(8888)))]),
        ],
        wiped_storages: Vec::new(),
    };
    let r2b = db.commit_flat_v2(u2b.clone()).unwrap();
    let r2b_ref = db_ref.commit_flat_v2(u2b).unwrap();
    assert_eq!(r2b.state_root, r2b_ref.state_root);

    db.checkpoint_through(h2b).unwrap();
    db_ref.checkpoint_through(h2b).unwrap();

    // Pinned pre-checkpoint snapshot at block 1 MUST remain 100% MVCC-intact!
    assert_eq!(snap_blk1.state_root(), r1.state_root);
    assert_eq!(
        snap_blk1.storage(acct_raw, raw_slots[2]).unwrap(),
        Some(U256::from_u64(12))
    );
    drop(snap_blk1);

    // Post-checkpoint epoch G+1 prewarm MUST repopulate fresh epoch auth buckets cleanly.
    let st_post_ckpt = db.prewarm_merkle_working_set(
        &[acct_raw, acct_mega],
        &[(acct_raw, raw_slots[0]), (acct_mega, mega_0x55)],
        None,
    );
    assert!(st_post_ckpt.auth_buckets_warmed >= 2);

    let h3 = keccak256(b"m54-idle-blk3");
    let u3 = FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 3,
        block_hash: h3,
        accounts: Vec::new(),
        storage: vec![
            (acct_raw, vec![(raw_slots[3], Some(U256::from_u64(3333)))]),
            (acct_mega, vec![(mega_0x55, Some(U256::from_u64(4444)))]),
        ],
        wiped_storages: Vec::new(),
    };
    let r3 = db.commit_flat_v2(u3.clone()).unwrap();
    let r3_ref = db_ref.commit_flat_v2(u3).unwrap();
    assert_eq!(r3.state_root, r3_ref.state_root);
    db.checkpoint_through(h3).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), r3.state_root);

    store.shutdown().unwrap();
    db_ref.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone54_codex_p1_regressions_bounded_scan_budget_and_tiny_hot_cache() {
    let dir = std::env::temp_dir().join(format!("ethrexdb-m54-p1-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_nocache = dir.join("v6_m54_p1_nocache.dat");
    let p_wipe = dir.join("v6_m54_p1_wipe.dat");
    let p_tiny = dir.join("v6_m54_p1_tiny.dat");

    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"m54-p1-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };

    // Build a 1,500-slot split mega-contract (~15+ DataV5 storage leaf pages).
    let mega = test_acct("m54-p1-mega");
    let mega_slots: Vec<SlotHash> = (0..1500u64)
        .map(|i| test_slot(&format!("m54-p1-slot-{i}")))
        .collect();
    let h1 = keccak256(b"m54-p1-blk1");
    let u1 = FlatBlockUpdate {
        parent: genesis,
        block_number: 1,
        block_hash: h1,
        accounts: vec![(
            mega,
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(100),
                ..Default::default()
            }),
        )],
        storage: vec![(
            mega,
            mega_slots
                .iter()
                .enumerate()
                .map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 1))))
                .collect(),
        )],
        wiped_storages: Vec::new(),
    };

    // 1. P1 #1 Trigger A: `cache_bytes(0)` + `hot_subtree_cache` enabled MUST NOT fall back to
    //    unsplit D=0 and scan the entire 1,500-slot durable contract!
    let db_nocache = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_nocache).unwrap()),
        Config::default()
            .cache_bytes(0)
            .hot_subtree_cache_bytes_strict(16 * 1024 * 1024)
            .auto_checkpoint(false),
        genesis,
    )
    .unwrap();
    db_nocache.commit_flat_v2(u1.clone()).unwrap();
    db_nocache.checkpoint_through(h1).unwrap();
    let st_nocache = db_nocache.prewarm_merkle_working_set(&[mega], &[(mega, mega_slots[0])], None);
    assert_eq!(st_nocache.auth_buckets_warmed, 0);
    assert!(
        st_nocache.io_pages <= 12,
        "cache_bytes(0) unresolved D=0 MUST NOT scan full 1,500-slot mega-contract (io_pages={})",
        st_nocache.io_pages
    );
    db_nocache.shutdown().unwrap();

    // 2. P1 #1 Trigger B: Large durable contract wiped & recreated with 4 inline slots in a live
    //    overlay MUST NOT schedule the dead durable contract's full range!
    let db_wipe = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_wipe).unwrap()),
        Config::default()
            .cache_bytes(16 * 1024 * 1024)
            .hot_subtree_cache_bytes_strict(16 * 1024 * 1024)
            .auto_checkpoint(false),
        genesis,
    )
    .unwrap();
    db_wipe.commit_flat_v2(u1).unwrap();
    db_wipe.checkpoint_through(h1).unwrap();
    let h2 = keccak256(b"m54-p1-blk2-wipe");
    db_wipe
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_wipe.head_block(),
            block_number: 2,
            block_hash: h2,
            accounts: vec![(
                mega,
                Some(AccountState {
                    nonce: 2,
                    balance: U256::from_u64(200),
                    ..Default::default()
                }),
            )],
            storage: vec![(
                mega,
                (0..4usize)
                    .map(|i| (mega_slots[i], Some(U256::from_u64(9000 + i as u64))))
                    .collect(),
            )],
            wiped_storages: vec![mega],
        })
        .unwrap();
    db_wipe.clear_cache();
    let st_wipe = db_wipe.prewarm_merkle_working_set(&[mega], &[(mega, mega_slots[0])], None);
    assert_eq!(st_wipe.auth_buckets_warmed, 0);
    assert!(
        st_wipe.io_pages <= 12,
        "overlay-wiped mega-contract MUST NOT scan dead durable contract range (io_pages={})",
        st_wipe.io_pages
    );

    // 3. P1 #2: Massive 20,000-hint Wave-1 burst across 4 threads is strictly bounded by
    //    MAX_WAVE1_HINTS_PER_SESSION and finishes cleanly without backlog hang!
    let h3 = keccak256(b"m54-p1-blk3-burst");
    let sess = db_wipe
        .begin_v2_block_session(db_wipe.head_block(), 3, h3)
        .unwrap();
    let handle = sess.prefetch_handle();
    std::thread::scope(|s| {
        for t in 0..4u64 {
            let h = handle.clone();
            s.spawn(move || {
                let mut accts = Vec::with_capacity(2500);
                let mut slots = Vec::with_capacity(2500);
                for i in 0..2500u64 {
                    let a = test_acct(&format!("m54-burst-{t}-{i}"));
                    let sl = test_slot(&format!("m54-burst-s-{t}-{i}"));
                    accts.push(a);
                    slots.push((a, sl));
                }
                h.submit_wave1_hints(accts, slots);
            });
        }
    });
    let r3 = sess
        .finish(FlatBlockUpdate {
            parent: db_wipe.head_block(),
            block_number: 3,
            block_hash: h3,
            accounts: Vec::new(),
            storage: vec![(mega, vec![(mega_slots[0], Some(U256::from_u64(777)))])],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    assert!(handle.is_cancelled());
    db_wipe.checkpoint_through(h3).unwrap();
    assert_eq!(db_wipe.verify_inline_merkle_v2().unwrap(), r3.state_root);
    db_wipe.shutdown().unwrap();

    // 4. P2 #7: Tiny 1 KiB HotStorageBucketCache accurately reports 0 auth_buckets_warmed when
    //    shard budget rejects admission (never over-reports failed admissions!).
    let db_tiny = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(&p_tiny).unwrap()),
        Config::default()
            .cache_bytes(16 * 1024 * 1024)
            .hot_subtree_cache_bytes_strict(1024)
            .auto_checkpoint(false),
        genesis,
    )
    .unwrap();
    let small_acct = test_acct("m54-tiny-acct");
    let small_slots: Vec<SlotHash> = (0..8u64)
        .map(|i| test_slot(&format!("m54-tiny-s-{i}")))
        .collect();
    let ht1 = keccak256(b"m54-tiny-blk1");
    db_tiny
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: ht1,
            accounts: vec![(
                small_acct,
                Some(AccountState {
                    nonce: 1,
                    ..Default::default()
                }),
            )],
            storage: vec![(
                small_acct,
                small_slots
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 1))))
                    .collect(),
            )],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db_tiny.checkpoint_through(ht1).unwrap();
    let st_tiny =
        db_tiny.prewarm_merkle_working_set(&[small_acct], &[(small_acct, small_slots[0])], None);
    assert_eq!(
        st_tiny.auth_buckets_warmed, 0,
        "1 KiB shard budget MUST reject auth admission and report 0 auth_buckets_warmed"
    );
    assert_eq!(db_tiny.hot_subtree_cache_stats().entries, 0);
    db_tiny.shutdown().unwrap();

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn milestone56_coloc_storage_auth_promotion_and_hot_state_bucket_cache_end_to_end() {
    let dir = std::env::temp_dir().join(format!(
        "ethrexdb-m56-state-coloc-auth-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let genesis = ethrexdb::BlockId {
        number: 0,
        hash: keccak256(b"m56-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };

    // An explicit zero overrides automatic sizing on small nodes.
    let (_, _, _, hot_1g) = Config::default()
        .cache_bytes(1024 * 1024 * 1024)
        .hot_subtree_cache_bytes_strict(0)
        .effective_all_cache_budgets();
    assert_eq!(hot_1g, 0);
    assert_eq!(
        ethrexdb::HotStorageBucketCache::auto_budget_for_total_cache(1024 * 1024 * 1024),
        64 * 1024 * 1024
    );
    assert_eq!(
        ethrexdb::HotStorageBucketCache::auto_budget_for_total_cache(2 * 1024 * 1024 * 1024),
        128 * 1024 * 1024
    );
    assert_eq!(
        ethrexdb::HotStorageBucketCache::auto_budget_for_total_cache(4 * 1024 * 1024 * 1024),
        256 * 1024 * 1024
    );

    let base_cfg = Config {
        cache_bytes: 16 * 1024 * 1024,
        row_cache_bytes: 2 * 1024 * 1024,
        hot_subtree_cache_bytes: 0,
        auto_hot_subtree_cache: false,
        auto_checkpoint: false,
        ..Config::default()
    };

    let db_ref = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(dir.join("ref.db")).unwrap()),
        base_cfg,
        genesis,
    )
    .unwrap();
    let db_hot = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(dir.join("hot.db")).unwrap()),
        base_cfg.hot_subtree_cache_bytes_strict(1024 * 1024), // 768 KiB storage + 256 KiB state
        genesis,
    )
    .unwrap();
    assert_eq!(db_hot.hot_subtree_cache_stats().budget_bytes, 768 * 1024);
    assert_eq!(db_hot.hot_state_cache_stats().budget_bytes, 256 * 1024);
    assert_eq!(db_ref.hot_state_cache_stats().budget_bytes, 0);

    // Build accounts sharing exact 3-nibble prefixes to exercise:
    // - Bucket 0x123: 10 accounts (unsplit D=3 bucket -> HotStateBucketCache + StateBucketAuth!)
    // - Bucket 0x456: 6 accounts (deletion -> 1-account clean collapse -> 0-account Empty collapse!)
    // - Bucket 0x789: 28 accounts with 8 in nibble 0x0 (split D=3 -> D=4 co-located child!)
    let mk_acct_in_pfx = |tag: &str, pfx_nibbles: &[u8], idx: u64| -> AccountHash {
        let mut h = keccak256(&[tag.as_bytes(), &idx.to_le_bytes()].concat()).0;
        for (i, &n) in pfx_nibbles.iter().enumerate() {
            if i.is_multiple_of(2) {
                h[i / 2] = (n << 4) | (h[i / 2] & 0x0f);
            } else {
                h[i / 2] = (h[i / 2] & 0xf0) | (n & 0x0f);
            }
        }
        AccountHash(H256(h))
    };
    let mk_slot_in_nib = |tag: &str, nib0: u8, idx: u64| -> SlotHash {
        let mut h = keccak256(&[tag.as_bytes(), &idx.to_le_bytes()].concat()).0;
        h[0] = (nib0 << 4) | (h[0] & 0x0f);
        SlotHash(H256(h))
    };

    let b123_accts: Vec<AccountHash> = (0..10u64)
        .map(|i| mk_acct_in_pfx("m56-b123", &[0x1, 0x2, 0x3, (i % 10) as u8], i))
        .collect();
    let b456_accts: Vec<AccountHash> = (0..6u64)
        .map(|i| mk_acct_in_pfx("m56-b456", &[0x4, 0x5, 0x6, i as u8], i))
        .collect();
    let mut b789_accts: Vec<AccountHash> = (0..8u64)
        .map(|i| mk_acct_in_pfx("m56-b789-n0", &[0x7, 0x8, 0x9, 0x0, i as u8], i))
        .collect();
    for i in 0..20u64 {
        b789_accts.push(mk_acct_in_pfx(
            "m56-b789-rest",
            &[0x7, 0x8, 0x9, ((i % 15) + 1) as u8],
            i,
        ));
    }

    // Co-located Format v6 split contract (`D = 0` co-located SplitBranch16, child nibble 0x0 has
    // 6 unsplit slots -> exercises the M56 co-located `StorageBucketAuth` promotion fix!).
    let coloc_contract = b123_accts[0];
    let mut coloc_slots: Vec<SlotHash> = (0..6u64)
        .map(|i| mk_slot_in_nib("m56-coloc-n0", 0x0, i))
        .collect();
    for i in 0..19u64 {
        coloc_slots.push(mk_slot_in_nib("m56-coloc-rest", ((i % 15) + 1) as u8, i));
    }

    type StorUpdates = Vec<(AccountHash, Vec<(SlotHash, Option<U256>)>)>;
    let commit_both = |blk_num: u64,
                       bh_tag: u64,
                       accounts: Vec<(AccountHash, Option<AccountState>)>,
                       storage: StorUpdates|
     -> (H256, ethrexdb::V2CommitReceipt) {
        let bh = keccak256(&[b"m56-blk".as_slice(), &bh_tag.to_le_bytes()].concat());
        let r_ref = db_ref
            .commit_flat_v2(FlatBlockUpdate {
                parent: db_ref.head_block(),
                block_number: blk_num,
                block_hash: bh,
                accounts: accounts.clone(),
                storage: storage.clone(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let r_hot = db_hot
            .commit_flat_v2(FlatBlockUpdate {
                parent: db_hot.head_block(),
                block_number: blk_num,
                block_hash: bh,
                accounts,
                storage,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        assert_eq!(
            r_hot.state_root, r_ref.state_root,
            "block {blk_num}: M56 state_root diverged from uncached reference"
        );
        assert_eq!(
            r_hot.updated_storage_roots, r_ref.updated_storage_roots,
            "block {blk_num}: M56 storage_roots diverged"
        );
        (bh, r_hot)
    };

    // Block 1: seed all accounts + coloc_contract storage, then checkpoint so overlays are EMPTY!
    let mut init_accts: Vec<(AccountHash, Option<AccountState>)> = Vec::new();
    for &a in b123_accts
        .iter()
        .chain(b456_accts.iter())
        .chain(b789_accts.iter())
    {
        init_accts.push((
            a,
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(1_000),
                ..Default::default()
            }),
        ));
    }
    let init_stor = vec![(
        coloc_contract,
        coloc_slots
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, Some(U256::from_u64(i as u64 + 1))))
            .collect(),
    )];
    let (bh1, _) = commit_both(1, 1, init_accts, init_stor);
    db_ref.checkpoint_through(bh1).unwrap();
    db_hot.checkpoint_through(bh1).unwrap();

    // Pin a pre-checkpoint snapshot at gen 1 for MVCC isolation verification later.
    let snap_gen1 = db_hot.begin_read(At::Head).unwrap();

    // Block 2 (post-checkpoint empty overlays): touch 1 slot in coloc_contract's D=1 nibble 0x0
    // AND 1 account each in b123, b456, b789[0] (co-located D=4 state child!).
    // Under low-fill (< 50%), BOTH StorageBucketAuth (co-located fix!) AND StateBucketAuth
    // MUST promote immediately and record fast_hits!
    let (bh2, _) = commit_both(
        2,
        2,
        vec![
            (
                coloc_contract,
                Some(AccountState {
                    nonce: 2,
                    balance: U256::from_u64(2_000),
                    ..Default::default()
                }),
            ),
            (
                b456_accts[0],
                Some(AccountState {
                    nonce: 2,
                    balance: U256::from_u64(2_000),
                    ..Default::default()
                }),
            ),
            (
                b789_accts[0],
                Some(AccountState {
                    nonce: 2,
                    balance: U256::from_u64(2_000),
                    ..Default::default()
                }),
            ),
        ],
        vec![(coloc_contract, vec![(coloc_slots[0], Some(U256::from_u64(999)))])],
    );
    let stor_st2 = db_hot.hot_subtree_cache_stats();
    let state_st2 = db_hot.hot_state_cache_stats();
    assert!(
        stor_st2.entries >= 1 && stor_st2.fast_hits >= 1,
        "M56 coloc storage promotion MUST retain entry and immediately produce fast_hit on low-fill, got {stor_st2:?}"
    );
    assert!(
        state_st2.entries >= 3 && state_st2.fast_hits >= 3,
        "M56 HotStateBucketCache MUST retain entries and immediately produce >=3 fast_hits across D=3/D=4/coloc buckets, got {state_st2:?}"
    );

    // Block 3 (with live overlays!): touch sibling slots/accounts -> MUST hit cached StateBucketAuth
    // and StorageBucketAuth cleanly while merging live overlays + sorted_muts!
    let (bh3, _) = commit_both(
        3,
        3,
        vec![
            (
                b123_accts[1],
                Some(AccountState {
                    nonce: 3,
                    balance: U256::from_u64(3_000),
                    ..Default::default()
                }),
            ),
            (
                b789_accts[1],
                Some(AccountState {
                    nonce: 3,
                    balance: U256::from_u64(3_000),
                    ..Default::default()
                }),
            ),
        ],
        vec![(coloc_contract, vec![(coloc_slots[1], Some(U256::from_u64(1_001)))])],
    );
    assert!(db_hot.hot_subtree_cache_stats().fast_hits > stor_st2.fast_hits);
    assert!(db_hot.hot_state_cache_stats().fast_hits > state_st2.fast_hits);

    // Block 4: Exercise 1-account clean collapse + 0-account Empty collapse on b456, AND
    // split-threshold crossing (>16 accounts) on b123!
    let mut b4_accts: Vec<(AccountHash, Option<AccountState>)> = b456_accts[..5]
        .iter()
        .map(|&a| (a, None))
        .collect();
    for extra in 0..12u64 {
        b4_accts.push((
            mk_acct_in_pfx("m56-b123-extra", &[0x1, 0x2, 0x3, ((extra % 6) + 10) as u8], extra),
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(500 + extra),
                ..Default::default()
            }),
        ));
    }
    let _ = commit_both(4, 4, b4_accts, Vec::new());

    // Block 5: Delete the last surviving clean account in b456 -> 0-account Empty collapse!
    let _ = commit_both(5, 5, vec![(b456_accts[5], None)], Vec::new());

    // Reorg / rollback back to Block 3 and commit an alternate Block 4'!
    db_ref.rollback(2).unwrap();
    db_hot.rollback(2).unwrap();
    assert_eq!(db_ref.head_block().hash, bh3);
    assert_eq!(db_hot.head_block().hash, bh3);
    let (bh4_alt, _) = commit_both(
        4,
        404,
        vec![
            (
                b456_accts[2],
                Some(AccountState {
                    nonce: 99,
                    balance: U256::from_u64(99_999),
                    ..Default::default()
                }),
            ),
            (
                b123_accts[2],
                Some(AccountState {
                    nonce: 42,
                    balance: U256::from_u64(42_000),
                    ..Default::default()
                }),
            ),
        ],
        vec![(coloc_contract, vec![(coloc_slots[2], Some(U256::from_u64(2_002)))])],
    );

    // Checkpoint through bh2 (gen 1 -> gen 2) and verify pinned snap_gen1 STILL reads gen 1 data!
    db_ref.checkpoint_through(bh2).unwrap();
    db_hot.checkpoint_through(bh2).unwrap();
    assert_eq!(
        snap_gen1.account(b456_accts[0]).unwrap().unwrap().nonce,
        1,
        "pinned gen 1 snapshot must remain isolated after checkpoint"
    );
    drop(snap_gen1);

    // Checkpoint through bh4_alt (gen 2 -> gen 3), run compaction, then commit Block 5'!
    db_ref.checkpoint_through(bh4_alt).unwrap();
    db_hot.checkpoint_through(bh4_alt).unwrap();
    let _ = db_hot.compact_underfilled_pages(90, 64).unwrap();
    let (bh5_post_compact, rec5) = commit_both(
        5,
        505,
        vec![
            (
                b123_accts[3],
                Some(AccountState {
                    nonce: 7,
                    balance: U256::from_u64(7_777),
                    ..Default::default()
                }),
            ),
            (
                b789_accts[2],
                Some(AccountState {
                    nonce: 7,
                    balance: U256::from_u64(7_777),
                    ..Default::default()
                }),
            ),
        ],
        vec![(coloc_contract, vec![(coloc_slots[3], Some(U256::from_u64(3_003)))])],
    );
    db_ref.checkpoint_through(bh5_post_compact).unwrap();
    db_hot.checkpoint_through(bh5_post_compact).unwrap();
    assert_eq!(db_hot.verify_inline_merkle_v2().unwrap(), rec5.state_root);
    assert_eq!(db_hot.scrub_all_pages().unwrap().state_root, rec5.state_root);
    assert_v6_anchor_invariants(&db_hot, "m56 final");

    db_hot.shutdown().unwrap();
    db_ref.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn page_local_35b_singleton_refs_wire_encoding_savings_and_backwards_compat() {
    use ethrexdb::codec::{AccountState, FlatAccountRow, StorageAnchorLoc};
    use ethrexdb::merkle_v2::{SmallRlp, SubtreeSummary, combine_children};
    use ethrexdb::page::{
        KvPageView, PAGE_SIZE, PageRef, encode_data_v5_page, encoded_data_page_bytes_for_format,
    };

    // Build a D=6 co-located StateMerkleAnchor (`prefix = 0xabcdef`) with 10 singleton accounts
    // and 6 empty children, co-located on the same DataV5 page as all 10 FlatAccount rows.
    let prefix = NibblePath::from_nibbles(&[0xa, 0xb, 0xc, 0xd, 0xe, 0xf]).unwrap();
    let mut children: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
    let mut entries: Vec<(DbKey, Vec<u8>)> = Vec::new();
    let mut acct_states: Vec<(AccountHash, AccountState)> = Vec::new();
    for nib in 0..10u8 {
        let mut h = keccak256(&format!("local-ref-acct-{nib}").into_bytes()).0;
        h[0] = 0xab;
        h[1] = 0xcd;
        h[2] = 0xef;
        h[3] = (nib << 4) | (h[3] & 0x0f);
        let acct = AccountHash(H256(h));
        let st = AccountState {
            nonce: 10 + u64::from(nib),
            balance: U256::from_u64(1_000_000 + u64::from(nib) * 777),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let cpath = ethrexdb::CompactPath::from_packed_checked(&h, 64).unwrap();
        children[nib as usize] = SubtreeSummary::SingleLeaf {
            key: cpath,
            value_rlp: SmallRlp::from_vec(st.encode_rlp()),
        };
        let row = FlatAccountRow {
            storage_generation: 1,
            account: st,
        };
        entries.push((DbKey::flat_account(acct), row.encode_v6(StorageAnchorLoc::Inline)));
        acct_states.push((acct, st));
    }
    let split16 = combine_children(prefix, &children).into_split16_v6_owned(children);
    let canonical_anchor_bytes = split16.encode_v4();
    let anchor_key = DbKey::state_merkle_anchor(prefix).unwrap();
    entries.push((anchor_key, canonical_anchor_bytes.clone()));
    entries.sort_by_key(|(k, _)| *k);

    let slice_refs: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let est_bytes = encoded_data_page_bytes_for_format(true, slice_refs.len(), |i| slice_refs[i]);
    let pref = PageRef::new(42, 1);
    let page = encode_data_v5_page(pref, &slice_refs).expect("encode DataV5 with local refs");
    let view = KvPageView::decode(&page, Some(pref), None, Some(100)).expect("decode DataV5");

    // 1. Exact byte-identical sizing parity!
    assert_eq!(
        est_bytes,
        view.occupied_bytes(),
        "encoded_data_page_bytes_for_format MUST match encode_data_v5_page byte-for-byte"
    );

    // 2. Verify ~78 B saved per singleton (10 singletons => >= 650 B saved on this single page!).
    let legacy_anchor_len = canonical_anchor_bytes.len();
    let page_without_compression_lower_bound =
        64 + 3 + 1 + (11 * 4) + legacy_anchor_len + (10 * 40);
    assert!(
        view.occupied_bytes() + 650 < page_without_compression_lower_bound,
        "expected >= 650 B saved across 10 singletons: occupied={} vs uncompressed_lb={}",
        view.occupied_bytes(),
        page_without_compression_lower_bound
    );

    // 3. Generic API (`with_value_at`, `value_cow`, `to_data_entries`) returns 100% canonical bytes!
    assert_eq!(view.key_at(0), anchor_key);
    view.with_value_at(0, |b| {
        assert_eq!(
            b,
            canonical_anchor_bytes.as_slice(),
            "with_value_at MUST transparently expand ctag=5 back to canonical encode_v4 bytes"
        );
    });
    assert_eq!(view.value_cow(0).as_ref(), canonical_anchor_bytes.as_slice());
    let roundtrip_entries = view.to_data_entries();
    assert_eq!(roundtrip_entries, entries);

    // 4. Verify `verify_local_singleton_hashes()` passes and `DATA_V5_FLAG_ANCHOR_LOCAL_REFS` is set!
    view.verify_local_singleton_hashes()
        .expect("all 10 ctag=5 singleton hashes must verify cleanly");
    let slot0_meta = page.0[64 + 3 + 1 + 3]; // ORDINARY_HEADER_LEN=64, prefix_bytes=3, owner_count=1, slot0.meta
    assert_ne!(
        slot0_meta & 0x40,
        0,
        "anchor slot must have DATA_V5_FLAG_ANCHOR_LOCAL_REFS set"
    );

    // 5. Backwards compatibility: a legacy DataV5 page with ONLY the anchor (no FlatAccounts ->
    //    no 0x40 flag, pure ctag=3) decodes cleanly and preserves exact canonical bytes!
    let legacy_only = [(anchor_key, canonical_anchor_bytes.as_slice())];
    let legacy_page = encode_data_v5_page(pref, &legacy_only).unwrap();
    let legacy_view = KvPageView::decode(&legacy_page, Some(pref), None, Some(100)).unwrap();
    legacy_view.verify_local_singleton_hashes().unwrap();
    assert_eq!(legacy_view.value_cow(0).as_ref(), canonical_anchor_bytes.as_slice());
    let decoded_legacy =
        SubtreeSummary::decode_for_format(legacy_view.value_cow(0).as_ref(), true).unwrap();
    assert_eq!(decoded_legacy, split16);
    assert_eq!(decoded_legacy.try_encode_v4().unwrap(), canonical_anchor_bytes);

    // 6. Synthetic mismatch safety: if a FlatAccount on the page has a DIFFERENT AccountState
    //    than the anchor's SingleLeaf.value_rlp, encode_data_v5_page MUST NOT compress it!
    let mut mismatched = entries.clone();
    let bad_row = FlatAccountRow {
        storage_generation: 1,
        account: AccountState {
            nonce: 999_999,
            balance: U256::from_u64(42),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        },
    };
    mismatched[1].1 = bad_row.encode_v6(StorageAnchorLoc::Inline);
    let mis_refs: Vec<(DbKey, &[u8])> = mismatched.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let mis_est = encoded_data_page_bytes_for_format(true, mis_refs.len(), |i| mis_refs[i]);
    let mis_page = encode_data_v5_page(pref, &mis_refs).unwrap();
    let mis_view = KvPageView::decode(&mis_page, Some(pref), None, Some(100)).unwrap();
    assert_eq!(mis_est, mis_view.occupied_bytes());
    assert_eq!(mis_view.to_data_entries(), mismatched);
    mis_view.verify_local_singleton_hashes().unwrap();
    // 1 child stayed embedded ctag=3 (~113 B) while 9 stayed compressed ctag=5 (35 B), so
    // `mis_view.occupied_bytes()` is ~78 B larger than `view.occupied_bytes()`!
    assert!(
        mis_view.occupied_bytes() > view.occupied_bytes() + 50,
        "mismatched child must remain embedded ctag=3: mis={} vs all_local={}",
        mis_view.occupied_bytes(),
        view.occupied_bytes()
    );
    let _ = PAGE_SIZE;
}

#[test]
fn page_local_35b_singleton_refs_corrupt_adversarial_fail_closed() {
    use ethrexdb::codec::{AccountState, FlatAccountRow, FlatStorageRow, StorageAnchorLoc};
    use ethrexdb::merkle_v2::{SmallRlp, SubtreeSummary, combine_children};
    use ethrexdb::page::{AlignedPage, KvPageView, PageError, PageRef, encode_data_v5_page, page_crc32c};

    let resign_crc = |page: &mut AlignedPage| {
        let crc = page_crc32c(&page.0, 8);
        page.0[8..12].copy_from_slice(&crc.to_le_bytes());
    };

    // Build a valid page containing 1 anchor (slot 0), 2 FlatAccounts (slots 1, 2), and 1 FlatStorage (slot 3).
    let prefix = NibblePath::from_nibbles(&[0x1, 0x2, 0x3, 0x4, 0x5, 0x6]).unwrap();
    let mut h0 = [0x11u8; 32];
    h0[0] = 0x12;
    h0[1] = 0x34;
    h0[2] = 0x56;
    h0[3] = 0x05; // child nibble 0
    let mut h1 = [0x22u8; 32];
    h1[0] = 0x12;
    h1[1] = 0x34;
    h1[2] = 0x56;
    h1[3] = 0x7a; // child nibble 7
    let a0 = AccountHash(H256(h0));
    let a1 = AccountHash(H256(h1));
    let st = AccountState {
        nonce: 5,
        balance: U256::from_u64(55_555),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let mut children: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
    children[0] = SubtreeSummary::SingleLeaf {
        key: ethrexdb::CompactPath::from_packed_checked(&h0, 64).unwrap(),
        value_rlp: SmallRlp::from_vec(st.encode_rlp()),
    };
    children[7] = SubtreeSummary::SingleLeaf {
        key: ethrexdb::CompactPath::from_packed_checked(&h1, 64).unwrap(),
        value_rlp: SmallRlp::from_vec(st.encode_rlp()),
    };
    let split16 = combine_children(prefix, &children).into_split16_v6_owned(children);
    let anchor_bytes = split16.encode_v4();
    let row_bytes = FlatAccountRow {
        storage_generation: 1,
        account: st,
    }
    .encode_v6(StorageAnchorLoc::Inline);
    let stor_bytes = FlatStorageRow {
        storage_generation: 1,
        value: U256::from_u64(999),
    }
    .encode()
    .unwrap();
    let mut entries = [
        (DbKey::state_merkle_anchor(prefix).unwrap(), anchor_bytes.clone()),
        (DbKey::flat_account(a0), row_bytes.clone()),
        (DbKey::flat_account(a1), row_bytes.clone()),
        (DbKey::flat_storage(a1, SlotHash(H256([0xaa; 32]))), stor_bytes),
    ];
    entries.sort_by_key(|(k, _)| *k);
    let refs: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let pref = PageRef::new(9, 1);
    let valid_page = encode_data_v5_page(pref, &refs).expect("valid DataV5 page");
    let view = KvPageView::decode(&valid_page, Some(pref), None, Some(100)).unwrap();

    // Locate slot 0 directory metadata and anchor cell value inside `valid_page`.
    let prefix_bytes = view.prefix.packed_len();
    let owner_bytes = view.owner_dict_len() * (64 - view.prefix.len()).div_ceil(2);
    let dir_start = 64 + prefix_bytes + 1 + owner_bytes;
    let slot0_meta_off = dir_start + 3;
    assert_ne!(
        valid_page.0[slot0_meta_off] & 0x40,
        0,
        "slot 0 must have DATA_V5_FLAG_ANCHOR_LOCAL_REFS set"
    );
    let slot0_cell_off =
        u16::from_le_bytes([valid_page.0[dir_start], valid_page.0[dir_start + 1]]) as usize;
    let slot0_key_bytes = (valid_page.0[dir_start + 2] as usize).div_ceil(2);
    let val_off = slot0_cell_off + slot0_key_bytes;
    let child0_ctag_off = val_off + 38;
    assert_eq!(valid_page.0[child0_ctag_off], 5, "child 0 must be ctag=5");

    // 1. Clearing 0x40 flag while leaving ctag=5 in cell -> KvPageView::decode MUST reject immediately!
    {
        let mut bad = valid_page.clone();
        bad.0[slot0_meta_off] &= !0x40;
        resign_crc(&mut bad);
        assert!(matches!(
            KvPageView::decode(&bad, Some(pref), None, Some(100)),
            Err(PageError::InvalidCellLayout { .. })
        ));
    }

    // 1b. Tampering stored 32-byte `leaf_hash` inside `ctag = 5` (valid CRC32C!) ->
    //     `KvPageView::verify_local_singleton_hashes` MUST fail closed!
    {
        let mut bad = valid_page.clone();
        bad.0[child0_ctag_off + 3] ^= 0xff;
        resign_crc(&mut bad);
        let v = KvPageView::decode(&bad, Some(pref), None, Some(100)).unwrap();
        assert!(matches!(
            v.verify_local_singleton_hashes(),
            Err(PageError::InvalidCellLayout { .. })
        ));
    }

    // 1c. Format v6 RootPage required_features negotiation (`ROOT_FEATURES_V6_ALL`):
    //     v6 encodes bit 0 | bit 1 (0x03), accepts 0..=3, rejects unknown bit 2 (4);
    //     v1..=v5 reject bit 0 and bit 1!
    {
        use ethrexdb::page::{
            FORMAT_MAJOR_V5, FORMAT_MAJOR_V6, ROOT_FEATURE_V6_COLUMNAR_STORAGE_LEAF,
            ROOT_FEATURE_V6_LOCAL_SINGLETON_REFS, ROOT_FEATURES_V6_ALL, RootPage,
        };
        let rp = RootPage {
            generation: 0,
            db_uuid: [0x55; 16],
            genesis_hash: keccak256(b"feat-test"),
            block_number: 0,
            block_hash: keccak256(b"feat-test"),
            state_root: EMPTY_TRIE_HASH,
            physical_root: PageRef::new(2, 0),
            free_list_head: PageRef::NULL,
            next_id: 4,
            merkle_root: PageRef::new(3, 0),
        };
        let mut p_v6 = rp.encode_with_major(FORMAT_MAJOR_V6).unwrap();
        assert_eq!(
            u32::from_le_bytes(p_v6.0[20..24].try_into().unwrap()),
            ROOT_FEATURES_V6_ALL
        );
        assert_eq!(RootPage::decode_with_major(&p_v6, 0).unwrap(), (rp, FORMAT_MAJOR_V6));
        // Legacy v6 (`0`), bit-0 (`1`), bit-1 (`2`), and bit-0|1 (`3`) MUST all decode cleanly!
        for feat in [
            0u32,
            ROOT_FEATURE_V6_LOCAL_SINGLETON_REFS,
            ROOT_FEATURE_V6_COLUMNAR_STORAGE_LEAF,
            ethrexdb::page::ROOT_FEATURE_V6_DELTA_RUNS_ACTIVE,
            ROOT_FEATURES_V6_ALL,
            ethrexdb::page::ROOT_FEATURES_V6_SUPPORTED,
        ] {
            let mut p_ok = p_v6.clone();
            p_ok.0[20..24].copy_from_slice(&feat.to_le_bytes());
            let crc_ok = page_crc32c(&p_ok.0, 16);
            p_ok.0[16..20].copy_from_slice(&crc_ok.to_le_bytes());
            assert_eq!(
                RootPage::decode_with_major(&p_ok, 0).unwrap(),
                (rp, FORMAT_MAJOR_V6)
            );
        }
        // Unknown feature bit 3 (`8`) on v6 MUST fail closed!
        p_v6.0[20..24].copy_from_slice(&8u32.to_le_bytes());
        let crc_bad = page_crc32c(&p_v6.0, 16);
        p_v6.0[16..20].copy_from_slice(&crc_bad.to_le_bytes());
        assert_eq!(
            RootPage::decode_with_major(&p_v6, 0),
            Err(PageError::UnsupportedFeatures(8))
        );
        // Feature bits on Format v5 MUST fail closed!
        for bad_v5_feat in [
            ROOT_FEATURE_V6_LOCAL_SINGLETON_REFS,
            ROOT_FEATURE_V6_COLUMNAR_STORAGE_LEAF,
            ethrexdb::page::ROOT_FEATURE_V6_DELTA_RUNS_ACTIVE,
            ROOT_FEATURES_V6_ALL,
            ethrexdb::page::ROOT_FEATURES_V6_SUPPORTED,
        ] {
            let mut p_v5 = rp.encode_with_major(FORMAT_MAJOR_V5).unwrap();
            p_v5.0[20..24].copy_from_slice(&bad_v5_feat.to_le_bytes());
            let crc_v5 = page_crc32c(&p_v5.0, 16);
            p_v5.0[16..20].copy_from_slice(&crc_v5.to_le_bytes());
            assert_eq!(
                RootPage::decode_with_major(&p_v5, 0),
                Err(PageError::UnsupportedFeatures(bad_v5_feat))
            );
        }
    }

    // 2. Setting 0x40 flag on FlatAccount without GEN_* -> KvPageView::decode MUST reject!
    {
        let mut bad = valid_page.clone();
        let slot1_meta_off = dir_start + 4 + 3;
        bad.0[slot1_meta_off] = (ethrexdb::KeyTag::FlatAccount as u8) | 0x40;
        resign_crc(&mut bad);
        assert!(matches!(
            KvPageView::decode(&bad, Some(pref), None, Some(100)),
            Err(PageError::InvalidCellLayout { .. })
        ));
    }

    // 3. Self-reference (`slot_idx == 0 == anchor_idx`) -> KvPageView::decode MUST reject!
    {
        let mut bad = valid_page.clone();
        bad.0[child0_ctag_off + 1..child0_ctag_off + 3].copy_from_slice(&0u16.to_le_bytes());
        resign_crc(&mut bad);
        assert!(matches!(
            KvPageView::decode(&bad, Some(pref), None, Some(100)),
            Err(PageError::InvalidCellLayout { .. })
        ));
    }

    // 4. Out-of-bounds `slot_idx == 4 == entry_count` and `u16::MAX` -> MUST reject!
    for oob in [4u16, 100u16, u16::MAX] {
        let mut bad = valid_page.clone();
        bad.0[child0_ctag_off + 1..child0_ctag_off + 3].copy_from_slice(&oob.to_le_bytes());
        resign_crc(&mut bad);
        assert!(matches!(
            KvPageView::decode(&bad, Some(pref), None, Some(100)),
            Err(PageError::InvalidCellLayout { .. })
        ));
    }

    // 5. Wrong target tag (`slot_idx == 3`, which is FlatStorage, NOT FlatAccount!) -> MUST reject!
    {
        let mut bad = valid_page.clone();
        bad.0[child0_ctag_off + 1..child0_ctag_off + 3].copy_from_slice(&3u16.to_le_bytes());
        resign_crc(&mut bad);
        assert!(matches!(
            KvPageView::decode(&bad, Some(pref), None, Some(100)),
            Err(PageError::InvalidCellLayout { .. })
        ));
    }

    // 6. Prefix / child-nibble mismatch (`child 0` pointing to slot 2 which is in nibble 7!) -> MUST reject!
    {
        let mut bad = valid_page.clone();
        bad.0[child0_ctag_off + 1..child0_ctag_off + 3].copy_from_slice(&2u16.to_le_bytes());
        resign_crc(&mut bad);
        assert!(matches!(
            KvPageView::decode(&bad, Some(pref), None, Some(100)),
            Err(PageError::InvalidCellLayout { .. })
        ));
    }

    // 7. Internal staging `ctag = 6` on disk -> MUST be rejected by KvPageView::decode!
    {
        let mut bad = valid_page.clone();
        bad.0[child0_ctag_off] = 6;
        resign_crc(&mut bad);
        assert!(matches!(
            KvPageView::decode(&bad, Some(pref), None, Some(100)),
            Err(PageError::InvalidCellLayout { .. })
        ));
    }

    // 8. Vacuous `0x40` flag on a legacy anchor with 0 `ctag = 5` children -> MUST reject!
    {
        let legacy_only = [(DbKey::state_merkle_anchor(prefix).unwrap(), anchor_bytes.as_slice())];
        let mut bad = encode_data_v5_page(pref, &legacy_only).unwrap();
        let lview = KvPageView::decode(&bad, Some(pref), None, Some(100)).unwrap();
        let ldir = 64 + lview.prefix.packed_len() + 1;
        bad.0[ldir + 3] |= 0x40;
        resign_crc(&mut bad);
        assert!(matches!(
            KvPageView::decode(&bad, Some(pref), None, Some(100)),
            Err(PageError::InvalidCellLayout { .. })
        ));
    }

    // 9. Standalone `SubtreeSummary::decode_for_format` MUST reject both `ctag = 5` and `ctag = 6`!
    for bad_ctag in [5u8, 6u8] {
        let mut crafted = vec![5u8, 6u8, 0x12, 0x34, 0x56, 0u8];
        crafted.extend_from_slice(&[0xaa; 32]); // branch_ref
        crafted.push(bad_ctag);
        crafted.extend_from_slice(&[0x01; 34]);
        crafted.extend(std::iter::repeat_n(0u8, 15));
        assert!(SubtreeSummary::decode_for_format(&crafted, true).is_err());
        assert!(SubtreeSummary::decode_for_format(&crafted, false).is_err());
    }
}

#[test]
fn page_local_35b_singleton_refs_mainnet_d6_full_lifecycle() {
    use ethrexdb::{BulkConfig, BulkFlatAccount, FlatBlockUpdate};

    let dir = std::env::temp_dir().join(format!("ethrexdb-local-ref-d6-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();

    // Generate 64 Mainnet-density D=6 buckets under 1 D=3 prefix (`0xabc`), 26 accounts/bucket
    // (= 1.625 accounts/D=7 child -> ~32% singletons per D=6 co-located anchor!).
    let mut bulk: Vec<BulkFlatAccount> = Vec::with_capacity(64 * 26);
    let mut by_bucket: Vec<Vec<AccountHash>> = vec![Vec::new(); 64];
    for (b, bucket) in by_bucket.iter_mut().enumerate() {
        let b4 = (b >> 4) as u8;
        let b5 = (b & 0x0f) as u8;
        for i in 0..26usize {
            let mut h = keccak256(&format!("d6-life-{b}-{i}").into_bytes()).0;
            h[0] = 0xab;
            h[1] = 0xc0 | (b4 & 0x0f);
            h[2] = (b5 << 4) | (b4 & 0x0f);
            let a = AccountHash(H256(h));
            bucket.push(a);
            bulk.push((
                a,
                AccountState {
                    nonce: 1,
                    balance: U256::from_u64(10_000 + (b * 100 + i) as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
                Vec::new(),
            ));
        }
    }
    bulk.sort_unstable_by_key(|(a, _, _)| *a);
    bulk.dedup_by_key(|(a, _, _)| *a);

    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .row_cache_bytes(4 * 1024 * 1024)
        .auto_checkpoint(false)
        .async_checkpoint(true)
        .checkpoint_lag(16);
    let bhash0 = keccak256(b"d6-life-genesis");

    let (db_v6, _s6, r6_0) = Database::bulk_load_v6_streaming(
        Arc::new(ethrexdb::PosixFileStore::create_new(dir.join("v6.dat")).unwrap()),
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
    )
    .unwrap();
    let (db_v4, _s4, r4_0) = Database::bulk_load_v4_streaming(
        Arc::new(ethrexdb::PosixFileStore::create_new(dir.join("v4.dat")).unwrap()),
        cfg,
        0,
        bhash0,
        BulkConfig::default(),
        bulk.iter().cloned().map(Ok::<_, ethrexdb::BulkError>),
    )
    .unwrap();
    assert_eq!(r6_0, r4_0, "bulk_load v6 and v4 genesis roots must match");
    assert_eq!(db_v6.verify_inline_merkle_v2().unwrap(), r6_0);
    assert_v6_anchor_invariants(&db_v6, "d6-life genesis");

    // Verify eth_getProof cryptographically (`verify_mpt_proof`) on disk right after bulk load!
    let snap0 = db_v6.begin_read(At::Head).unwrap();
    for &probe in by_bucket[0].iter().take(6) {
        let proof = snap0.get_proof_v2(probe, &[]).unwrap();
        let expected_rlp = proof.state.unwrap().encode_rlp();
        assert_eq!(
            verify_mpt_proof(r6_0, &NibblePath::from_account(probe), &proof.account_proof).unwrap(),
            Some(expected_rlp),
            "on-disk eth_getProof MUST cryptographically verify against state_root"
        );
        assert_eq!(proof.state.unwrap().nonce, 1);
    }
    drop(snap0);

    type StorUpdateVec = Vec<(AccountHash, Vec<(SlotHash, Option<U256>)>)>;
    let commit_both = |num: u64,
                       tag: &str,
                       accts: Vec<(AccountHash, Option<AccountState>)>,
                       stor: StorUpdateVec|
     -> (H256, H256) {
        let bh = keccak256(tag.as_bytes());
        let u6 = FlatBlockUpdate {
            parent: db_v6.head_block(),
            block_number: num,
            block_hash: bh,
            accounts: accts.clone(),
            storage: stor.clone(),
            wiped_storages: Vec::new(),
        };
        let u4 = FlatBlockUpdate {
            parent: db_v4.head_block(),
            block_number: num,
            block_hash: bh,
            accounts: accts,
            storage: stor,
            wiped_storages: Vec::new(),
        };
        let rec6 = db_v6.commit_flat_v2(u6).unwrap();
        let rec4 = db_v4.commit_flat_v2(u4).unwrap();
        assert_eq!(
            rec6.state_root, rec4.state_root,
            "v6 vs v4 state_root mismatch at block {num} ({tag})"
        );
        (bh, rec6.state_root)
    };

    // Block 1: Direct overwrite of accounts across buckets 0..8 + delete 1 account in bucket 1!
    let mut b1_accts = Vec::new();
    for (b, bucket) in by_bucket.iter().enumerate().take(8) {
        b1_accts.push((
            bucket[0],
            Some(AccountState {
                nonce: 2,
                balance: U256::from_u64(50_000 + b as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }
    b1_accts.push((by_bucket[1][1], None));
    let (bh1, r1) = commit_both(1, "d6-life-b1", b1_accts, Vec::new());

    // Verify eth_getProof cryptographically (`verify_mpt_proof`) against uncheckpointed
    // CommitOverlay containing HashedSingleLeaf (both inclusion AND non-inclusion of deleted acct)!
    let snap1 = db_v6.begin_read(At::Head).unwrap();
    for &probe in [by_bucket[0][0], by_bucket[0][1], by_bucket[1][1]].iter() {
        let proof = snap1.get_proof_v2(probe, &[]).unwrap();
        let expected_rlp = proof.state.map(|s| s.encode_rlp());
        assert_eq!(
            verify_mpt_proof(r1, &NibblePath::from_account(probe), &proof.account_proof).unwrap(),
            expected_rlp,
            "overlay eth_getProof MUST cryptographically verify against state_root"
        );
    }
    drop(snap1);

    // Block 2 (uncheckpointed on top of Block 1!): Insert a 2nd account into bucket 0's existing
    // nibbles (exercises HashedSingleLeaf -> BranchAt from CommitOverlay!) AND insert 64 storage
    // slots into bucket 0's first account (forcing physical_root page splits separating the D=6
    // anchor from its FlatAccounts during checkpoint!).
    let mut b2_accts = Vec::new();
    for extra in 0..4u8 {
        let mut h = by_bucket[0][extra as usize].0.0;
        h[31] ^= 0xff;
        b2_accts.push((
            AccountHash(H256(h)),
            Some(AccountState {
                nonce: 7,
                balance: U256::from_u64(77_000 + u64::from(extra)),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }
    let heavy_slots: Vec<(SlotHash, Option<U256>)> = (0..64u64)
        .map(|s| {
            (
                SlotHash(keccak256(&format!("split-slot-{s}").into_bytes())),
                Some(U256::from_u64(1000 + s)),
            )
        })
        .collect();
    let (bh2, _) = commit_both(2, "d6-life-b2", b2_accts, vec![(by_bucket[0][0], heavy_slots)]);

    // Block 3 (STILL uncheckpointed!): Update another account in bucket 0, THEN checkpoint ONLY
    // bh1 (gen 0->1), THEN checkpoint bh2 (triggering page splits across gen 1->2!), THEN
    // checkpoint bh3 (async-checkpoint staging resolution against the ALREADY-SPLIT page!!).
    let (bh3, _) = commit_both(
        3,
        "d6-life-b3",
        vec![(
            by_bucket[0][5],
            Some(AccountState {
                nonce: 33,
                balance: U256::from_u64(333_333),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        )],
        Vec::new(),
    );
    db_v6.checkpoint_through(bh1).unwrap();
    db_v4.checkpoint_through(bh1).unwrap();
    db_v6.checkpoint_through(bh2).unwrap();
    db_v4.checkpoint_through(bh2).unwrap();
    db_v6.checkpoint_through(bh3).unwrap();
    db_v4.checkpoint_through(bh3).unwrap();
    assert_eq!(db_v6.verify_inline_merkle_v2().unwrap(), db_v4.state_root());
    assert_v6_anchor_invariants(&db_v6, "d6-life post-split-checkpoints");

    // Block 4: True branch collapse (`non_empty_count == 1`) onto an UNTOUCHED `HashedSingleLeaf`:
    // pick an account in bucket 2 that is the SOLE occupant of its D=7 nibble, and delete all
    // other 25 accounts in bucket 2 so the D=6 anchor collapses onto that untouched singleton!
    let mut d7_counts = [0usize; 16];
    for &a in &by_bucket[2] {
        d7_counts[(a.0.0[3] >> 4) as usize] += 1;
    }
    let solo_acct = by_bucket[2]
        .iter()
        .copied()
        .find(|a| d7_counts[(a.0.0[3] >> 4) as usize] == 1)
        .expect("bucket 2 must have at least one true singleton D=7 nibble");
    let collapse_deletes: Vec<(AccountHash, Option<AccountState>)> = by_bucket[2]
        .iter()
        .copied()
        .filter(|&a| a != solo_acct)
        .map(|a| (a, None))
        .collect();
    let (bh4, _) = commit_both(4, "d6-life-b4-collapse", collapse_deletes, Vec::new());

    // Block 5 + 6: True co-located leaf-split (`physical_root`) -> interior (`merkle_root`)
    // promotion at D=5! First seed 20 accounts in a fresh D=5 prefix `0xdef12` (creating a
    // co-located D=5 anchor with singleton D=6 children) and checkpoint it so its singletons are
    // stored on disk as 35B `ctag = 5`. Then insert 18 accounts into ONE D=6 nibble (`0xdef125`),
    // promoting D=5 from `physical_root` -> `merkle_root` and spawning a co-located D=6 child!
    let mut d5_seed = Vec::new();
    for nib6 in 0..10u8 {
        for k in 0..2u8 {
            let mut h = keccak256(&format!("d5-promo-seed-{nib6}-{k}").into_bytes()).0;
            h[0] = 0xde;
            h[1] = 0xf1;
            h[2] = 0x20 | nib6;
            // Make nib6 in 0..6 true singletons (only emit k==0 for nib6 < 6)!
            if nib6 < 6 && k > 0 {
                continue;
            }
            d5_seed.push((
                AccountHash(H256(h)),
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(3_000 + u64::from(nib6) * 10 + u64::from(k)),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }
    }
    // Add 8 more accounts in nib6 = 0xf so total under 0xdef12 is > 16 (forces D=5 split!).
    for k in 0..8u8 {
        let mut h = keccak256(&format!("d5-promo-fill-{k}").into_bytes()).0;
        h[0] = 0xde;
        h[1] = 0xf1;
        h[2] = 0x2f;
        d5_seed.push((
            AccountHash(H256(h)),
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(4_000 + u64::from(k)),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }
    let (bh5_seed, _) = commit_both(5, "d6-life-b5-d5seed", d5_seed, Vec::new());
    db_v6.checkpoint_through(bh5_seed).unwrap();
    db_v4.checkpoint_through(bh5_seed).unwrap();
    assert_v6_anchor_invariants(&db_v6, "d6-life d5 colocated seed");

    let mut promo_accts = Vec::new();
    for j in 0..18u8 {
        let mut h = keccak256(&format!("promo-d5-to-d6-{j}").into_bytes()).0;
        h[0] = 0xde;
        h[1] = 0xf1;
        h[2] = 0x2a; // 18 accounts in D=6 nibble `a` -> promotes D=5 anchor to merkle_root!
        promo_accts.push((
            AccountHash(H256(h)),
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(5_000 + u64::from(j)),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        ));
    }
    let (bh6_promo, _) = commit_both(6, "d6-life-b6-d5promo", promo_accts.clone(), Vec::new());
    db_v6.checkpoint_through(bh6_promo).unwrap();
    db_v4.checkpoint_through(bh6_promo).unwrap();
    assert_eq!(db_v6.verify_inline_merkle_v2().unwrap(), db_v4.state_root());
    assert_v6_anchor_invariants(&db_v6, "d6-life d5 promoted to merkle_root");

    // Block 7 + Rollback (reorg) test back to Block 6, then commit alternate Block 7'!
    let _ = bh4;
    let (_bh7, _r7) = commit_both(
        7,
        "d6-life-b7-rollback-me",
        vec![(
            by_bucket[4][1],
            Some(AccountState {
                nonce: 77,
                balance: U256::from_u64(777_777),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        )],
        Vec::new(),
    );
    db_v6.rollback(1).unwrap();
    db_v4.rollback(1).unwrap();
    assert_eq!(db_v6.head_block().hash, bh6_promo);
    assert_eq!(db_v6.state_root(), db_v4.state_root());
    let (bh7_alt, r7_alt) = commit_both(
        7,
        "d6-life-b7-alt",
        vec![(
            by_bucket[4][2],
            Some(AccountState {
                nonce: 88,
                balance: U256::from_u64(888_888),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        )],
        Vec::new(),
    );
    db_v6.checkpoint_through(bh7_alt).unwrap();
    db_v4.checkpoint_through(bh7_alt).unwrap();

    // Run compaction + verify + scrub + reopen!
    let _ = db_v6.compact_underfilled_pages(95, 128).unwrap();
    assert_eq!(db_v6.verify_inline_merkle_v2().unwrap(), r7_alt);
    assert_eq!(db_v6.scrub_all_pages().unwrap().state_root, r7_alt);
    assert_v6_anchor_invariants(&db_v6, "d6-life final");
    db_v6.shutdown().unwrap();
    db_v4.shutdown().unwrap();
    drop(db_v6);
    drop(db_v4);

    // Cold reopen + verify!
    let reopened = Database::open(
        Arc::new(ethrexdb::PosixFileStore::open(dir.join("v6.dat")).unwrap()),
        cfg,
    )
    .unwrap();
    assert_eq!(reopened.state_root(), r7_alt);
    assert_eq!(reopened.verify_inline_merkle_v2().unwrap(), r7_alt);
    assert_v6_anchor_invariants(&reopened, "d6-life reopened");
    reopened.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Regression tests covering all Codex 0.177.4 findings:
/// 1. P0 #1: Legacy v6 recovery with a single valid `required_features == 0` root torn at EVERY
///    header byte boundary `1..=64` via `FaultInjectingMemoryStore`.
/// 2. P1 #2: CRC-valid corrupted `ctag = 5` `leaf_hash` MUST fail closed on an unrelated sibling
///    commit instead of contaminating the next MPT root.
/// 3. P1 #3 + P2 #5: Malformed compact branch children (`BranchAt` with `branch_path.len() == 0`,
///    wrong child nibble), raw `ctag = 5` encoder input, and truncated/trailing unflagged wire-tag-5
///    anchors MUST fail closed across encode, decode, AND MPT recombination.
/// 4. P2 #4: Public `tree::apply_mutations_for_format` MUST reject `ctag = 6` staging refs and
///    NEVER emit mismatched `ctag = 5` when a `FlatAccount` is mutated without its anchor.
/// 5. P2 #6: Non-monotonic split crossing 4 KiB + large 10,000-entry batch scaling (no O(n^2)).
#[test]
fn page_local_35b_singleton_refs_codex_regression_suite() {
    use ethrexdb::alloc::EpochAllocator;
    use ethrexdb::cache::S3FifoPageCache;
    use ethrexdb::codec::{AccountState, FlatAccountRow, StorageAnchorLoc};
    use ethrexdb::io::fault::FaultInjectingMemoryStore;
    use ethrexdb::key::{
        AccountHash, CompactPath, DbKey, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256, NibblePath,
        U256, keccak256,
    };
    use ethrexdb::merkle_v2::{MptChildRef, SmallRlp, SubtreeSummary, combine_children};
    use ethrexdb::page::{
        AlignedPage, KvPageView, ORDINARY_HEADER_LEN, PAGE_SIZE, PageError, PageKind, PageRef,
        ROOT_FEATURES_V6_ALL, RootPage, encode_data_v5_page, page_crc32c,
    };
    use ethrexdb::tree::{self, TreeOp};
    use ethrexdb::{BlockId, FlatBlockUpdate, PageStore, WritePage};

    // ── 1. P0 #1: Legacy v6 single-root recovery torn at every byte boundary 1..=64 ─────────
    {
        let mem = Arc::new(FaultInjectingMemoryStore::new());
        let cfg = Config::default();
        let gen0 = BlockId {
            number: 0,
            hash: keccak256(b"legacy-v6-gen0"),
            state_root: EMPTY_TRIE_HASH,
        };
        let db = Database::create_v6(mem.clone(), cfg, gen0).unwrap();
        let mut a1 = [0u8; 32];
        a1[0] = 0x11;
        a1[31] = 0x01;
        let bh1 = keccak256(b"legacy-v6-b1");
        let rec1 = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: db.head_block(),
                block_number: 1,
                block_hash: bh1,
                accounts: vec![(
                    AccountHash(H256(a1)),
                    Some(AccountState {
                        nonce: 5,
                        balance: U256::from_u64(500),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let r1 = rec1.state_root;
        db.checkpoint_through(bh1).unwrap();
        let orig_gen = db.durable_head().generation;
        db.shutdown().unwrap();
        drop(db);

        // Rewrite winning slot as a LEGACY v6 root (`required_features == 0`) and zero the
        // fallback slot (simulating a single-valid-root legacy v6 snapshot!).
        let win_slot = orig_gen % 2;
        let lose_slot = 1 - win_slot;
        let mut p_win = (**mem.read_pages(&[win_slot]).unwrap().outcomes[0]
            .as_ref()
            .unwrap())
        .clone();
        p_win.0[20..24].copy_from_slice(&0u32.to_le_bytes());
        let crc_leg = page_crc32c(&p_win.0, 16);
        p_win.0[16..20].copy_from_slice(&crc_leg.to_le_bytes());
        let zero_page = AlignedPage::zeroed();
        mem.write_pages(&[
            WritePage {
                id: win_slot,
                data: &p_win,
            },
            WritePage {
                id: lose_slot,
                data: &zero_page,
            },
        ])
        .unwrap();
        mem.sync_data().unwrap();

        // Now record history while opening the legacy v6 DB with the new binary, then crash with
        // a torn active-root header at EVERY byte boundary `1..=64`!
        mem.set_record_history(true);
        let h_start = mem.history_len();
        let opened = Database::open(mem.clone(), cfg).unwrap();
        assert_eq!(opened.state_root(), r1);
        assert_eq!(opened.durable_head().generation, orig_gen);
        // Merely opening MUST preserve legacy `required_features == 0` byte-for-byte!
        let after_open = mem.read_pages(&[win_slot]).unwrap().outcomes[0]
            .as_ref()
            .unwrap()
            .clone();
        assert_eq!(
            u32::from_le_bytes(after_open.0[20..24].try_into().unwrap()),
            0,
            "opening legacy v6 DB must keep winning root byte-identical (required_features == 0)"
        );
        let h_end = mem.history_len();
        opened.shutdown().unwrap();
        drop(opened);

        for h_idx in h_start..h_end {
            for tear_bytes in 1..=64usize {
                let crashed = Arc::new(mem.crash_at_history_with_header_tear(
                    h_idx,
                    0x55aa + tear_bytes as u64,
                    None,
                    Some(tear_bytes),
                ));
                let rec = Database::open(crashed, cfg).unwrap_or_else(|e| {
                    panic!(
                        "legacy v6 recovery MUST survive torn rewrite at history={h_idx}, tear={tear_bytes}: {e:?}"
                    )
                });
                assert_eq!(rec.durable_head().generation, orig_gen);
                assert_eq!(rec.state_root(), r1);
                rec.shutdown().unwrap();
            }
        }

        // Publishing a NEW checkpoint introduces `ROOT_FEATURE_V6_LOCAL_SINGLETON_REFS` on the
        // alternate slot cleanly!
        let db2 = Database::open(mem.clone(), cfg).unwrap();
        let bh2 = keccak256(b"legacy-v6-b2");
        let rec2 = db2
            .commit_flat_v2(FlatBlockUpdate {
                parent: db2.head_block(),
                block_number: 2,
                block_hash: bh2,
                accounts: vec![(
                    AccountHash(H256(a1)),
                    Some(AccountState {
                        nonce: 6,
                        balance: U256::from_u64(600),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let r2 = rec2.state_root;
        db2.checkpoint_through(bh2).unwrap();
        let new_slot = db2.durable_head().generation % 2;
        assert_ne!(new_slot, win_slot);
        let p_new = mem.read_pages(&[new_slot]).unwrap().outcomes[0]
            .as_ref()
            .unwrap()
            .clone();
        assert_eq!(
            u32::from_le_bytes(p_new.0[20..24].try_into().unwrap()),
            ROOT_FEATURES_V6_ALL
        );
        assert_eq!(db2.state_root(), r2);
        db2.shutdown().unwrap();
    }

    // ── 2. P1 #2: CRC-valid corrupted ctag=5 leaf_hash blocks unrelated sibling commit ──────
    {
        let dir = std::env::temp_dir().join(format!(
            "ethrexdb_codex_p1_2_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("p1_2.dat");
        let cfg = Config::default();
        let db = Database::create_v6(
            Arc::new(ethrexdb::PosixFileStore::create_new(&db_path).unwrap()),
            cfg,
            BlockId {
                number: 0,
                hash: keccak256(b"p1-2-gen0"),
                state_root: EMPTY_TRIE_HASH,
            },
        )
        .unwrap();
        // Populate a single D6 bucket (`0xabcdef`) with > V2_ADAPTIVE_SPLIT_THRESHOLD accounts
        // so it splits into a co-located D6 `StateMerkleAnchor` with ctag=5 singletons!
        let bh1 = keccak256(b"p1-2-b1");
        let mut accts = Vec::new();
        let mut keys_in_bucket = Vec::new();
        for nib in 0..10u8 {
            let mut kb = [0u8; 32];
            kb[0] = 0xab;
            kb[1] = 0xcd;
            kb[2] = 0xef;
            kb[3] = (nib << 4) | 0x03;
            kb[31] = nib + 1;
            let ah = AccountHash(H256(kb));
            keys_in_bucket.push(ah);
            accts.push((
                ah,
                Some(AccountState {
                    nonce: 10 + nib as u64,
                    balance: U256::from_u64(10_000 + nib as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }
        // Add extra accounts in nibble 0x0f so bucket triggers D6 adaptive split (>= 16 accts).
        for j in 0..20u8 {
            let mut kb = [0u8; 32];
            kb[0] = 0xab;
            kb[1] = 0xcd;
            kb[2] = 0xef;
            kb[3] = 0xf0 | (j & 0x0f);
            kb[30] = j;
            kb[31] = 0xee;
            accts.push((
                AccountHash(H256(kb)),
                Some(AccountState {
                    nonce: 50 + j as u64,
                    balance: U256::from_u64(50_000 + j as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }
        // Also add 60 accounts under `0xabff..` so bucket `0xab` splits into >= 2 leaves, then
        // delete 50 of them in block 2 so the live D6 anchor leaf is eligible for compaction merge!
        let mut extra_keys = Vec::new();
        for j in 0..60u8 {
            let mut kb = [0u8; 32];
            kb[0] = 0xab;
            kb[1] = 0xff;
            kb[2] = j;
            kb[31] = 0x77;
            let ah = AccountHash(H256(kb));
            extra_keys.push(ah);
            accts.push((
                ah,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(1000 + j as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ));
        }
        db.commit_flat_v2(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 1,
            block_hash: bh1,
            accounts: accts,
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
        db.checkpoint_through(bh1).unwrap();
        let bh1b = keccak256(b"p1-2-b1b-underfill");
        db.commit_flat_v2(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 2,
            block_hash: bh1b,
            accounts: extra_keys[..50].iter().map(|&k| (k, None)).collect(),
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
        db.checkpoint_through(bh1b).unwrap();
        db.shutdown().unwrap();
        drop(db);

        // Locate EVERY DataV5 page containing a flagged (`0x40`) D6 StateMerkleAnchor on disk,
        // flip 1 bit in a `ctag = 5` `leaf_hash`, and recompute a VALID CRC32C!
        let store = ethrexdb::PosixFileStore::open(&db_path).unwrap();
        let next_id = store.len_bytes().unwrap() / PAGE_SIZE as u64;
        let mut corrupted_count = 0usize;
        for pid in 2..next_id {
            let page_arc = store.read_pages(&[pid]).unwrap().outcomes[0]
                .as_ref()
                .unwrap()
                .clone();
            let Ok(view) = KvPageView::decode(&page_arc, None, None, Some(next_id)) else {
                continue;
            };
            if view.header.kind != PageKind::DataV5 {
                continue;
            }
            let pfx_bytes = (view.header.prefix_nibbles as usize).div_ceil(2);
            let owner_count = page_arc.0[ORDINARY_HEADER_LEN + pfx_bytes] as usize;
            let owner_suffix_bytes = 32usize.saturating_sub(view.header.prefix_nibbles as usize / 2);
            let dir_start = ORDINARY_HEADER_LEN + pfx_bytes + 1 + owner_count * owner_suffix_bytes;
            for idx in 0..view.len() {
                let slot_off = dir_start + idx * 4;
                let meta = page_arc.0[slot_off + 3];
                let has_gen = (meta & 0x30) != 0;
                if !has_gen && (meta & 0x40) != 0 {
                    let cell_off =
                        u16::from_le_bytes([page_arc.0[slot_off], page_arc.0[slot_off + 1]]) as usize;
                    let cell_end = if idx == 0 {
                        PAGE_SIZE
                    } else {
                        let prev_slot = dir_start + (idx - 1) * 4;
                        u16::from_le_bytes([page_arc.0[prev_slot], page_arc.0[prev_slot + 1]]) as usize
                    };
                    let mut bad = (*page_arc).clone();
                    let aux = page_arc.0[slot_off + 2] as usize;
                    let key_bytes = aux.div_ceil(2);
                    let val_start = cell_off + key_bytes;
                    let raw = &bad.0[val_start..cell_end];
                    assert_eq!(raw[0], 5);
                    let plen = raw[1] as usize;
                    let ref_off = 2 + plen.div_ceil(2);
                    let mut p = if raw[ref_off] == 0 {
                        ref_off + 33
                    } else {
                        ref_off + 1 + raw[ref_off] as usize
                    };
                    let mut flipped = false;
                    for _ in 0..16 {
                        match raw[p] {
                            0 => p += 1,
                            1 | 2 | 4 => p += 33,
                            3 => {
                                let cl = u16::from_le_bytes([raw[p + 1], raw[p + 2]]) as usize;
                                p += 3 + cl;
                            }
                            5 => {
                                bad.0[val_start + p + 3] ^= 0x80;
                                flipped = true;
                                break;
                            }
                            _ => unreachable!(),
                        }
                    }
                    assert!(flipped);
                    let crc = page_crc32c(&bad.0, 8);
                    bad.0[8..12].copy_from_slice(&crc.to_le_bytes());
                    store
                        .write_pages(&[WritePage {
                            id: pid,
                            data: &bad,
                        }])
                        .unwrap();
                    store.sync_data().unwrap();
                    corrupted_count += 1;
                    break;
                }
            }
        }
        assert!(
            corrupted_count > 0,
            "must find flagged DataV5 StateMerkleAnchor page on disk"
        );
        drop(store);

        // Cold reopen & attempt to mutate an UNRELATED sibling (`keys_in_bucket[5]`) in the same
        // D6 bucket -> MUST FAIL CLOSED with `Err` instead of producing a contaminated state root!
        let reopened = Database::open(
            Arc::new(ethrexdb::PosixFileStore::open(&db_path).unwrap()),
            cfg,
        )
        .unwrap();
        let bh2 = keccak256(b"p1-2-b2-must-fail");
        let res = reopened.commit_flat_v2(FlatBlockUpdate {
            parent: reopened.head_block(),
            block_number: 3,
            block_hash: bh2,
            accounts: vec![(
                keys_in_bucket[5],
                Some(AccountState {
                    nonce: 999,
                    balance: U256::from_u64(999_999),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        });
        assert!(
            res.is_err(),
            "CRC-valid corrupted ctag=5 leaf_hash MUST fail closed during unrelated sibling commit!"
        );
        // Compaction MUST ALSO fail closed instead of silently rewriting & healing the corrupted hash!
        assert!(
            reopened.compact_underfilled_pages(99, 128).is_err(),
            "compaction MUST fail closed on CRC-valid corrupted ctag=5 singleton page!"
        );
        assert!(
            reopened.scrub_all_pages().is_err(),
            "scrub_all_pages MUST fail closed on CRC-valid corrupted ctag=5 singleton page!"
        );
        reopened.shutdown().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ── 3. P1 #3 + P2 #5: Malformed compact branch children, raw ctag=5, truncated wire tag 5 ─
    {
        let prefix = NibblePath::from_nibbles(&[0xa, 0xb, 0xc, 0xd, 0xe, 0xf]).unwrap();
        let anchor_key = DbKey::state_merkle_anchor(prefix).unwrap();
        let pref = PageRef::new(50, 1);

        // 3a. Malformed `ctag = 3` child with `BranchAt { branch_path.len() == 0 }` under D=6:
        // Previously passed wire validation and panicked in `CompactPath::slice(7, 0)`!
        let mut bad_branch_child = vec![5u8, 6u8, 0xab, 0xcd, 0xef, 0u8];
        bad_branch_child.extend_from_slice(&[0x11u8; 32]); // branch_ref
        // Child 0: ctag=3 wrapping BranchAt(len=0, hash=[0x22; 32]) = 35 bytes
        let mut inner_ba0 = vec![2u8, 0u8, 0u8];
        inner_ba0.extend_from_slice(&[0x22u8; 32]);
        bad_branch_child.push(3u8);
        bad_branch_child.extend_from_slice(&(inner_ba0.len() as u16).to_le_bytes());
        bad_branch_child.extend_from_slice(&inner_ba0);
        bad_branch_child.extend(std::iter::repeat_n(0u8, 15));
        assert!(
            encode_data_v5_page(pref, &[(anchor_key, bad_branch_child.as_slice())]).is_err(),
            "encode_data_v5_page MUST reject malformed wire-tag-5 child BranchAt(len=0)"
        );
        // Also craft a raw DataV5 page with that malformed BranchAt(len=0) child -> KvPageView::decode rejects!
        let mut raw_bad_page = encode_data_v5_page(pref, &[(anchor_key, &[0u8][..])]).unwrap();
        let slot_off = ORDINARY_HEADER_LEN + 3 + 1;
        let new_off = (PAGE_SIZE - bad_branch_child.len()) as u16;
        raw_bad_page.0[slot_off..slot_off + 2].copy_from_slice(&new_off.to_le_bytes());
        raw_bad_page.0[16..18].copy_from_slice(&new_off.to_le_bytes()); // OrdinaryHeader.hi
        raw_bad_page.0[new_off as usize..PAGE_SIZE].copy_from_slice(&bad_branch_child);
        let crc_b = page_crc32c(&raw_bad_page.0, 8);
        raw_bad_page.0[8..12].copy_from_slice(&crc_b.to_le_bytes());
        assert!(
            matches!(
                KvPageView::decode(&raw_bad_page, Some(pref), None, Some(100)),
                Err(PageError::InvalidCellLayout { index: 0, .. })
            ),
            "KvPageView::decode MUST reject malformed BranchAt(len=0) child with InvalidCellLayout(0)"
        );

        // 3b. Malformed `ctag = 3` child with `SingleLeaf` belonging to WRONG child nibble (nib 1 in slot 0):
        let mut bad_leaf_nib = vec![5u8, 6u8, 0xab, 0xcd, 0xef, 0u8];
        bad_leaf_nib.extend_from_slice(&[0x11u8; 32]);
        let mut wrong_key = [0u8; 32];
        wrong_key[0] = 0xab;
        wrong_key[1] = 0xcd;
        wrong_key[2] = 0xef;
        wrong_key[3] = 0x10; // nibble 1, NOT nibble 0!
        let inner_leaf = SubtreeSummary::SingleLeaf {
            key: CompactPath::from_packed_checked(&wrong_key, 64).unwrap(),
            value_rlp: SmallRlp::from_slice(&[0xc1, 0x80]),
        }
        .encode();
        bad_leaf_nib.push(3u8);
        bad_leaf_nib.extend_from_slice(&(inner_leaf.len() as u16).to_le_bytes());
        bad_leaf_nib.extend_from_slice(&inner_leaf);
        bad_leaf_nib.extend(std::iter::repeat_n(0u8, 15));
        assert!(encode_data_v5_page(pref, &[(anchor_key, bad_leaf_nib.as_slice())]).is_err());

        // 3b2. Malformed `ctag = 3` child with `BranchAt` belonging to WRONG child nibble (nib 1 in slot 0):
        let mut bad_branch_nib = vec![5u8, 6u8, 0xab, 0xcd, 0xef, 0u8];
        bad_branch_nib.extend_from_slice(&[0x11u8; 32]);
        let wrong_bp = CompactPath::from_packed_checked(&[0xab, 0xcd, 0xef, 0x10], 7).unwrap();
        let inner_wrong_b = SubtreeSummary::BranchAt {
            branch_path: wrong_bp,
            branch_ref: MptChildRef::Hash(H256([0x44; 32])),
        }
        .encode();
        bad_branch_nib.push(3u8);
        bad_branch_nib.extend_from_slice(&(inner_wrong_b.len() as u16).to_le_bytes());
        bad_branch_nib.extend_from_slice(&inner_wrong_b);
        bad_branch_nib.extend(std::iter::repeat_n(0u8, 15));
        assert!(encode_data_v5_page(pref, &[(anchor_key, bad_branch_nib.as_slice())]).is_err());

        // 3c. Raw `ctag = 5` input to public `encode_data_v5_page` MUST be rejected!
        let mut raw_ctag5 = vec![5u8, 6u8, 0xab, 0xcd, 0xef, 0u8];
        raw_ctag5.extend_from_slice(&[0x11u8; 32]);
        raw_ctag5.push(5u8);
        raw_ctag5.extend_from_slice(&1u16.to_le_bytes());
        raw_ctag5.extend_from_slice(&[0x33u8; 32]);
        raw_ctag5.extend(std::iter::repeat_n(0u8, 15));
        assert!(
            matches!(
                encode_data_v5_page(pref, &[(anchor_key, raw_ctag5.as_slice())]),
                Err(PageError::InvalidCellLayout { .. })
            ),
            "encode_data_v5_page MUST reject raw ctag=5 input"
        );

        // 3d. Truncated & trailing-byte unflagged `wire tag 5` anchors MUST be rejected by BOTH
        //     `encode_data_v5_page` AND `KvPageView::decode`!
        let mut truncated_w5 = vec![5u8, 6u8, 0xab, 0xcd, 0xef, 0u8];
        truncated_w5.extend_from_slice(&[0x11u8; 32]);
        truncated_w5.extend_from_slice(&[0u8; 8]); // only 8 of 16 children!
        assert!(encode_data_v5_page(pref, &[(anchor_key, truncated_w5.as_slice())]).is_err());

        let mut valid_empty_w5 = vec![5u8, 6u8, 0xab, 0xcd, 0xef, 0u8];
        valid_empty_w5.extend_from_slice(&[0x11u8; 32]);
        valid_empty_w5.extend_from_slice(&[0u8; 16]);
        let mut trailing_w5 = valid_empty_w5.clone();
        trailing_w5.push(0x99);
        assert!(encode_data_v5_page(pref, &[(anchor_key, trailing_w5.as_slice())]).is_err());

        // Craft a raw unflagged DataV5 page with truncated wire-tag-5 -> KvPageView::decode rejects!
        let mut valid_page =
            encode_data_v5_page(pref, &[(anchor_key, valid_empty_w5.as_slice())]).unwrap();
        let slot_off = ORDINARY_HEADER_LEN + 3 + 1; // prefix=3B, owner_count=1B
        let cell_off = u16::from_le_bytes([valid_page.0[slot_off], valid_page.0[slot_off + 1]]) as usize;
        // Shorten cell by shifting offset +4 (truncates 4 children of wire tag 5) and recompute CRC!
        let new_off = (cell_off + 4) as u16;
        valid_page.0[slot_off..slot_off + 2].copy_from_slice(&new_off.to_le_bytes());
        valid_page.0[16..18].copy_from_slice(&new_off.to_le_bytes()); // OrdinaryHeader.hi
        valid_page.0.copy_within(cell_off..PAGE_SIZE - 4, cell_off + 4);
        valid_page.0[cell_off..cell_off + 4].fill(0); // keep free space [lo..hi) canonical zero!
        let crc = page_crc32c(&valid_page.0, 8);
        valid_page.0[8..12].copy_from_slice(&crc.to_le_bytes());
        assert!(
            matches!(
                KvPageView::decode(&valid_page, Some(pref), None, Some(100)),
                Err(PageError::InvalidCellLayout { index: 0, .. })
            ),
            "KvPageView::decode MUST reject truncated unflagged wire-tag-5 anchor with InvalidCellLayout(0)"
        );
    }

    // ── 4. P2 #4: Public CoW `apply_mutations_for_format` staging boundary & account update ──
    {
        let store = FaultInjectingMemoryStore::new();
        let cache = S3FifoPageCache::new(4 * 1024 * 1024);
        let prefix = NibblePath::from_nibbles(&[0x2, 0x2, 0x3, 0x3, 0x4, 0x4]).unwrap();
        let anchor_key = DbKey::state_merkle_anchor(prefix).unwrap();
        let mut key0 = [0u8; 32];
        key0[0] = 0x22;
        key0[1] = 0x33;
        key0[2] = 0x44;
        key0[3] = 0x05;
        let ah0 = AccountHash(H256(key0));
        let acct0 = AccountState {
            nonce: 1,
            balance: U256::from_u64(1000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let row0 = FlatAccountRow {
            storage_generation: 1,
            account: acct0,
        };
        let mut children: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
        children[0] = SubtreeSummary::SingleLeaf {
            key: CompactPath::from_packed_checked(&key0, 64).unwrap(),
            value_rlp: SmallRlp::from_slice(&acct0.encode_rlp()),
        };
        let mut key1 = key0;
        key1[3] = 0x15;
        let ah1 = AccountHash(H256(key1));
        let acct1 = AccountState {
            nonce: 2,
            balance: U256::from_u64(2000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let row1 = FlatAccountRow {
            storage_generation: 1,
            account: acct1,
        };
        children[1] = SubtreeSummary::SingleLeaf {
            key: CompactPath::from_packed_checked(&key1, 64).unwrap(),
            value_rlp: SmallRlp::from_slice(&acct1.encode_rlp()),
        };
        let split16 = combine_children(prefix, &children).into_split16_v6_owned(children);
        let init_entries = [
            (anchor_key, split16.encode_v4()),
            (DbKey::flat_account(ah0), row0.encode_v6(StorageAnchorLoc::Inline)),
            (DbKey::flat_account(ah1), row1.encode_v6(StorageAnchorLoc::Inline)),
        ];
        let root_ref = PageRef::new(2, 1);
        let init_refs: Vec<(DbKey, &[u8])> = init_entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let init_page = encode_data_v5_page(root_ref, &init_refs).unwrap();
        store
            .write_pages(&[WritePage {
                id: 2,
                data: &init_page,
            }])
            .unwrap();
        store.sync_data().unwrap();

        let mut alloc = EpochAllocator::new(3);
        // 4a. Public `apply_mutations_for_format` MUST REJECT `ctag = 6` staging bytes (even with wrong hash)!
        let mut bad_staged = vec![5u8, 6u8, 0x22, 0x33, 0x44, 0u8];
        bad_staged.extend_from_slice(&[0xaa; 32]);
        bad_staged.push(6u8);
        bad_staged.extend_from_slice(&key0);
        bad_staged.extend_from_slice(&[0xde; 32]); // forged wrong hash!
        bad_staged.extend(std::iter::repeat_n(0u8, 15));
        let res_staged = tree::apply_mutations_for_format(
            root_ref,
            alloc.next_id(),
            &[],
            &[(anchor_key, TreeOp::Put(bad_staged))],
            &store,
            &cache,
            &mut alloc,
            2,
            0,
            true,
        );
        assert!(
            res_staged.is_err(),
            "public apply_mutations_for_format MUST reject internal ctag=6 staging bytes!"
        );

        // 4b. Public `apply_mutations_for_format` updating ONLY `FlatAccount(ah0)` WITHOUT updating
        //     its anchor MUST expand canonically and NEVER leave a mismatched ctag=5 hash on disk!
        let mut alloc2 = EpochAllocator::new(3);
        let new_row0 = FlatAccountRow {
            storage_generation: 1,
            account: AccountState {
                nonce: 999,
                balance: U256::from_u64(999_999),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
        };
        let out = tree::apply_mutations_for_format(
            root_ref,
            alloc2.next_id(),
            &[],
            &[(
                DbKey::flat_account(ah0),
                TreeOp::Put(new_row0.encode_v6(StorageAnchorLoc::Inline)),
            )],
            &store,
            &cache,
            &mut alloc2,
            2,
            0,
            true,
        )
        .unwrap();
        let (_, new_page) = out.dirty_pages.last().unwrap();
        let new_view = KvPageView::decode(new_page, Some(out.new_root), None, Some(alloc2.next_id())).unwrap();
        new_view
            .verify_local_singleton_hashes()
            .expect("public FlatAccount mutation without anchor update must never create mismatched ctag=5");
    }

    // ── 5. P2 #6: Large-batch scaling (10,000 mutations sharing a state-anchor leaf, O(n)!) ─
    {
        let store = FaultInjectingMemoryStore::new();
        let cache = S3FifoPageCache::new(16 * 1024 * 1024);
        let prefix = NibblePath::from_nibbles(&[0x5, 0x5, 0x5, 0x5, 0x5, 0x5]).unwrap();
        let anchor_key = DbKey::state_merkle_anchor(prefix).unwrap();
        let empty_split = SubtreeSummary::SplitBranch16 {
            branch_path: CompactPath::from_nibble_path(&prefix).unwrap(),
            branch_ref: MptChildRef::Hash(keccak256(b"empty-split")),
            children: Arc::new(ethrexdb::merkle_v2::SplitChildren16::empty()),
            child_heap_bytes: 0,
        };
        let root_ref = PageRef::new(2, 1);
        let anc_bytes = empty_split.encode_v4();
        let init_page = encode_data_v5_page(root_ref, &[(anchor_key, anc_bytes.as_slice())]).unwrap();
        store
            .write_pages(&[WritePage {
                id: 2,
                data: &init_page,
            }])
            .unwrap();
        store.sync_data().unwrap();

        let mut ops: Vec<(DbKey, TreeOp)> = Vec::with_capacity(10_000);
        let acct = AccountState {
            nonce: 1,
            balance: U256::from_u64(42),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let row = FlatAccountRow {
            storage_generation: 1,
            account: acct,
        }
        .encode_v6(StorageAnchorLoc::Inline);
        for i in 0..10_000u32 {
            let mut kb = [0u8; 32];
            kb[0] = 0x55;
            kb[1] = 0x55;
            kb[2] = 0x55;
            kb[3] = 0x60;
            kb[28..32].copy_from_slice(&i.to_be_bytes());
            ops.push((DbKey::flat_account(AccountHash(H256(kb))), TreeOp::Put(row.clone())));
        }
        let mut alloc = EpochAllocator::new(3);
        let t0 = std::time::Instant::now();
        let out = tree::apply_mutations_for_format(
            root_ref,
            alloc.next_id(),
            &[],
            &ops,
            &store,
            &cache,
            &mut alloc,
            2,
            0,
            true,
        )
        .unwrap();
        let elapsed_ms = t0.elapsed().as_millis();
        assert!(!out.dirty_pages.is_empty());
        assert!(
            elapsed_ms < 5_000,
            "10,000-entry batch with state anchor took {elapsed_ms}ms (must not be O(n^2)!)"
        );
    }

    // ── 6. Oversized synthetic anchor expanding > 4 KiB on account delete fails closed (no stack overflow!) ─
    {
        let store = FaultInjectingMemoryStore::new();
        let cache = S3FifoPageCache::new(4 * 1024 * 1024);
        let prefix = NibblePath::from_nibbles(&[0x7, 0x7, 0x7, 0x7, 0x7, 0x7]).unwrap();
        let anchor_key = DbKey::state_merkle_anchor(prefix).unwrap();
        let mut k0 = [0u8; 32];
        k0[0] = 0x77;
        k0[1] = 0x77;
        k0[2] = 0x77;
        k0[3] = 0x05;
        let mut k1 = k0;
        k1[3] = 0x15;
        let ah1 = AccountHash(H256(k1));
        let acct1 = AccountState {
            nonce: 100,
            balance: U256::from_u64(1_000_000),
            storage_root: keccak256(b"oversized-stor"),
            code_hash: EMPTY_KECCAK_HASH,
        };
        let row1 = FlatAccountRow {
            storage_generation: 1,
            account: acct1,
        }
        .encode_v6(StorageAnchorLoc::Inline);
        let mut children: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
        children[0] = SubtreeSummary::SingleLeaf {
            key: CompactPath::from_packed_checked(&k0, 64).unwrap(),
            value_rlp: SmallRlp::from_vec(vec![0xaa; 3_825]),
        };
        children[1] = SubtreeSummary::SingleLeaf {
            key: CompactPath::from_packed_checked(&k1, 64).unwrap(),
            value_rlp: SmallRlp::from_slice(&acct1.encode_rlp()),
        };
        let children = ethrexdb::merkle_v2::SplitChildren16::from_array(children);
        let child_heap_bytes = SubtreeSummary::compute_children_heap_bytes(&children);
        let split16 = SubtreeSummary::SplitBranch16 {
            branch_path: CompactPath::from_nibble_path(&prefix).unwrap(),
            branch_ref: MptChildRef::Hash(keccak256(b"oversized-branch")),
            children: Arc::new(children),
            child_heap_bytes,
        };
        let anc_bytes = split16.encode_v4();
        let root_ref = PageRef::new(2, 1);
        // Fits on 1 page ONLY when k1 compresses from ~113 B -> 35 B!
        let init_page = encode_data_v5_page(
            root_ref,
            &[
                (anchor_key, anc_bytes.as_slice()),
                (DbKey::flat_account(ah1), row1.as_slice()),
            ],
        )
        .unwrap();
        store
            .write_pages(&[WritePage {
                id: 2,
                data: &init_page,
            }])
            .unwrap();
        store.sync_data().unwrap();

        let mut alloc = EpochAllocator::new(3);
        let res = tree::apply_mutations_for_format(
            root_ref,
            alloc.next_id(),
            &[],
            &[(DbKey::flat_account(ah1), TreeOp::Delete)],
            &store,
            &cache,
            &mut alloc,
            2,
            0,
            true,
        );
        assert!(
            matches!(res, Err(ethrexdb::tree::TreeError::ValueTooLarge(_))),
            "deleting compressed account from oversized synthetic anchor MUST fail cleanly with ValueTooLarge, got {res:?}"
        );
    }
    let _ = RootPage::decode_with_major;
}

#[test]
fn buffered_warm_session_resolves_missing_anchors_on_demand() {
    let dir = tempfile::tempdir().unwrap();
    let config = Config::default()
        .cache_bytes(3usize << 30)
        .preallocate_page_frames(false)
        .auto_checkpoint(false)
        .async_checkpoint(false)
        .ring_capacity(16);
    let genesis = ethrexdb::BlockId {
        state_root: EMPTY_TRIE_HASH,
        ..Default::default()
    };
    let db = Database::create_v6(
        Arc::new(ethrexdb::PosixFileStore::create_new(dir.path().join("demand.db")).unwrap()),
        config,
        genesis,
    )
    .unwrap();
    let owner = test_acct("hot-owner");
    let slot = |n: u64| SlotHash(keccak256(&n.to_be_bytes()));
    let update = |parent: ethrexdb::BlockId, number: u64, slots| FlatBlockUpdate {
        parent,
        block_number: number,
        block_hash: keccak256(&number.to_be_bytes()),
        accounts: vec![(
            owner,
            Some(AccountState {
                nonce: number,
                ..Default::default()
            }),
        )],
        storage: vec![(owner, slots)],
        wiped_storages: Vec::new(),
    };
    let initial = (0..8192)
        .map(|n| (slot(n), Some(U256::from_u64(n + 1))))
        .collect();
    db.commit_flat_v2(update(genesis, 1, initial)).unwrap();
    db.checkpoint_through(db.head_block().hash).unwrap();
    for number in 2..=7 {
        db.commit_flat_v2(update(
            db.head_block(),
            number,
            vec![(slot(1), Some(U256::from_u64(number)))],
        ))
        .unwrap();
    }
    let parent = db.head_block();
    let changes = (0..256)
        .map(|n| (slot(31 * n), (n % 3 != 0).then(|| U256::from_u64(n + 42))))
        .collect();
    let last = update(parent, 8, changes);
    let result = db
        .begin_v2_block_session(parent, 8, last.block_hash)
        .unwrap()
        .finish(last.clone())
        .unwrap();
    assert!(result.session_telemetry.warm_pref_skip);
    assert_eq!(result.session_telemetry.v4_wave_keys, 0);
    db.rollback_to_block(parent).unwrap();
    let reference = db.commit_flat_v2(last).unwrap();
    assert_eq!(
        result.visible.block.state_root,
        reference.visible.block.state_root
    );
    db.checkpoint_through(db.head_block().hash).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        result.visible.block.state_root
    );
}
