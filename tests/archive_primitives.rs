#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use ethrexdb::codec::AccountState;
use ethrexdb::merkle_v2::{
    DEFAULT_STATE_ANCHOR_DEPTH, SubtreeSummary, combine_bucket_summaries_to_root,
    prefix_from_bucket_index,
};
use ethrexdb::{
    AccountHash, At, BlockId, BulkConfig, BulkError, Config, Database, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, H256, NibblePath, SlotHash, U256,
    keccak256,
};

fn dense_acct(prefix: [u8; 3], idx: u64) -> AccountHash {
    let mut h = keccak256(&idx.to_le_bytes()).0;
    h[0] = prefix[0];
    h[1] = prefix[1];
    h[2] = prefix[2];
    AccountHash(H256(h))
}

fn test_acct(seed: &str) -> AccountHash {
    AccountHash(keccak256(seed.as_bytes()))
}

fn test_slot(seed: &str) -> SlotHash {
    SlotHash(keccak256(seed.as_bytes()))
}

fn nibble_prefix(nibbles: &[u8]) -> NibblePath {
    let mut packed = [0u8; 32];
    for (i, &nib) in nibbles.iter().enumerate() {
        if (i & 1) == 0 {
            packed[i >> 1] = nib << 4;
        } else {
            packed[i >> 1] |= nib & 0x0f;
        }
    }
    NibblePath::from_packed_checked(&packed[..nibbles.len().div_ceil(2)], nibbles.len())
        .expect("valid nibble prefix")
}

#[test]
fn v6_prefix_scans_and_anchor_extraction_match_ground_truth_across_durable_overlays_and_wipes() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .row_cache_bytes(4 * 1024 * 1024)
        .auto_checkpoint(false);

    // Seed a dense account bucket (`0xabc...`, > 40 accounts so it triggers SplitBranch16!)
    // plus a contract with > 40 storage slots (triggers CoLocated SplitBranch16!) and a
    // second contract we will SELFDESTRUCT + recreate to test generation isolation.
    let mut bulk = Vec::new();
    let mut expected_accounts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut expected_storage: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    for i in 0..48u64 {
        let a = dense_acct([0xAB, 0xC0, 0x00], i);
        let st = AccountState {
            nonce: i + 1,
            balance: U256::from_u64(1_000 + i),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        bulk.push((a, st, Vec::new()));
        expected_accounts.insert(a, st);
    }

    let big_contract = test_acct("big-contract");
    let mut big_slots = Vec::new();
    let mut big_map = BTreeMap::new();
    for s in 0..48u64 {
        let slot = test_slot(&format!("big-slot-{s}"));
        let val = U256::from_u64(10_000 + s);
        big_slots.push((slot, val));
        big_map.insert(slot, val);
    }
    big_slots.sort_by_key(|(s, _)| *s);
    let big_acct_init = AccountState {
        nonce: 1,
        balance: U256::from_u64(500),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: keccak256(b"big-code"),
    };
    bulk.push((big_contract, big_acct_init, big_slots));
    expected_storage.insert(big_contract, big_map);

    let wiped_contract = test_acct("wiped-contract");
    let mut wiped_slots = Vec::new();
    for s in 0..16u64 {
        wiped_slots.push((test_slot(&format!("old-gen-{s}")), U256::from_u64(777 + s)));
    }
    wiped_slots.sort_by_key(|(s, _)| *s);
    let wiped_init = AccountState {
        nonce: 1,
        balance: U256::from_u64(999),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: keccak256(b"wiped-code"),
    };
    bulk.push((wiped_contract, wiped_init, wiped_slots));

    bulk.sort_by_key(|(a, _, _)| *a);
    let h0 = keccak256(b"block-0");
    let (db, _stats, root0) = Database::bulk_load_v6_streaming(
        store,
        cfg,
        0,
        h0,
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .expect("bulk_load_v6");

    // Refresh ground truth accounts (storage_root filled by bulk_load_v6).
    let snap0 = db.begin_read(At::BlockHash(h0)).expect("snap0");
    for (acct, st) in expected_accounts.iter_mut() {
        *st = snap0.account(*acct).expect("acct").expect("present");
    }
    expected_accounts.insert(
        big_contract,
        snap0.account(big_contract).expect("big").expect("present"),
    );
    expected_accounts.insert(
        wiped_contract,
        snap0
            .account(wiped_contract)
            .expect("wiped")
            .expect("present"),
    );

    // Block 1 (unsealed overlay):
    // - modify dense account 0
    // - delete dense account 1
    // - insert new dense account 99
    // - update & delete slots on big_contract
    // - wipe & recreate wiped_contract with 2 brand-new slots (must NOT leak old 16 slots!)
    let mod_acct = dense_acct([0xAB, 0xC0, 0x00], 0);
    let del_acct = dense_acct([0xAB, 0xC0, 0x00], 1);
    let new_acct = dense_acct([0xAB, 0xC0, 0x00], 99);
    let mod_state = AccountState {
        nonce: 77,
        balance: U256::from_u64(999_999),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let new_state = AccountState {
        nonce: 1,
        balance: U256::from_u64(42),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let big_slot_del = test_slot("big-slot-0");
    let big_slot_mod = test_slot("big-slot-1");
    let big_slot_new = test_slot("big-slot-new");
    let new_wiped_s0 = test_slot("new-gen-0");
    let new_wiped_s1 = test_slot("new-gen-1");

    let h1 = keccak256(b"block-1");
    let upd = FlatBlockUpdate {
        parent: BlockId {
            number: 0,
            hash: h0,
            state_root: root0,
        },
        block_number: 1,
        block_hash: h1,
        accounts: vec![
            (mod_acct, Some(mod_state)),
            (del_acct, None),
            (new_acct, Some(new_state)),
            (wiped_contract, Some(wiped_init)),
        ],
        storage: vec![
            (
                big_contract,
                vec![
                    (big_slot_del, None),
                    (big_slot_mod, Some(U256::from_u64(88_888))),
                    (big_slot_new, Some(U256::from_u64(99_999))),
                ],
            ),
            (
                wiped_contract,
                vec![
                    (new_wiped_s0, Some(U256::from_u64(111))),
                    (new_wiped_s1, Some(U256::from_u64(222))),
                ],
            ),
        ],
        wiped_storages: vec![wiped_contract],
    };
    let receipt1 = db.commit_flat_v2(upd).expect("commit block 1");
    let root1 = receipt1.state_root;

    // Update ground truth for block 1.
    expected_accounts.insert(mod_acct, mod_state);
    expected_accounts.remove(&del_acct);
    expected_accounts.insert(new_acct, new_state);
    let big_map = expected_storage.get_mut(&big_contract).unwrap();
    big_map.remove(&big_slot_del);
    big_map.insert(big_slot_mod, U256::from_u64(88_888));
    big_map.insert(big_slot_new, U256::from_u64(99_999));
    let mut new_wiped_map = BTreeMap::new();
    new_wiped_map.insert(new_wiped_s0, U256::from_u64(111));
    new_wiped_map.insert(new_wiped_s1, U256::from_u64(222));
    expected_storage.insert(wiped_contract, new_wiped_map);

    // Check BOTH unsealed block 1 AND after sealing block 1 to durable disk!
    for phase in ["unsealed", "durable"] {
        if phase == "durable" {
            db.checkpoint_through(h1).expect("checkpoint block 1");
        }
        let snap1 = db.begin_read(At::BlockHash(h1)).expect("snap1");
        assert_eq!(snap1.state_root(), root1);

        // Refresh updated storage roots in expected_accounts.
        expected_accounts.insert(big_contract, snap1.account(big_contract).unwrap().unwrap());
        expected_accounts.insert(
            wiped_contract,
            snap1.account(wiped_contract).unwrap().unwrap(),
        );

        // 1. Account prefix scans at depths 0, 1, 2, 3, and exact 64-nibble key!
        for p in [
            nibble_prefix(&[]),
            nibble_prefix(&[0xA]),
            nibble_prefix(&[0xA, 0xB]),
            nibble_prefix(&[0xA, 0xB, 0xC]),
            NibblePath::from_account(mod_acct),
            NibblePath::from_account(del_acct),
        ] {
            let mut got = Vec::new();
            snap1
                .visit_accounts_prefix(p, |acct, st| {
                    got.push((acct, st));
                    Ok(())
                })
                .expect("visit_accounts_prefix");
            let want: Vec<(AccountHash, AccountState)> = expected_accounts
                .iter()
                .filter(|(acct, _)| NibblePath::from_account(**acct).starts_with(&p))
                .map(|(a, s)| (*a, *s))
                .collect();
            assert_eq!(got, want, "phase={phase} account prefix {p:?} mismatch");
        }

        // 2. Storage prefix scans on big_contract (split) AND wiped_contract (generation-isolated)!
        for contract in [big_contract, wiped_contract] {
            let want_map = &expected_storage[&contract];
            for p in [
                nibble_prefix(&[]),
                nibble_prefix(&[0x0]),
                nibble_prefix(&[0x5]),
                nibble_prefix(&[0xF]),
            ] {
                let mut got = Vec::new();
                snap1
                    .visit_storage_prefix(contract, p, |slot, val| {
                        got.push((slot, val));
                        Ok(())
                    })
                    .expect("visit_storage_prefix");
                let want: Vec<(SlotHash, U256)> = want_map
                    .iter()
                    .filter(|(slot, _)| NibblePath::from_h256(&slot.0).starts_with(&p))
                    .map(|(s, v)| (*s, *v))
                    .collect();
                assert_eq!(
                    got, want,
                    "phase={phase} storage prefix {p:?} mismatch for {contract:?}"
                );
            }
        }

        // 3. `state_level3_anchors_v6` combines to exact `snap1.state_root()` AND exposes the
        // split `0xabc` bucket with valid routed child anchors!
        let l3 = snap1.state_level3_anchors_v6().expect("l3 anchors");
        assert_eq!(l3.len(), 4096);
        assert_eq!(
            combine_bucket_summaries_to_root(DEFAULT_STATE_ANCHOR_DEPTH, &l3),
            root1,
            "phase={phase}: D=3 anchors must combine to exact state_root"
        );
        let abc_idx = 0xABCu16 as usize;
        let abc_prefix = prefix_from_bucket_index(abc_idx, DEFAULT_STATE_ANCHOR_DEPTH);
        assert!(
            l3[abc_idx].inline_children().is_some() || l3[abc_idx].is_split(),
            "phase={phase}: dense bucket 0xabc should be split, got {:?}",
            l3[abc_idx]
        );
        if let Some(children) = l3[abc_idx].inline_children() {
            for (nib, child) in children.iter().enumerate() {
                if child.is_split() {
                    let mut nibs = [0xA, 0xB, 0xC, nib as u8];
                    let cp = nibble_prefix(&nibs);
                    let sub = snap1
                        .state_anchor_at_prefix_routed_v6(cp, child.is_colocated_split())
                        .expect("routed state anchor");
                    assert!(
                        sub.is_some(),
                        "phase={phase}: split child {nibs:?} must exist at routed anchor"
                    );
                    let _ = &mut nibs;
                }
            }
        }
        let _ = abc_prefix;

        // 4. `storage_root_anchor_v6` matches big_contract's exact storage_root!
        let big_anchor = snap1
            .storage_root_anchor_v6(big_contract)
            .expect("big storage anchor")
            .expect("big contract (48 slots) must have a split root storage anchor");
        assert_eq!(
            big_anchor.to_root_hash(),
            expected_accounts[&big_contract].storage_root,
            "phase={phase}: big_contract root storage anchor hash must equal storage_root"
        );
        if let Some(children) = big_anchor.inline_children() {
            for (nib, child) in children.iter().enumerate() {
                if child.is_split() {
                    let sub = snap1
                        .storage_anchor_at_prefix_routed_v6(
                            big_contract,
                            nibble_prefix(&[nib as u8]),
                            child.is_colocated_split(),
                        )
                        .expect("routed storage anchor");
                    assert!(sub.is_some());
                }
            }
        }

        // Absent account returns empty storage prefix scan and `None` anchor cleanly.
        let mut absent_slots = Vec::new();
        snap1
            .visit_storage_prefix(del_acct, NibblePath::empty(), |s, v| {
                absent_slots.push((s, v));
                Ok(())
            })
            .expect("absent storage scan");
        assert!(absent_slots.is_empty());
        assert_eq!(
            snap1
                .storage_root_anchor_v6(del_acct)
                .expect("absent anchor"),
            None
        );

        // Empty-storage account returns `Some(SubtreeSummary::Empty)`.
        assert_eq!(
            snap1
                .storage_root_anchor_v6(mod_acct)
                .expect("empty anchor"),
            Some(SubtreeSummary::Empty)
        );
    }

    // Verify prefix length > 64 is rejected cleanly.
    let too_long = NibblePath::from_packed_checked(&[0u8; 33], 65).expect("65 nibbles");
    assert!(
        snap0
            .visit_accounts_prefix(too_long, |_, _| Ok(()))
            .is_err()
    );
    assert!(
        snap0
            .visit_storage_prefix(big_contract, too_long, |_, _| Ok(()))
            .is_err()
    );
}

#[test]
fn code_slab_visit_all_streams_verified_bytecodes() {
    let dir = tempfile::TempDir::new().unwrap();
    let slab_path = dir.path().join("codeslab.dat");
    let slab = ethrexdb::CodeSlab::open_or_create(&slab_path, 1024 * 1024).expect("open slab");

    let mut expected = BTreeMap::new();
    for i in 1..=8u8 {
        let code = vec![0x60, i, 0x60, 0x00, 0x52, 0x60, 0x20, 0x60, 0x00, 0xf3];
        let hash = keccak256(&code);
        assert!(slab.put(hash, &code).expect("put"));
        expected.insert(hash, code);
    }

    let mut seen = BTreeMap::new();
    let count = slab
        .visit_all::<()>(&mut |hash, bytes| {
            seen.insert(hash, bytes.to_vec());
            Ok(())
        })
        .expect("visit_all");
    assert_eq!(count, expected.len() as u64);
    assert_eq!(seen, expected);

    // Concurrent append from inside the first callback must NOT appear in the active scan,
    // and MUST appear on the subsequent scan.
    let late_code = vec![0x60, 0xFE, 0x00];
    let late_hash = keccak256(&late_code);
    let mut appended = false;
    let mut during_seen = BTreeMap::new();
    let count_during = slab
        .visit_all::<()>(&mut |hash, bytes| {
            if !appended {
                appended = true;
                assert!(slab.put(late_hash, &late_code).expect("concurrent put"));
            }
            during_seen.insert(hash, bytes.to_vec());
            Ok(())
        })
        .expect("visit_all during concurrent append");
    assert_eq!(count_during, expected.len() as u64);
    assert!(!during_seen.contains_key(&late_hash));

    expected.insert(late_hash, late_code);
    let mut after_seen = BTreeMap::new();
    let count_after = slab
        .visit_all::<()>(&mut |hash, bytes| {
            after_seen.insert(hash, bytes.to_vec());
            Ok(())
        })
        .expect("visit_all after concurrent append");
    assert_eq!(count_after, expected.len() as u64);
    assert_eq!(after_seen, expected);
}

#[test]
fn code_slab_visit_all_rejects_corrupt_crc_hash_duplicate_and_truncation() {
    use std::io::{Seek, SeekFrom, Write};

    // Case 1: Bad CRC32C ONLY (stored CRC flipped while hash and payload remain intact) ->
    // must fail closed before callback sees corrupt record even though Keccak still matches!
    {
        let dir = tempfile::TempDir::new().unwrap();
        let slab_path = dir.path().join("bad_crc.dat");
        let slab = ethrexdb::CodeSlab::open_or_create(&slab_path, 64 * 1024).expect("open");
        let c1 = vec![0x60, 0x01, 0x00, 0x00];
        let h1 = keccak256(&c1);
        slab.put(h1, &c1).expect("put");
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&slab_path)
            .unwrap();
        // Flip a bit ONLY in the stored CRC32C at offset 64 (header) + 36 = 100.
        let mut crc_bytes = [0u8; 4];
        f.seek(SeekFrom::Start(100)).unwrap();
        std::io::Read::read_exact(&mut f, &mut crc_bytes).unwrap();
        crc_bytes[0] ^= 0xFF;
        f.seek(SeekFrom::Start(100)).unwrap();
        f.write_all(&crc_bytes).unwrap();
        f.sync_all().unwrap();
        let mut called = 0u64;
        assert!(
            slab.visit_all::<()>(&mut |_, _| {
                called += 1;
                Ok(())
            })
            .is_err()
        );
        assert_eq!(called, 0);
    }

    // Case 2: Valid CRC32C but payload does not match code_hash -> must fail closed.
    {
        let dir = tempfile::TempDir::new().unwrap();
        let slab_path = dir.path().join("bad_hash.dat");
        let slab = ethrexdb::CodeSlab::open_or_create(&slab_path, 64 * 1024).expect("open");
        let c1 = vec![0x60, 0x02, 0x00, 0x00];
        let h1 = keccak256(&c1);
        slab.put(h1, &c1).expect("put");
        let forged_payload = vec![0x60, 0x99, 0x00, 0x00];
        // Recompute CRC32C for (h1, len=4, forged_payload).
        let mut crc = crc32c::crc32c(&h1.0);
        crc = crc32c::crc32c_append(crc, &4u32.to_le_bytes());
        crc = crc32c::crc32c_append(crc, &forged_payload);
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .open(&slab_path)
            .unwrap();
        f.seek(SeekFrom::Start(64 + 36)).unwrap();
        f.write_all(&crc.to_le_bytes()).unwrap();
        f.write_all(&forged_payload).unwrap();
        f.sync_all().unwrap();
        let mut called = 0u64;
        assert!(
            slab.visit_all::<()>(&mut |_, _| {
                called += 1;
                Ok(())
            })
            .is_err()
        );
        assert_eq!(called, 0);
    }

    // Case 3: Equal-length valid record B copied over record A's slot -> caught by index alignment!
    {
        let dir = tempfile::TempDir::new().unwrap();
        let slab_path = dir.path().join("dup_rec.dat");
        let slab = ethrexdb::CodeSlab::open_or_create(&slab_path, 64 * 1024).expect("open");
        let ca = vec![0x60, 0xAA, 0x00, 0x00];
        let cb = vec![0x60, 0xBB, 0x00, 0x00];
        slab.put(keccak256(&ca), &ca).expect("put a");
        slab.put(keccak256(&cb), &cb).expect("put b");
        let raw = std::fs::read(&slab_path).unwrap();
        let rec_size = 40 + 4;
        let rec_b = raw[64 + rec_size..64 + 2 * rec_size].to_vec();
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .open(&slab_path)
            .unwrap();
        f.seek(SeekFrom::Start(64)).unwrap();
        f.write_all(&rec_b).unwrap();
        f.sync_all().unwrap();
        let mut called = 0u64;
        assert!(
            slab.visit_all::<()>(&mut |_, _| {
                called += 1;
                Ok(())
            })
            .is_err()
        );
        assert_eq!(called, 0);
    }

    // Case 4: Truncated file shorter than snapshot_len -> must fail closed.
    {
        let dir = tempfile::TempDir::new().unwrap();
        let slab_path = dir.path().join("trunc.dat");
        let slab = ethrexdb::CodeSlab::open_or_create(&slab_path, 64 * 1024).expect("open");
        let c1 = vec![0x60, 0x03, 0x00, 0x00];
        slab.put(keccak256(&c1), &c1).expect("put");
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(&slab_path)
            .unwrap();
        f.set_len(80).unwrap();
        f.sync_all().unwrap();
        assert!(slab.visit_all::<()>(&mut |_, _| Ok(())).is_err());
    }
}

#[test]
fn v6_inline_storage_nested_split_routing_multi_overlay_and_non_v6_guard() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .row_cache_bytes(4 * 1024 * 1024)
        .auto_checkpoint(false);

    // 1. Account with 1 inline slot (`StorageAnchorLoc::Inline`) AND contract with 28 slots all
    // sharing first nibble `0x0` (forcing a nested D=1 storage split!).
    let inline_contract = AccountHash(H256([0x11; 32]));
    let nested_contract = AccountHash(H256([0x22; 32]));
    let mut nested_slots = Vec::new();
    for i in 0u8..28 {
        let mut s = [0u8; 32];
        s[0] = i & 0x0f; // ALL share first nibble 0x0!
        s[1] = i;
        s[31] = i.wrapping_mul(7).wrapping_add(1);
        nested_slots.push((SlotHash(H256(s)), U256::from_u64(1000 + u64::from(i))));
    }
    nested_slots.sort_by_key(|(k, _)| *k);

    let inline_slot = SlotHash(H256([0x33; 32]));
    let mut bulk = vec![
        (
            inline_contract,
            AccountState {
                nonce: 1,
                balance: U256::from_u64(10),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            vec![(inline_slot, U256::from_u64(0xCAFE))],
        ),
        (
            nested_contract,
            AccountState {
                nonce: 2,
                balance: U256::from_u64(20),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            nested_slots,
        ),
    ];
    bulk.sort_by_key(|(a, _, _)| *a);

    let h0 = H256([0x10; 32]);
    let (db, _stats, root0) = Database::bulk_load_v6_streaming(
        store,
        cfg,
        0,
        h0,
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .expect("bulk_load_v6");

    // Hold snap0 across TWO overlapping unsealed commits AND a checkpoint to verify MVCC isolation!
    let snap0 = db.begin_read(At::BlockHash(h0)).expect("snap0");

    // Inline contract (`1` slot) MUST return `Some(SingleLeaf)` matching exact `storage_root`!
    let inline_acct = snap0.account(inline_contract).unwrap().unwrap();
    let inline_anchor = snap0
        .storage_root_anchor_v6(inline_contract)
        .expect("inline anchor")
        .expect("inline non-empty contract must return Some(SingleLeaf)");
    assert_eq!(inline_anchor.to_root_hash(), inline_acct.storage_root);
    assert!(inline_anchor.try_encode_v4().is_ok());

    // Nested contract (`28` slots under first nibble 0x0): MUST execute routed child lookup at
    // `[0x0]` AND verify fetched child's Merkle ref matches parent marker + `try_encode_v4().is_ok()`!
    let nested_root = snap0
        .storage_root_anchor_v6(nested_contract)
        .expect("nested root")
        .expect("nested root present");
    assert_eq!(
        nested_root.to_root_hash(),
        snap0
            .account(nested_contract)
            .unwrap()
            .unwrap()
            .storage_root
    );
    assert!(nested_root.try_encode_v4().is_ok());
    let children = nested_root.inline_children().expect("nested root split");
    assert!(
        children[0].is_split(),
        "first nibble 0x0 with 28 slots must be split, got {:?}",
        children[0]
    );
    let sub0 = snap0
        .storage_anchor_at_prefix_routed_v6(
            nested_contract,
            nibble_prefix(&[0x0]),
            children[0].is_colocated_split(),
        )
        .expect("routed storage lookup")
        .expect("nested child 0x0 must exist");
    assert_eq!(
        sub0.to_child_ref(1),
        children.get_summary(0).to_child_ref(1),
        "routed child Merkle ref must match parent marker"
    );
    assert!(sub0.try_encode_v4().is_ok());

    // Commit two overlapping unsealed blocks updating `inline_contract`.
    let b0 = BlockId {
        number: 0,
        hash: h0,
        state_root: root0,
    };
    let h1 = H256([0x11; 32]);
    let u1 = FlatBlockUpdate {
        block_number: 1,
        block_hash: h1,
        parent: b0,
        accounts: vec![(
            inline_contract,
            Some(AccountState {
                nonce: 2,
                balance: U256::from_u64(11),
                storage_root: inline_acct.storage_root,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        )],
        wiped_storages: Vec::new(),
        storage: Vec::new(),
    };
    let r1 = db.commit_flat_v2(u1).expect("commit 1");
    let snap1 = db.begin_read(At::BlockHash(h1)).expect("snap1");

    let h2 = H256([0x12; 32]);
    let u2 = FlatBlockUpdate {
        block_number: 2,
        block_hash: h2,
        parent: BlockId {
            number: 1,
            hash: h1,
            state_root: r1.state_root,
        },
        accounts: vec![(
            inline_contract,
            Some(AccountState {
                nonce: 3,
                balance: U256::from_u64(12),
                storage_root: inline_acct.storage_root,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        )],
        wiped_storages: Vec::new(),
        storage: Vec::new(),
    };
    let r2 = db.commit_flat_v2(u2).expect("commit 2");
    db.checkpoint_through(h1).expect("checkpoint 1");

    // Verify snap0, snap1, and snap2 all stayed strictly isolated across both overlays + checkpoint!
    let snap2 = db.begin_read(At::BlockHash(h2)).expect("snap2");
    assert_eq!(snap0.account(inline_contract).unwrap().unwrap().nonce, 1);
    assert_eq!(snap1.account(inline_contract).unwrap().unwrap().nonce, 2);
    assert_eq!(snap2.account(inline_contract).unwrap().unwrap().nonce, 3);
    assert_eq!(
        combine_bucket_summaries_to_root(
            DEFAULT_STATE_ANCHOR_DEPTH,
            &snap1.state_level3_anchors_v6().unwrap()
        ),
        r1.state_root
    );
    assert_eq!(
        combine_bucket_summaries_to_root(
            DEFAULT_STATE_ANCHOR_DEPTH,
            &snap2.state_level3_anchors_v6().unwrap()
        ),
        r2.state_root
    );

    // 2. Non-v6 database (Format v4) MUST reject `*_v6` anchor APIs (fail closed).
    let store_v4 = Arc::new(FaultInjectingMemoryStore::new());
    let db_v4 = Database::create_v4(
        store_v4,
        cfg,
        BlockId {
            number: 0,
            hash: h0,
            state_root: EMPTY_TRIE_HASH,
        },
    )
    .expect("create_v4");
    let snap_v4 = db_v4.begin_read(At::Head).expect("snap_v4");
    assert!(snap_v4.state_level3_anchors_v6().is_err());
    assert!(
        snap_v4
            .state_anchor_at_prefix_routed_v6(nibble_prefix(&[0, 0, 0]), false)
            .is_err()
    );
    assert!(snap_v4.storage_root_anchor_v6(inline_contract).is_err());
    assert!(
        snap_v4
            .storage_anchor_at_prefix_routed_v6(inline_contract, NibblePath::empty(), false)
            .is_err()
    );
}

#[test]
fn v6_prefix_scans_exhaustive_lengths_and_sflt_lidx_equivalence() {
    use ethrexdb::{DbError, IoError, PosixFileStore};
    use std::sync::atomic::AtomicBool;
    use tempfile::tempdir;

    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("archive_sflt_equiv.db");
    let sflt_path = dir.path().join("archive_sflt_equiv.sflt");
    let make_cfg = |cache_bytes: usize| {
        Config::default()
            .cache_bytes(cache_bytes)
            .row_cache_bytes(if cache_bytes > 0 { 1024 * 1024 } else { 0 })
            .auto_checkpoint(false)
            .async_checkpoint(false)
    };

    let store = Arc::new(PosixFileStore::create_new(&db_path).expect("create store"));
    let h0 = keccak256(b"sflt-equiv-genesis");
    let db = Database::create_v6(
        store,
        make_cfg(8 * 1024 * 1024),
        BlockId {
            number: 0,
            hash: h0,
            state_root: EMPTY_TRIE_HASH,
        },
    )
    .expect("create_v6");

    let mut ref_accounts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut ref_storage: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>> = BTreeMap::new();

    let contract_a = test_acct("sflt-contract-a");
    let contract_b = test_acct("sflt-contract-b");
    let mut a_slots = Vec::new();
    let mut a_map = BTreeMap::new();
    for i in 0..40u64 {
        let s = test_slot(&format!("a-slot-{i}"));
        let v = U256::from_u64(100 + i);
        a_slots.push((s, Some(v)));
        a_map.insert(s, v);
    }
    let mut b_slots = Vec::new();
    let mut b_map_pre_wipe = BTreeMap::new();
    for i in 0..24u64 {
        let s = test_slot(&format!("b-slot-{i}"));
        let v = U256::from_u64(500 + i);
        b_slots.push((s, Some(v)));
        b_map_pre_wipe.insert(s, v);
    }

    let mut b1_accts = vec![
        (
            contract_a,
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(10),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: keccak256(b"code-a"),
            }),
        ),
        (
            contract_b,
            Some(AccountState {
                nonce: 1,
                balance: U256::from_u64(20),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: keccak256(b"code-b"),
            }),
        ),
    ];
    for i in 0..32u64 {
        let eoa = dense_acct([0xDE, 0xAD, 0x00], i);
        let st = AccountState {
            nonce: i + 1,
            balance: U256::from_u64(1000 + i),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        b1_accts.push((eoa, Some(st)));
        ref_accounts.insert(eoa, st);
    }

    let h1 = keccak256(b"sflt-blk-1");
    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 1,
            block_hash: h1,
            accounts: b1_accts,
            wiped_storages: Vec::new(),
            storage: vec![(contract_a, a_slots), (contract_b, b_slots)],
        })
        .expect("commit 1");
    db.checkpoint_through(h1).expect("checkpoint 1");
    let pinned_pre_wipe = db.begin_read(At::BlockHash(h1)).expect("pinned pre-wipe");
    ref_accounts.insert(
        contract_a,
        pinned_pre_wipe.account(contract_a).unwrap().unwrap(),
    );
    ref_accounts.insert(
        contract_b,
        pinned_pre_wipe.account(contract_b).unwrap().unwrap(),
    );
    ref_storage.insert(contract_a, a_map.clone());
    ref_storage.insert(contract_b, b_map_pre_wipe.clone());

    // Block 2: SELFDESTRUCT + recreate contract_b with overlapping (0..8) and disjoint (100..108)
    // slots, overwrite & delete in contract_a, and delete one EOA.
    let mut b_new_slots = Vec::new();
    let mut b_map_post_wipe = BTreeMap::new();
    for i in 0..8u64 {
        let s = test_slot(&format!("b-slot-{i}"));
        let v = U256::from_u64(9000 + i);
        b_new_slots.push((s, Some(v)));
        b_map_post_wipe.insert(s, v);
    }
    for i in 100..108u64 {
        let s = test_slot(&format!("b-slot-{i}"));
        let v = U256::from_u64(9500 + i);
        b_new_slots.push((s, Some(v)));
        b_map_post_wipe.insert(s, v);
    }
    let deleted_eoa = dense_acct([0xDE, 0xAD, 0x00], 5);
    ref_accounts.remove(&deleted_eoa);
    let del_slot_a = test_slot("a-slot-3");
    let ov_slot_a = test_slot("a-slot-4");
    a_map.remove(&del_slot_a);
    a_map.insert(ov_slot_a, U256::from_u64(424242));

    let h2 = keccak256(b"sflt-blk-2");
    let r2 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: BlockId {
                number: 1,
                hash: h1,
                state_root: r1.state_root,
            },
            block_number: 2,
            block_hash: h2,
            accounts: vec![
                (deleted_eoa, None),
                (
                    contract_b,
                    Some(AccountState {
                        nonce: 2,
                        balance: U256::from_u64(77),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: keccak256(b"code-b-v2"),
                    }),
                ),
            ],
            wiped_storages: vec![contract_b],
            storage: vec![
                (
                    contract_a,
                    vec![
                        (del_slot_a, None),
                        (ov_slot_a, Some(U256::from_u64(424242))),
                    ],
                ),
                (contract_b, b_new_slots),
            ],
        })
        .expect("commit 2");
    db.checkpoint_through(h2).expect("checkpoint 2");
    let snap2 = db.begin_read(At::BlockHash(h2)).expect("snap2");
    ref_accounts.insert(contract_a, snap2.account(contract_a).unwrap().unwrap());
    ref_accounts.insert(contract_b, snap2.account(contract_b).unwrap().unwrap());
    ref_storage.insert(contract_a, a_map.clone());
    ref_storage.insert(contract_b, b_map_post_wipe.clone());

    // Pre-wipe pinned snapshot MUST still yield exact pre-wipe slots (no leakage from block 2).
    let mut pre_wipe_seen = BTreeMap::new();
    pinned_pre_wipe
        .visit_storage_prefix(contract_b, NibblePath::empty(), |s, v| {
            assert!(pre_wipe_seen.insert(s, v).is_none());
            Ok(())
        })
        .expect("pre-wipe scan");
    assert_eq!(pre_wipe_seen, b_map_pre_wipe);

    let check_snapshot_against_ref = |snap: &ethrexdb::ReadSnapshot, label: &str| {
        // 1. Exhaustive prefix lengths 0..=64 for accounts (target: contract_a) and storage.
        let acct_full = NibblePath::from_account(contract_a);
        for len in 0..=64 {
            let pfx = acct_full.slice(0, len);
            let mut got = Vec::new();
            snap.visit_accounts_prefix(pfx, |a, st| {
                got.push((a, st));
                Ok(())
            })
            .expect("visit_accounts_prefix");
            for w in got.windows(2) {
                assert!(
                    w[0].0 < w[1].0,
                    "{label}: account order violated at len {len}"
                );
            }
            let exp: Vec<(AccountHash, AccountState)> = ref_accounts
                .iter()
                .filter(|(a, _)| NibblePath::from_account(**a).starts_with(&pfx))
                .map(|(a, s)| (*a, *s))
                .collect();
            assert_eq!(got, exp, "{label}: account prefix mismatch at len {len}");
        }

        let target_slot = test_slot("b-slot-0");
        let slot_full = NibblePath::from_h256(&target_slot.0);
        for len in 0..=64 {
            let pfx = slot_full.slice(0, len);
            let mut got = Vec::new();
            snap.visit_storage_prefix(contract_b, pfx, |s, v| {
                got.push((s, v));
                Ok(())
            })
            .expect("visit_storage_prefix");
            for w in got.windows(2) {
                assert!(
                    w[0].0 < w[1].0,
                    "{label}: storage order violated at len {len}"
                );
            }
            let exp: Vec<(SlotHash, U256)> = b_map_post_wipe
                .iter()
                .filter(|(s, _)| NibblePath::from_h256(&s.0).starts_with(&pfx))
                .map(|(s, v)| (*s, *v))
                .collect();
            assert_eq!(got, exp, "{label}: storage prefix mismatch at len {len}");
        }

        // 2. Old wiped-only slots MUST be absent both in point reads and prefix scans.
        for i in 8..24u64 {
            let old_s = test_slot(&format!("b-slot-{i}"));
            assert_eq!(
                snap.storage(contract_b, old_s).unwrap(),
                None,
                "{label}: stale slot {i}"
            );
        }
        // 3. Missing account yields empty storage scan.
        let mut missing_seen = 0usize;
        snap.visit_storage_prefix(deleted_eoa, NibblePath::empty(), |_, _| {
            missing_seen += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            missing_seen, 0,
            "{label}: missing account must emit 0 slots"
        );

        // 4. Early callback error propagation stops immediately.
        let mut visits = 0usize;
        let stop_err = snap.visit_accounts_prefix(NibblePath::empty(), |_, _| {
            visits += 1;
            Err(DbError::Io(IoError::Injected("stop-early".into())))
        });
        assert!(
            stop_err.is_err() && visits == 1,
            "{label}: callback error must abort immediately"
        );

        // 5. v6 Merkle anchors reconstruct exact state root.
        let l3 = snap.state_level3_anchors_v6().expect("l3 anchors");
        assert_eq!(
            combine_bucket_summaries_to_root(DEFAULT_STATE_ANCHOR_DEPTH, &l3),
            r2.state_root,
            "{label}: state root mismatch"
        );
        assert!(snap.storage_root_anchor_v6(contract_a).unwrap().is_some());
        assert!(snap.storage_root_anchor_v6(contract_b).unwrap().is_some());
        assert!(snap.storage_root_anchor_v6(deleted_eoa).unwrap().is_none());
    };

    // Baseline: No .sflt, no .lidx
    check_snapshot_against_ref(&snap2, "no-filter-no-lidx");

    // Live filter: Build live .sflt + .lidx
    let cancel = AtomicBool::new(false);
    let fstats = db
        .build_storage_filter_l3_hot_from_snapshot(1 << 20, 7, 2, &cancel)
        .expect("build l3-hot sflt");
    assert!(fstats.is_ribbon);
    assert!(db.save_storage_filter(&sflt_path).expect("save sflt"));
    db.build_leaf_directory().expect("build lidx");
    let snap2_sflt = db
        .begin_read(At::BlockHash(h2))
        .expect("snap2 with sflt+lidx");
    check_snapshot_against_ref(&snap2_sflt, "live-sflt-and-lidx");
    drop(snap2_sflt);
    drop(snap2);
    drop(pinned_pre_wipe);
    drop(db);

    // Cold reopen: Cold-cache reopen + reloaded .sflt
    let store_reopen = Arc::new(PosixFileStore::open(&db_path).expect("reopen store"));
    let db_reopen = Database::open(store_reopen, make_cfg(0)).expect("reopen db");
    assert!(
        db_reopen
            .load_storage_filter(&sflt_path)
            .expect("load sflt")
            .is_some()
    );
    let snap_reopen = db_reopen
        .begin_read(At::BlockHash(h2))
        .expect("snap2 cold reopen");
    check_snapshot_against_ref(&snap_reopen, "cold-reopen-reloaded-sflt");
}

#[test]
fn code_slab_visit_all_concurrent_append_reentrancy_and_stale_cidx() {
    use ethrexdb::CodeSlab;
    use std::fs::OpenOptions;
    use tempfile::tempdir;

    let dir = tempdir().expect("tempdir");
    let code_path = dir.path().join("concurrent.code");
    let cidx_path = CodeSlab::index_path_for(&code_path);
    let slab = Arc::new(CodeSlab::open_or_create(&code_path, 1024 * 1024).expect("open slab"));

    let c1 = b"bytecode-initial-1".to_vec();
    let h1 = keccak256(&c1);
    let c2 = b"bytecode-initial-2".to_vec();
    let h2 = keccak256(&c2);
    let c3 = b"bytecode-concurrent-append-during-visit".to_vec();
    let h3 = keccak256(&c3);

    slab.put_batch(&[(h1, c1.as_slice()), (h2, c2.as_slice())])
        .expect("put initial");
    slab.sync_and_save_index().expect("sync initial");
    // Save stale valid .cidx snapshot (knows only c1, c2).
    let stale_cidx_bytes = std::fs::read(&cidx_path).expect("read cidx");

    // Append c3 INSIDE the visit_all callback AND perform a reentrant slab.get(h1):
    // proves (1) no internal locks are held during callback (no deadlock), and
    // (2) visit_all strictly bounds reads to captured snapshot_len (never sees c3 in this pass).
    let mut seen_pass1 = Vec::new();
    let mut appended_inside = false;
    let count1 = slab
        .visit_all(&mut |hash, bytes| -> std::result::Result<(), String> {
            // Reentrant read must succeed without deadlocking.
            assert_eq!(
                slab.get(h1).map_err(|e| e.to_string())?.as_deref(),
                Some(c1.as_slice())
            );
            if !appended_inside {
                appended_inside = true;
                slab.put_batch(&[(h3, c3.as_slice())])
                    .map_err(|e| e.to_string())?;
                slab.sync_and_save_index().map_err(|e| e.to_string())?;
            }
            seen_pass1.push((hash, bytes.to_vec()));
            Ok(())
        })
        .expect("visit_all initial snapshot");
    assert_eq!(count1, 2);
    assert_eq!(seen_pass1, vec![(h1, c1.clone()), (h2, c2.clone())]);

    // Subsequent visit_all sees all 3 committed entries.
    let mut seen_pass2 = Vec::new();
    let count2 = slab
        .visit_all(&mut |hash, bytes| -> std::result::Result<(), String> {
            seen_pass2.push((hash, bytes.to_vec()));
            Ok(())
        })
        .expect("visit_all after append");
    assert_eq!(count2, 3);
    assert_eq!(
        seen_pass2,
        vec![(h1, c1.clone()), (h2, c2.clone()), (h3, c3.clone())]
    );
    drop(slab);

    // Overwrite .cidx with the stale valid .cidx from before c3, reopen, and verify recovery + visit_all!
    {
        let mut f = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&cidx_path)
            .expect("open cidx");
        std::io::Write::write_all(&mut f, &stale_cidx_bytes).expect("write stale cidx");
        f.sync_all().expect("sync stale cidx");
    }
    let reopened =
        CodeSlab::open_or_create(&code_path, 1024 * 1024).expect("reopen with stale cidx");
    let mut seen_reopen = Vec::new();
    let count_reopen = reopened
        .visit_all(&mut |hash, bytes| -> std::result::Result<(), String> {
            seen_reopen.push((hash, bytes.to_vec()));
            Ok(())
        })
        .expect("visit_all after stale cidx recovery");
    assert_eq!(count_reopen, 3);
    assert_eq!(seen_reopen, vec![(h1, c1), (h2, c2), (h3, c3)]);
}

#[test]
fn v6_merkle_anchors_reopen_cold_cache_and_routed_equivalence() {
    use ethrexdb::PosixFileStore;
    use tempfile::tempdir;

    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("anchors_cold.db");
    let make_cfg = |cache_bytes: usize| {
        Config::default()
            .cache_bytes(cache_bytes)
            .row_cache_bytes(0)
            .auto_checkpoint(false)
            .async_checkpoint(false)
    };

    let mut bulk = Vec::new();
    for i in 0..50u64 {
        let a = dense_acct([0x12, 0x34, 0x00], i);
        let st = AccountState {
            nonce: i + 1,
            balance: U256::from_u64(500 + i),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        bulk.push((a, st, Vec::new()));
    }
    let big = test_acct("cold-big-storage");
    let mut big_slots: Vec<(SlotHash, U256)> = (0..50u64)
        .map(|s| (test_slot(&format!("cold-slot-{s}")), U256::from_u64(1 + s)))
        .collect();
    big_slots.sort_by_key(|(s, _)| *s);
    bulk.push((
        big,
        AccountState {
            nonce: 1,
            balance: U256::from_u64(9),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: keccak256(b"cold-big-code"),
        },
        big_slots,
    ));
    bulk.sort_by_key(|(a, _, _)| *a);

    let h0 = keccak256(b"anchors-cold-0");
    let store = Arc::new(PosixFileStore::create_new(&db_path).expect("create"));
    let (db, _, root0) = Database::bulk_load_v6_streaming(
        store,
        make_cfg(8 * 1024 * 1024),
        0,
        h0,
        BulkConfig::default(),
        bulk.into_iter().map(Ok::<_, BulkError>),
    )
    .expect("bulk load");

    let warm_snap = db.begin_read(At::BlockHash(h0)).expect("warm snap");
    let warm_l3 = warm_snap.state_level3_anchors_v6().expect("warm l3");
    let warm_storage_root = warm_snap
        .storage_root_anchor_v6(big)
        .expect("warm storage root");
    let warm_routed_state = warm_snap
        .state_anchor_at_prefix_routed_v6(
            prefix_from_bucket_index(0x123, DEFAULT_STATE_ANCHOR_DEPTH),
            false,
        )
        .expect("warm routed state");
    assert_eq!(
        combine_bucket_summaries_to_root(DEFAULT_STATE_ANCHOR_DEPTH, &warm_l3),
        root0
    );
    drop(warm_snap);
    drop(db);

    // Cold-cache reopen MUST return bit-for-bit identical anchors and state root.
    let store_cold = Arc::new(PosixFileStore::open(&db_path).expect("reopen"));
    let db_cold = Database::open(store_cold, make_cfg(0)).expect("open cold");
    let cold_snap = db_cold.begin_read(At::BlockHash(h0)).expect("cold snap");
    let cold_l3 = cold_snap.state_level3_anchors_v6().expect("cold l3");
    let cold_storage_root = cold_snap
        .storage_root_anchor_v6(big)
        .expect("cold storage root");
    let cold_routed_state = cold_snap
        .state_anchor_at_prefix_routed_v6(
            prefix_from_bucket_index(0x123, DEFAULT_STATE_ANCHOR_DEPTH),
            false,
        )
        .expect("cold routed state");
    assert_eq!(cold_l3, warm_l3);
    assert_eq!(cold_storage_root, warm_storage_root);
    assert_eq!(cold_routed_state, warm_routed_state);
    assert_eq!(
        combine_bucket_summaries_to_root(DEFAULT_STATE_ANCHOR_DEPTH, &cold_l3),
        root0
    );

    // Verify `state_level1_anchors_v6` matches depth-3 recombination across durable genesis,
    // linear blocks, empty no-op blocks, checkpoint flips, rollbacks, and competing same-height
    // branches with distinct hashes.
    let verify_l1_eq_l3 = |snap: &ethrexdb::ReadSnapshot, expected_root: H256, label: &str| {
        let l1 = snap.state_level1_anchors_v6().expect("l1");
        let l3 = snap.state_level3_anchors_v6().expect("l3");
        let l1_root = combine_bucket_summaries_to_root(1, &l1);
        let l3_root = combine_bucket_summaries_to_root(DEFAULT_STATE_ANCHOR_DEPTH, &l3);
        assert_eq!(l1_root, expected_root, "{label}: l1 root mismatch");
        assert_eq!(l3_root, expected_root, "{label}: l3 root mismatch");
    };
    verify_l1_eq_l3(&cold_snap, root0, "cold-genesis");
    drop(cold_snap);

    let empty_code_hash = keccak256(&[]);
    let b0 = db_cold.head_block();
    let h1 = keccak256(b"l1-block-1");
    let a1 = AccountHash(keccak256(b"l1-acct-1"));
    let r1 = db_cold
        .commit_flat_v2(FlatBlockUpdate {
            parent: b0,
            block_number: 1,
            block_hash: h1,
            accounts: vec![(
                a1,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(100),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: empty_code_hash,
                }),
            )],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .expect("commit b1");
    verify_l1_eq_l3(
        &db_cold.begin_read(At::BlockHash(h1)).unwrap(),
        r1.state_root,
        "block-1",
    );

    // Empty block 2 shares parent state root and level1.
    let h2 = keccak256(b"l1-block-2-empty");
    let r2 = db_cold
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_cold.head_block(),
            block_number: 2,
            block_hash: h2,
            accounts: Vec::new(),
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .expect("commit empty b2");
    assert_eq!(r2.state_root, r1.state_root);
    verify_l1_eq_l3(
        &db_cold.begin_read(At::BlockHash(h2)).unwrap(),
        r2.state_root,
        "block-2-empty",
    );

    // Checkpoint through block 1, then roll back block 2 and commit competing block 2b at the same height.
    db_cold.checkpoint_through(h1).expect("checkpoint h1");
    verify_l1_eq_l3(
        &db_cold.begin_read(At::BlockHash(h1)).unwrap(),
        r1.state_root,
        "block-1-durable",
    );
    verify_l1_eq_l3(
        &db_cold.begin_read(At::BlockHash(h2)).unwrap(),
        r2.state_root,
        "block-2-after-ckpt",
    );

    db_cold
        .rollback_to_block(BlockId {
            number: 1,
            hash: h1,
            state_root: r1.state_root,
        })
        .expect("rollback to h1");
    let h2b = keccak256(b"l1-block-2-competing");
    let a2b = AccountHash(keccak256(b"l1-acct-2b"));
    let r2b = db_cold
        .commit_flat_v2(FlatBlockUpdate {
            parent: db_cold.head_block(),
            block_number: 2,
            block_hash: h2b,
            accounts: vec![(
                a2b,
                Some(AccountState {
                    nonce: 9,
                    balance: U256::from_u64(999),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: empty_code_hash,
                }),
            )],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .expect("commit competing b2b");
    assert_ne!(r2b.state_root, r2.state_root);
    verify_l1_eq_l3(
        &db_cold.begin_read(At::BlockHash(h2b)).unwrap(),
        r2b.state_root,
        "block-2b-competing",
    );
}

#[test]
fn code_slab_bulk_load_error_rolls_back_index_and_offset() {
    let dir = tempfile::TempDir::new().unwrap();
    let slab_path = dir.path().join("bulk_fail.code");
    let slab = ethrexdb::CodeSlab::open_or_create(&slab_path, 64 * 1024).expect("open");

    let c1 = vec![0x60, 0x01, 0x60, 0x02];
    let h1 = keccak256(&c1);
    let c2 = vec![0x60, 0x03, 0x60, 0x04];
    let h2 = keccak256(&c2);
    let wrong_hash = keccak256(b"mismatch");

    // Second item fails validation; first item must NOT remain in index, physical tail must be
    // truncated back to the 64-byte header immediately BEFORE any subsequent write!
    let err = slab.bulk_load(vec![
        Ok::<_, ethrexdb::DbError>((h1, c1.clone())),
        Ok::<_, ethrexdb::DbError>((wrong_hash, c2.clone())),
    ]);
    assert!(err.is_err(), "mismatched code hash must abort bulk_load");
    assert!(
        slab.get(h1).expect("get h1").is_none(),
        "rolled-back h1 must not be indexed"
    );
    assert_eq!(
        std::fs::metadata(&slab_path).expect("stat slab").len(),
        64,
        "failed bulk_load must physically truncate staged tail back to start_off"
    );

    // Subsequent put_batch must NOT deduplicate h1 and must persist cleanly at the original offset.
    let added = slab
        .put_batch(&[(h1, c1.as_slice()), (h2, c2.as_slice())])
        .expect("put_batch");
    assert_eq!(
        added, 2,
        "h1 must not be skipped as already indexed after failed bulk_load"
    );
    slab.sync_and_save_index().expect("sync");

    let mut visited = Vec::new();
    slab.visit_all::<()>(&mut |h, bytes| {
        visited.push((h, bytes.to_vec()));
        Ok(())
    })
    .expect("visit_all");
    assert_eq!(visited.len(), 2);
    assert_eq!(
        slab.get(h1).expect("get h1").as_deref(),
        Some(c1.as_slice())
    );
    assert_eq!(
        slab.get(h2).expect("get h2").as_deref(),
        Some(c2.as_slice())
    );

    // Interior corruption on record 1 while valid record 2 follows MUST fail recovery instead of
    // silently truncating record 2!
    drop(slab);
    let cidx_path = dir.path().join("bulk_fail.code.cidx");
    let _ = std::fs::remove_file(&cidx_path);
    let original_len = std::fs::metadata(&slab_path)
        .expect("stat before corrupt")
        .len();
    {
        use std::io::{Read, Seek, SeekFrom, Write};
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&slab_path)
            .expect("open raw");
        let mut crc_bytes = [0u8; 4];
        f.seek(SeekFrom::Start(64 + 36)).unwrap();
        f.read_exact(&mut crc_bytes).unwrap();
        crc_bytes[0] ^= 0xFF;
        f.seek(SeekFrom::Start(64 + 36)).unwrap();
        f.write_all(&crc_bytes).unwrap();
        f.sync_all().unwrap();
    }
    let reopen_err = ethrexdb::CodeSlab::open_or_create(&slab_path, 64 * 1024);
    assert!(
        reopen_err.is_err(),
        "interior record corruption with valid trailing records must fail closed instead of truncating"
    );
    assert_eq!(
        std::fs::metadata(&slab_path)
            .expect("stat after refused recovery")
            .len(),
        original_len,
        "refused interior corruption recovery must preserve the file intact"
    );

    // Also test all 3 damaged-length interior cases on record 1 (oversized > MAX_BYTECODE_LEN,
    // past-EOF length, and exact-EOF length) while valid record 2 follows: every case must fail
    // closed and preserve exact file length!
    let rec1_len_bytes = (c1.len() as u32).to_le_bytes();
    let exact_eof_len = (original_len - 64 - 40) as u32;
    for (label, bad_len) in [
        ("oversized_len", u32::MAX),
        ("past_eof_len", exact_eof_len + 100),
        ("exact_eof_len", exact_eof_len),
    ] {
        // Restore record 1's CRC first, then corrupt only its length field.
        let p = dir.path().join(format!("bad_len_{label}.code"));
        let s = ethrexdb::CodeSlab::open_or_create(&p, 64 * 1024).unwrap();
        s.put_batch(&[(h1, c1.as_slice()), (h2, c2.as_slice())])
            .unwrap();
        s.sync_and_save_index().unwrap();
        drop(s);
        let _ = std::fs::remove_file(ethrexdb::CodeSlab::index_path_for(&p));
        let len_before = std::fs::metadata(&p).unwrap().len();
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&p)
                .unwrap();
            f.seek(SeekFrom::Start(64 + 32)).unwrap();
            f.write_all(&bad_len.to_le_bytes()).unwrap();
            f.sync_all().unwrap();
        }
        assert!(
            ethrexdb::CodeSlab::open_or_create(&p, 64 * 1024).is_err(),
            "{label}: damaged interior length before valid record 2 must fail closed"
        );
        assert_eq!(
            std::fs::metadata(&p).unwrap().len(),
            len_before,
            "{label}: refused recovery must preserve file length intact"
        );
        let _ = rec1_len_bytes;
    }

    // Complete record whose ONLY damage is its CRC32C field (Keccak still matches payload)
    // followed by 1 trailing byte of the next header, with `.cidx` missing: must fail closed and
    // preserve exact file length rather than truncating the committed record!
    {
        let p = dir.path().join("crc_rot_plus_1b.code");
        let s = ethrexdb::CodeSlab::open_or_create(&p, 64 * 1024).unwrap();
        s.put(h1, &c1).unwrap();
        s.sync_and_save_index().unwrap();
        drop(s);
        let _ = std::fs::remove_file(ethrexdb::CodeSlab::index_path_for(&p));
        {
            use std::io::{Read, Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&p)
                .unwrap();
            let mut crc_bytes = [0u8; 4];
            f.seek(SeekFrom::Start(64 + 36)).unwrap();
            f.read_exact(&mut crc_bytes).unwrap();
            crc_bytes[0] ^= 0xFF;
            f.seek(SeekFrom::Start(64 + 36)).unwrap();
            f.write_all(&crc_bytes).unwrap();
            f.seek(SeekFrom::End(0)).unwrap();
            f.write_all(&[0x42]).unwrap();
            f.sync_all().unwrap();
        }
        let len_before = std::fs::metadata(&p).unwrap().len();
        assert!(
            ethrexdb::CodeSlab::open_or_create(&p, 64 * 1024).is_err(),
            "Keccak-matching record with damaged CRC + 1 trailing byte must fail closed"
        );
        assert_eq!(
            std::fs::metadata(&p).unwrap().len(),
            len_before,
            "refused CRC-rot recovery must preserve file length intact"
        );
    }

    // A repeated record is recovered, and visit_all streams its bytecode once. The same copy
    // written over another record hides that one, which must fail instead of streaming the rest.
    {
        let p = dir.path().join("dup_phys.code");
        let s = ethrexdb::CodeSlab::open_or_create(&p, 64 * 1024).unwrap();
        s.put_batch(&[(h1, c1.as_slice()), (h2, c2.as_slice())])
            .unwrap();
        s.sync_and_save_index().unwrap();
        drop(s);
        let _ = std::fs::remove_file(ethrexdb::CodeSlab::index_path_for(&p));
        let mut raw = std::fs::read(&p).unwrap();
        let record = 64..64 + 40 + c1.len();
        raw.extend_from_within(record.clone());
        std::fs::write(&p, &raw).unwrap();
        let s = ethrexdb::CodeSlab::open_or_create(&p, 64 * 1024).unwrap();
        let visited = || {
            let mut visited = Vec::new();
            let result = s.visit_all::<()>(&mut |h, _| {
                visited.push(h);
                Ok(())
            });
            (result, visited)
        };
        let (result, hashes) = visited();
        assert_eq!((result.unwrap(), hashes), (2, vec![h1, h2]));

        assert_eq!(c1.len(), c2.len());
        raw.copy_within(record.clone(), record.end);
        std::fs::write(&p, &raw).unwrap();
        let (result, hashes) = visited();
        assert!(result.is_err(), "a hidden record must fail the visit");
        assert!(!hashes.contains(&h2));
    }

    // Unwinding panic inside bulk_load iterator must roll back physical tail back to 64 bytes
    // and leave the slab cleanly usable without residual tail bytes.
    {
        let p = dir.path().join("bulk_unwind.code");
        let s = ethrexdb::CodeSlab::open_or_create(&p, 64 * 1024).unwrap();
        let c1_clone = c1.clone();
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut step = 0usize;
            let iter = std::iter::from_fn(move || {
                step += 1;
                if step == 1 {
                    Some(Ok::<_, ethrexdb::DbError>((h1, c1_clone.clone())))
                } else {
                    panic!("simulated iterator unwind");
                }
            });
            let _ = s.bulk_load(iter);
        }));
        assert!(panic_res.is_err(), "expected simulated panic");
        assert_eq!(
            std::fs::metadata(&p).unwrap().len(),
            64,
            "unwinding bulk_load must truncate staged tail back to 64-byte header"
        );
        assert!(s.get(h1).unwrap().is_none());
        assert_eq!(s.put_batch(&[(h1, c1.as_slice())]).unwrap(), 1);
        s.sync_and_save_index().unwrap();
        assert_eq!(s.get(h1).unwrap().as_deref(), Some(c1.as_slice()));
    }
}

#[test]
fn visit_accounts_and_storage_prefix_stream_early_stop() {
    let dir = tempfile::TempDir::new().unwrap();
    let db_path = dir.path().join("stream_stop.dat");
    let store = Arc::new(ethrexdb::PosixFileStore::create_new(&db_path).expect("create store"));
    let cfg = Config::default()
        .cache_bytes(4 * 1024 * 1024)
        .row_cache_bytes(0)
        .auto_checkpoint(false)
        .async_checkpoint(false);
    let (db, _, _) = Database::bulk_load_v6_streaming(
        store,
        cfg,
        0,
        H256::ZERO,
        BulkConfig::default(),
        std::iter::empty::<
            std::result::Result<(AccountHash, AccountState, Vec<(SlotHash, U256)>), BulkError>,
        >(),
    )
    .expect("create v6");
    let empty_code_hash = keccak256(&[]);

    // Commit 16 accounts + storage slots durably and 1 more in overlays.
    let mut accts = Vec::new();
    let mut slot_pairs = Vec::new();
    let target_acct = AccountHash(H256([0x11; 32]));
    for i in 0u8..16 {
        let mut raw = [0u8; 32];
        raw[0] = i;
        raw[31] = 0xaa;
        let a = AccountHash(H256(raw));
        accts.push((
            a,
            Some(AccountState {
                nonce: u64::from(i) + 1,
                balance: U256::from_u64(u64::from(i) * 10 + 1),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: empty_code_hash,
            }),
        ));
    }
    accts.push((
        target_acct,
        Some(AccountState {
            nonce: 1,
            balance: U256::from_u64(5),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: empty_code_hash,
        }),
    ));
    for s in 0u8..12 {
        let mut raw = [0u8; 32];
        raw[0] = s;
        raw[31] = 0x55;
        slot_pairs.push((SlotHash(H256(raw)), Some(U256::from_u64(u64::from(s) + 1))));
    }
    let h1 = keccak256(b"stream-b1");
    db.commit_flat_v2(FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 1,
        block_hash: h1,
        accounts: accts,
        storage: vec![(target_acct, slot_pairs)],
        wiped_storages: Vec::new(),
    })
    .expect("commit b1");
    db.checkpoint_through(h1).expect("checkpoint b1");

    // Add an overlay overwrite + new account & new slot.
    let h2 = keccak256(b"stream-b2");
    let ov_acct = AccountHash(H256([0x00; 32]));
    db.commit_flat_v2(FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 2,
        block_hash: h2,
        accounts: vec![(
            ov_acct,
            Some(AccountState {
                nonce: 99,
                balance: U256::from_u64(777),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: empty_code_hash,
            }),
        )],
        storage: vec![(
            target_acct,
            vec![(SlotHash(H256([0x00; 32])), Some(U256::from_u64(888)))],
        )],
        wiped_storages: Vec::new(),
    })
    .expect("commit b2");

    let snap = db.begin_read(At::BlockHash(h2)).expect("snap");
    let empty_prefix = NibblePath::from_nibbles(&[]).expect("empty prefix");
    // Early-stop on the 2nd account with empty prefix must halt immediately and return the error.
    let mut seen_accts = 0usize;
    let res = snap.visit_accounts_prefix(empty_prefix, |_a, _st| {
        seen_accts += 1;
        if seen_accts == 2 {
            return Err(ethrexdb::DbError::Io(ethrexdb::IoError::Injected(
                "stop".to_string(),
            )));
        }
        Ok(())
    });
    assert!(res.is_err());
    assert_eq!(seen_accts, 2);

    // Early-stop on the 3rd storage slot with empty prefix must halt immediately.
    let mut seen_slots = 0usize;
    let res = snap.visit_storage_prefix(target_acct, empty_prefix, |_s, _v| {
        seen_slots += 1;
        if seen_slots == 3 {
            return Err(ethrexdb::DbError::Io(ethrexdb::IoError::Injected(
                "stop".to_string(),
            )));
        }
        Ok(())
    });
    assert!(res.is_err());
    assert_eq!(seen_slots, 3);
}
