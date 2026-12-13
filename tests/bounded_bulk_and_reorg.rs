use std::collections::BTreeMap;
use std::sync::Arc;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BulkConfig, BulkError, BulkFlatAccount, Config,
    Database, DbError, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, FlatBlockUpdate, H256, PosixFileStore,
    SlotHash, U256, keccak256,
};

fn make_account_hash(seed: u64) -> AccountHash {
    AccountHash(keccak256(&seed.to_be_bytes()))
}

fn make_slot_hash(acct_seed: u64, slot_idx: u64) -> SlotHash {
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&acct_seed.to_be_bytes());
    buf[8..].copy_from_slice(&slot_idx.to_be_bytes());
    SlotHash(keccak256(&buf))
}

#[test]
fn bounded_v6_bulk_load_matches_legacy_and_handles_large_contracts() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Build a rich dataset covering 0, 1, 2, 19, 20, 21, 100, and 10_000 slots
    // PLUS an adversarial deep-shared-prefix contract (>25 slots sharing first 5 bytes / 10 nibbles).
    let mut accounts_map: BTreeMap<AccountHash, (AccountState, Vec<(SlotHash, U256)>)> =
        BTreeMap::new();

    let specs: &[(u64, u64)] = &[
        (1, 0),
        (2, 1),
        (3, 2),
        (4, 19),
        (5, 20),
        (6, 21),
        (7, 100),
        (8, 10_000), // > V6_BOUNDED_LARGE_CONTRACT_SLOTS (4_096): exercises true streaming 2-pass!
    ];
    for &(acct_seed, slot_count) in specs {
        let acct = make_account_hash(acct_seed);
        let mut slots: Vec<(SlotHash, U256)> = (1..=slot_count)
            .map(|j| {
                // Inject occasional zero values to verify zero-skip parity.
                let val = if j % 97 == 0 {
                    U256::ZERO
                } else {
                    U256::from_u64(acct_seed * 100_000 + j)
                };
                (make_slot_hash(acct_seed, j), val)
            })
            .collect();
        slots.sort_unstable_by_key(|(s, _)| *s);
        slots.dedup_by_key(|(s, _)| *s);
        let state = AccountState {
            nonce: acct_seed,
            balance: U256::from_u64(acct_seed * 1_000_000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        accounts_map.insert(acct, (state, slots));
    }

    // Adversarial deep shared prefix (> 20 slots sharing 10 nibbles, crossing V6_STORAGE_MAX_ADAPTIVE_DEPTH = 7)
    {
        let acct = make_account_hash(999);
        let mut slots = Vec::new();
        for j in 1u64..=35 {
            let mut raw = [0u8; 32];
            raw[0] = 0xab;
            raw[1] = 0xcd;
            raw[2] = 0xef;
            raw[3] = 0x12;
            raw[4] = 0x34;
            raw[31] = j as u8;
            slots.push((SlotHash(H256(raw)), U256::from_u64(j + 10)));
        }
        // Also add one distant slot under nibble 0x0 so root combines distant + deep cluster
        let mut distant = [0u8; 32];
        distant[0] = 0x01;
        slots.push((SlotHash(H256(distant)), U256::from_u64(777)));
        slots.sort_unstable_by_key(|(s, _)| *s);
        let state = AccountState {
            nonce: 42,
            balance: U256::from_u64(999),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        accounts_map.insert(acct, (state, slots));
    }

    let block_num = 12_345_678u64;
    let block_hash = keccak256(b"pivot-block-hash");

    // 1. Reference bulk load via legacy `bulk_load_v6_streaming`
    let ref_path = dir.path().join("ref_v6.dat");
    let ref_store = Arc::new(PosixFileStore::create_new(&ref_path).expect("create ref"));
    let ref_iter = accounts_map
        .iter()
        .map(|(&acct, (st, slots))| Ok::<BulkFlatAccount, BulkError>((acct, *st, slots.clone())));
    let (ref_db, _ref_stats, ref_root) = Database::bulk_load_v6_streaming(
        ref_store,
        Config::default(),
        block_num,
        block_hash,
        BulkConfig::default(),
        ref_iter,
    )
    .expect("ref bulk load");
    assert_eq!(ref_db.verify_inline_merkle_v2().expect("ref verify"), ref_root);
    drop(ref_db);

    // 2. Bounded-memory bulk load via `bulk_load_v6_streaming_bounded`
    let bnd_path = dir.path().join("bounded_v6.dat");
    let bnd_store = Arc::new(PosixFileStore::create_new(&bnd_path).expect("create bounded"));
    let acct_iter = accounts_map
        .iter()
        .map(|(&acct, (st, _))| Ok::<_, BulkError>((acct, *st)));
    let (bnd_db, bnd_stats, bnd_root) = Database::bulk_load_v6_streaming_bounded(
        bnd_store,
        Config::default(),
        block_num,
        block_hash,
        Some(ref_root),
        BulkConfig::default(),
        acct_iter,
        |acct| {
            let slots = accounts_map
                .get(&acct)
                .map(|(_, s)| s.clone())
                .unwrap_or_default();
            Ok::<_, BulkError>(slots.into_iter().map(Ok))
        },
    )
    .expect("bounded bulk load");

    assert_eq!(bnd_root, ref_root, "bounded v6 state_root must match legacy exactly");
    assert_eq!(bnd_db.head_block(), BlockId {
        number: block_num,
        hash: block_hash,
        state_root: ref_root,
    });
    assert!(bnd_stats.entries > 10_000);
    assert_eq!(
        bnd_db.verify_inline_merkle_v2().expect("bounded verify"),
        ref_root
    );
    drop(bnd_db);

    // 3. Reopen from disk and verify Merkle + point reads for every account and sampled slots
    let reopened = Database::open(
        Arc::new(PosixFileStore::open(&bnd_path).expect("reopen")),
        Config::default(),
    )
    .expect("open bounded");
    assert_eq!(reopened.state_root(), ref_root);
    assert_eq!(
        reopened.verify_inline_merkle_v2().expect("reopened verify"),
        ref_root
    );
    let snap = reopened.begin_read(At::Head).expect("read head");
    for (&acct, (expected_st, slots)) in &accounts_map {
        let got = snap.get_account_direct(acct).expect("get acct").expect("acct present");
        assert_eq!(got.nonce, expected_st.nonce);
        assert_eq!(got.balance, expected_st.balance);
        for &(slot, val) in slots.iter().step_by(71) {
            let got_slot = snap.get_storage_direct(acct, slot).expect("get slot");
            if val.is_zero() {
                assert_eq!(got_slot, None);
            } else {
                assert_eq!(got_slot, Some(val.0));
            }
        }
    }
}

#[test]
fn bounded_v6_bulk_load_mismatched_root_does_not_write_root_page() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("bad_root.dat");
    let store = Arc::new(PosixFileStore::create_new(&path).expect("create"));
    let acct = make_account_hash(1);
    let st = AccountState {
        nonce: 1,
        balance: U256::from_u64(100),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let wrong_root = keccak256(b"definitely-wrong-root");
    let res = Database::bulk_load_v6_streaming_bounded(
        store,
        Config::default(),
        10,
        keccak256(b"blk10"),
        Some(wrong_root),
        BulkConfig::default(),
        std::iter::once(Ok::<_, BulkError>((acct, st))),
        |_| Ok::<_, BulkError>(std::iter::empty::<Result<(SlotHash, U256), BulkError>>()),
    );
    assert!(
        matches!(res, Err(DbError::Bulk(BulkError::StateRootMismatch { .. }))),
        "expected StateRootMismatch"
    );

    // Reopening the staging file MUST fail because RootPage slot 0 was never written!
    let reopen = Database::open(
        Arc::new(PosixFileStore::open(&path).expect("open file")),
        Config::default(),
    );
    assert!(reopen.is_err(), "failed staging file must not open as valid DB");
}

#[test]
fn rollback_to_block_and_rollback_if_head_handle_reorgs_and_reject_wrong_hash() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("reorg_v6.dat");
    let store = Arc::new(PosixFileStore::create_new(&path).expect("create"));
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .checkpoint_lag(16)
        .async_checkpoint(false)
        .auto_checkpoint(false);
    let db = Database::create_v6(store, cfg, genesis).expect("create v6");

    let a1 = make_account_hash(1);
    let a2 = make_account_hash(2);

    // Commit block 1
    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: keccak256(b"blk1"),
            accounts: vec![(
                a1,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(500),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: vec![],
            wiped_storages: vec![],
        })
        .expect("commit blk1");
    let b1 = BlockId {
        number: 1,
        hash: keccak256(b"blk1"),
        state_root: r1.state_root,
    };

    // Commit block 2a
    let r2a = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: b1,
            block_number: 2,
            block_hash: keccak256(b"blk2a"),
            accounts: vec![(
                a2,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(111),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: vec![],
            wiped_storages: vec![],
        })
        .expect("commit blk2a");
    let b2a = BlockId {
        number: 2,
        hash: keccak256(b"blk2a"),
        state_root: r2a.state_root,
    };

    // Both b1 and b2a are readable & extendable in the ring!
    assert!(db.has_state_root(b1.state_root));
    assert!(db.can_extend_state_root(b1.state_root));
    assert!(db.has_state_root(b2a.state_root));

    // Wrong block hash with SAME state_root MUST be rejected by rollback_to_block!
    let fake_b1 = BlockId {
        number: 1,
        hash: keccak256(b"wrong-hash"),
        state_root: b1.state_root,
    };
    assert!(matches!(
        db.rollback_to_block(fake_b1),
        Err(DbError::ParentMismatch { .. })
    ));

    // Real 1-block reorg: roll back from b2a to b1 and commit sibling b2b!
    let rolled = db.rollback_to_block(b1).expect("rollback to b1");
    assert_eq!(rolled, b1);
    assert_eq!(db.head_block(), b1);

    let r2b = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: b1,
            block_number: 2,
            block_hash: keccak256(b"blk2b"),
            accounts: vec![(
                a2,
                Some(AccountState {
                    nonce: 2,
                    balance: U256::from_u64(222),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: vec![],
            wiped_storages: vec![],
        })
        .expect("commit blk2b");
    let b2b = BlockId {
        number: 2,
        hash: keccak256(b"blk2b"),
        state_root: r2b.state_root,
    };
    assert_ne!(b2a.state_root, b2b.state_root);
    assert_eq!(db.head_block(), b2b);

    // Test rollback_if_head (e.g. unwinding an invalid block whose root mismatched header)
    assert!(!db.rollback_if_head(b2a).expect("non-matching head is no-op"));
    assert_eq!(db.head_block(), b2b);
    assert!(db.rollback_if_head(b2b).expect("unwind matching head"));
    assert_eq!(db.head_block(), b1);

    // Re-commit b2b, checkpoint, and verify restart + inline Merkle
    let r2b_again = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: b1,
            block_number: 2,
            block_hash: keccak256(b"blk2b"),
            accounts: vec![(
                a2,
                Some(AccountState {
                    nonce: 2,
                    balance: U256::from_u64(222),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: vec![],
            wiped_storages: vec![],
        })
        .expect("recommit blk2b");
    assert_eq!(r2b_again.state_root, b2b.state_root);
    db.checkpoint_through(b2b.hash).expect("checkpoint");
    assert_eq!(db.verify_inline_merkle_v2().expect("verify"), b2b.state_root);
    drop(db);

    let reopened = Database::open(
        Arc::new(PosixFileStore::open(&path).expect("reopen")),
        Config::default(),
    )
    .expect("reopen db");
    assert_eq!(reopened.head_block(), b2b);
    assert_eq!(
        reopened.verify_inline_merkle_v2().expect("reopened verify"),
        b2b.state_root
    );
}
