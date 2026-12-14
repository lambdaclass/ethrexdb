use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BulkConfig, BulkError, BulkFlatAccount, Config,
    Database, DbError, DbKey, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexStateStore,
    FlatBlockUpdate, H256, IoError, IoStatsSnapshot, PageId, PageStore, PosixFileStore, ReadBatch,
    SlotHash, U256, WritePage, keccak256,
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

struct RecordingPageStore {
    inner: PosixFileStore,
    page0_writes: Arc<AtomicUsize>,
    page1_writes: Arc<AtomicUsize>,
}

impl RecordingPageStore {
    fn new(inner: PosixFileStore) -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let p0 = Arc::new(AtomicUsize::new(0));
        let p1 = Arc::new(AtomicUsize::new(0));
        (
            Self {
                inner,
                page0_writes: Arc::clone(&p0),
                page1_writes: Arc::clone(&p1),
            },
            p0,
            p1,
        )
    }
}

impl PageStore for RecordingPageStore {
    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
        self.inner.read_pages(ids)
    }

    fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError> {
        for p in pages {
            if p.id == 0 {
                self.page0_writes.fetch_add(1, Ordering::SeqCst);
            } else if p.id == 1 {
                self.page1_writes.fetch_add(1, Ordering::SeqCst);
            }
        }
        self.inner.write_pages(pages)
    }

    fn sync_data(&self) -> Result<(), IoError> {
        self.inner.sync_data()
    }

    fn ensure_len(&self, pages: u64) -> Result<(), IoError> {
        self.inner.ensure_len(pages)
    }

    fn len_bytes(&self) -> Result<u64, IoError> {
        self.inner.len_bytes()
    }

    fn instance_id(&self) -> u64 {
        self.inner.instance_id()
    }

    fn stats(&self) -> IoStatsSnapshot {
        self.inner.stats()
    }

    fn reset_stats(&self) {
        self.inner.reset_stats()
    }
}

type DurableEntryList = Vec<(DbKey, Vec<u8>)>;

fn collect_durable_trees(db: &Database) -> (DurableEntryList, DurableEntryList) {
    let mut data_entries = Vec::new();
    db.visit_durable_entries_streaming(|k, v| {
        data_entries.push((k, v.to_vec()));
        Ok(())
    })
    .expect("visit_durable_entries_streaming");
    let mut merkle_entries = Vec::new();
    db.visit_durable_merkle_entries_streaming(|k, v| {
        merkle_entries.push((k, v.to_vec()));
        Ok(())
    })
    .expect("visit_durable_merkle_entries_streaming");
    (data_entries, merkle_entries)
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
        (8, 10_000), // > V6_BOUNDED_LARGE_CONTRACT_SLOTS (4_096): exercises true streaming passes!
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
    assert_eq!(
        ref_db.verify_inline_merkle_v2().expect("ref verify"),
        ref_root
    );
    let (ref_data_entries, ref_merkle_entries) = collect_durable_trees(&ref_db);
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

    assert_eq!(
        bnd_root, ref_root,
        "bounded v6 state_root must match legacy exactly"
    );
    assert_eq!(
        bnd_db.head_block(),
        BlockId {
            number: block_num,
            hash: block_hash,
            state_root: ref_root,
        }
    );
    assert!(bnd_stats.entries > 10_000);
    assert_eq!(
        bnd_db.verify_inline_merkle_v2().expect("bounded verify"),
        ref_root
    );

    // P2-8: Full byte-for-byte durable tree equivalence (accounts + placement hints + co-located
    // anchors + flat storage + dedicated Merkle tree anchors)!
    let (bnd_data_entries, bnd_merkle_entries) = collect_durable_trees(&bnd_db);
    assert_eq!(
        bnd_data_entries, ref_data_entries,
        "durable flat+colocated entries (including anchor placement & hints) must match legacy byte-for-byte"
    );
    assert_eq!(
        bnd_merkle_entries, ref_merkle_entries,
        "durable Merkle tree entries must match legacy byte-for-byte"
    );
    assert!(
        !bnd_merkle_entries.is_empty(),
        "dataset with 10k-slot contract must emit non-empty Merkle tree anchors"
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
        let got = snap
            .get_account_direct(acct)
            .expect("get acct")
            .expect("acct present");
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
    let raw_store = PosixFileStore::create_new(&path).expect("create");
    let (recording_store, page0_writes, page1_writes) = RecordingPageStore::new(raw_store);
    let store: Arc<dyn PageStore> = Arc::new(recording_store);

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
    assert_eq!(
        page0_writes.load(Ordering::SeqCst),
        0,
        "RootPage slot 0 MUST NEVER be written on StateRootMismatch"
    );
    assert_eq!(
        page1_writes.load(Ordering::SeqCst),
        0,
        "RootPage slot 1 MUST NEVER be written on StateRootMismatch"
    );

    // Reopening the staging file MUST fail because RootPage slot 0 was never written!
    let reopen = Database::open(
        Arc::new(PosixFileStore::open(&path).expect("open file")),
        Config::default(),
    );
    assert!(
        reopen.is_err(),
        "failed staging file must not open as valid DB"
    );
}

#[test]
fn bounded_v6_pass2b_drift_same_count_value_change_and_key_replacement_rejected() {
    let dir = tempfile::tempdir().expect("tempdir");
    let acct = make_account_hash(4242);
    let st = AccountState {
        nonce: 5,
        balance: U256::from_u64(50_000),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };

    // 4,200 nonzero slots (> V6_BOUNDED_LARGE_CONTRACT_SLOTS = 4,096) to force the uncached
    // 3-pass streaming path (Pass 1 root, Pass 2A anchors, Pass 2B flat rows).
    let mut base_slots: Vec<(SlotHash, U256)> = (1u64..=4_200)
        .map(|j| (make_slot_hash(4242, j), U256::from_u64(j * 13 + 7)))
        .collect();
    base_slots.sort_unstable_by_key(|(s, _)| *s);
    base_slots.dedup_by_key(|(s, _)| *s);
    assert!(base_slots.len() > 4_096);

    // Case A: Pass 2B changes ONE nonzero value while keeping identical keys and count.
    {
        let path = dir.path().join("drift_val.dat");
        let raw_store = PosixFileStore::create_new(&path).expect("create");
        let (rec_store, p0, p1) = RecordingPageStore::new(raw_store);
        let calls = AtomicUsize::new(0);
        let res = Database::bulk_load_v6_streaming_bounded(
            Arc::new(rec_store),
            Config::default(),
            100,
            keccak256(b"drift-val"),
            None,
            BulkConfig::default(),
            std::iter::once(Ok::<_, BulkError>((acct, st))),
            |_| {
                let pass = calls.fetch_add(1, Ordering::SeqCst);
                let mut slots = base_slots.clone();
                if pass == 2 {
                    // Mutate one value in Pass 2B preserving sort order and nonzero count!
                    slots[2_048].1 = U256::from_u64(999_999_999);
                }
                Ok::<_, BulkError>(slots.into_iter().map(Ok))
            },
        );
        assert!(
            matches!(
                res,
                Err(DbError::Bulk(BulkError::StorageRootMismatch { account, .. }))
                    if account == acct
            ),
            "Pass-2B same-count value drift MUST fail with StorageRootMismatch"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            3,
            "expected all 3 passes to run"
        );
        assert_eq!(
            p0.load(Ordering::SeqCst),
            0,
            "slot 0 must never be written on Pass-2B drift"
        );
        assert_eq!(
            p1.load(Ordering::SeqCst),
            0,
            "slot 1 must never be written on Pass-2B drift"
        );
    }

    // Case B: Pass 2B replaces ONE key with a different sorted key while keeping identical count.
    {
        let path = dir.path().join("drift_key.dat");
        let raw_store = PosixFileStore::create_new(&path).expect("create");
        let (rec_store, p0, p1) = RecordingPageStore::new(raw_store);
        let calls = AtomicUsize::new(0);

        // Pick an index where we can replace key[idx] with a strictly-in-between key.
        let mut replacement_idx = None;
        let mut replacement_key = None;
        for idx in 1..(base_slots.len() - 1) {
            let prev = base_slots[idx - 1].0.0.0;
            let cur = base_slots[idx].0.0.0;
            let next = base_slots[idx + 1].0.0.0;
            let mut cand = cur;
            if cand[31] < u8::MAX {
                cand[31] += 1;
                if cand > prev && cand < next && cand != cur {
                    replacement_idx = Some(idx);
                    replacement_key = Some(SlotHash(H256(cand)));
                    break;
                }
            }
        }
        let idx = replacement_idx.expect("found in-between key");
        let new_key = replacement_key.expect("new key");

        let res = Database::bulk_load_v6_streaming_bounded(
            Arc::new(rec_store),
            Config::default(),
            101,
            keccak256(b"drift-key"),
            None,
            BulkConfig::default(),
            std::iter::once(Ok::<_, BulkError>((acct, st))),
            |_| {
                let pass = calls.fetch_add(1, Ordering::SeqCst);
                let mut slots = base_slots.clone();
                if pass == 2 {
                    // Replace key at `idx` preserving strictly ascending order & exact count!
                    slots[idx].0 = new_key;
                }
                Ok::<_, BulkError>(slots.into_iter().map(Ok))
            },
        );
        assert!(
            matches!(
                res,
                Err(DbError::Bulk(BulkError::StorageRootMismatch { account, .. }))
                    if account == acct
            ),
            "Pass-2B same-count key replacement MUST fail with StorageRootMismatch"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            3,
            "expected all 3 passes to run"
        );
        assert_eq!(
            p0.load(Ordering::SeqCst),
            0,
            "slot 0 must never be written on Pass-2B drift"
        );
        assert_eq!(
            p1.load(Ordering::SeqCst),
            0,
            "slot 1 must never be written on Pass-2B drift"
        );
    }
}

#[test]
fn bounded_v6_rejects_unsorted_and_duplicate_slots() {
    let dir = tempfile::tempdir().expect("tempdir");
    let acct = make_account_hash(303);
    let st = AccountState {
        nonce: 1,
        balance: U256::from_u64(10),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let s1 = SlotHash(H256([0x10; 32]));
    let s2 = SlotHash(H256([0x20; 32]));

    // Out-of-order slots rejected.
    let res_unsorted = Database::bulk_load_v6_streaming_bounded(
        Arc::new(PosixFileStore::create_new(dir.path().join("unsorted.dat")).unwrap()),
        Config::default(),
        1,
        keccak256(b"u"),
        None,
        BulkConfig::default(),
        std::iter::once(Ok::<_, BulkError>((acct, st))),
        |_| {
            Ok::<_, BulkError>(
                vec![(s2, U256::from_u64(1)), (s1, U256::from_u64(2))]
                    .into_iter()
                    .map(Ok),
            )
        },
    );
    assert!(matches!(
        res_unsorted,
        Err(DbError::Bulk(BulkError::KeysNotStrictlyIncreasing { .. }))
    ));

    // Duplicate key involving a zero value is also rejected (checked before zero-skipping).
    let res_dup_zero = Database::bulk_load_v6_streaming_bounded(
        Arc::new(PosixFileStore::create_new(dir.path().join("dup_zero.dat")).unwrap()),
        Config::default(),
        1,
        keccak256(b"dz"),
        None,
        BulkConfig::default(),
        std::iter::once(Ok::<_, BulkError>((acct, st))),
        |_| {
            Ok::<_, BulkError>(
                vec![(s1, U256::ZERO), (s1, U256::from_u64(5))]
                    .into_iter()
                    .map(Ok),
            )
        },
    );
    assert!(matches!(
        res_dup_zero,
        Err(DbError::Bulk(BulkError::KeysNotStrictlyIncreasing { .. }))
    ));
}

#[test]
fn owned_and_borrowed_sessions_reject_parent_identity_mismatch() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("session_parent.dat");
    let store = Arc::new(PosixFileStore::create_new(&path).expect("create"));
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"sess-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .checkpoint_lag(16)
        .async_checkpoint(false)
        .auto_checkpoint(false);
    let db = Arc::new(Database::create_v6(store, cfg, genesis).expect("create v6"));

    let acct = make_account_hash(88);
    let s1 = make_slot_hash(88, 1);
    let blk1_hash = keccak256(b"blk1-same-hash");

    // Commit block 1 with root R1.
    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: blk1_hash,
            accounts: vec![(
                acct,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(100),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: vec![(acct, vec![(s1, Some(U256::from_u64(1)))])],
            wiped_storages: vec![],
        })
        .expect("commit R1");
    let b1_r1 = BlockId {
        number: 1,
        hash: blk1_hash,
        state_root: r1.state_root,
    };

    // 1. Same hash, wrong state_root -> MUST fail immediately on both owned & borrowed sessions!
    let wrong_root_parent = BlockId {
        number: 1,
        hash: blk1_hash,
        state_root: keccak256(b"wrong-state-root"),
    };
    assert!(matches!(
        db.begin_v2_block_session_owned(wrong_root_parent, 2, keccak256(b"blk2")),
        Err(DbError::ParentMismatch { .. })
    ));
    assert!(matches!(
        db.begin_v2_block_session(wrong_root_parent, 2, keccak256(b"blk2")),
        Err(DbError::ParentMismatch { .. })
    ));

    // 2. Same hash & state_root, wrong number -> MUST fail immediately!
    let wrong_num_parent = BlockId {
        number: 99,
        hash: blk1_hash,
        state_root: r1.state_root,
    };
    assert!(matches!(
        db.begin_v2_block_session_owned(wrong_num_parent, 100, keccak256(b"blk100")),
        Err(DbError::ParentMismatch { .. })
    ));

    // 2b. Session::finish MUST reject mismatched caller-supplied update identity (P2-9)!
    {
        let sess_bad_upd = db
            .begin_v2_block_session_owned(b1_r1, 2, keccak256(b"blk2-expected"))
            .expect("begin session");
        let err = sess_bad_upd.finish(FlatBlockUpdate {
            parent: genesis, // wrong parent!
            block_number: 2,
            block_hash: keccak256(b"blk2-expected"),
            accounts: vec![],
            storage: vec![],
            wiped_storages: vec![],
        });
        assert!(
            matches!(err, Err(DbError::ParentMismatch { .. })),
            "finish() must reject mismatched update.parent instead of silently overwriting"
        );
    }

    // 3. Session starts on valid (1, H, R1), then DB rolls back and commits (1, H, R2).
    // Finishing the session MUST fail with ParentMismatch and leave R2 intact!
    let sess = db
        .begin_v2_block_session_owned(b1_r1, 2, keccak256(b"blk2"))
        .expect("begin owned session on R1");
    db.rollback_to_block(genesis).expect("rollback");
    let r2 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: blk1_hash,
            accounts: vec![(
                acct,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(200),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: vec![(acct, vec![(s1, Some(U256::from_u64(2)))])],
            wiped_storages: vec![],
        })
        .expect("commit R2");
    assert_ne!(r1.state_root, r2.state_root);

    let finish_res = sess.finish(FlatBlockUpdate {
        parent: b1_r1,
        block_number: 2,
        block_hash: keccak256(b"blk2"),
        accounts: vec![],
        storage: vec![],
        wiped_storages: vec![],
    });
    assert!(
        matches!(finish_res, Err(DbError::ParentMismatch { .. })),
        "session bound to R1 MUST fail when active parent became R2"
    );
    assert_eq!(db.state_root(), r2.state_root);
}

#[test]
fn verify_inline_merkle_v2_streaming_handles_parallel_fanout_and_large_contract() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Spread 300 accounts across buckets (forcing FanOutPage root -> parallel verification path)
    // plus one large contract with 12,000 slots to exercise O(64) streaming verification!
    let mut accounts_map: BTreeMap<AccountHash, (AccountState, Vec<(SlotHash, U256)>)> =
        BTreeMap::new();
    for seed in 1u64..=300 {
        let acct = make_account_hash(10_000 + seed);
        let slot_count = if seed == 150 {
            12_000u64
        } else if seed % 17 == 0 {
            50u64
        } else {
            0u64
        };
        let mut slots: Vec<(SlotHash, U256)> = (1..=slot_count)
            .map(|j| {
                (
                    make_slot_hash(10_000 + seed, j),
                    U256::from_u64(seed * 1_000_000 + j),
                )
            })
            .collect();
        slots.sort_unstable_by_key(|(s, _)| *s);
        slots.dedup_by_key(|(s, _)| *s);
        let st = AccountState {
            nonce: seed,
            balance: U256::from_u64(seed * 777),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        accounts_map.insert(acct, (st, slots));
    }

    let path = dir.path().join("parallel_verify.dat");
    let store = Arc::new(PosixFileStore::create_new(&path).expect("create"));
    let (db, _stats, root) = Database::bulk_load_v6_streaming_bounded(
        store,
        Config::default(),
        555,
        keccak256(b"par-verify"),
        None,
        BulkConfig::default(),
        accounts_map
            .iter()
            .map(|(&a, (s, _))| Ok::<_, BulkError>((a, *s))),
        |acct| {
            let slots = accounts_map
                .get(&acct)
                .map(|(_, s)| s.clone())
                .unwrap_or_default();
            Ok::<_, BulkError>(slots.into_iter().map(Ok))
        },
    )
    .expect("bulk load");

    // Verify both live and reopened DB via streaming O(64) storage verifier.
    assert_eq!(db.verify_inline_merkle_v2().expect("verify live"), root);
    drop(db);
    let reopened = Database::open(
        Arc::new(PosixFileStore::open(&path).expect("open")),
        Config::default(),
    )
    .expect("reopen");
    assert_eq!(
        reopened.verify_inline_merkle_v2().expect("verify reopened"),
        root
    );
}

#[test]
fn bounded_path_import_cleans_up_staging_on_failure_and_preserves_existing_target() {
    let dir = tempfile::tempdir().expect("tempdir");
    let target = dir.path().join("snap_state.dat");
    let acct = make_account_hash(9001);
    let st = AccountState {
        nonce: 7,
        balance: U256::from_u64(777),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };

    // 1. Failing import (wrong expected_state_root) MUST clean up staging file completely!
    let wrong_root = keccak256(b"wrong-root");
    let fail_res = EthrexStateStore::bulk_load_v6_streaming_bounded_path(
        &target,
        Config::default(),
        10,
        keccak256(b"blk10"),
        Some(wrong_root),
        BulkConfig::default(),
        std::iter::once(Ok::<_, BulkError>((acct, st))),
        |_| Ok::<_, BulkError>(std::iter::empty::<Result<(SlotHash, U256), BulkError>>()),
    );
    assert!(matches!(
        fail_res,
        Err(DbError::Bulk(BulkError::StateRootMismatch { .. }))
    ));
    assert!(
        !target.exists(),
        "target file must not exist after failed import"
    );
    let leftovers: Vec<_> = std::fs::read_dir(dir.path())
        .expect("read_dir")
        .map(|e| e.unwrap().file_name())
        .collect();
    assert!(
        leftovers.is_empty(),
        "failed path import left stranded staging files: {leftovers:?}"
    );

    // 2. Retrying at the EXACT same path with valid root succeeds and leaves zero staging files!
    let (store, _stats, root) = EthrexStateStore::bulk_load_v6_streaming_bounded_path(
        &target,
        Config::default(),
        10,
        keccak256(b"blk10"),
        None,
        BulkConfig::default(),
        std::iter::once(Ok::<_, BulkError>((acct, st))),
        |_| Ok::<_, BulkError>(std::iter::empty::<Result<(SlotHash, U256), BulkError>>()),
    )
    .expect("retry at same path must succeed");
    assert!(
        target.exists(),
        "target file must exist after successful import"
    );
    assert_eq!(store.database().state_root(), root);
    assert_eq!(
        store
            .database()
            .verify_inline_merkle_v2()
            .expect("verify imported"),
        root
    );
    let entries: Vec<_> = std::fs::read_dir(dir.path())
        .expect("read_dir")
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(
        entries,
        vec![std::ffi::OsString::from("snap_state.dat")],
        "no staging files may remain after successful publish"
    );
    // P1-3: Exclusive lock MUST have remained held continuously through publication so a second
    // exclusive opener on `target` is rejected while `store` is alive!
    assert!(
        PosixFileStore::open(&target).is_err(),
        "published DB must still hold exclusive flock without a lock-release gap"
    );
    drop(store);

    // 3. Calling again on an existing target MUST fail with AlreadyExists without clobbering!
    let orig_len = std::fs::metadata(&target).expect("meta").len();
    let dup_res = EthrexStateStore::bulk_load_v6_streaming_bounded_path(
        &target,
        Config::default(),
        11,
        keccak256(b"blk11"),
        None,
        BulkConfig::default(),
        std::iter::once(Ok::<_, BulkError>((acct, st))),
        |_| Ok::<_, BulkError>(std::iter::empty::<Result<(SlotHash, U256), BulkError>>()),
    );
    assert!(matches!(
        dup_res,
        Err(DbError::Io(IoError::Os(ref e))) if e.kind() == std::io::ErrorKind::AlreadyExists
    ));
    assert_eq!(std::fs::metadata(&target).expect("meta").len(), orig_len);
    let entries_after: Vec<_> = std::fs::read_dir(dir.path())
        .expect("read_dir")
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(
        entries_after,
        vec![std::ffi::OsString::from("snap_state.dat")]
    );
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
    assert!(
        !db.rollback_if_head(b2a)
            .expect("non-matching head is no-op")
    );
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
    assert_eq!(
        db.verify_inline_merkle_v2().expect("verify"),
        b2b.state_root
    );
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
