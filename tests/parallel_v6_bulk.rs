#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ethrexdb::{
    AccountHash, AccountState, At, BulkConfig, BulkError, Config, Database, DbError, DbKey,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexStateStore, FORMAT_MAJOR_V6, FlatBlockUpdate, H256,
    IoError, IoStatsSnapshot, NibblePath, PageId, PageStore, PosixFileStore, ReadBatch,
    SHARD_RANGES_16, SlotHash, U256, WritePage, keccak256, verify_mpt_proof,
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
type DatasetMap = BTreeMap<AccountHash, (AccountState, Vec<(SlotHash, U256)>)>;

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

fn build_rich_dataset() -> DatasetMap {
    let mut map: DatasetMap = BTreeMap::new();

    // Ensure every 16-shard bucket has accounts + varying contract sizes including
    // mega-contracts (>4,096 slots triggering 3-pass streaming), shared storage roots,
    // and deep shared-prefix slots.
    for seed in 1u64..=640 {
        let acct = make_account_hash(seed);
        let slot_count: u64 = match seed {
            10 | 200 => 5_500, // 2 mega-contracts exceeding 4,096-slot cache threshold
            11..=15 => 120,
            16..=30 => 25,
            31..=50 => 20,
            51..=80 => 19,
            81..=120 => 3,
            121..=160 => 1,
            _ if seed % 7 == 0 => 35,
            _ if seed % 3 == 0 => 5,
            _ => 0,
        };
        let mut slots = Vec::with_capacity(slot_count as usize);
        for i in 0..slot_count {
            let s = make_slot_hash(seed, i);
            let v = if i % 13 == 0 {
                // Include some zero values (skipped during bulk load)
                U256::ZERO
            } else {
                U256::from_u64(seed * 100_000 + i + 1)
            };
            slots.push((s, v));
        }
        slots.sort_unstable_by_key(|(s, _)| *s);
        let state = AccountState {
            nonce: seed,
            balance: U256::from_u64(seed * 1_000_000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: if slot_count > 0 {
                keccak256(&seed.to_le_bytes())
            } else {
                EMPTY_KECCAK_HASH
            },
        };
        map.insert(acct, (state, slots));
    }

    // Two distinct contracts with identical storage slots (shared storage root).
    let mut shared_slots = Vec::new();
    for i in 0u64..64 {
        shared_slots.push((make_slot_hash(99_999, i), U256::from_u64(i + 42)));
    }
    shared_slots.sort_unstable_by_key(|(s, _)| *s);
    for seed in [70_001u64, 70_002u64] {
        let acct = make_account_hash(seed);
        let state = AccountState {
            nonce: 7,
            balance: U256::from_u64(777),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: keccak256(b"shared-storage-code"),
        };
        map.insert(acct, (state, shared_slots.clone()));
    }

    // Adversarial deep shared-prefix storage slots (first 5 bytes identical).
    let deep_acct = make_account_hash(88_888);
    let mut deep_slots = Vec::new();
    for i in 0u64..48 {
        let mut raw = [0u8; 32];
        raw[0..5].copy_from_slice(&[0xab, 0xcd, 0xef, 0x12, 0x34]);
        raw[5..13].copy_from_slice(&i.to_be_bytes());
        deep_slots.push((SlotHash(H256(raw)), U256::from_u64(i + 1)));
    }
    deep_slots.sort_unstable_by_key(|(s, _)| *s);
    map.insert(
        deep_acct,
        (
            AccountState {
                nonce: 9,
                balance: U256::from_u64(999),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: keccak256(b"deep-prefix-code"),
            },
            deep_slots,
        ),
    );

    map
}

fn shard_ranges_n(n: usize) -> Vec<(u8, u8)> {
    assert!(256usize.is_multiple_of(n) && (1..=16).contains(&n));
    let step = 256 / n;
    (0..n)
        .map(|i| ((i * step) as u8, ((i + 1) * step - 1) as u8))
        .collect()
}

fn verify_db_and_proofs(db: &Database, expected_root: H256, dataset: &DatasetMap) {
    assert_eq!(db.format_major(), FORMAT_MAJOR_V6);
    assert_eq!(db.head_block().state_root, expected_root);

    let verified_root = db
        .verify_inline_merkle_v2()
        .expect("verify_inline_merkle_v2");
    assert_eq!(verified_root, expected_root);

    let (audit, _tree_stats) = db
        .audit_allocator_and_stats()
        .expect("audit_allocator_and_stats");
    assert_eq!(
        audit.free_or_quarantined_pages, 0,
        "must have zero free pages"
    );
    assert_eq!(audit.free_list_meta_pages, 0, "must have zero free meta pages");
    assert_eq!(
        audit.next_id,
        audit.live_tree_pages + 2,
        "every allocated page in [2, next_id) must be live with zero leaks"
    );

    // Verify Format v6 MPT proofs for EOAs, small contracts, mega-contracts, and absent keys.
    let snap = db.begin_read(At::Head).expect("begin_read");
    let sample_seeds = [1u64, 10, 12, 16, 81, 200, 70_001, 70_002, 88_888];
    for seed in sample_seeds {
        let acct = make_account_hash(seed);
        let (_, slots) = dataset.get(&acct).expect("sample account present");
        let query_slots: Vec<SlotHash> = slots
            .iter()
            .filter(|(_, v)| !v.is_zero())
            .take(5)
            .map(|(s, _)| *s)
            .chain(std::iter::once(make_slot_hash(seed, 999_999))) // absent slot proof
            .collect();
        let proof = snap.get_proof_v6(acct, &query_slots).expect("get_proof_v6");
        let acct_state = proof.state.expect("account state present");
        let mut acct_rlp_buf = [0u8; 112];
        let acct_rlp = acct_state.encode_rlp_stack(&mut acct_rlp_buf);
        let verified_acct = verify_mpt_proof(
            expected_root,
            &NibblePath::from_account(acct),
            &proof.account_proof,
        )
        .expect("account proof verification");
        assert_eq!(
            verified_acct.as_deref(),
            Some(acct_rlp),
            "account proof RLP mismatch for seed {seed}"
        );
        for sp in &proof.storage_proofs {
            let expected_val_rlp = if sp.value.is_zero() {
                None
            } else {
                let mut buf = Vec::new();
                ethrexdb::codec::rlp_encode_u256(&sp.value, &mut buf);
                Some(buf)
            };
            let verified_slot = verify_mpt_proof(
                acct_state.storage_root,
                &NibblePath::from_h256(&sp.slot.0),
                &sp.proof,
            )
            .expect("storage proof verification");
            assert_eq!(
                verified_slot, expected_val_rlp,
                "storage proof failed for seed {seed}, slot {:?}",
                sp.slot
            );
        }
    }

    // Absent account proof.
    let absent_acct = make_account_hash(12_345_678);
    assert!(!dataset.contains_key(&absent_acct));
    let absent_proof = snap.get_proof_v6(absent_acct, &[]).expect("absent proof");
    assert!(absent_proof.state.is_none());
    let verified_absent = verify_mpt_proof(
        expected_root,
        &NibblePath::from_account(absent_acct),
        &absent_proof.account_proof,
    )
    .expect("absent account proof verification");
    assert!(verified_absent.is_none());
}

#[test]
fn parallel_v6_bulk_parity_1_2_4_16_shards_exact_match() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dataset = Arc::new(build_rich_dataset());
    let block_num = 22_000_000u64;
    let block_hash = keccak256(b"parallel-v6-parity-block");

    // 1. Single-threaded reference build via `bulk_load_v6_streaming_bounded_path`.
    let ref_path = dir.path().join("ref_1t.dat");
    let ref_accts: Vec<(AccountHash, AccountState)> =
        dataset.iter().map(|(&a, (st, _))| (a, *st)).collect();
    let (ref_store, ref_stats, ref_root) = EthrexStateStore::bulk_load_v6_streaming_bounded_path(
        &ref_path,
        Config::default(),
        block_num,
        block_hash,
        None,
        BulkConfig::default(),
        ref_accts.into_iter().map(Ok::<_, BulkError>),
        |acct| {
            let slots = dataset
                .get(&acct)
                .map(|(_, s)| s.clone())
                .unwrap_or_default();
            Ok::<_, BulkError>(slots.into_iter().map(Ok::<_, BulkError>))
        },
    )
    .expect("single-threaded reference bulk load");
    let ref_db = ref_store.database();
    verify_db_and_proofs(ref_db, ref_root, &dataset);
    let ref_trees = collect_durable_trees(ref_db);
    let ref_file_len = std::fs::metadata(&ref_path).unwrap().len();

    // Prepare a live follow-up block update to execute on both reference and 16-shard DBs.
    let mega_acct = make_account_hash(10);
    let new_acct = make_account_hash(999_001);
    let live_update = |parent| FlatBlockUpdate {
        parent,
        block_number: block_num + 1,
        block_hash: keccak256(b"live-block-after-parallel-bulk"),
        accounts: vec![
            (
                mega_acct,
                Some(AccountState {
                    nonce: 99,
                    balance: U256::from_u64(42_000_000),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: keccak256(&10u64.to_le_bytes()),
                }),
            ),
            (
                new_acct,
                Some(AccountState {
                    nonce: 1,
                    balance: U256::from_u64(5_000),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            ),
        ],
        storage: vec![(
            mega_acct,
            vec![
                (make_slot_hash(10, 0), Some(U256::from_u64(999_999))),
                (make_slot_hash(10, 1), None), // delete existing slot
                (make_slot_hash(10, 50_000), Some(U256::from_u64(123_456))),
            ],
        )],
        wiped_storages: vec![],
    };

    let ref_receipt = ref_db
        .commit_flat_v2(live_update(ref_db.head_block()))
        .expect("ref commit_flat_v2");
    ref_db
        .checkpoint_through(ref_receipt.visible.block.hash)
        .expect("ref checkpoint");
    assert_eq!(
        ref_db.verify_inline_merkle_v2().unwrap(),
        ref_receipt.visible.block.state_root
    );
    ref_db.shutdown().unwrap();
    drop(ref_store);

    // 2. Compare against 1, 2, 4, and 16 shards in parallel!
    for num_shards in [1usize, 2, 4, 16] {
        let ranges = shard_ranges_n(num_shards);
        let par_path = dir.path().join(format!("par_{num_shards}s.dat"));
        let ds = Arc::clone(&dataset);
        let (par_store, par_stats, par_root) = EthrexStateStore::bulk_load_v6_sharded_parallel_path(
            &par_path,
            Config::default(),
            block_num,
            block_hash,
            Some(ref_root),
            BulkConfig::default().with_workers(num_shards),
            &ranges,
            |_shard_idx, b_lo, b_hi| {
                let shard_accts: Vec<(AccountHash, AccountState)> = ds
                    .iter()
                    .filter(|(a, _)| a.0.0[0] >= b_lo && a.0.0[0] <= b_hi)
                    .map(|(&a, (st, _))| (a, *st))
                    .collect();
                let ds_slots = Arc::clone(&ds);
                let open_slots = move |acct: AccountHash| {
                    let slots = ds_slots
                        .get(&acct)
                        .map(|(_, s)| s.clone())
                        .unwrap_or_default();
                    Ok::<_, BulkError>(slots.into_iter().map(Ok::<_, BulkError>))
                };
                Ok::<_, BulkError>((shard_accts.into_iter().map(Ok::<_, BulkError>), open_slots))
            },
        )
        .unwrap_or_else(|e| panic!("parallel {num_shards}-shard bulk load failed: {e}"));

        assert_eq!(par_root, ref_root, "root mismatch for {num_shards} shards");
        assert_eq!(par_stats.entries, ref_stats.entries);
        assert_eq!(par_stats.leaf_pages, ref_stats.leaf_pages);
        assert_eq!(par_stats.branch_pages, ref_stats.branch_pages);
        assert_eq!(par_stats.total_pages, ref_stats.total_pages);
        assert_eq!(
            std::fs::metadata(&par_path).unwrap().len(),
            ref_file_len,
            "file size mismatch for {num_shards} shards"
        );

        let par_db = par_store.database();
        verify_db_and_proofs(par_db, par_root, &dataset);
        let par_trees = collect_durable_trees(par_db);
        assert_eq!(
            par_trees, ref_trees,
            "durable physical + merkle trees differ for {num_shards} shards"
        );

        // Execute live follow-up block and verify exact post-block root parity!
        let par_receipt = par_db
            .commit_flat_v2(live_update(par_db.head_block()))
            .expect("par commit_flat_v2");
        assert_eq!(
            par_receipt.visible.block.state_root, ref_receipt.visible.block.state_root,
            "post-block state_root mismatch for {num_shards} shards"
        );
        par_db
            .checkpoint_through(par_receipt.visible.block.hash)
            .expect("par checkpoint");
        assert_eq!(
            par_db.verify_inline_merkle_v2().unwrap(),
            par_receipt.visible.block.state_root
        );
        let (post_audit, _) = par_db.audit_allocator_and_stats().unwrap();
        assert!(post_audit.live_tree_pages > 0);
        par_db.shutdown().unwrap();
    }
}

#[test]
fn parallel_v6_bulk_empty_and_sparse_shards() {
    let dir = tempfile::tempdir().expect("tempdir");
    let block_hash = keccak256(b"empty-and-sparse");

    // 1. Completely empty database across 16 shards.
    let empty_path = dir.path().join("empty_16s.dat");
    let (empty_store, empty_stats, empty_root) =
        EthrexStateStore::bulk_load_v6_sharded_parallel_path(
            &empty_path,
            Config::default(),
            0,
            block_hash,
            Some(EMPTY_TRIE_HASH),
            BulkConfig::default(),
            &SHARD_RANGES_16,
            |_s, _lo, _hi| {
                let open_slots = |_acct: AccountHash| {
                    Ok::<_, BulkError>(std::iter::empty::<Result<(SlotHash, U256), BulkError>>())
                };
                Ok::<_, BulkError>((
                    std::iter::empty::<Result<(AccountHash, AccountState), BulkError>>(),
                    open_slots,
                ))
            },
        )
        .expect("empty 16-shard load");
    assert_eq!(empty_root, EMPTY_TRIE_HASH);
    assert_eq!(empty_stats.entries, 0);
    assert_eq!(
        empty_store.database().verify_inline_merkle_v2().unwrap(),
        EMPTY_TRIE_HASH
    );
    let (audit, _) = empty_store.database().audit_allocator_and_stats().unwrap();
    assert_eq!(audit.free_or_quarantined_pages, 0);
    assert_eq!(audit.next_id, audit.live_tree_pages + 2);
    empty_store.database().shutdown().unwrap();

    // 2. Sparse DB: only 2 of 16 shards populated (shards 0 and 15).
    let mut sparse: DatasetMap = BTreeMap::new();
    let mut a0 = [0u8; 32];
    a0[0] = 0x05;
    a0[31] = 1;
    let mut a15 = [0u8; 32];
    a15[0] = 0xf7;
    a15[31] = 2;
    sparse.insert(
        AccountHash(H256(a0)),
        (
            AccountState {
                nonce: 1,
                balance: U256::from_u64(100),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            vec![(make_slot_hash(1, 0), U256::from_u64(55))],
        ),
    );
    sparse.insert(
        AccountHash(H256(a15)),
        (
            AccountState {
                nonce: 2,
                balance: U256::from_u64(200),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
            vec![],
        ),
    );
    let sparse = Arc::new(sparse);

    let ref_path = dir.path().join("sparse_1t.dat");
    let (_, _, ref_root) = EthrexStateStore::bulk_load_v6_streaming_bounded_path(
        &ref_path,
        Config::default(),
        1,
        block_hash,
        None,
        BulkConfig::default(),
        sparse
            .iter()
            .map(|(&a, (st, _))| Ok::<_, BulkError>((a, *st))),
        |acct| {
            let slots = sparse.get(&acct).map(|(_, s)| s.clone()).unwrap_or_default();
            Ok::<_, BulkError>(slots.into_iter().map(Ok::<_, BulkError>))
        },
    )
    .expect("sparse ref load");

    let par_path = dir.path().join("sparse_16s.dat");
    let sp = Arc::clone(&sparse);
    let (par_store, _, par_root) = EthrexStateStore::bulk_load_v6_sharded_parallel_path(
        &par_path,
        Config::default(),
        1,
        block_hash,
        Some(ref_root),
        BulkConfig::default(),
        &SHARD_RANGES_16,
        |_s, lo, hi| {
            let accts: Vec<(AccountHash, AccountState)> = sp
                .iter()
                .filter(|(a, _)| a.0.0[0] >= lo && a.0.0[0] <= hi)
                .map(|(&a, (st, _))| (a, *st))
                .collect();
            let sp_slots = Arc::clone(&sp);
            let open_slots = move |acct: AccountHash| {
                let slots = sp_slots
                    .get(&acct)
                    .map(|(_, s)| s.clone())
                    .unwrap_or_default();
                Ok::<_, BulkError>(slots.into_iter().map(Ok::<_, BulkError>))
            };
            Ok::<_, BulkError>((accts.into_iter().map(Ok::<_, BulkError>), open_slots))
        },
    )
    .expect("sparse 16-shard load");
    assert_eq!(par_root, ref_root);
    assert_eq!(
        par_store.database().verify_inline_merkle_v2().unwrap(),
        ref_root
    );
    let (audit, _) = par_store.database().audit_allocator_and_stats().unwrap();
    assert_eq!(audit.free_or_quarantined_pages, 0);
    assert_eq!(audit.next_id, audit.live_tree_pages + 2);
    par_store.database().shutdown().unwrap();
}

#[test]
fn parallel_v6_bulk_tight_budget_spill_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut dataset = build_rich_dataset();
    // Add 96 clustered accounts sharing a single 3-nibble prefix in 4 separate shards
    // (`96 * size_of::<BoundedBucketAccount>() > 15 KiB >> 4 KiB`) so `BucketAccountBuffer`
    // genuinely triggers `spill_all_buffered()` concurrently across multiple worker threads!
    for shard_prefix in [0x01u8, 0x42, 0x83, 0xc4] {
        for i in 0u64..96 {
            let mut raw = [0u8; 32];
            raw[0] = shard_prefix;
            raw[1] = 0x50 | ((i >> 8) as u8 & 0x0f);
            raw[2..10].copy_from_slice(&i.to_be_bytes());
            let acct = AccountHash(H256(raw));
            let slots = if i % 4 == 0 {
                let mut v = vec![
                    (make_slot_hash(500_000 + i, 1), U256::from_u64(i + 1)),
                    (make_slot_hash(500_000 + i, 2), U256::from_u64(i + 2)),
                ];
                v.sort_unstable_by_key(|(s, _)| *s);
                v
            } else {
                Vec::new()
            };
            dataset.insert(
                acct,
                (
                    AccountState {
                        nonce: i + 1,
                        balance: U256::from_u64((i + 1) * 100),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    },
                    slots,
                ),
            );
        }
    }
    let dataset = Arc::new(dataset);
    let block_hash = keccak256(b"spill-parity");

    let ref_store: Arc<dyn PageStore> =
        Arc::new(PosixFileStore::create_new(dir.path().join("ref.dat")).unwrap());
    let (ref_db, ref_stats, ref_root) = Database::bulk_load_v6_streaming_bounded(
        ref_store,
        Config::default(),
        10,
        block_hash,
        None,
        BulkConfig::default(),
        dataset
            .iter()
            .map(|(&a, (st, _))| Ok::<_, BulkError>((a, *st))),
        |acct| {
            let slots = dataset
                .get(&acct)
                .map(|(_, s)| s.clone())
                .unwrap_or_default();
            Ok::<_, BulkError>(slots.into_iter().map(Ok::<_, BulkError>))
        },
    )
    .expect("ref load");
    let ref_trees = collect_durable_trees(&ref_db);
    ref_db.shutdown().unwrap();

    // Force heavy concurrent anchor + bucket-account external disk spills across 8 workers!
    let par_store: Arc<dyn PageStore> =
        Arc::new(PosixFileStore::create_new(dir.path().join("par_spill.dat")).unwrap());
    let ds = Arc::clone(&dataset);
    let (par_db, par_stats, par_root) = Database::bulk_load_v6_sharded_parallel_with_budgets(
        par_store,
        Config::default(),
        10,
        block_hash,
        Some(ref_root),
        BulkConfig::default().with_workers(8),
        &SHARD_RANGES_16,
        |_s, b_lo, b_hi| {
            let accts: Vec<(AccountHash, AccountState)> = ds
                .iter()
                .filter(|(a, _)| a.0.0[0] >= b_lo && a.0.0[0] <= b_hi)
                .map(|(&a, (st, _))| (a, *st))
                .collect();
            let ds_slots = Arc::clone(&ds);
            let open_slots = move |acct: AccountHash| {
                let slots = ds_slots
                    .get(&acct)
                    .map(|(_, s)| s.clone())
                    .unwrap_or_default();
                Ok::<_, BulkError>(slots.into_iter().map(Ok::<_, BulkError>))
            };
            Ok::<_, BulkError>((accts.into_iter().map(Ok::<_, BulkError>), open_slots))
        },
        4 * 1024, // 4 KiB anchor budget -> forces external spill + k-way merge
        4 * 1024, // 4 KiB bucket account budget -> forces bucket account spill
    )
    .expect("parallel tight-budget spill load");

    assert_eq!(par_root, ref_root);
    assert_eq!(par_stats.entries, ref_stats.entries);
    assert_eq!(par_stats.total_pages, ref_stats.total_pages);
    verify_db_and_proofs(&par_db, ref_root, &dataset);
    assert_eq!(collect_durable_trees(&par_db), ref_trees);
    par_db.shutdown().unwrap();
}

#[test]
fn parallel_v6_bulk_fail_closed_validation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dataset = Arc::new(build_rich_dataset());
    let block_hash = keccak256(b"fail-closed");

    // 1. StateRootMismatch MUST fail closed BEFORE writing RootPage slot 0 or slot 1!
    let rec_path = dir.path().join("mismatch_rec.dat");
    let raw_store = PosixFileStore::create_new(&rec_path).unwrap();
    let (rec_store, p0_writes, p1_writes) = RecordingPageStore::new(raw_store);
    let ds = Arc::clone(&dataset);
    let wrong_root = keccak256(b"deliberately-wrong-root");
    let err = Database::bulk_load_v6_sharded_parallel(
        Arc::new(rec_store),
        Config::default(),
        1,
        block_hash,
        Some(wrong_root),
        BulkConfig::default().with_workers(4),
        &SHARD_RANGES_16,
        |_s, b_lo, b_hi| {
            let accts: Vec<(AccountHash, AccountState)> = ds
                .iter()
                .filter(|(a, _)| a.0.0[0] >= b_lo && a.0.0[0] <= b_hi)
                .map(|(&a, (st, _))| (a, *st))
                .collect();
            let ds_slots = Arc::clone(&ds);
            let open_slots = move |acct: AccountHash| {
                let slots = ds_slots
                    .get(&acct)
                    .map(|(_, s)| s.clone())
                    .unwrap_or_default();
                Ok::<_, BulkError>(slots.into_iter().map(Ok::<_, BulkError>))
            };
            Ok::<_, BulkError>((accts.into_iter().map(Ok::<_, BulkError>), open_slots))
        },
    )
    .err()
    .expect("must fail on wrong expected_state_root");
    assert!(matches!(
        err,
        DbError::Bulk(BulkError::StateRootMismatch { expected, .. }) if expected == wrong_root
    ));
    assert_eq!(
        p0_writes.load(Ordering::SeqCst),
        0,
        "RootPage slot 0 must NOT be written on StateRootMismatch"
    );
    assert_eq!(
        p1_writes.load(Ordering::SeqCst),
        0,
        "RootPage slot 1 must NOT be written on StateRootMismatch"
    );

    // 2. Path API cleans up staging file and leaves destination nonexistent on mismatch.
    let dst_path = dir.path().join("should_not_exist.dat");
    let ds2 = Arc::clone(&dataset);
    let path_err = EthrexStateStore::bulk_load_v6_sharded_parallel_path(
        &dst_path,
        Config::default(),
        1,
        block_hash,
        Some(wrong_root),
        BulkConfig::default().with_workers(4),
        &SHARD_RANGES_16,
        |_s, b_lo, b_hi| {
            let accts: Vec<(AccountHash, AccountState)> = ds2
                .iter()
                .filter(|(a, _)| a.0.0[0] >= b_lo && a.0.0[0] <= b_hi)
                .map(|(&a, (st, _))| (a, *st))
                .collect();
            let ds_slots = Arc::clone(&ds2);
            let open_slots = move |acct: AccountHash| {
                let slots = ds_slots
                    .get(&acct)
                    .map(|(_, s)| s.clone())
                    .unwrap_or_default();
                Ok::<_, BulkError>(slots.into_iter().map(Ok::<_, BulkError>))
            };
            Ok::<_, BulkError>((accts.into_iter().map(Ok::<_, BulkError>), open_slots))
        },
    )
    .err()
    .expect("path API must fail closed");
    assert!(matches!(
        path_err,
        DbError::Bulk(BulkError::StateRootMismatch { .. })
    ));
    assert!(!dst_path.exists());
    let leftover_staging = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .any(|e| e.file_name().to_string_lossy().contains(".staging."));
    assert!(!leftover_staging, "staging file must be cleaned up on error");

    // 3. Invalid shard layouts rejected before doing any work.
    let bad_layouts: &[&[(u8, u8)]] = &[
        &[],
        &[(0x20, 0x10)],
        &[(0x00, 0x10), (0x10, 0x20)],
        &[(0x20, 0x2f), (0x10, 0x1f)],
    ];
    for (idx, layout) in bad_layouts.iter().enumerate() {
        let p = dir.path().join(format!("bad_layout_{idx}.dat"));
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(&p).unwrap());
        let err = Database::bulk_load_v6_sharded_parallel(
            store,
            Config::default(),
            1,
            block_hash,
            None,
            BulkConfig::default(),
            layout,
            |_s, _lo, _hi| {
                let open_slots = |_acct: AccountHash| {
                    Ok::<_, BulkError>(std::iter::empty::<Result<(SlotHash, U256), BulkError>>())
                };
                Ok::<_, BulkError>((
                    std::iter::empty::<Result<(AccountHash, AccountState), BulkError>>(),
                    open_slots,
                ))
            },
        )
        .err()
        .expect("invalid shard layout must fail");
        assert!(matches!(err, DbError::Bulk(BulkError::InvalidShardLayout(_))));
    }

    // 4. Out-of-shard account rejected strictly.
    let oos_path = dir.path().join("oos.dat");
    let oos_err = EthrexStateStore::bulk_load_v6_sharded_parallel_path(
        &oos_path,
        Config::default(),
        1,
        block_hash,
        None,
        BulkConfig::default().with_workers(4),
        &SHARD_RANGES_16,
        |s, _lo, _hi| {
            let accts: Vec<(AccountHash, AccountState)> = if s == 0 {
                // Account with first byte 0x20 yielded by shard 0 (owns 0x00..=0x0f)!
                let mut raw = [0u8; 32];
                raw[0] = 0x20;
                vec![(
                    AccountHash(H256(raw)),
                    AccountState {
                        nonce: 1,
                        balance: U256::ZERO,
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    },
                )]
            } else {
                vec![]
            };
            let open_slots = |_acct: AccountHash| {
                Ok::<_, BulkError>(std::iter::empty::<Result<(SlotHash, U256), BulkError>>())
            };
            Ok::<_, BulkError>((accts.into_iter().map(Ok::<_, BulkError>), open_slots))
        },
    )
    .err()
    .expect("out-of-shard account must fail");
    assert!(matches!(
        oos_err,
        DbError::Bulk(BulkError::AccountOutOfShardRange {
            bucket: 0x20,
            bucket_lo: 0x00,
            bucket_hi: 0x0f,
            ..
        })
    ));
    assert!(!oos_path.exists());

    // 5. Non-strictly-increasing accounts inside a shard rejected strictly.
    let dup_path = dir.path().join("dup.dat");
    let dup_err = EthrexStateStore::bulk_load_v6_sharded_parallel_path(
        &dup_path,
        Config::default(),
        1,
        block_hash,
        None,
        BulkConfig::default().with_workers(4),
        &SHARD_RANGES_16,
        |s, _lo, _hi| {
            let accts: Vec<(AccountHash, AccountState)> = if s == 2 {
                let mut a = [0u8; 32];
                a[0] = 0x21;
                let st = AccountState {
                    nonce: 1,
                    balance: U256::ZERO,
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                };
                vec![(AccountHash(H256(a)), st), (AccountHash(H256(a)), st)]
            } else {
                vec![]
            };
            let open_slots = |_acct: AccountHash| {
                Ok::<_, BulkError>(std::iter::empty::<Result<(SlotHash, U256), BulkError>>())
            };
            Ok::<_, BulkError>((accts.into_iter().map(Ok::<_, BulkError>), open_slots))
        },
    )
    .err()
    .expect("duplicate account must fail");
    assert!(matches!(
        dup_err,
        DbError::Bulk(BulkError::KeysNotStrictlyIncreasing { .. })
    ));
    assert!(!dup_path.exists());

    // 6. Pass-2B same-count value drift on an uncached mega-contract (>4,096 slots) MUST fail closed.
    let drift_path = dir.path().join("drift.dat");
    let pass_calls = Arc::new(AtomicUsize::new(0));
    let mut mega_slots = Vec::with_capacity(4_500);
    for i in 0u64..4_500 {
        mega_slots.push((make_slot_hash(4242, i), U256::from_u64(i + 1)));
    }
    mega_slots.sort_unstable_by_key(|(s, _)| *s);
    let mega_slots = Arc::new(mega_slots);
    let drift_err = EthrexStateStore::bulk_load_v6_sharded_parallel_path(
        &drift_path,
        Config::default(),
        1,
        block_hash,
        None,
        BulkConfig::default().with_workers(4),
        &SHARD_RANGES_16,
        |s, _lo, _hi| {
            let accts: Vec<(AccountHash, AccountState)> = if s == 5 {
                let mut a = [0u8; 32];
                a[0] = 0x55;
                vec![(
                    AccountHash(H256(a)),
                    AccountState {
                        nonce: 1,
                        balance: U256::from_u64(1),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: keccak256(b"drift"),
                    },
                )]
            } else {
                vec![]
            };
            let calls = Arc::clone(&pass_calls);
            let slots_ref = Arc::clone(&mega_slots);
            let open_slots = move |_acct: AccountHash| {
                let call_no = calls.fetch_add(1, Ordering::SeqCst);
                let mut v = (*slots_ref).clone();
                if call_no == 2 {
                    // Mutate 1 value on Pass 2B while preserving exact slot count and keys!
                    v[0].1 = U256::from_u64(9_999_999);
                }
                Ok::<_, BulkError>(v.into_iter().map(Ok::<_, BulkError>))
            };
            Ok::<_, BulkError>((accts.into_iter().map(Ok::<_, BulkError>), open_slots))
        },
    )
    .err()
    .expect("Pass-2B value drift must fail closed");
    assert!(matches!(
        drift_err,
        DbError::Bulk(BulkError::StorageRootMismatch { .. })
    ));
    assert!(!drift_path.exists());
}

/// Real release-mode throughput benchmark: 1-thread `bulk_load_v6_streaming_bounded_path` vs
/// 16-shard parallel `bulk_load_v6_sharded_parallel_path` on a multi-million-row dataset!
/// Run on CI with:
/// `cargo test --release --test parallel_v6_bulk parallel_v6_bulk_bench_1t_vs_16_shards -- --ignored --nocapture`
#[test]
#[ignore = "throughput benchmark; run explicitly in --release -- --ignored --nocapture"]
fn parallel_v6_bulk_bench_1t_vs_16_shards() {
    use std::time::Instant;

    const NUM_ACCOUNTS: usize = 200_000;
    const SLOTS_PER_CONTRACT: usize = 30;
    const NUM_MEGA: usize = 16;
    const MEGA_SLOTS: usize = 15_000;

    let t_gen = Instant::now();
    // Pre-generate 16 disjoint sorted shards of accounts & deterministic slot generators so the
    // benchmark measures pure Format v6 bulk-build throughput (matching real `snap1_flat_staging`).
    type ShardAccountRow = (AccountHash, AccountState, Vec<(SlotHash, U256)>);
    let mut shards_data: Vec<Vec<ShardAccountRow>> = (0..16).map(|_| Vec::new()).collect();

    // Fast deterministic xorshift64-derived H256 (avoids 3M keccak calls during test setup).
    let fast_h256 = |a: u64, b: u64| -> H256 {
        let mut x = a
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(b.wrapping_mul(0xbf58_476d_1ce4_e5b9))
            ^ 0x94d0_49bb_1331_11eb;
        let mut out = [0u8; 32];
        for chunk in out.as_chunks_mut::<8>().0 {
            x ^= x >> 30;
            x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^= x >> 31;
            chunk.copy_from_slice(&x.to_be_bytes());
        }
        H256(out)
    };

    let mut total_slots: usize = 0;
    for i in 0..NUM_ACCOUNTS {
        let h = fast_h256(1, i as u64 + 1);
        let s_idx = (h.0[0] >> 4) as usize;
        let acct = AccountHash(h);
        let slots = if i % 2 == 0 {
            let mut v = Vec::with_capacity(SLOTS_PER_CONTRACT);
            for j in 0..SLOTS_PER_CONTRACT {
                v.push((
                    SlotHash(fast_h256(i as u64 + 10_000_000, j as u64 + 1)),
                    U256::from_u64((i as u64) * 100 + j as u64 + 1),
                ));
            }
            v.sort_unstable_by_key(|(s, _)| *s);
            v.dedup_by_key(|(s, _)| *s);
            total_slots += v.len();
            v
        } else {
            Vec::new()
        };
        let state = AccountState {
            nonce: i as u64 + 1,
            balance: U256::from_u64((i as u64 + 1) * 1_000_000),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: if slots.is_empty() {
                EMPTY_KECCAK_HASH
            } else {
                fast_h256(2, i as u64)
            },
        };
        shards_data[s_idx].push((acct, state, slots));
    }

    // Add 1 mega-contract (10,000 slots, crossing 4,096 cache threshold!) to each of the 16 shards.
    for (m, shard) in shards_data.iter_mut().enumerate().take(NUM_MEGA) {
        let mut h = fast_h256(99, m as u64 + 1);
        h.0[0] = ((m as u8) << 4) | 0x08;
        let acct = AccountHash(h);
        let mut v = Vec::with_capacity(MEGA_SLOTS);
        for j in 0..MEGA_SLOTS {
            v.push((
                SlotHash(fast_h256(900_000_000 + m as u64, j as u64 + 1)),
                U256::from_u64((m as u64 + 1) * 1_000_000 + j as u64 + 1),
            ));
        }
        v.sort_unstable_by_key(|(s, _)| *s);
        v.dedup_by_key(|(s, _)| *s);
        total_slots += v.len();
        shard.push((
            acct,
            AccountState {
                nonce: 42,
                balance: U256::from_u64(999_999_999),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: fast_h256(3, m as u64),
            },
            v,
        ));
    }

    for shard in &mut shards_data {
        shard.sort_unstable_by_key(|(a, _, _)| *a);
        shard.dedup_by_key(|(a, _, _)| *a);
    }
    let total_accounts: usize = shards_data.iter().map(|s| s.len()).sum();
    let shards_arc = Arc::new(shards_data);
    println!(
        "Generated dataset: {total_accounts} accounts + {total_slots} storage slots across 16 shards in {:.2}s",
        t_gen.elapsed().as_secs_f64()
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let block_hash = keccak256(b"bench-1t-vs-16s");

    // 1. Single-threaded baseline
    let p_1t = dir.path().join("bench_1t.dat");
    let t_1t = Instant::now();
    let shards_ref = Arc::clone(&shards_arc);
    let all_accts = (0..16).flat_map(|s| {
        let len = shards_ref[s].len();
        let sr = Arc::clone(&shards_ref);
        (0..len).map(move |i| Ok::<_, BulkError>((sr[s][i].0, sr[s][i].1)))
    });
    let shards_slots_1t = Arc::clone(&shards_arc);
    let (store_1t, stats_1t, root_1t) = EthrexStateStore::bulk_load_v6_streaming_bounded_path(
        &p_1t,
        Config::default().cache_bytes(32 * 1024 * 1024),
        1,
        block_hash,
        None,
        BulkConfig::default(),
        all_accts,
        move |acct| {
            let s = (acct.0.0[0] >> 4) as usize;
            let idx = shards_slots_1t[s]
                .binary_search_by_key(&acct, |(a, _, _)| *a)
                .expect("account present");
            let len = shards_slots_1t[s][idx].2.len();
            let sr = Arc::clone(&shards_slots_1t);
            Ok::<_, BulkError>((0..len).map(move |j| Ok::<_, BulkError>(sr[s][idx].2[j])))
        },
    )
    .expect("1t benchmark build");
    let dur_1t = t_1t.elapsed().as_secs_f64();
    let size_1t = std::fs::metadata(&p_1t).unwrap().len();
    let mib_1t = size_1t as f64 / (1024.0 * 1024.0);
    let mib_s_1t = mib_1t / dur_1t;
    store_1t.database().shutdown().unwrap();
    drop(store_1t);

    // 2. 16-shard parallel build
    let p_16s = dir.path().join("bench_16s.dat");
    let t_16s = Instant::now();
    let shards_par = Arc::clone(&shards_arc);
    let (store_16s, stats_16s, root_16s) = EthrexStateStore::bulk_load_v6_sharded_parallel_path(
        &p_16s,
        Config::default().cache_bytes(32 * 1024 * 1024),
        1,
        block_hash,
        Some(root_1t),
        BulkConfig::default().with_workers(16),
        &SHARD_RANGES_16,
        move |s, _b_lo, _b_hi| {
            let len = shards_par[s].len();
            let sr_a = Arc::clone(&shards_par);
            let acct_iter = (0..len).map(move |i| Ok::<_, BulkError>((sr_a[s][i].0, sr_a[s][i].1)));
            let sr_s = Arc::clone(&shards_par);
            let open_slots = move |acct: AccountHash| {
                let idx = sr_s[s]
                    .binary_search_by_key(&acct, |(a, _, _)| *a)
                    .expect("account present");
                let slen = sr_s[s][idx].2.len();
                let sr_i = Arc::clone(&sr_s);
                Ok::<_, BulkError>((0..slen).map(move |j| Ok::<_, BulkError>(sr_i[s][idx].2[j])))
            };
            Ok::<_, BulkError>((acct_iter, open_slots))
        },
    )
    .expect("16-shard benchmark build");
    let dur_16s = t_16s.elapsed().as_secs_f64();
    let size_16s = std::fs::metadata(&p_16s).unwrap().len();
    let mib_16s = size_16s as f64 / (1024.0 * 1024.0);
    let mib_s_16s = mib_16s / dur_16s;

    assert_eq!(root_16s, root_1t, "16-shard root MUST match 1t root");
    assert_eq!(stats_16s.entries, stats_1t.entries);
    assert_eq!(stats_16s.total_pages, stats_1t.total_pages);
    assert_eq!(size_16s, size_1t, "file sizes MUST match identically");
    assert_eq!(
        store_16s.database().verify_inline_merkle_v2().unwrap(),
        root_1t
    );
    let (audit, _) = store_16s.database().audit_allocator_and_stats().unwrap();
    assert_eq!(audit.free_or_quarantined_pages, 0);
    assert_eq!(audit.next_id, audit.live_tree_pages + 2);
    store_16s.database().shutdown().unwrap();

    let speedup = dur_1t / dur_16s;
    let proj_150gib_1t_min = (150.0 * 1024.0 / mib_s_1t) / 60.0;
    let proj_150gib_16s_min = (150.0 * 1024.0 / mib_s_16s) / 60.0;
    println!("=== Format v6 Bulk Build Benchmark (stabileo-ci1) ===");
    println!(
        "  1-thread : {:.2}s | {:.2} MiB ({} pages, {} entries) | {:.1} MiB/s | {:.0} rows/s | proj 150 GiB: {:.1} min",
        dur_1t, mib_1t, stats_1t.total_pages, stats_1t.entries, mib_s_1t, stats_1t.rows_per_sec, proj_150gib_1t_min
    );
    println!(
        "  16-shard : {:.2}s | {:.2} MiB ({} pages, {} entries) | {:.1} MiB/s | {:.0} rows/s | proj 150 GiB: {:.1} min",
        dur_16s, mib_16s, stats_16s.total_pages, stats_16s.entries, mib_s_16s, stats_16s.rows_per_sec, proj_150gib_16s_min
    );
    println!("  Speedup  : {:.2}x | state_root={:?} (BIT-FOR-BIT IDENTICAL)", speedup, root_16s);
}
