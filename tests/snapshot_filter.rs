#![forbid(unsafe_code)]

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, DbError, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, IoError, IoStatsSnapshot, PageId,
    PageStore, ReadBatch, SlotHash, StorageSlotFilter, U256, WritePage, keccak256,
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::Duration;

const LIMIT: Duration = Duration::from_secs(10);

struct Gate {
    started: mpsc::Sender<()>,
    resume: mpsc::Receiver<()>,
}

struct PausedStore {
    inner: FaultInjectingMemoryStore,
    gate: Mutex<Option<Gate>>,
}

impl PausedStore {
    fn pause_next_read(&self) -> (mpsc::Receiver<()>, mpsc::Sender<()>) {
        let (started, rx) = mpsc::channel();
        let (tx, resume) = mpsc::channel();
        *self.gate.lock().unwrap() = Some(Gate { started, resume });
        (rx, tx)
    }
}

impl PageStore for PausedStore {
    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
        let gate = self.gate.lock().unwrap().take();
        if let Some(gate) = gate {
            gate.started.send(()).unwrap();
            gate.resume
                .recv_timeout(LIMIT)
                .expect("checkpoint blocked by scan");
        }
        self.inner.read_pages(ids)
    }
    fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError> {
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

fn setup() -> (Database, Arc<PausedStore>) {
    let store = Arc::new(PausedStore {
        inner: FaultInjectingMemoryStore::new(),
        gate: Mutex::new(None),
    });
    let db = Database::create_v6(
        store.clone(),
        Config::default()
            .auto_checkpoint(false)
            .async_checkpoint(false)
            .cache_bytes(0),
        BlockId {
            number: 0,
            hash: keccak256(b"genesis"),
            state_root: EMPTY_TRIE_HASH,
        },
    )
    .unwrap();
    checkpoint(&db, 1, false);
    (db, store)
}

fn account() -> AccountHash {
    AccountHash(keccak256(b"contract"))
}
fn slot(i: u64) -> SlotHash {
    SlotHash(keccak256(&i.to_be_bytes()))
}

fn checkpoint(db: &Database, n: u64, wipe: bool) {
    let hash = keccak256(&n.to_be_bytes());
    db.commit_flat_v2(FlatBlockUpdate {
        parent: db.head_block(),
        block_number: n,
        block_hash: hash,
        accounts: vec![(
            account(),
            Some(AccountState {
                nonce: n,
                balance: U256::from_u64(5),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            }),
        )],
        storage: vec![(account(), vec![(slot(n), Some(U256::from_u64(n)))])],
        wiped_storages: if wipe { vec![account()] } else { vec![] },
    })
    .unwrap();
    db.checkpoint_through(hash).unwrap();
}

#[test]
fn snapshot_filter_catches_up_concurrent_checkpoints_and_survives_reload() {
    let (db, store) = setup();
    let pinned = db.begin_read(At::Head).unwrap();
    let cancel = AtomicBool::new(false);
    let (started, resume) = store.pause_next_read();
    std::thread::scope(|scope| {
        let build =
            scope.spawn(|| db.build_storage_filter_l3_hot_from_snapshot(1 << 20, 7, 2, &cancel));
        started.recv_timeout(LIMIT).unwrap();
        assert!(
            db.build_storage_filter_l3_hot_from_snapshot(1 << 20, 7, 1, &cancel)
                .is_err()
        );
        for n in 2..=6 {
            checkpoint(&db, n, n == 3);
        }
        assert!(db.storage_filter_stats().is_none());
        resume.send(()).unwrap();
        let stats = build.join().unwrap().unwrap();
        assert!(stats.is_ribbon && stats.all_storage_mode);
    });
    assert_eq!(
        pinned.storage(account(), slot(1)).unwrap(),
        Some(U256::from_u64(1))
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.sflt");
    assert!(db.save_storage_filter(&path).unwrap());
    db.clear_storage_filter();
    assert!(db.load_storage_filter(&path).unwrap().is_some());
    checkpoint(&db, 7, false);
    let snap = db.begin_read(At::Head).unwrap();
    for n in 1..=7 {
        assert_eq!(
            snap.storage(account(), slot(n)).unwrap(),
            (n >= 3).then(|| U256::from_u64(n))
        );
    }
}

#[test]
fn snapshot_filter_cancellation_failure_and_concurrent_clear_never_publish() {
    let (db, store) = setup();
    let cancel = AtomicBool::new(true);
    db.build_storage_filter(1 << 20, 0).unwrap();
    let build = || db.build_storage_filter_l3_hot_from_snapshot(1 << 20, 7, 1, &cancel);
    assert!(matches!(build(), Err(DbError::StorageFilterCancelled)));
    cancel.store(false, Ordering::Release);
    store.inner.set_offline(true);
    assert!(build().is_err());
    store.inner.set_offline(false);
    for clear in [false, true] {
        let (started, resume) = store.pause_next_read();
        std::thread::scope(|scope| {
            let task = scope.spawn(build);
            started.recv_timeout(LIMIT).unwrap();
            if clear {
                db.clear_storage_filter();
            } else {
                cancel.store(true, Ordering::Release);
            }
            resume.send(()).unwrap();
            let error = task.join().unwrap().unwrap_err();
            if clear {
                assert!(db.storage_filter_stats().is_none());
            } else {
                assert!(matches!(error, DbError::StorageFilterCancelled));
                assert!(!db.storage_filter_stats().unwrap().is_ribbon);
            }
        });
        cancel.store(false, Ordering::Release);
    }
    assert!(build().unwrap().is_ribbon);
}

#[test]
fn writes_to_known_slots_do_not_wear_the_filter_and_new_slots_stay_visible() {
    let (db, _) = setup();
    let write = |n: u64, slots: &[u64]| {
        let hash = keccak256(&n.to_be_bytes());
        let mut rows: Vec<_> = slots
            .iter()
            .map(|&s| (slot(s), Some(U256::from_u64(n))))
            .collect();
        rows.sort_unstable_by_key(|(s, _)| *s);
        db.commit_flat_v2(FlatBlockUpdate {
            parent: db.head_block(),
            block_number: n,
            block_hash: hash,
            accounts: vec![],
            storage: vec![(account(), rows)],
            wiped_storages: vec![],
        })
        .unwrap();
        db.checkpoint_through(hash).unwrap();
    };
    let old: Vec<u64> = (1_000..3_000).collect();
    write(2, &old);
    assert_eq!(db.storage_filter_wear(), None);
    db.build_storage_filter_l3_hot_from_snapshot(1 << 20, 7, 1, &AtomicBool::new(false))
        .unwrap();
    assert_eq!(db.storage_filter_wear(), Some(0.0));

    // Slots of the build: nothing to record.
    write(3, &old);
    assert_eq!(db.storage_filter_stats().unwrap().live_inserts, 0);
    assert_eq!(db.storage_filter_wear(), Some(0.0));

    // New slots: the wear grows, and every one of them is read back, before and after a reload.
    let new: Vec<u64> = (10_000..14_000).collect();
    write(4, &new);
    let live = db.storage_filter_stats().unwrap().live_inserts;
    assert!((3_800..=4_000).contains(&live), "{live}");
    let wear = db.storage_filter_wear().unwrap();
    // 4,000 slots in the smallest delta: about 62 per block of 512 bits, (1 - e^-0.98)^8.
    assert!((0.01..0.04).contains(&wear), "{wear}");
    // Again the same slots: known by now only to the delta, whose bits they set again.
    write(5, &new);
    assert_eq!(db.storage_filter_wear(), Some(wear));

    let check = |db: &Database| {
        let snap = db.begin_read(At::Head).unwrap();
        for (slots, value) in [(&old, 3), (&new, 5)] {
            for &s in slots {
                let got = snap.storage(account(), slot(s)).unwrap();
                assert_eq!(got, Some(U256::from_u64(value)), "slot {s}");
            }
        }
        assert_eq!(snap.storage(account(), slot(99_999)).unwrap(), None);
    };
    check(&db);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.sflt");
    assert!(db.save_storage_filter(&path).unwrap());
    db.clear_storage_filter();
    assert!(db.load_storage_filter(&path).unwrap().is_some());
    assert_eq!(db.storage_filter_wear(), Some(wear));
    check(&db);
}

/// A contract that fills the budget before its entry in the list of contracts is counted does not fit.
/// It must not take the place of a smaller one that does.
#[test]
fn a_contract_that_just_misses_the_budget_does_not_displace_a_smaller_one() {
    const BUDGET: usize = 8 * 1024;
    let size = |n: u64| {
        (n as f64 * StorageSlotFilter::estimated_ribbon_bpk(7) / 8.0).ceil() as usize
            + StorageSlotFilter::recommended_ribbon_delta_bytes(n)
    };
    let large = (1..).take_while(|&n| size(n) <= BUDGET).last().unwrap();
    assert!(size(large) + 48 > BUDGET);
    let (db, _) = setup();
    let mut contracts = [(b"large", large), (b"small", 3_000)]
        .map(|(name, n)| (AccountHash(keccak256(name)), n));
    contracts.sort_unstable_by_key(|(account, _)| *account);
    let hash = keccak256(b"two contracts");
    db.commit_flat_v2(FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 2,
        block_hash: hash,
        accounts: vec![],
        storage: contracts
            .iter()
            .map(|&(account, n)| {
                let mut rows: Vec<_> = (0..n).map(|s| (slot(s), Some(U256::from_u64(1)))).collect();
                rows.sort_unstable_by_key(|(s, _)| *s);
                (account, rows)
            })
            .collect(),
        wiped_storages: vec![],
    })
    .unwrap();
    db.checkpoint_through(hash).unwrap();
    for hot in [false, true] {
        let stats = if hot {
            db.build_storage_filter_l3_hot_from_snapshot(BUDGET, 7, 1, &AtomicBool::new(false))
        } else {
            db.build_storage_filter_ribbon(BUDGET, 7)
        }
        .unwrap();
        assert!(!stats.all_storage_mode);
        assert!(stats.covered_slots >= 3_000, "hot {hot}: {stats:?}");
        db.clear_storage_filter();
    }
}

/// A copy of a database has executed nothing, but can cover the contracts of the original's filter.
#[test]
fn a_filter_can_be_built_for_named_contracts() {
    use ethrexdb::bulk::BulkError;
    use ethrexdb::codec::AccountState;
    use ethrexdb::key::{AccountHash, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, SlotHash, U256, keccak256};
    use ethrexdb::{BulkConfig, Config, EthrexStateStore};

    let account = |i: u64| AccountHash(keccak256(&i.to_be_bytes()));
    let slot = |i: u64, s: u64| SlotHash(keccak256(&[i.to_be_bytes(), s.to_be_bytes()].concat()));
    // Two big contracts, of which the smallest filter holds one, and fifty small ones.
    let slots = |i: u64| match i {
        0 => 4_000,
        1 => 3_800,
        _ => 30,
    };
    let mut rows: Vec<_> = (0..52u64)
        .map(|i| {
            let mut storage: Vec<_> = (0..slots(i)).map(|s| (slot(i, s), U256::from_u64(s + 1))).collect();
            storage.sort_by_key(|(slot, _)| *slot);
            let state = AccountState {
                nonce: 1,
                balance: U256::from_u64(i),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            (account(i), state, storage)
        })
        .collect();
    rows.sort_by_key(|(account, ..)| *account);
    let dir = tempfile::tempdir().unwrap();
    let (store, ..) = EthrexStateStore::bulk_load_v6_streaming_path(
        &dir.path().join("state.dat"),
        Config::default().cache_bytes(8 << 20).auto_checkpoint(false).async_checkpoint(false),
        1,
        keccak256(b"block"),
        BulkConfig::default(),
        rows.into_iter().map(Ok::<_, BulkError>),
    )
    .unwrap();
    let db = store.database();

    assert!(db.storage_filter_contracts().is_none());
    db.build_storage_filter_l3_hot(8 * 1024, 7).unwrap();
    let largest = db.storage_filter_contracts().unwrap();
    assert!(largest.contains(&account(0)));
    let wanted: Vec<_> = (2..52).map(account).collect();
    let stats = db.build_storage_filter_l3_hot_for(8 * 1024, 7, &wanted).unwrap();
    let covered = db.storage_filter_contracts().unwrap();
    assert_eq!(covered.len(), stats.covered_contracts);
    assert!(wanted.iter().all(|contract| covered.contains(contract)));
    let snapshot = db.begin_read(ethrexdb::At::Head).unwrap();
    for i in 0..52 {
        assert_eq!(snapshot.storage(account(i), slot(i, 3)).unwrap(), Some(U256::from_u64(4)));
        assert_eq!(snapshot.storage(account(i), slot(i, 9_999)).unwrap(), None);
    }
    drop(snapshot);
    store.shutdown().unwrap();
}
