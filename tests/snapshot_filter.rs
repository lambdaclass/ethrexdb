#![forbid(unsafe_code)]

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, DbError, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, IoError, IoStatsSnapshot, PageId,
    PageStore, ReadBatch, SlotHash, U256, WritePage, keccak256,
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
        assert!(stats.live_inserts >= 4);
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
