#![forbid(unsafe_code)]

//! Overlay byte and count accessors used to schedule checkpoints under memory pressure.

use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Duration;

use ethrexdb::{
    AccountHash, AccountState, BlockId, Config, Database, DbError, EthrexStateStore,
    FaultInjectingMemoryStore, FlatBlockUpdate, IoError, IoStatsSnapshot, PageId, PageStore,
    ReadBatch, RingError, SlotHash, U256, WritePage, keccak256,
};

fn create(budget: usize) -> Database {
    Database::create_v6(
        Arc::new(FaultInjectingMemoryStore::new()),
        Config::default()
            .cache_bytes(16 << 20)
            .overlay_budget_bytes(budget)
            .auto_checkpoint(false)
            .async_checkpoint(false),
        BlockId::default(),
    )
    .unwrap()
}

/// A block touching `width` accounts with one slot each.
fn commit(db: &Database, number: u64, width: u64) -> Result<BlockId, DbError> {
    let accounts: Vec<AccountHash> = (0..width)
        .map(|i| AccountHash(keccak256(format!("account-{number}-{i}").as_bytes())))
        .collect();
    db.commit_flat_v2(FlatBlockUpdate {
        parent: db.head_block(),
        block_number: number,
        block_hash: keccak256(format!("block-{number}").as_bytes()),
        accounts: accounts
            .iter()
            .map(|&a| {
                let state = AccountState {
                    nonce: number,
                    ..Default::default()
                };
                (a, Some(state))
            })
            .collect(),
        storage: accounts
            .iter()
            .map(|&a| {
                let slot = SlotHash(keccak256(a.0.as_bytes()));
                (a, vec![(slot, Some(U256::from_u64(number)))])
            })
            .collect(),
        wiped_storages: vec![],
    })?;
    Ok(db.head_block())
}

#[test]
fn overlay_bytes_track_commits_and_checkpoints() {
    let db = create(512 << 20);
    assert_eq!(db.overlay_budget_bytes(), 512 << 20);
    assert_eq!(db.overlay_bytes_used(), 0);
    assert_eq!(db.unsealed_overlay_count(), 0);

    let mut used = vec![0usize];
    let mut blocks = Vec::new();
    for number in 1..=3 {
        blocks.push(commit(&db, number, 40 * number).unwrap());
        let now = db.overlay_bytes_used();
        assert!(
            now > *used.last().unwrap(),
            "block {number} adds overlay bytes"
        );
        used.push(now);
        assert_eq!(db.unsealed_overlay_count(), number as usize);
        assert_eq!(db.active_overlay_count(), number as usize);
    }

    // Checkpointing the first two blocks releases exactly their bytes.
    db.checkpoint_through(blocks[1].hash).unwrap();
    assert_eq!(db.overlay_bytes_used(), used[3] - used[2]);
    assert_eq!(db.unsealed_overlay_count(), 1);
    assert_eq!(db.pending_sealed_count(), 0);

    db.checkpoint_through(blocks[2].hash).unwrap();
    assert_eq!(db.overlay_bytes_used(), 0);
    assert_eq!(db.unsealed_overlay_count(), 0);
}

#[test]
fn overlay_budget_error_matches_reported_usage() {
    let probe = create(0);
    assert_eq!(probe.overlay_budget_bytes(), 0, "zero disables the limit");
    commit(&probe, 1, 50).unwrap();
    let per_block = probe.overlay_bytes_used();
    drop(probe);

    // Room for two blocks of this shape, not three.
    let budget = per_block * 5 / 2;
    let db = create(budget);
    assert_eq!(db.overlay_budget_bytes(), budget);
    commit(&db, 1, 50).unwrap();
    commit(&db, 2, 50).unwrap();
    let before = db.overlay_bytes_used();
    assert!(before <= budget);
    match commit(&db, 3, 50) {
        Err(DbError::Ring(RingError::OverlayBudgetExceeded { used, budget: b })) => {
            assert_eq!(b, budget);
            assert!(used > budget);
            assert!(used > before, "projection includes the rejected block");
        }
        other => panic!("expected OverlayBudgetExceeded, got {other:?}"),
    }
    assert_eq!(
        db.overlay_bytes_used(),
        before,
        "a rejected block holds no bytes"
    );
    assert_eq!(db.unsealed_overlay_count(), 2);
}

#[test]
fn store_facade_reports_database_accounting() {
    let db = Arc::new(create(64 << 20));
    let store = EthrexStateStore::new(db.clone());
    commit(&db, 1, 10).unwrap();
    assert_eq!(store.overlay_bytes_used(), db.overlay_bytes_used());
    assert!(store.overlay_bytes_used() > 0);
    assert_eq!(store.overlay_budget_bytes(), 64 << 20);
    assert_eq!(store.unsealed_overlay_count(), 1);
}

#[test]
fn rollback_returns_the_bytes_of_the_discarded_blocks() {
    let db = create(512 << 20);
    let mut used = vec![0usize];
    let mut blocks = Vec::new();
    for number in 1..=4 {
        blocks.push(commit(&db, number, 30 * number).unwrap());
        used.push(db.overlay_bytes_used());
    }
    db.rollback(1).unwrap();
    assert_eq!(db.overlay_bytes_used(), used[3]);
    assert_eq!(db.unsealed_overlay_count(), 3);
    db.rollback_to_block(blocks[0]).unwrap();
    assert_eq!(db.overlay_bytes_used(), used[1]);
    assert_eq!(db.unsealed_overlay_count(), 1);

    // Another branch of the same height accounts for its own bytes.
    commit(&db, 2, 5).unwrap();
    assert!(db.overlay_bytes_used() > used[1] && db.overlay_bytes_used() < used[2]);

    // Nothing below a durable block can be rolled back, and a refused rollback changes nothing.
    db.checkpoint_through(blocks[0].hash).unwrap();
    let after_checkpoint = db.overlay_bytes_used();
    assert!(matches!(
        db.rollback(2),
        Err(DbError::Ring(RingError::BeyondRollbackFloor {
            depth: 2,
            available: 1
        }))
    ));
    assert_eq!(db.overlay_bytes_used(), after_checkpoint);
    db.rollback(1).unwrap();
    assert_eq!(db.overlay_bytes_used(), 0);
    assert_eq!(db.unsealed_overlay_count(), 0);
}

#[test]
fn a_block_larger_than_the_budget_fails_at_once() {
    let probe = create(0);
    commit(&probe, 1, 10).unwrap();
    let small = probe.overlay_bytes_used();
    drop(probe);

    let budget = small * 3;
    for auto in [false, true] {
        let db = Database::create_v6(
            Arc::new(FaultInjectingMemoryStore::new()),
            Config::default()
                .cache_bytes(16 << 20)
                .overlay_budget_bytes(budget)
                .auto_checkpoint(auto)
                .async_checkpoint(auto),
            BlockId::default(),
        )
        .unwrap();
        for held in 0..=1 {
            let before = db.overlay_bytes_used();
            match commit(&db, held + 1, 400) {
                // Waiting for a checkpoint could never make room for it.
                Err(DbError::Ring(RingError::OverlayBudgetExceeded { used, budget: b })) => {
                    assert_eq!(b, budget);
                    assert!(used > budget);
                }
                other => panic!("expected OverlayBudgetExceeded, got {other:?}"),
            }
            assert_eq!(db.overlay_bytes_used(), before);
            assert_eq!(db.active_overlay_count(), held as usize);
            commit(&db, held + 1, 10).unwrap();
        }
    }
}

/// A store whose writes wait while the gate is closed.
struct GatedStore {
    inner: FaultInjectingMemoryStore,
    open: Mutex<bool>,
    changed: Condvar,
}

impl GatedStore {
    fn set_open(&self, open: bool) {
        *self.open.lock().unwrap() = open;
        self.changed.notify_all();
    }
}

impl PageStore for GatedStore {
    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
        self.inner.read_pages(ids)
    }
    fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError> {
        let guard = self.open.lock().unwrap();
        drop(self.changed.wait_while(guard, |open| !*open).unwrap());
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
        self.inner.reset_stats();
    }
}

#[test]
fn a_commit_over_budget_waits_for_the_sealed_blocks_to_become_durable() {
    let probe = create(0);
    commit(&probe, 1, 50).unwrap();
    let per_block = probe.overlay_bytes_used();
    drop(probe);

    let store = Arc::new(GatedStore {
        inner: FaultInjectingMemoryStore::new(),
        open: Mutex::new(true),
        changed: Condvar::new(),
    });
    let budget = per_block * 5 / 2;
    let db = Arc::new(
        Database::create_v6(
            store.clone(),
            Config::default()
                .cache_bytes(16 << 20)
                .overlay_budget_bytes(budget)
                .checkpoint_lag(1)
                .max_pending_sealed(8)
                .auto_checkpoint(true)
                .async_checkpoint(true),
            BlockId::default(),
        )
        .unwrap(),
    );
    store.set_open(false);
    commit(&db, 1, 50).unwrap();
    commit(&db, 2, 50).unwrap();
    // Block 1 is sealed, but its checkpoint cannot write.
    assert_eq!(db.pending_sealed_count(), 1);
    assert_eq!(db.unsealed_overlay_count(), 1);
    let before = db.overlay_bytes_used();
    assert!(before <= budget && before + per_block > budget);

    let (sender, committed) = mpsc::channel();
    let writer = {
        let db = db.clone();
        std::thread::spawn(move || sender.send(commit(&db, 3, 50)).unwrap())
    };
    let waited = committed.recv_timeout(Duration::from_millis(300));
    let held = (db.overlay_bytes_used(), db.active_overlay_count());
    // Open the gate before asserting, so a failure does not leave the writer waiting.
    store.set_open(true);
    assert!(waited.is_err(), "the commit must wait, got {waited:?}");
    assert_eq!(held, (before, 2), "a waiting block holds no bytes");
    let result = committed.recv_timeout(Duration::from_secs(60));
    result.expect("the commit proceeds").expect("and succeeds");
    writer.join().unwrap();
    assert!(db.overlay_bytes_used() <= budget);
    assert_eq!(db.head_block().number, 3);
    db.wait_idle().unwrap();
    assert_eq!(db.pending_sealed_count(), 0);
    assert_eq!(db.unsealed_overlay_count(), 1);
}

#[test]
fn a_read_only_database_reports_no_budget_and_no_overlays() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let config = Config::default()
        .cache_bytes(16 << 20)
        .overlay_budget_bytes(64 << 20)
        .auto_checkpoint(false)
        .async_checkpoint(false);
    let db = Database::create_v6(store.clone(), config, BlockId::default()).unwrap();
    let head = commit(&db, 1, 10).unwrap();
    db.checkpoint_through(head.hash).unwrap();
    assert_eq!(db.overlay_budget_bytes(), 64 << 20);
    db.shutdown().unwrap();
    drop(db);

    let db = Arc::new(Database::open_read_only(store, config).unwrap());
    let facade = EthrexStateStore::new(db.clone());
    let check = || {
        assert_eq!(db.overlay_budget_bytes(), 0);
        assert_eq!(facade.overlay_budget_bytes(), 0);
        assert_eq!(db.overlay_bytes_used(), 0);
        assert_eq!(db.unsealed_overlay_count(), 0);
    };
    check();
    assert!(
        commit(&db, 2, 1).is_err(),
        "a read-only database commits nothing"
    );
    assert_eq!(db.head_block(), head);
    check();
}
