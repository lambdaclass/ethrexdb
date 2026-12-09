#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, DbError, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FaultInjectingMemoryStore, H256, InjectedFault, IoError, IoStatsSnapshot,
    PageId, PageStore, PathUpdate, PosixFileStore, ReadBatch, RingError, SlotHash, StateDiff,
    U256, WritePage, keccak256,
};

fn block_id(num: u64, salt: u64) -> BlockId {
    let mut pre = [0u8; 16];
    pre[..8].copy_from_slice(&num.to_le_bytes());
    pre[8..16].copy_from_slice(&salt.to_le_bytes());
    let h = keccak256(&pre);
    pre[8..16].copy_from_slice(&(salt ^ 0xA5A5_5A5A).to_le_bytes());
    let r = keccak256(&pre);
    BlockId {
        number: num,
        hash: h,
        state_root: r,
    }
}

fn acct(i: u64) -> AccountHash {
    AccountHash(keccak256(&i.to_le_bytes()))
}

fn slot(i: u64) -> SlotHash {
    SlotHash(keccak256(&(i.wrapping_add(0x10_0000)).to_le_bytes()))
}

/// Build a self-consistent block diff where account `a_idx` gets `nonce = tag` and its slot 0
/// gets `value = tag * 100 + a_idx + 1`, so concurrent readers can verify cross-key atomicity
/// against the exact expected tag for `snap.block().hash`!
fn make_consistent_diff(
    parent: BlockId,
    block: BlockId,
    tag: u64,
    num_accounts: u64,
) -> StateDiff {
    let mut state_updates = Vec::with_capacity(num_accounts as usize);
    let mut storage_updates = Vec::with_capacity(num_accounts as usize);
    for i in 0..num_accounts {
        let a = acct(i);
        let st = AccountState {
            nonce: tag,
            balance: U256::from_u64(tag * 1_000 + i + 1),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        state_updates.push(PathUpdate::FlatAccount {
            account: a,
            state: Some(st),
        });
        storage_updates.push((
            a,
            vec![PathUpdate::FlatStorage {
                slot: slot(i),
                value: Some(U256::from_u64(tag * 100 + i + 1)),
            }],
        ));
    }
    StateDiff {
        parent,
        block,
        state_updates,
        storage_updates,
        wiped_storages: Vec::new(),
    }
}

/// Deterministic I/O interceptor wrapping any `PageStore`:
/// - Can pause inside `write_pages` on a specific ordinary-page write count with deadline waits!
/// - Can add a per-write delay to test bounded backpressure queues.
struct InterceptPageStore {
    inner: Arc<dyn PageStore>,
    write_delay: Duration,
    pause_on_write_call: Option<usize>,
    non_root_write_calls: AtomicUsize,
    gate: (Mutex<(bool, bool)>, Condvar), // (entered_pause, released)
}

impl InterceptPageStore {
    fn new(
        inner: Arc<dyn PageStore>,
        write_delay: Duration,
        pause_on_write_call: Option<usize>,
    ) -> Self {
        Self {
            inner,
            write_delay,
            pause_on_write_call,
            non_root_write_calls: AtomicUsize::new(0),
            gate: (Mutex::new((false, false)), Condvar::new()),
        }
    }

    fn wait_until_mid_io(&self, timeout: Duration) {
        let (lock, cvar) = &self.gate;
        let deadline = Instant::now() + timeout;
        let mut st = lock.lock().unwrap();
        while !st.0 {
            let rem = deadline.saturating_duration_since(Instant::now());
            assert!(!rem.is_zero(), "timed out waiting for worker to enter mid-I/O");
            let (guard, _) = cvar.wait_timeout(st, rem).unwrap();
            st = guard;
        }
    }

    fn release_mid_io(&self) {
        let (lock, cvar) = &self.gate;
        let mut st = lock.lock().unwrap();
        st.1 = true;
        cvar.notify_all();
    }
}

struct GateGuard {
    intercept: Arc<InterceptPageStore>,
}

impl Drop for GateGuard {
    fn drop(&mut self) {
        self.intercept.release_mid_io();
    }
}

struct ReaderFleetGuard {
    stop: Arc<AtomicBool>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl Drop for ReaderFleetGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl PageStore for InterceptPageStore {
    fn instance_id(&self) -> u64 {
        self.inner.instance_id()
    }

    fn read_pages(&self, ids: &[PageId]) -> std::result::Result<ReadBatch, IoError> {
        self.inner.read_pages(ids)
    }

    fn write_pages(&self, pages: &[WritePage<'_>]) -> std::result::Result<(), IoError> {
        let is_root_only = pages.len() == 1 && pages[0].id <= 1;
        if !is_root_only {
            let call_num = self.non_root_write_calls.fetch_add(1, Ordering::SeqCst) + 1;
            if self.pause_on_write_call == Some(call_num) {
                let (lock, cvar) = &self.gate;
                let mut st = lock.lock().unwrap();
                st.0 = true;
                cvar.notify_all();
                while !st.1 {
                    st = cvar.wait(st).unwrap();
                }
            }
            if !self.write_delay.is_zero() {
                thread::sleep(self.write_delay);
            }
        }
        self.inner.write_pages(pages)
    }

    fn sync_data(&self) -> std::result::Result<(), IoError> {
        self.inner.sync_data()
    }

    fn ensure_len(&self, pages: u64) -> std::result::Result<(), IoError> {
        self.inner.ensure_len(pages)
    }

    fn len_bytes(&self) -> std::result::Result<u64, IoError> {
        self.inner.len_bytes()
    }

    fn stats(&self) -> IoStatsSnapshot {
        self.inner.stats()
    }

    fn reset_stats(&self) {
        self.inner.reset_stats();
    }

    fn advise_dontneed(&self) -> std::result::Result<(), IoError> {
        self.inner.advise_dontneed()
    }
}

#[test]
fn concurrent_16_readers_async_commits_mid_io_rollback_reopen_and_audit() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("async_mid_io.db");
    let posix = Arc::new(PosixFileStore::create_new(&db_path).unwrap());

    // Write call #1 is genesis inside Database::create; write call #2 is the FIRST background
    // checkpoint! Pause deterministically on call #2 so we execute rollback(depth) + fork commit
    // RIGHT IN THE MIDDLE OF BACKGROUND CHECKPOINT I/O!
    let intercept = Arc::new(InterceptPageStore::new(posix, Duration::ZERO, Some(2)));
    let _gate_guard = GateGuard {
        intercept: Arc::clone(&intercept),
    };

    let genesis = block_id(0, 0);
    let cfg = Config::default()
        .cache_bytes(2 * 1024 * 1024)
        .ring_capacity(16)
        .checkpoint_lag(4)
        .max_pending_sealed(8)
        .async_checkpoint(true)
        .auto_checkpoint(true);

    let db = Arc::new(Database::create(intercept.clone(), cfg, genesis, None).unwrap());
    assert!(db.is_async_checkpoint_enabled());

    // Shared map of block_hash -> expected tag (updated BEFORE committing each block) so all 16
    // readers verify BOTH presence AND exact expected tag for `snap.block().hash`!
    let tag_registry: Arc<RwLock<BTreeMap<H256, u64>>> = Arc::new(RwLock::new(BTreeMap::new()));

    // Launch 16 concurrent reader threads with an unwind-safe fleet guard.
    let stop_readers = Arc::new(AtomicBool::new(false));
    let verified_non_genesis = Arc::new(AtomicUsize::new(0));
    let mut reader_handles = Vec::with_capacity(16);
    for tid in 0..16u64 {
        let rdb = Arc::clone(&db);
        let stop = Arc::clone(&stop_readers);
        let verified = Arc::clone(&verified_non_genesis);
        let tags = Arc::clone(&tag_registry);
        reader_handles.push(thread::spawn(move || {
            let mut iter = 0u64;
            while !stop.load(Ordering::Relaxed) {
                let snap = rdb.begin_read(At::Head).expect("begin_read head");
                let blk = snap.block();
                if blk.number > 0 {
                    let expected_tag = *tags
                        .read()
                        .unwrap()
                        .get(&blk.hash)
                        .expect("committed block must be in tag registry");
                    let a_idx = (tid + iter) % 24;
                    let acc = snap
                        .account(acct(a_idx))
                        .expect("read account")
                        .expect("non-genesis account must be present");
                    let s_val = snap.storage(acct(a_idx), slot(a_idx)).expect("read slot");
                    assert_eq!(
                        acc.nonce, expected_tag,
                        "stale/wrong-fork nonce on tid={tid} block={}",
                        blk.number
                    );
                    assert_eq!(
                        acc.balance,
                        U256::from_u64(expected_tag * 1_000 + a_idx + 1),
                        "torn account balance on tid={tid}"
                    );
                    assert_eq!(
                        s_val,
                        Some(U256::from_u64(expected_tag * 100 + a_idx + 1)),
                        "cross-key account/storage mismatch on tid={tid} block={}",
                        blk.number
                    );
                    verified.fetch_add(1, Ordering::Relaxed);
                }
                iter += 1;
            }
        }));
    }
    let mut fleet = ReaderFleetGuard {
        stop: Arc::clone(&stop_readers),
        handles: reader_handles,
    };

    // Commit blocks 1..=5. Because checkpoint_lag == 4, block 5 seals block 1 and wakes the
    // background worker, which pauses deterministically inside write_pages (call #2)!
    let mut chain = vec![genesis];
    for num in 1..=5u64 {
        let parent = *chain.last().unwrap();
        let b = block_id(num, num);
        let tag = num;
        tag_registry.write().unwrap().insert(b.hash, tag);
        db.commit_block(make_consistent_diff(parent, b, tag, 24))
            .unwrap();
        chain.push(b);
    }

    // Wait with bounded deadline until background worker is deterministically mid-I/O flushing b1!
    intercept.wait_until_mid_io(Duration::from_secs(5));

    // While worker is mid-I/O:
    // 1. Attempting to roll back past the sealed block 1 (depth 5) MUST fail with BeyondRollbackFloor.
    assert!(matches!(
        db.rollback(5),
        Err(DbError::Ring(RingError::BeyondRollbackFloor { .. }))
    ));

    // 2. Roll back 2 unsealed blocks (blocks 5 and 4 -> head becomes block 3)!
    let rolled_head = db.rollback(2).unwrap();
    assert_eq!(rolled_head, chain[3]);
    chain.truncate(4); // [genesis, b1, b2, b3]

    // 3. Commit a competing canonical fork (b4_fork, b5_fork) while worker is STILL mid-I/O!
    let b4_fork = block_id(4, 44_444);
    let b5_fork = block_id(5, 55_555);
    tag_registry.write().unwrap().insert(b4_fork.hash, 44_444);
    tag_registry.write().unwrap().insert(b5_fork.hash, 55_555);
    db.commit_block(make_consistent_diff(chain[3], b4_fork, 44_444, 24))
        .unwrap();
    db.commit_block(make_consistent_diff(b4_fork, b5_fork, 55_555, 24))
        .unwrap();
    chain.push(b4_fork);
    chain.push(b5_fork);

    // Release the background worker! Rebase MUST preserve the rollback + fork suffix and NEVER
    // resurrect the rolled-back original b4/b5!
    intercept.release_mid_io();
    db.wait_idle().unwrap();

    assert_eq!(
        db.head_block(),
        b5_fork,
        "rebase must never undo mid-I/O rollback"
    );
    assert_eq!(db.durable_head().block, chain[1]);
    {
        let snap_after_rebase = db.begin_read(At::Head).unwrap();
        assert_eq!(
            snap_after_rebase.account(acct(0)).unwrap().unwrap().nonce,
            55_555
        );
        assert_eq!(
            snap_after_rebase.storage(acct(0), slot(0)).unwrap(),
            Some(U256::from_u64(55_555 * 100 + 1))
        );
    }

    // Continue streaming 60 more blocks with periodic rollbacks while background worker checkpoints!
    let mut salt = 100_000u64;
    for step in 0..60u64 {
        if step > 0 && step % 15 == 0 {
            let prev_len = chain.len();
            let new_head = db.rollback(2).unwrap();
            assert_eq!(new_head, chain[prev_len - 3]);
            chain.truncate(prev_len - 2);
        }
        let parent = *chain.last().unwrap();
        salt += 1;
        let b = block_id(parent.number + 1, salt);
        tag_registry.write().unwrap().insert(b.hash, salt);
        db.commit_block(make_consistent_diff(parent, b, salt, 24))
            .unwrap();
        chain.push(b);
    }

    // Explicitly checkpoint through the final head AND verify idempotent checkpoint_through on an
    // already-durable earlier block!
    let tip_block = *chain.last().unwrap();
    let durable_tip = db.checkpoint_through(tip_block.hash).unwrap();
    assert_eq!(durable_tip.block, tip_block);
    assert!(db.total_checkpoints() >= 2);

    let ancestor = chain[1];
    let anc_dur = db.checkpoint_through(ancestor.hash).unwrap();
    assert!(anc_dur.generation <= durable_tip.generation);

    // Stop 16 readers explicitly and verify they completed substantial non-genesis checks!
    fleet.stop.store(true, Ordering::Relaxed);
    for h in fleet.handles.drain(..) {
        h.join().expect("reader thread panicked");
    }
    assert!(
        verified_non_genesis.load(Ordering::Relaxed) > 100,
        "16 concurrent readers must verify non-genesis snapshots"
    );

    // Full [2, next_id) allocator partition audit BEFORE shutdown.
    let audit_live = db.audit_allocator().unwrap();
    assert_eq!(
        audit_live.live_tree_pages
            + audit_live.free_list_meta_pages
            + audit_live.free_or_quarantined_pages,
        audit_live.next_id - 2
    );

    // Graceful shutdown & drop, then clean reopen from disk!
    db.shutdown().unwrap();
    drop(db);
    drop(_gate_guard);
    drop(intercept);

    let reopened_store = Arc::new(PosixFileStore::open(&db_path).unwrap());
    let reopened = Database::open(reopened_store, Config::default()).unwrap();
    assert_eq!(reopened.durable_head().block, tip_block);
    assert_eq!(reopened.head_block(), tip_block);

    let final_tag = *tag_registry.read().unwrap().get(&tip_block.hash).unwrap();
    let rsnap = reopened.begin_read(At::Head).unwrap();
    for i in 0..24u64 {
        let acc = rsnap.account(acct(i)).unwrap().unwrap();
        assert_eq!(acc.nonce, final_tag);
        assert_eq!(acc.balance, U256::from_u64(final_tag * 1_000 + i + 1));
        assert_eq!(
            rsnap.storage(acct(i), slot(i)).unwrap(),
            Some(U256::from_u64(final_tag * 100 + i + 1))
        );
    }

    let audit_reopen = reopened.audit_allocator().unwrap();
    assert_eq!(
        audit_reopen.live_tree_pages
            + audit_reopen.free_list_meta_pages
            + audit_reopen.free_or_quarantined_pages,
        audit_reopen.next_id - 2
    );
}

#[test]
fn deterministic_backpressure_blocks_producer_and_rollback_wakes_byte_waiter() {
    // Part 1: Deterministic count backpressure — gate worker I/O on write call #2 (first
    // checkpoint), fill sealed queue to max_pending_sealed=2, prove next commit_block genuinely
    // blocks, then release worker and observe admission!
    let mem = Arc::new(FaultInjectingMemoryStore::new());
    let intercept = Arc::new(InterceptPageStore::new(mem, Duration::ZERO, Some(2)));
    let _gate = GateGuard {
        intercept: Arc::clone(&intercept),
    };
    let genesis = block_id(0, 0);
    let cfg = Config::default()
        .cache_bytes(512 * 1024)
        .checkpoint_lag(1)
        .max_pending_sealed(2)
        .async_checkpoint(true)
        .auto_checkpoint(true);
    let db = Arc::new(Database::create(intercept.clone(), cfg, genesis, None).unwrap());

    // b1 (unsealed, lag=1), b2 (seals b1 -> worker enters mid-I/O!), b3 (seals b2 -> floor=2==max!)
    let b1 = block_id(1, 1);
    let b2 = block_id(2, 2);
    let b3 = block_id(3, 3);
    let b4 = block_id(4, 4);
    db.commit_block(make_consistent_diff(genesis, b1, 1, 8))
        .unwrap();
    db.commit_block(make_consistent_diff(b1, b2, 2, 8)).unwrap();
    intercept.wait_until_mid_io(Duration::from_secs(5));
    db.commit_block(make_consistent_diff(b2, b3, 3, 8)).unwrap();
    assert_eq!(db.pending_sealed_count(), 2);

    // Spawn producer committing b4 — MUST block on backpressure until worker is released!
    let (tx, rx) = mpsc::channel();
    let db_p = Arc::clone(&db);
    let producer = thread::spawn(move || {
        let res = db_p.commit_block(make_consistent_diff(b3, b4, 4, 8));
        let _ = tx.send(res);
    });
    assert!(
        rx.recv_timeout(Duration::from_millis(80)).is_err(),
        "producer must block while pending_sealed_count == max_pending_sealed"
    );

    // Release worker -> drains b1..b2 -> unblocks producer immediately!
    intercept.release_mid_io();
    let res = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("producer must unblock once worker drains")
        .expect("b4 commit succeeds");
    assert_eq!(res.block, b4);
    producer.join().unwrap();
    assert_eq!(db.checkpoint_through(b4.hash).unwrap().block, b4);
    assert!(db.audit_allocator().is_ok());

    // Part 2: Individually oversized overlay immediately returns OverlayBudgetExceeded without waiting!
    let mem2 = Arc::new(FaultInjectingMemoryStore::new());
    let tiny_cfg = Config::default()
        .overlay_budget_bytes(512)
        .checkpoint_lag(4)
        .async_checkpoint(true)
        .auto_checkpoint(true);
    let db2 = Database::create(mem2, tiny_cfg, genesis, None).unwrap();
    let err = db2
        .commit_block(make_consistent_diff(genesis, b1, 1, 16))
        .unwrap_err();
    assert!(matches!(
        err,
        DbError::Ring(RingError::OverlayBudgetExceeded { .. })
    ));

    // Part 3: Rollback wakes a byte-backpressure waiter even while worker I/O stays paused!
    let mem3 = Arc::new(FaultInjectingMemoryStore::new());
    let intercept3 = Arc::new(InterceptPageStore::new(mem3, Duration::ZERO, Some(2)));
    let _gate3 = GateGuard {
        intercept: Arc::clone(&intercept3),
    };
    // Each 8-account overlay is ~2.5 KiB. Budget 6 KiB allows 2 overlays (b1 sealed + b2 unsealed),
    // and b3 hits byte backpressure! Rolling back b2 immediately wakes b3 to detect ParentMismatch!
    let cfg3 = Config::default()
        .overlay_budget_bytes(6 * 1024)
        .checkpoint_lag(1)
        .max_pending_sealed(16)
        .async_checkpoint(true)
        .auto_checkpoint(true);
    let db3 = Arc::new(Database::create(intercept3.clone(), cfg3, genesis, None).unwrap());
    db3.commit_block(make_consistent_diff(genesis, b1, 1, 8))
        .unwrap();
    db3.commit_block(make_consistent_diff(b1, b2, 2, 8))
        .unwrap();
    intercept3.wait_until_mid_io(Duration::from_secs(5));

    let (tx3, rx3) = mpsc::channel();
    let db3_p = Arc::clone(&db3);
    let prod3 = thread::spawn(move || {
        let res = db3_p.commit_block(make_consistent_diff(b2, b3, 3, 8));
        let _ = tx3.send(res);
    });
    assert!(
        rx3.recv_timeout(Duration::from_millis(80)).is_err(),
        "b3 should sleep on overlay_budget_bytes while worker is paused"
    );
    // Roll back unsealed b2 while worker is STILL paused -> wakes prod3 immediately!
    assert_eq!(db3.rollback(1).unwrap(), b1);
    let woken = rx3
        .recv_timeout(Duration::from_secs(2))
        .expect("rollback must wake byte-backpressure waiter immediately");
    assert!(matches!(woken, Err(DbError::ParentMismatch { .. })));
    prod3.join().unwrap();
    intercept3.release_mid_io();
    db3.shutdown().unwrap();
}

#[test]
fn sync_fallback_concurrent_shutdown_exact_tip_retry_and_manual_scope() {
    let dir = tempfile::tempdir().unwrap();
    let genesis = block_id(0, 0);

    // 1. Exact tip retry remains idempotent even AFTER worker rebases tip to disk (lag=0)!
    let mem_retry = Arc::new(FaultInjectingMemoryStore::new());
    let db_retry = Database::create(
        mem_retry,
        Config::default()
            .checkpoint_lag(0)
            .async_checkpoint(true)
            .auto_checkpoint(true),
        genesis,
        None,
    )
    .unwrap();
    let b1 = block_id(1, 1);
    let diff1 = make_consistent_diff(genesis, b1, 1, 4);
    db_retry.commit_block(diff1.clone()).unwrap();
    db_retry.wait_idle().unwrap();
    assert_eq!(db_retry.active_overlay_count(), 0);
    // Retrying exact diff1 after rebase MUST succeed idempotently!
    assert_eq!(db_retry.commit_block(diff1).unwrap().block, b1);
    db_retry.shutdown().unwrap();

    // 2. Manual checkpoint_through(A) with auto_checkpoint(false) flushes ONLY through A (not B)
    //    identically in both sync and async modes!
    for async_mode in [false, true] {
        let mem = Arc::new(FaultInjectingMemoryStore::new());
        let db = Database::create(
            mem,
            Config::default()
                .checkpoint_lag(0)
                .auto_checkpoint(false)
                .async_checkpoint(async_mode),
            genesis,
            None,
        )
        .unwrap();
        let ba = block_id(1, 10);
        let bb = block_id(2, 20);
        db.commit_block(make_consistent_diff(genesis, ba, 10, 4))
            .unwrap();
        db.commit_block(make_consistent_diff(ba, bb, 20, 4))
            .unwrap();
        let dur_a = db.checkpoint_through(ba.hash).unwrap();
        assert_eq!(
            dur_a.block, ba,
            "manual checkpoint_through(A) must stop at A (async={async_mode})"
        );
        assert_eq!(db.durable_head().block, ba);
        assert_eq!(db.head_block(), bb);
        db.shutdown().unwrap();
    }

    // 3. Concurrent shutdown() callers BOTH wait until worker finishes and observe identical result!
    let mem_sd = Arc::new(FaultInjectingMemoryStore::new());
    let intercept_sd = Arc::new(InterceptPageStore::new(mem_sd, Duration::ZERO, Some(2)));
    let _gate_sd = GateGuard {
        intercept: Arc::clone(&intercept_sd),
    };
    let db_sd = Arc::new(
        Database::create(
            intercept_sd.clone(),
            Config::default()
                .checkpoint_lag(0)
                .auto_checkpoint(true)
                .async_checkpoint(true),
            genesis,
            None,
        )
        .unwrap(),
    );
    db_sd
        .commit_block(make_consistent_diff(genesis, b1, 1, 6))
        .unwrap();
    intercept_sd.wait_until_mid_io(Duration::from_secs(5));

    let (tx1, rx1) = mpsc::channel();
    let (tx2, rx2) = mpsc::channel();
    let db_s1 = Arc::clone(&db_sd);
    let db_s2 = Arc::clone(&db_sd);
    let h1 = thread::spawn(move || {
        let _ = tx1.send(db_s1.shutdown().is_ok());
    });
    let h2 = thread::spawn(move || {
        let _ = tx2.send(db_s2.shutdown().is_ok());
    });
    // Neither shutdown caller may return early while worker is still mid-I/O!
    assert!(rx1.recv_timeout(Duration::from_millis(80)).is_err());
    assert!(rx2.recv_timeout(Duration::from_millis(80)).is_err());
    intercept_sd.release_mid_io();
    assert!(rx1.recv_timeout(Duration::from_secs(5)).unwrap());
    assert!(rx2.recv_timeout(Duration::from_secs(5)).unwrap());
    h1.join().unwrap();
    h2.join().unwrap();
    assert_eq!(db_sd.durable_head().block, b1);

    // 4. Drop WITHOUT explicit shutdown() drains sealed overlays cleanly on PosixFileStore.
    let drop_path = dir.path().join("drop_drain.db");
    let drop_store = Arc::new(PosixFileStore::create_new(&drop_path).unwrap());
    let drop_cfg = Config::default()
        .async_checkpoint(true)
        .auto_checkpoint(true)
        .checkpoint_lag(2)
        .max_pending_sealed(16);
    let drop_db = Database::create(drop_store, drop_cfg, genesis, None).unwrap();

    let mut parent = genesis;
    let mut drop_blocks = Vec::new();
    for num in 1..=10u64 {
        let b = block_id(num, 500 + num);
        drop_db
            .commit_block(make_consistent_diff(parent, b, 500 + num, 12))
            .unwrap();
        drop_blocks.push(b);
        parent = b;
    }
    drop(drop_db);

    let reopened_store = Arc::new(PosixFileStore::open(&drop_path).unwrap());
    let reopened = Database::open(reopened_store, Config::default()).unwrap();
    assert_eq!(reopened.durable_head().block, drop_blocks[7]);
    assert!(reopened.audit_allocator().is_ok());
}

#[test]
fn store_lease_prevents_dual_writers_and_reopen_syncs_after_barrier2_failure() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = block_id(0, 0);
    let db = Database::create(store.clone(), Config::default(), genesis, None).unwrap();

    // Concurrent Database::open on the same PageStore instance MUST fail!
    assert!(matches!(
        Database::open(store.clone(), Config::default()),
        Err(DbError::AlreadyInitialized)
    ));

    // Hold a ReadSnapshot, drop db -> lease STILL held until snapshot drops!
    let snap = db.begin_read(At::Head).unwrap();
    drop(db);
    assert!(matches!(
        Database::open(store.clone(), Config::default()),
        Err(DbError::AlreadyInitialized)
    ));
    drop(snap);

    // Once DB + all snapshots are dropped, reopen succeeds!
    let db2 = Database::open(store.clone(), Config::default()).unwrap();

    // Inject Barrier 2 failure on b1 -> root slot 1 is written in pending media but NOT synced!
    let b1 = block_id(1, 1);
    db2.commit_block(make_consistent_diff(genesis, b1, 1, 8))
        .unwrap();
    store.push_sync_fault(None); // Barrier 1 succeeds
    store.push_sync_fault(Some(InjectedFault::IoError("barrier2-fail".into())));
    assert!(db2.checkpoint_through(b1.hash).is_err());
    assert!(matches!(
        db2.checkpoint_through(b1.hash),
        Err(DbError::WriterTainted)
    ));
    drop(db2);

    // Reopen live store WITHOUT power cycle -> open() MUST run recovery sync_data() before
    // advertising b1 as Durable, so a subsequent crash_drop_all_unsynced STILL preserves b1!
    let db3 = Database::open(store.clone(), Config::default()).unwrap();
    let dur_after_reopen = db3.checkpoint_through(b1.hash).unwrap();
    assert_eq!(dur_after_reopen.block, b1);
    drop(db3);

    let after_crash = Arc::new(store.crash_drop_all_unsynced());
    let db4 = Database::open(after_crash, Config::default()).unwrap();
    assert_eq!(
        db4.durable_head().block,
        b1,
        "reopen recovery sync must ensure advertised Durable root survives subsequent power loss"
    );
    assert!(db4.audit_allocator().is_ok());
}

#[test]
fn async_worker_transient_retry_never_strands_subsequent_sealed_block() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = block_id(0, 0);
    let cfg = Config::default()
        .async_checkpoint(true)
        .auto_checkpoint(true)
        .checkpoint_lag(0)
        .max_pending_sealed(8);

    let db = Database::create(store.clone(), cfg, genesis, None).unwrap();

    // Block 1 triggers transient ENOSPC!
    let b1 = block_id(1, 1);
    let b2 = block_id(2, 2);
    let b3 = block_id(3, 3);
    store.push_write_fault(Some(InjectedFault::NoSpace));
    db.commit_block(make_consistent_diff(genesis, b1, 1, 8))
        .unwrap();
    assert!(db.wait_idle().is_err());

    // Recover via explicit checkpoint_through(b1), then commit b2 and b3 -> wait_idle & shutdown
    // MUST persist all the way through b3 with zero stranded blocks!
    assert_eq!(db.checkpoint_through(b1.hash).unwrap().block, b1);
    db.commit_block(make_consistent_diff(b1, b2, 2, 8)).unwrap();
    db.commit_block(make_consistent_diff(b2, b3, 3, 8)).unwrap();
    db.wait_idle().unwrap();
    assert_eq!(db.durable_head().block, b3);
    db.shutdown().unwrap();
    drop(db);

    let reopened = Database::open(store, Config::default()).unwrap();
    assert_eq!(reopened.durable_head().block, b3);
    assert!(reopened.audit_allocator().is_ok());
}
