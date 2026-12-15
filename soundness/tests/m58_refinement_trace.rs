#![forbid(unsafe_code)]

//! Live Executable Code-to-TLA+ Refinement Trace Validator for `soundness/tla/M58BaseDeltaReorg.tla`.
//!
//! Drives a REAL Format v6 `Database` (`auto_checkpoint=true`, `async_checkpoint=true`,
//! `checkpoint_lag=2`) over `BlockingInterceptStore(FaultInjectingMemoryStore)` with zero
//! caller-supplied counters and zero fabricated state clones:
//! - `project_real_db_state(&db)` reads REAL `(ckpt_in_flight, active_readers)` directly from
//!   `Database::soundness_runtime_counters()` and `(disk_gen, durable, physical_root, ring_chain,
//!   rollback_floor, published_lidx)` directly from `ReadSnapshot`.
//! - `project_crashed_media_state(&crashed_store)` derives crashed durability directly by decoding
//!   `RootPage` slots `0` and `1` from the stable media image (ZERO `..cur.clone()`!).
//! - Deterministic `pre_ckpt_capture_hook` observes `CommitBlock` (`in_flight == 0`) BEFORE
//!   `AsyncCkptStart` (`in_flight == 1`).
//! - Deterministic `post_precompute_lidx_hook` intercepts `CheckpointActor` **AFTER** `prev_lidx`
//!   and `precomputed_lidx = Some(...)` are constructed and **BEFORE** `pub_lock` is acquired,
//!   executing `DetachLidx` right inside the stale-`.lidx` publication race window to exercise the
//!   exact `Arc::ptr_eq` guard in `src/ring.rs`!
//! - Isolates the M58 `DeltaLeafOverlay` hit & fallback counters around a SINGLE proven delta key
//!   AND verifies 100% same-generation account, storage-slot, and deleted-key equivalence against
//!   an independent authoritative DB opened with NO `.lidx` attached.

#[path = "support/live_trace.rs"]
mod live_trace;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ethrexdb::leaf_dir::default_lidx_path;
use ethrexdb::page::RootPage;
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, DbError, DbKey, DeltaLeafOverlay,
    DeltaLeafSpan, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexStateStore, FaultInjectingMemoryStore,
    FlatBlockUpdate, PageRef, PageStore, PosixFileStore, RingError, SlotHash, U256, keccak256,
};
use ethrexdb_soundness::blocking_store::{BlockingInterceptStore, RendezvousGate};
use ethrexdb_soundness::m58_trace::{
    PrecomputedLidxMeta, ProjectedM58State, check_invariants, check_next_step,
    check_post_barrier2_powercut, check_recover_with_optional_lidx_sidecar,
};
use tempfile::tempdir;

fn project_real_db_state(db: &Database) -> ProjectedM58State {
    // Observe REAL in-flight prefix length and REAL active external `ReadSnapshot` count
    // (dedicated `SoundnessReaderGuard` excluding internal backup/migration/scrub leases)
    // BEFORE opening the temporary projection snapshot!
    let (ckpt_in_flight, active_readers) = db.soundness_runtime_counters();
    let snap = db.begin_read(At::Head).unwrap();
    let (disk_gen, durable, physical_root, merkle_root, next_id, ring_chain, rollback_floor) =
        snap.ring_snapshot_info();
    let (
        lidx_attached,
        lidx_snap_gen,
        lidx_bound_gen,
        lidx_bound_root,
        lidx_max_pid,
        retired_leaves,
        delta_spans,
    ) = if let Some(pld) = snap.published_lidx() {
        (
            true,
            pld.dir.snapshot_gen(),
            pld.bound_disk_gen(),
            pld.bound_physical_root(),
            pld.dir.max_page_id(),
            pld.retired.len(),
            pld.delta_span_count(),
        )
    } else {
        (false, 0, 0, PageRef::NULL, 0, 0, 0)
    };
    ProjectedM58State {
        disk_gen,
        durable,
        physical_root,
        merkle_root,
        next_id,
        ring_chain,
        rollback_floor,
        ckpt_in_flight,
        lidx_attached,
        lidx_snap_gen,
        lidx_bound_gen,
        lidx_bound_root,
        lidx_max_pid,
        retired_leaves,
        delta_spans,
        active_readers,
        crashed: false,
    }
}

/// Derive the crashed durable state directly from stable media (`RootPage` slots 0 & 1) with
/// zero reference to pre-crash in-memory state!
fn project_crashed_media_state(store: &dyn PageStore) -> ProjectedM58State {
    let mut best: Option<RootPage> = None;
    for slot in [0u64, 1u64] {
        if let Ok(mut batch) = store.read_pages(&[slot])
            && let Some(Ok(raw)) = batch.outcomes.pop()
            && let Ok((rp, _major)) = RootPage::decode_with_major(&raw, slot)
            && best.as_ref().is_none_or(|cur| rp.generation > cur.generation)
        {
            best = Some(rp);
        }
    }
    let root = best.expect("crashed stable media must contain at least one valid RootPage");
    ProjectedM58State {
        disk_gen: root.generation,
        durable: BlockId {
            number: root.block_number,
            hash: root.block_hash,
            state_root: root.state_root,
        },
        physical_root: root.physical_root,
        merkle_root: root.merkle_root,
        next_id: root.next_id,
        ring_chain: Vec::new(),
        rollback_floor: 0,
        ckpt_in_flight: 0,
        lidx_attached: false,
        lidx_snap_gen: 0,
        lidx_bound_gen: 0,
        lidx_bound_root: PageRef::NULL,
        lidx_max_pid: 0,
        retired_leaves: 0,
        delta_spans: 0,
        active_readers: 0,
        crashed: true,
    }
}

fn wait_for_floor(db: &Database, target_floor: usize) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let floor = db.begin_read(At::Head).unwrap().ring_snapshot_info().6;
        if floor >= target_floor {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for rollback_floor >= {target_floor} (current={floor})"
        );
        std::thread::yield_now();
    }
}

#[test]
fn refinement_trace_m58_base_delta_reorg_matches_tla_spec() {
    let ring_cap = 8usize;
    let checkpoint_lag = 2usize;
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"m58-refinement-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let make_cfg = |async_ckpt: bool| {
        Config::default()
            .ring_capacity(ring_cap)
            .auto_checkpoint(async_ckpt)
            .async_checkpoint(async_ckpt)
            .checkpoint_lag(checkpoint_lag)
            .cache_bytes(0) // Force real page reads through `.lidx` + M58 DeltaLeafOverlay!
            .row_cache_bytes(0)
    };

    let raw_store = Arc::new(FaultInjectingMemoryStore::new());
    let blocking_store = Arc::new(BlockingInterceptStore::new(raw_store.clone()));
    let db = Arc::new(Database::create_v6(blocking_store.clone(), make_cfg(true), genesis).unwrap());

    let pre_capture_gate = Arc::new(RendezvousGate::new("pre_ckpt_capture_hook"));
    let post_precompute_gate = Arc::new(RendezvousGate::new("post_precompute_lidx_hook"));
    let captured_precomputed_lidx: Arc<Mutex<Option<PrecomputedLidxMeta>>> =
        Arc::new(Mutex::new(None));
    {
        let g = Arc::clone(&pre_capture_gate);
        db.set_soundness_pre_ckpt_capture_hook(Some(Arc::new(move || g.on_actor_arrive())));
    }
    {
        let g = Arc::clone(&post_precompute_gate);
        let cap = Arc::clone(&captured_precomputed_lidx);
        db.set_soundness_post_precompute_lidx_hook(Some(Arc::new(
            move |(snap_gen, bound_gen, bound_root, max_pid, retired_leaves, delta_spans)| {
                *cap.lock().unwrap_or_else(|e| e.into_inner()) = Some(PrecomputedLidxMeta {
                    snap_gen,
                    bound_gen,
                    bound_root,
                    max_pid,
                    retired_leaves,
                    delta_spans,
                });
                g.on_actor_arrive();
            },
        )));
    }

    let mut actions_covered: BTreeSet<&'static str> = BTreeSet::new();
    let accts: Vec<AccountHash> = (0u64..128)
        .map(|i| AccountHash(keccak256(&format!("m58-trace-acct-{i}").into_bytes())))
        .collect();
    let slot0 = SlotHash(keccak256(b"m58-trace-slot-0"));
    let mut oracle_accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut oracle_slots: BTreeMap<AccountHash, U256> = BTreeMap::new();

    let mut cur = project_real_db_state(&db);
    check_invariants(&cur, ring_cap).unwrap();

    // 1. `RebuildLidx` at disk_gen = 0 -> attaches base `.lidx`.
    db.build_leaf_directory().unwrap();
    let nxt = project_real_db_state(&db);
    check_next_step(&cur, &nxt, "RebuildLidx", ring_cap, checkpoint_lag).unwrap();
    let mut trace = vec![("Init", nxt.clone())];
    actions_covered.insert("RebuildLidx");
    cur = nxt;

    // 2. `CommitBlock` (#1: 128 accounts + 16 storage slots; ring_len=1 <= lag=2 -> floor stays 0).
    let mut seed_accts = Vec::new();
    let mut seed_stor = Vec::new();
    for (i, &a) in accts.iter().enumerate() {
        let st = AccountState {
            nonce: i as u64 + 1,
            balance: U256::from_u64(10_000 + i as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_accts.insert(a, st);
        seed_accts.push((a, Some(st)));
        if i < 16 {
            let v = U256::from_u64(500 + i as u64);
            oracle_slots.insert(a, v);
            seed_stor.push((a, vec![(slot0, Some(v))]));
        }
    }
    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: keccak256(b"m58-trace-blk-1"),
            accounts: seed_accts,
            storage: seed_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let nxt = project_real_db_state(&db);
    check_next_step(&cur, &nxt, "CommitBlock", ring_cap, checkpoint_lag).unwrap();
    trace.push(("CommitBlock", nxt.clone()));
    actions_covered.insert("CommitBlock");
    cur = nxt;

    // 3. `CommitBlock` (#2: updates accts[0..4]; ring_len=2 <= lag=2 -> floor stays 0).
    let mut b2_accts = Vec::new();
    for &a in &accts[0..4] {
        let mut st = oracle_accts[&a];
        st.nonce += 1;
        st.balance = U256::from_u64(20_000 + st.nonce);
        oracle_accts.insert(a, st);
        b2_accts.push((a, Some(st)));
    }
    let r2 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: r1.visible.block,
            block_number: 2,
            block_hash: keccak256(b"m58-trace-blk-2"),
            accounts: b2_accts,
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let nxt = project_real_db_state(&db);
    check_next_step(&cur, &nxt, "CommitBlock", ring_cap, checkpoint_lag).unwrap();
    trace.push(("CommitBlock", nxt.clone()));
    cur = nxt;

    // 4. REAL auto-sealing `CommitBlock` (#3_A: ring_len=3 > lag=2 -> floor 0 -> 1, in_flight == 0!)
    //    Intercept `CheckpointActor` at `pre_capture_gate` BEFORE prefix capture so `CommitBlock`
    //    (`in_flight == 0`) and `AsyncCkptStart` (`in_flight == 1`) are BOTH directly observed!
    let pre_ep1 = pre_capture_gate.arm();
    let mut st_3a = oracle_accts[&accts[20]];
    st_3a.balance = U256::from_u64(333_333);
    let _r3_a = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: r2.visible.block,
            block_number: 3,
            block_hash: keccak256(b"m58-trace-blk-3-A"),
            accounts: vec![(accts[20], Some(st_3a))],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let pre_g1 = pre_capture_gate.wait_until_paused(pre_ep1);
    let after_commit3 = project_real_db_state(&db);
    assert_eq!(after_commit3.rollback_floor, 1);
    assert_eq!(after_commit3.ckpt_in_flight, 0);
    check_next_step(&cur, &after_commit3, "CommitBlock", ring_cap, checkpoint_lag).unwrap();
    trace.push(("CommitBlock", after_commit3.clone()));
    cur = after_commit3;

    // Arm `write_pages` pause and release `pre_g1` -> actor captures prefix (in_flight == 1)!
    let wr_ep1 = blocking_store.arm_next_write_pause();
    pre_g1.release();
    let wr_g1 = blocking_store.wait_until_ckpt_paused(wr_ep1);
    let started1 = project_real_db_state(&db);
    assert_eq!(started1.ckpt_in_flight, 1);
    check_next_step(&cur, &started1, "AsyncCkptStart", ring_cap, checkpoint_lag).unwrap();
    trace.push(("AsyncCkptStart", started1.clone()));
    actions_covered.insert("AsyncCkptStart");
    cur = started1;

    // 5. WHILE CheckpointActor is PAUSED in-flight (`in_flight == 1`):
    //    (a) REAL `ExplicitSeal`: spawn `checkpoint_through(r2)` advancing `rollback_floor: 1 -> 2`!
    let db_for_seal = Arc::clone(&db);
    let r2_hash = r2.visible.block.hash;
    let seal_thread = std::thread::spawn(move || db_for_seal.checkpoint_through(r2_hash));
    wait_for_floor(&db, 2);
    let after_explicit_seal = project_real_db_state(&db);
    check_next_step(&cur, &after_explicit_seal, "ExplicitSeal", ring_cap, checkpoint_lag).unwrap();
    trace.push(("ExplicitSeal", after_explicit_seal.clone()));
    actions_covered.insert("ExplicitSeal");
    cur = after_explicit_seal;

    //    (b) REAL concurrent `ReorgRollback` on unsealed #3_A while CheckpointActor is in-flight!
    assert_eq!(db.rollback(1).unwrap(), r2.visible.block);
    let after_rb = project_real_db_state(&db);
    check_next_step(&cur, &after_rb, "ReorgRollback", ring_cap, checkpoint_lag).unwrap();
    trace.push(("ReorgRollback", after_rb.clone()));
    actions_covered.insert("ReorgRollback");
    cur = after_rb;

    //    (c) POST-BARRIER-2 / PRE-REBASE WINDOW (both durability barriers succeeded AND
    //        `precomputed_lidx = Some(...)` was built, BEFORE `pub_lock` rebase!):
    //        1. Witness a REAL PowerCut RIGHT INSIDE THIS WINDOW: Barrier-2 already committed
    //           `disk_gen = 1` (`r1.visible.block`) durably on media while the in-memory ring
    //           still references `disk_gen = 0`, refining `AsyncCkptComplete ; PowerCut`!
    //        2. Execute `DetachLidx` (`clear_leaf_directory()`) while `precomputed_lidx = Some(...)`
    //           sits on `CheckpointActor`'s stack, proving `rebase_after_checkpoint` sees
    //           `(None, Some(prev_lidx))` and refuses to install the stale precomputed directory!
    let post_ep1 = post_precompute_gate.arm();
    wr_g1.release();
    let post_g1 = post_precompute_gate.wait_until_paused(post_ep1);

    //        1. Post-Barrier-2 / Pre-Rebase PowerCut witness (using REAL projected `precomputed_lidx`!):
    let real_precomp = captured_precomputed_lidx
        .lock()
        .unwrap()
        .take()
        .expect("post_precompute_lidx_hook MUST capture real precomputed_lidx metadata");
    {
        let mid_crash_store = Arc::new(raw_store.crash_drop_all_unsynced());
        let mid_crashed = project_crashed_media_state(mid_crash_store.as_ref());
        assert_eq!(mid_crashed.disk_gen, cur.disk_gen + 1);
        assert_eq!(mid_crashed.durable, r1.visible.block);
        assert_eq!(real_precomp.bound_gen, mid_crashed.disk_gen);
        assert_eq!(real_precomp.bound_root, mid_crashed.physical_root);
        check_post_barrier2_powercut(
            &cur,
            &mid_crashed,
            Some(real_precomp),
            ring_cap,
            checkpoint_lag,
        )
        .unwrap();
        let mid_rec_db = Database::open(mid_crash_store, make_cfg(false)).unwrap();
        let mid_rec = project_real_db_state(&mid_rec_db);
        check_next_step(&mid_crashed, &mid_rec, "Recover", ring_cap, checkpoint_lag).unwrap();
        assert_eq!(
            mid_rec_db.verify_inline_merkle_v2().unwrap(),
            r1.visible.block.state_root
        );
        mid_rec_db.audit_allocator().unwrap();
        mid_rec_db.shutdown().unwrap();
    }

    //        2. Concurrent `DetachLidx` after `precomputed_lidx = Some(...)` and before `pub_lock`,
    //           PLUS a second post-Barrier-2 PowerCut witness AFTER concurrent detach (`prev.lidx_attached=false`
    //           while `precomputed_lidx = Some(real_precomp)` sits on the actor stack!):
    db.clear_leaf_directory();
    let after_detach = project_real_db_state(&db);
    assert!(!after_detach.lidx_attached && after_detach.ckpt_in_flight == 1);
    check_next_step(&cur, &after_detach, "DetachLidx", ring_cap, checkpoint_lag).unwrap();
    trace.push(("DetachLidx", after_detach.clone()));
    actions_covered.insert("DetachLidx");
    cur = after_detach;
    {
        let post_detach_crash = Arc::new(raw_store.crash_drop_all_unsynced());
        let post_detach_proj = project_crashed_media_state(post_detach_crash.as_ref());
        check_post_barrier2_powercut(
            &cur,
            &post_detach_proj,
            Some(real_precomp),
            ring_cap,
            checkpoint_lag,
        )
        .unwrap();
    }

    // 6. Arm `pre_capture_gate` for #2 BEFORE releasing `post_g1` -> deterministically observe:
    //    - #1 `AsyncCkptComplete` (`disk_gen = 1, in_flight = 0, lidx_attached = false` because
    //      `rebase_after_checkpoint` rejected the stale `precomputed_lidx` after detach!), then
    //    - #2 `AsyncCkptStart` (`in_flight = 1`), then #2 `AsyncCkptComplete` (`disk_gen = 2`).
    let pre_ep2 = pre_capture_gate.arm();
    post_g1.release();
    let pre_g2 = pre_capture_gate.wait_until_paused(pre_ep2);

    let after_ckpt1 = project_real_db_state(&db);
    assert_eq!(after_ckpt1.disk_gen, 1);
    assert_eq!(after_ckpt1.ckpt_in_flight, 0);
    assert!(
        !after_ckpt1.lidx_attached,
        "rebase_after_checkpoint MUST reject stale precomputed_lidx after post-precompute DetachLidx!"
    );
    check_next_step(&cur, &after_ckpt1, "AsyncCkptComplete", ring_cap, checkpoint_lag).unwrap();
    trace.push(("AsyncCkptComplete", after_ckpt1.clone()));
    actions_covered.insert("AsyncCkptComplete");
    cur = after_ckpt1;

    let wr_ep2 = blocking_store.arm_next_write_pause();
    pre_g2.release();
    let wr_g2 = blocking_store.wait_until_ckpt_paused(wr_ep2);
    let started2 = project_real_db_state(&db);
    assert_eq!(started2.ckpt_in_flight, 1);
    check_next_step(&cur, &started2, "AsyncCkptStart", ring_cap, checkpoint_lag).unwrap();
    trace.push(("AsyncCkptStart", started2.clone()));
    cur = started2;

    wr_g2.release();
    seal_thread.join().unwrap().unwrap();
    db.wait_idle().unwrap();
    let after_ckpt2 = project_real_db_state(&db);
    assert_eq!(after_ckpt2.disk_gen, 2);
    assert_eq!(after_ckpt2.ckpt_in_flight, 0);
    check_next_step(&cur, &after_ckpt2, "AsyncCkptComplete", ring_cap, checkpoint_lag).unwrap();
    trace.push(("AsyncCkptComplete", after_ckpt2.clone()));
    cur = after_ckpt2;

    // 7. Rebuild Base `.lidx` over the 128-account tree at `disk_gen = 2` (`RebuildLidx`)!
    db.build_leaf_directory().unwrap();
    let nxt = project_real_db_state(&db);
    check_next_step(&cur, &nxt, "RebuildLidx", ring_cap, checkpoint_lag).unwrap();
    trace.push(("RebuildLidx", nxt.clone()));
    cur = nxt;

    // Witness REAL Base `.lidx` hit (isolated single-key cold lookup with cache_bytes=0)!
    {
        let base_snap = db.begin_read(At::Head).unwrap();
        let before = db.leaf_directory_stats().unwrap();
        assert_eq!(
            base_snap.account(accts[0]).unwrap().unwrap().balance,
            oracle_accts[&accts[0]].balance
        );
        let after = db.leaf_directory_stats().unwrap();
        assert_eq!(
            after.hits,
            before.hits + 1,
            "expected exact +1 Base .lidx hit on single cold account lookup"
        );
        assert_eq!(after.fallbacks, before.fallbacks);
    }

    // 8. `ReaderBegin`: pin MVCC snapshot at `disk_gen = 2` BEFORE M58 DeltaLeafOverlay grows!
    let pinned_b2 = db.begin_read(At::Head).unwrap();
    let b2_a0_bal = oracle_accts[&accts[0]].balance;
    let nxt = project_real_db_state(&db);
    assert_eq!(nxt.active_readers, 1);
    check_next_step(&cur, &nxt, "ReaderBegin", ring_cap, checkpoint_lag).unwrap();
    trace.push(("ReaderBegin", nxt.clone()));
    actions_covered.insert("ReaderBegin");
    cur = nxt;

    // 9. Commit #3_B (mutates accts[0..8], updates slot0 on accts[0..4], deletes accts[40..128]),
    //    #4_B, and #5_B (auto-seals #3_B), observe `CommitBlock` -> `AsyncCkptStart` -> `AsyncCkptComplete`!
    let mut b3_updates = Vec::new();
    let mut b3_stor = Vec::new();
    for (i, &a) in accts[0..8].iter().enumerate() {
        let mut st = oracle_accts[&a];
        st.nonce += 10;
        st.balance = U256::from_u64(88_000 + st.nonce);
        oracle_accts.insert(a, st);
        b3_updates.push((a, Some(st)));
        if i < 4 {
            let nv = U256::from_u64(9_000 + i as u64);
            oracle_slots.insert(a, nv);
            b3_stor.push((a, vec![(slot0, Some(nv))]));
        }
    }
    for &a in &accts[40..128] {
        oracle_accts.remove(&a);
        b3_updates.push((a, None));
    }
    let r3_b = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: r2.visible.block,
            block_number: 3,
            block_hash: keccak256(b"m58-trace-blk-3-B"),
            accounts: b3_updates,
            storage: b3_stor,
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let nxt = project_real_db_state(&db);
    check_next_step(&cur, &nxt, "CommitBlock", ring_cap, checkpoint_lag).unwrap();
    trace.push(("CommitBlock", nxt.clone()));
    cur = nxt;

    let r4_b = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: r3_b.visible.block,
            block_number: 4,
            block_hash: keccak256(b"m58-trace-blk-4-B"),
            accounts: vec![(accts[10], Some(oracle_accts[&accts[10]]))],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let nxt = project_real_db_state(&db);
    check_next_step(&cur, &nxt, "CommitBlock", ring_cap, checkpoint_lag).unwrap();
    trace.push(("CommitBlock", nxt.clone()));
    cur = nxt;

    assert!(matches!(
        db.commit_flat_v2(FlatBlockUpdate {
            parent: r3_b.visible.block,
            block_number: 4,
            block_hash: keccak256(b"m58-trace-blk-4-C-illegal"),
            accounts: Vec::new(),
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        }),
        Err(DbError::ParentMismatch { .. })
    ));

    let pre_ep3 = pre_capture_gate.arm();
    let _r5_b = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: r4_b.visible.block,
            block_number: 5,
            block_hash: keccak256(b"m58-trace-blk-5-B"),
            accounts: vec![(accts[11], Some(oracle_accts[&accts[11]]))],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let pre_g3 = pre_capture_gate.wait_until_paused(pre_ep3);
    let after_commit5 = project_real_db_state(&db);
    assert_eq!(after_commit5.rollback_floor, 1);
    assert_eq!(after_commit5.ckpt_in_flight, 0);
    check_next_step(&cur, &after_commit5, "CommitBlock", ring_cap, checkpoint_lag).unwrap();
    trace.push(("CommitBlock", after_commit5.clone()));
    cur = after_commit5;

    let wr_ep3 = blocking_store.arm_next_write_pause();
    pre_g3.release();
    let wr_g3 = blocking_store.wait_until_ckpt_paused(wr_ep3);
    let started3 = project_real_db_state(&db);
    assert_eq!(started3.ckpt_in_flight, 1);
    check_next_step(&cur, &started3, "AsyncCkptStart", ring_cap, checkpoint_lag).unwrap();
    trace.push(("AsyncCkptStart", started3.clone()));
    cur = started3;

    wr_g3.release();
    db.wait_idle().unwrap();
    let after_ckpt3 = project_real_db_state(&db);
    check_next_step(&cur, &after_ckpt3, "AsyncCkptComplete", ring_cap, checkpoint_lag).unwrap();
    trace.push(("AsyncCkptComplete", after_ckpt3.clone()));
    assert!(
        after_ckpt3.lidx_attached && after_ckpt3.retired_leaves >= 1 && after_ckpt3.delta_spans >= 1,
        "expected M58 base+delta .lidx active with retired>=1 and delta>=1, got {after_ckpt3:?}"
    );
    assert!(after_ckpt3.lidx_snap_gen < after_ckpt3.lidx_bound_gen);
    cur = after_ckpt3;

    // Depth-2 `ReorgRollback` back to durable #3_B (ring now empty so durable M58 reads are unmasked)!
    assert_eq!(db.rollback(2).unwrap(), r3_b.visible.block);
    let after_rb2 = project_real_db_state(&db);
    check_next_step(&cur, &after_rb2, "ReorgRollback", ring_cap, checkpoint_lag).unwrap();
    trace.push(("ReorgRollback", after_rb2.clone()));
    cur = after_rb2;

    assert!(matches!(
        db.rollback(1),
        Err(DbError::Ring(RingError::BeyondRollbackFloor { .. }))
    ));

    // 10. ISOLATED single-key M58 `DeltaLeafOverlay` hit & zero-fallback witness + 100%
    //     same-generation account/storage/deletion equivalence against independent no-`.lidx` DB!
    let auth_store = Arc::new(raw_store.crash_drop_all_unsynced());
    let auth_db = Database::open(auth_store, make_cfg(false)).unwrap();
    assert_eq!(auth_db.durable_head(), db.durable_head());
    let auth_snap = auth_db.begin_read(At::Head).unwrap();
    assert!(auth_snap.published_lidx().is_none());

    let m58_snap = db.begin_read(At::Head).unwrap();
    let pld = m58_snap.published_lidx().expect("M58 published lidx attached");
    assert!(pld.delta_span_count() >= 1 && !pld.retired.is_empty());

    // Find a specific account whose key resolves strictly through M58 `DeltaLeafOverlay` (retired
    // in Base `.lidx`, live in `pld.delta`) and verify EXACT `+1 hit / +0 fallback` on THAT key!
    let mut isolated_delta_hit_verified = false;
    for &a in &accts[0..8] {
        let key = DbKey::flat_account(a);
        if let Some(delta_ref) = pld.delta.as_deref().and_then(|d| d.lookup_key(&key)) {
            assert!(
                delta_ref.birth_generation <= pld.bound_disk_gen()
                    && delta_ref.birth_generation > pld.dir.snapshot_gen(),
                "M58 delta leaf must satisfy snapshot_gen < birth_gen <= bound_disk_gen"
            );
            assert_eq!(pld.lookup_live_key(&key), Some(delta_ref));
            let s_before = pld.stats();
            let got = m58_snap.account(a).unwrap();
            let s_after = pld.stats();
            assert_eq!(got, auth_snap.account(a).unwrap());
            assert_eq!(
                s_after.hits,
                s_before.hits + 1,
                "isolated M58 delta key lookup MUST increment hits by exactly 1!"
            );
            assert_eq!(
                s_after.fallbacks, s_before.fallbacks,
                "isolated M58 delta key lookup MUST NOT fall back!"
            );
            isolated_delta_hit_verified = true;
            break;
        }
    }
    assert!(
        isolated_delta_hit_verified,
        "expected at least one isolated account served strictly via M58 DeltaLeafOverlay!"
    );

    // Exhaustive same-generation equivalence across ALL 128 accounts (live, mutated, deleted) & 16 slots!
    for (i, &a) in accts.iter().enumerate() {
        assert_eq!(
            m58_snap.account(a).unwrap(),
            auth_snap.account(a).unwrap(),
            "M58 account lookup diverged from same-gen no-.lidx authoritative DB at acct[{i}]!"
        );
        if i < 16 {
            let m58_slot = m58_snap.storage(a, slot0).unwrap();
            assert_eq!(
                m58_slot,
                auth_snap.storage(a, slot0).unwrap(),
                "M58 storage lookup diverged from same-gen no-.lidx authoritative DB at acct[{i}]!"
            );
            assert_eq!(m58_slot, oracle_slots.get(&a).copied());
        }
    }
    assert_eq!(pinned_b2.account(accts[0]).unwrap().unwrap().balance, b2_a0_bal);
    drop(m58_snap);
    drop(auth_snap);
    auth_db.shutdown().unwrap();

    // 10b. LIVE attached-to-attached `RebuildLidx` refresh (`lidx_attached=true, snap_gen=2 < disk_gen=3`)
    //      while `pinned_b2` is STILL active! Resets `snap_gen=3, retired=0, delta=0` atomically
    //      without disturbing `pinned_b2`'s pre-delta MVCC snapshot!
    assert!(cur.lidx_attached && cur.lidx_snap_gen < cur.disk_gen);
    db.build_leaf_directory().unwrap();
    let refreshed = project_real_db_state(&db);
    assert!(
        refreshed.lidx_attached
            && refreshed.lidx_snap_gen == refreshed.disk_gen
            && refreshed.retired_leaves == 0
            && refreshed.delta_spans == 0
    );
    check_next_step(&cur, &refreshed, "RebuildLidx", ring_cap, checkpoint_lag).unwrap();
    trace.push(("RebuildLidx", refreshed.clone()));
    assert_eq!(pinned_b2.account(accts[0]).unwrap().unwrap().balance, b2_a0_bal);
    cur = refreshed;

    // 11. `ReaderEnd`: release `pinned_b2`!
    drop(pinned_b2);
    let nxt = project_real_db_state(&db);
    assert_eq!(nxt.active_readers, 0);
    check_next_step(&cur, &nxt, "ReaderEnd", ring_cap, checkpoint_lag).unwrap();
    trace.push(("ReaderEnd", nxt.clone()));
    actions_covered.insert("ReaderEnd");
    cur = nxt;

    // Regression: holding an internal streaming commit session (`begin_v2_block_session`, which
    // clones snapshots into session shards & prefetch actors) MUST NOT inflate external reader count!
    {
        let sess = db
            .begin_v2_block_session(r3_b.visible.block, 4, keccak256(b"m58-internal-session-probe"))
            .unwrap();
        assert_eq!(
            db.soundness_runtime_counters().1,
            0,
            "internal streaming commit session MUST NOT inflate soundness external reader count!"
        );
        drop(sess);
    }
    // Regression: internal adapter `EthrexStateStore::apply_account_updates` (uses crate-private
    // `begin_read_inner(..., false)`) MUST NOT inflate external reader count either!
    {
        let v1_store = Arc::new(FaultInjectingMemoryStore::new());
        let v1_db = Arc::new(
            Database::create(v1_store, make_cfg(false), genesis, None).unwrap(),
        );
        let adapter = EthrexStateStore::new(Arc::clone(&v1_db));
        let b1 = BlockId {
            number: 1,
            hash: keccak256(b"adapter-internal-read-blk1"),
            state_root: EMPTY_TRIE_HASH,
        };
        assert_eq!(v1_db.soundness_runtime_counters().1, 0);
        adapter.apply_account_updates(genesis, b1, &[], None).unwrap();
        assert_eq!(
            v1_db.soundness_runtime_counters().1,
            0,
            "adapter apply_account_updates MUST NOT leak or inflate external reader count!"
        );
        adapter.shutdown().unwrap();
    }

    // 12. `CompactDetachLidx`: online compaction MUST merge/reclaim & publish fresh physical_root!
    let compact = db.compact_underfilled_pages(95, 128).unwrap();
    assert!(compact.pages_merged > 0 || compact.tail_pages_reclaimed > 0);
    let nxt = project_real_db_state(&db);
    check_next_step(&cur, &nxt, "CompactDetachLidx", ring_cap, checkpoint_lag).unwrap();
    trace.push(("CompactDetachLidx", nxt.clone()));
    actions_covered.insert("CompactDetachLidx");
    cur = nxt;

    // 13. Commit volatile uncheckpointed #4_volatile -> REAL unsynced `PowerCut` -> `Recover`!
    let mut volatile_st = oracle_accts[&accts[0]];
    volatile_st.balance = U256::from_u64(777_777);
    let _r4_volatile = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: r3_b.visible.block,
            block_number: 4,
            block_hash: keccak256(b"m58-trace-blk-4-volatile"),
            accounts: vec![(accts[0], Some(volatile_st))],
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();
    let nxt = project_real_db_state(&db);
    check_next_step(&cur, &nxt, "CommitBlock", ring_cap, checkpoint_lag).unwrap();
    trace.push(("CommitBlock", nxt.clone()));
    assert_eq!(nxt.ring_chain.len(), 1);
    cur = nxt;

    // REAL sudden power loss dropping volatile overlay #4_volatile!
    // Project crashed state DIRECTLY from stable media RootPage slots 0 & 1 (ZERO `..cur.clone()`!)
    let crashed_store = Arc::new(raw_store.crash_drop_all_unsynced());
    let crashed_proj = project_crashed_media_state(crashed_store.as_ref());
    check_next_step(&cur, &crashed_proj, "PowerCut", ring_cap, checkpoint_lag).unwrap();
    trace.push(("PowerCut", crashed_proj.clone()));
    actions_covered.insert("PowerCut");
    cur = crashed_proj;

    // `Recover`: reopen crashed store -> volatile overlay #4_volatile is gone, durable #3_B is intact!
    let recovered_db = Database::open(crashed_store, make_cfg(false)).unwrap();
    let rec_proj = project_real_db_state(&recovered_db);
    check_next_step(&cur, &rec_proj, "Recover", ring_cap, checkpoint_lag).unwrap();
    trace.push(("Recover", rec_proj.clone()));
    live_trace::export(&trace);
    actions_covered.insert("Recover");

    assert_eq!(
        recovered_db.verify_inline_merkle_v2().unwrap(),
        r3_b.visible.block.state_root
    );
    recovered_db.audit_allocator().unwrap();
    recovered_db.shutdown().unwrap();

    db.set_soundness_pre_ckpt_capture_hook(None);
    db.set_soundness_post_precompute_lidx_hook(None);
    db.shutdown().unwrap();

    blocking_store.assert_no_timeout();
    pre_capture_gate.assert_no_timeout();
    post_precompute_gate.assert_no_timeout();

    let expected_all: BTreeSet<&'static str> = [
        "ReaderBegin",
        "ReaderEnd",
        "CommitBlock",
        "ReorgRollback",
        "ExplicitSeal",
        "AsyncCkptStart",
        "AsyncCkptComplete",
        "RebuildLidx",
        "DetachLidx",
        "CompactDetachLidx",
        "PowerCut",
        "Recover",
    ]
    .into_iter()
    .collect();
    assert_eq!(actions_covered, expected_all);
}

#[test]
fn m58_delta_leaf_overlay_saturation_still_prunes_retired_pages() {
    let k1 = DbKey::flat_account(AccountHash(keccak256(b"sat-k1")));
    let k2 = DbKey::flat_account(AccountHash(keccak256(b"sat-k2")));
    let k3 = DbKey::flat_account(AccountHash(keccak256(b"sat-k3")));

    let s1 = DeltaLeafSpan {
        first_key: k1,
        last_key: k1,
        page_ref: PageRef::new(10, 1),
    };
    let s2 = DeltaLeafSpan {
        first_key: k2,
        last_key: k2,
        page_ref: PageRef::new(20, 2),
    };
    let s3 = DeltaLeafSpan {
        first_key: k3,
        last_key: k3,
        page_ref: PageRef::new(30, 3),
    };

    let d1 = DeltaLeafOverlay::advance(None, &[], &[s1], 1)
        .unwrap()
        .unwrap();
    assert_eq!(d1.len(), 1);
    assert_eq!(d1.lookup_key(&k1), Some(s1.page_ref));

    assert!(DeltaLeafOverlay::advance(Some(&d1), &[], &[s2], 1).is_none());
    assert_eq!(d1.lookup_key(&k2), None);

    let d2 = DeltaLeafOverlay::advance(Some(&d1), &[10], &[s2, s3], 1)
        .unwrap()
        .unwrap();
    assert_eq!(d2.len(), 1);
    assert_eq!(d2.lookup_key(&k1), None, "retired span MUST be pruned!");
    assert_eq!(d2.lookup_key(&k2), Some(s2.page_ref));
    assert_eq!(d2.lookup_key(&k3), None, "overflow span MUST fall back!");
}

/// Audit #26 P2-3: Real disk-backed (`PosixFileStore`) recovery witness covering BOTH:
/// 1. Reopening with a **matching** persisted `<db_path>.lidx` sidecar (`Database::open` auto-loads
///    `.lidx` -> validates via exact 2-step TLA+ refinement `Recover` + `RebuildLidx`!), AND
/// 2. Reopening with a **stale** persisted `<db_path>.lidx` sidecar after another checkpoint advances
///    `disk_gen` (`Database::open` fails closed and opens detached -> validates via `Recover`!).
#[test]
fn m58_disk_backed_recovery_matching_and_stale_lidx_sidecar() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("m58_sidecar_recovery.db");
    let lidx_path = default_lidx_path(&db_path);
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"m58-sidecar-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let make_cfg = || {
        Config::default()
            .auto_checkpoint(false)
            .async_checkpoint(false)
            .checkpoint_lag(2)
    };
    let a1 = AccountHash(keccak256(b"m58-sidecar-acct-1"));
    let a2 = AccountHash(keccak256(b"m58-sidecar-acct-2"));

    // 1. Create DB, commit & checkpoint block 1, build & persist matching `.lidx` sidecar.
    let (pre_crash_matching, b1) = {
        let store = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let db = Database::create_v6(store, make_cfg(), genesis).unwrap();
        let b1 = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: genesis,
                block_number: 1,
                block_hash: keccak256(b"m58-sidecar-b1"),
                accounts: vec![(
                    a1,
                    Some(AccountState {
                        nonce: 7,
                        ..Default::default()
                    }),
                )],
                storage: vec![],
                wiped_storages: vec![],
            })
            .unwrap()
            .visible
            .block;
        db.checkpoint_through(b1.hash).unwrap();
        db.build_leaf_directory().unwrap();
        assert!(
            db.save_leaf_directory(&lidx_path).unwrap(),
            "save_leaf_directory must persist matching .lidx sidecar"
        );
        assert!(lidx_path.is_file());
        (project_real_db_state(&db), b1)
    };

    // Crash & reopen with matching persisted `.lidx` sidecar:
    let crashed_matching = {
        let store = PosixFileStore::open(&db_path).unwrap();
        project_crashed_media_state(&store)
    };
    check_next_step(&pre_crash_matching, &crashed_matching, "PowerCut", 8, 2).unwrap();

    let (pre_crash_stale, b2) = {
        let store = Arc::new(PosixFileStore::open(&db_path).unwrap());
        let db = Database::open(store, make_cfg()).unwrap();
        let recovered = project_real_db_state(&db);
        assert!(
            recovered.lidx_attached,
            "Database::open MUST auto-load matching persisted <db_path>.lidx sidecar!"
        );
        assert_eq!(recovered.lidx_snap_gen, recovered.disk_gen);
        check_recover_with_optional_lidx_sidecar(&crashed_matching, &recovered, 8, 2).unwrap();
        assert_eq!(db.begin_read(At::Head).unwrap().account(a1).unwrap().unwrap().nonce, 7);

        // 2. Advance durable disk_gen WITHOUT re-saving `.lidx`, leaving `<db_path>.lidx` STALE!
        let b2 = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: b1,
                block_number: 2,
                block_hash: keccak256(b"m58-sidecar-b2"),
                accounts: vec![(
                    a2,
                    Some(AccountState {
                        nonce: 9,
                        ..Default::default()
                    }),
                )],
                storage: vec![],
                wiped_storages: vec![],
            })
            .unwrap()
            .visible
            .block;
        db.checkpoint_through(b2.hash).unwrap();
        (project_real_db_state(&db), b2)
    };

    // Crash & reopen with STALE persisted `.lidx` sidecar -> MUST fail closed (detached)!
    let crashed_stale = {
        let store = PosixFileStore::open(&db_path).unwrap();
        project_crashed_media_state(&store)
    };
    check_next_step(&pre_crash_stale, &crashed_stale, "PowerCut", 8, 2).unwrap();
    {
        let store = Arc::new(PosixFileStore::open(&db_path).unwrap());
        let db = Database::open(store, make_cfg()).unwrap();
        let recovered_stale = project_real_db_state(&db);
        assert!(
            !recovered_stale.lidx_attached,
            "Database::open MUST reject stale persisted <db_path>.lidx sidecar and open detached!"
        );
        assert_eq!(recovered_stale.durable, b2);
        check_recover_with_optional_lidx_sidecar(&crashed_stale, &recovered_stale, 8, 2).unwrap();
        assert_eq!(db.begin_read(At::Head).unwrap().account(a1).unwrap().unwrap().nonce, 7);
        assert_eq!(db.begin_read(At::Head).unwrap().account(a2).unwrap().unwrap().nonce, 9);
    }
}
