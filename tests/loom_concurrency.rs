//! Concurrency permutation & weak-memory-ordering (`Acquire`/`Release`/`AcqRel`/`Relaxed`) proofs
//! via [`loom::model`] targeting the core lock-free / concurrent protocols in `ethrexdb`.
//!
//! Each S9 test documents whether it runs **unbounded** (`preemption_bound = None`) or with a
//! default preemption bound (`Some(k)`) for fast CI, and ALWAYS honors an explicit
//! `LOOM_MAX_PREEMPTIONS` environment variable override without clobbering it.
//!
//! 1. `HotRowCache` even/odd `gen_state` seqlock (`src/row_cache.rs`).
//! 2. `ReorgRing` `Published` snapshot + `seal_through` + concurrent `rollback` +
//!    `rebase_after_checkpoint` (`src/ring.rs`).
//! 3. `V2BlockCommitSession` `AtomicU64` superseding, M8 cancel/drain & 2-slot anchor rotation,
//!    and M17 lock-free `running` + parallel D=1 countdown (`src/db.rs`).
//! 4. **S9 — Warm-streak two-reset invalidation (`src/db.rs`)**: models both `reset_warm_streak()`
//!    calls in `clear_cache()`, pre-clear & mid-clear sample commits, and guard invalidation.
//! 5. **S9 — `save_hot_page_hints_cancellable` epoch invalidation & shutdown barrier (`src/db.rs`)**:
//!    models entry + post-publication `hot_pages_epoch` increments, external cancel, publication
//!    failure vs post-rename fsync failure, shutdown barrier, and positive witnesses.
//! 6. **S9 — `S3FifoPageCache` upper-pin snapshot refresh vs `clear()`, lock-free
//!    `bump_freq_saturating`, and shard pinned/warmed/ghost admission invariants (`src/cache.rs`)**.
//! 7. **S9 — `OverlayTipIndex` background refresh vs separate rollback/append, precomputed rebase,
//!    competing refresh workers, and shutdown (`src/db.rs`, `src/ring.rs`)**.
//! 8. **S9 — `ReadSnapshot` `Arc`/`Weak<DiskVersion>` pinning + `EpochAllocator` quarantine with
//!    exact double-buffered root-slot parity `[None, Some(1)]` (`src/db.rs`, `src/alloc.rs`)**.
//! 9. **S9 — `open_read_only` shared-lock (`LOCK_SH`) / exclusive-writer (`LOCK_EX`) + `StoreLease`
//!    handoff across `ReadSnapshot` lifetimes (`src/db.rs`, `src/io/posix.rs`)**.
//! 10. **S9 — `PreparedProofsV2` lazily encoded branch nodes (`OnceLock`) and snapshot pin across a
//!     checkpoint that rebases the ring and recycles pages (`src/db/proofs.rs`,
//!     `src/merkle_v2.rs`)**.
//! 11. **S9 — `CodeSlab::bulk_load` publication after sync and in all index shards at once, with a
//!     concurrent reader, a source that reads the slab and a competing `put`
//!     (`src/code_slab.rs`)**.

use loom::sync::atomic::{AtomicU64, Ordering};
use loom::sync::{Arc, Mutex};
use loom::thread;

fn run_seqlock_model(reader_disk_gen: u64) {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(move || {
        // Mirrors `HotRowCache`: `gen_state = 2 * disk_gen` (even = quiescent, odd = transitioning).
        let gen_state = Arc::new(AtomicU64::new(0)); // disk_gen = 0
        let shard = Arc::new(Mutex::new(Some((0u64, 100u64))));

        // Thread 1: Checkpoint writer advancing disk_gen 0 -> 1 (invalidating key & writing through gen=1 val=200).
        let gs_w = gen_state.clone();
        let sh_w = shard.clone();
        let writer = thread::spawn(move || {
            gs_w.store(1, Ordering::Release);
            {
                let mut g = sh_w.lock().unwrap();
                *g = Some((1, 200)); // atomic invalidate + write-through while odd
            }
            gs_w.store(2, Ordering::Release);
        });

        // Thread 2: Stale gen=0 inserter racing with `advance_generation`!
        let gs_i = gen_state.clone();
        let sh_i = shard.clone();
        let inserter = thread::spawn(move || {
            if gs_i.load(Ordering::Acquire) != 0 {
                return;
            }
            let mut g = sh_i.lock().unwrap();
            if gs_i.load(Ordering::Acquire) != 0 {
                return;
            }
            *g = Some((0, 100));
        });

        // Thread 3: Reader checking `reader_disk_gen` under seqlock protocol!
        let gs_r = gen_state.clone();
        let sh_r = shard.clone();
        let reader = thread::spawn(move || {
            let expected = reader_disk_gen * 2;
            if gs_r.load(Ordering::Acquire) != expected {
                return;
            }
            let val = {
                let g = sh_r.lock().unwrap();
                *g
            };
            if gs_r.load(Ordering::Acquire) != expected {
                return;
            }
            if let Some((tag, v)) = val {
                assert_eq!(
                    tag, reader_disk_gen,
                    "seqlock violation: reader at disk_gen={reader_disk_gen} observed row from gen={tag} (val={v})"
                );
            }
        });

        writer.join().unwrap();
        inserter.join().unwrap();
        reader.join().unwrap();

        // After quiescence at gen=1, shard MUST NOT contain stale gen=0 data!
        assert_eq!(gen_state.load(Ordering::Acquire), 2);
        let final_val = *shard.lock().unwrap();
        assert_eq!(final_val, Some((1, 200)));
    });
}

#[test]
fn loom_hot_row_cache_seqlock_gen0_reader_vs_checkpoint_and_stale_inserter() {
    run_seqlock_model(0);
}

#[test]
fn loom_hot_row_cache_seqlock_gen1_reader_vs_checkpoint_and_stale_inserter() {
    run_seqlock_model(1);
}

#[derive(Clone, Copy, Debug)]
struct PublishedState {
    disk_gen: u64,
    tip: usize,
    rollback_floor: usize,
    /// Logical block number at each slot index (`0..tip`), where `disk_block` is the durable tip.
    disk_block: u64,
}

#[test]
fn loom_reorg_ring_seal_concurrent_rollback_and_rebase_preserve_invariants() {
    loom::model(|| {
        // Start with 2 uncommitted overlays above genesis (block #1, block #2).
        let published = Arc::new(Mutex::new(PublishedState {
            disk_gen: 0,
            tip: 2,
            rollback_floor: 0,
            disk_block: 0,
        }));
        let pub_lock = Arc::new(Mutex::new(()));

        // Seal block #1 (index 0 -> seal_len = 1) before launching concurrent rollback & rebase.
        {
            let _pg = pub_lock.lock().unwrap();
            let mut p = published.lock().unwrap();
            p.rollback_floor = 1;
        }

        // Thread 1: Concurrent rollback(1) trying to pop block #2 while checkpoint for block #1 runs.
        let p_rb = published.clone();
        let l_rb = pub_lock.clone();
        let rb_thread = thread::spawn(move || {
            let _pg = l_rb.lock().unwrap();
            let mut p = p_rb.lock().unwrap();
            let available = p.tip.saturating_sub(p.rollback_floor);
            if 1 <= available {
                p.tip -= 1;
            }
        });

        // Thread 2: Background CheckpointActor finishing I/O for sealed_count = 1 and rebasing.
        let p_ck = published.clone();
        let l_ck = pub_lock.clone();
        let ck_thread = thread::spawn(move || {
            let _pg = l_ck.lock().unwrap();
            let mut p = p_ck.lock().unwrap();
            let sealed_count = 1usize;
            assert!(sealed_count <= p.rollback_floor);
            assert!(sealed_count <= p.tip);
            p.disk_gen += 1;
            p.disk_block += sealed_count as u64;
            p.tip -= sealed_count;
            p.rollback_floor -= sealed_count;
        });

        // Thread 3: Concurrent lock-free snapshot reader verifying atomic invariants at every instant!
        let p_rd = published.clone();
        let rd_thread = thread::spawn(move || {
            let snap = *p_rd.lock().unwrap();
            assert!(
                snap.rollback_floor <= snap.tip,
                "torn snapshot: rollback_floor {} > tip {}",
                snap.rollback_floor,
                snap.tip
            );
            let head_block = snap.disk_block + snap.tip as u64;
            assert!(
                head_block == 1 || head_block == 2,
                "invalid head_block {head_block} from snap {snap:?}"
            );
        });

        rb_thread.join().unwrap();
        ck_thread.join().unwrap();
        rd_thread.join().unwrap();

        // Regardless of whether rollback ran before or after rebase, block #2 was rolled back and
        // block #1 was checkpointed durably -> final state MUST be disk_gen=1, disk_block=1, tip=0!
        let final_st = *published.lock().unwrap();
        assert_eq!(final_st.disk_gen, 1);
        assert_eq!(final_st.disk_block, 1);
        assert_eq!(final_st.tip, 0);
        assert_eq!(final_st.rollback_floor, 0);
    });
}

#[test]
fn loom_v2_session_atomic_superseding_never_overwrites_newer_result() {
    loom::model(|| {
        // Mirrors `V2BlockCommitSession` per-account `AtomicU64` sequence superseding:
        // Actor assigns seq=1 to job 1, then seq=2 to job 2 for the same hot contract.
        let latest_seq = Arc::new(AtomicU64::new(1));
        let result_slot: Arc<Mutex<Option<(u64, u64)>>> = Arc::new(Mutex::new(None));

        // Worker 1 (stale seq=1, value=111) races against Producer advancing seq -> 2 + Worker 2 (seq=2, value=222).
        let seq1 = latest_seq.clone();
        let res1 = result_slot.clone();
        let w1 = thread::spawn(move || {
            if seq1.load(Ordering::Acquire) != 1 {
                return;
            }
            // Simulate hashing work, then lock result map and re-check `latest_seq` before inserting!
            let mut guard = res1.lock().unwrap();
            if seq1.load(Ordering::Acquire) == 1 {
                *guard = Some((1, 111));
            }
        });

        // Producer supersedes seq=1 with seq=2 and dispatches Worker 2.
        latest_seq.store(2, Ordering::Release);
        let seq2 = latest_seq.clone();
        let res2 = result_slot.clone();
        let w2 = thread::spawn(move || {
            if seq2.load(Ordering::Acquire) != 2 {
                return;
            }
            let mut guard = res2.lock().unwrap();
            if seq2.load(Ordering::Acquire) == 2 {
                *guard = Some((2, 222));
            }
        });

        w1.join().unwrap();
        w2.join().unwrap();

        // Worker 2 MUST win in every possible interleaving — Worker 1 can NEVER overwrite seq=2!
        let final_res = *result_slot.lock().unwrap();
        assert_eq!(final_res, Some((2, 222)));
    });
}

#[test]
fn loom_m8_session_instant_cancel_and_running_drain_never_deadlocks_or_tears() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        use loom::sync::atomic::AtomicBool;
        use loom::sync::Condvar;

        // Mirrors Milestone 8's `V2BlockCommitSession::finish()` cancellation + `running` drain:
        // - Worker checks `cancelled` before locking `wr`, re-checks under `wr` before incrementing
        //   `running`, performs work, publishes result, decrements `running` and notifies `cvar`.
        // - `finish()` sets `cancelled = true` and waits on `cvar` until `running == 0`, then takes
        //   results. Must NEVER deadlock (missed wakeup) and NEVER observe half-published state!
        let cancelled = Arc::new(AtomicBool::new(false));
        let wr = Arc::new(Mutex::new((0usize /* running */, None::<u64> /* published */)));
        let cvar = Arc::new(Condvar::new());

        let c_w = cancelled.clone();
        let wr_w = wr.clone();
        let cv_w = cvar.clone();
        let worker = thread::spawn(move || {
            if c_w.load(Ordering::Acquire) {
                return;
            }
            {
                let mut g = wr_w.lock().unwrap();
                if c_w.load(Ordering::Acquire) {
                    return;
                }
                g.0 += 1;
            }
            // Simulate hashing work off the lock, then publish atomically while decrementing running.
            let computed = 42u64;
            let mut g = wr_w.lock().unwrap();
            g.1 = Some(computed);
            g.0 -= 1;
            if g.0 == 0 {
                cv_w.notify_all();
            }
        });

        // Main thread enters `finish()`:
        cancelled.store(true, Ordering::Release);
        let taken = {
            let mut g = wr.lock().unwrap();
            while g.0 > 0 {
                g = cvar.wait(g).unwrap();
            }
            g.1.take()
        };

        worker.join().unwrap();
        // Either worker aborted cleanly before running (`None`) OR finished completely (`Some(42)`).
        assert!(taken.is_none() || taken == Some(42));
        // After join, running MUST be 0!
        assert_eq!(wr.lock().unwrap().0, 0);
    });
}

#[test]
fn loom_m8_two_slot_anchor_cache_rotation_never_clobbers_newer_generation() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        // Mirrors Milestone 8's 2-slot `(cur, prev)` `V2StateAnchorCache` & `PrefixJumpTable`:
        // - Initially slot 0 holds gen=1 (`base_disk`).
        // - CheckpointActor transitions `base_disk (1) -> new_disk (2)` by shifting `(Some(2), Some(1))`.
        // - Concurrently, an in-flight session holding `base_disk (1)` probes BOTH slots, and a
        //   newly opened session holding `new_disk (2)` probes BOTH slots!
        // Proves: (a) `base_disk (1)` ALWAYS hits O(1) without reloading, (b) `new_disk (2)` ALWAYS
        // hits O(1) after publication, and (c) slot 0 NEVER regresses from gen=2 back to gen=1!
        let slots: Arc<Mutex<(Option<u64>, Option<u64>)>> = Arc::new(Mutex::new((Some(1), None)));

        let s_ckpt = slots.clone();
        let ckpt = thread::spawn(move || {
            let mut g = s_ckpt.lock().unwrap();
            let prev = g.0.take();
            *g = (Some(2), prev);
        });

        let s_old = slots.clone();
        let old_reader = thread::spawn(move || {
            let g = s_old.lock().unwrap();
            let hit = g.0 == Some(1) || g.1 == Some(1);
            assert!(
                hit,
                "in-flight base_disk (gen=1) missed 2-slot cache during checkpoint flip: {g:?}"
            );
        });

        let s_new = slots.clone();
        let new_reader = thread::spawn(move || {
            let g = s_new.lock().unwrap();
            // Either checkpoint hasn't published yet (`(Some(1), None)`) or both 2 & 1 are live!
            assert!(
                *g == (Some(1), None) || *g == (Some(2), Some(1)),
                "unexpected 2-slot state: {g:?}"
            );
        });

        ckpt.join().unwrap();
        old_reader.join().unwrap();
        new_reader.join().unwrap();

        assert_eq!(*slots.lock().unwrap(), (Some(2), Some(1)));
    });
}

/// Milestone 17 Loom proof: lock-free `AtomicUsize running` + `ParallelSplitContractState`
/// (`remaining` countdown + immediate per-nibble publishing) + `finish_spec_running` +
/// `SessionFinish` cancel/drain can NEVER deadlock, lose a wakeup, or publish a partial
/// combined root!
#[test]
fn loom_m17_lockfree_running_and_parallel_d1_countdown_never_deadlocks_or_loses_wakeup() {
    use loom::sync::Condvar;
    use loom::sync::atomic::{AtomicBool, AtomicUsize};

    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let cancelled = Arc::new(AtomicBool::new(false));
        let running = Arc::new(AtomicUsize::new(2)); // 2 parallel D=1 nibble workers
        let remaining = Arc::new(AtomicUsize::new(2));
        let failed = Arc::new(AtomicBool::new(false));
        // `(nibble0_published, nibble1_published, combined_root_published)`
        let results = Arc::new(Mutex::new((false, false, false)));
        let cvar = Arc::new(Condvar::new());

        let finish_one = |run: &AtomicUsize,
                          res: &Mutex<(bool, bool, bool)>,
                          cv: &Condvar| {
            if run.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _g = res.lock().unwrap();
                cv.notify_all();
            }
        };

        let spawn_nibble = |nib: usize| {
            let c = cancelled.clone();
            let run = running.clone();
            let rem = remaining.clone();
            let fail = failed.clone();
            let res = results.clone();
            let cv = cvar.clone();
            thread::spawn(move || {
                if !c.load(Ordering::Acquire) {
                    {
                        let mut g = res.lock().unwrap();
                        if nib == 0 {
                            g.0 = true;
                        } else {
                            g.1 = true;
                        }
                    }
                    if rem.fetch_sub(1, Ordering::AcqRel) == 1 && !fail.load(Ordering::Acquire) {
                        let mut g = res.lock().unwrap();
                        assert!(g.0 && g.1, "combined root must observe both nibbles!");
                        g.2 = true;
                    }
                } else {
                    fail.store(true, Ordering::Release);
                    let _ = rem.fetch_sub(1, Ordering::AcqRel);
                }
                finish_one(&run, &res, &cv);
            })
        };

        let w0 = spawn_nibble(0);
        let w1 = spawn_nibble(1);

        let c_fin = cancelled.clone();
        let run_fin = running.clone();
        let res_fin = results.clone();
        let cv_fin = cvar.clone();
        let finisher = thread::spawn(move || {
            c_fin.store(true, Ordering::Release);
            let mut g = res_fin.lock().unwrap();
            while run_fin.load(Ordering::Acquire) > 0 {
                g = cv_fin.wait(g).unwrap();
            }
            // Invariant: if combined root was published, BOTH individual nibbles MUST be present!
            if g.2 {
                assert!(g.0 && g.1);
            }
        });

        w0.join().unwrap();
        w1.join().unwrap();
        finisher.join().unwrap();
        assert_eq!(running.load(Ordering::Acquire), 0);
        assert_eq!(remaining.load(Ordering::Acquire), 0);
    });
}

// ============================================================================
// Milestone S9 — Loom Concurrency Proofs for v6 High-Concurrency Primitives
// ============================================================================

/// Build a [`loom::model::Builder`] that NEVER overrides an explicit `LOOM_MAX_PREEMPTIONS`
/// environment variable. When `LOOM_MAX_PREEMPTIONS` is unset, applies `default_bound` (`None`
/// for unbounded DPOR exploration, or `Some(k)` for multi-thread models bounded for CI speed).
fn s9_loom_builder(default_bound: Option<usize>) -> loom::model::Builder {
    let mut builder = loom::model::Builder::new();
    if std::env::var_os("LOOM_MAX_PREEMPTIONS").is_none() {
        builder.preemption_bound = default_bound;
    }
    builder
}

/// Cross-schedule positive-witness counter (non-Loom `std::sync::Arc<AtomicUsize>`) used to
/// assert that critical branches (install, guard rejection, reclamation, contention) are actually
/// reached across explored interleavings rather than passing vacuously.
#[derive(Clone, Default)]
struct Witness(std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl Witness {
    fn new() -> Self {
        Self(std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)))
    }
    fn inc(&self) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    fn get(&self) -> usize {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Helper matching `DbInner::reset_warm_streak` (`src/db.rs`).
fn model_reset_warm_streak(state: &AtomicU64) {
    let mut cur = state.load(Ordering::Acquire);
    loop {
        let next_epoch = (cur >> 16).wrapping_add(1);
        let next = next_epoch << 16;
        match state.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

/// Helper matching `DbInner::record_warm_streak_sample` (`src/db.rs`). Returns `true` iff the
/// sample matched `sample_epoch` and was committed.
fn model_record_warm_streak_sample(state: &AtomicU64, sample_epoch: u64, is_warm: bool) -> bool {
    let mut cur = state.load(Ordering::Acquire);
    loop {
        if (cur >> 16) != sample_epoch {
            return false;
        }
        let streak = (cur & 0xffff) as u16;
        let next_streak = if is_warm {
            streak.saturating_add(1)
        } else {
            0
        };
        let next = (sample_epoch << 16) | (next_streak as u64);
        match state.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
}

/// Helper matching `is_warm_pref_skip_active` (`src/db.rs`).
fn model_is_warm_pref_skip_active(state: &AtomicU64, expected_epoch: u64) -> bool {
    (state.load(Ordering::Acquire) >> 16) == expected_epoch
}

/// S9 Proof 1 (`src/db.rs` — `Database::clear_cache` two-reset `warm_streak_state` invalidation):
///
/// Default CI bound: `preemption_bound = Some(2)` (override via `LOOM_MAX_PREEMPTIONS`).
///
/// Models BOTH `reset_warm_streak()` calls in `clear_cache()` (pre-clear `1 -> 2` and post-clear
/// `2 -> 3`, with no synthetic cache-flag synchronization), racing against:
/// - a pre-clear block commit submitting stale `sample_epoch = 1`,
/// - a concurrent commit dynamically sampling `(ep, _)` via `load_warm_streak()` and submitting
///   `record_warm_streak_sample(ep, true)`, and
/// - a pre-clear session checking `is_warm_pref_skip_active(1)` plus a fresh session checking the
///   `EXEC_WARM_PREF_SKIP_MIN_STREAK` threshold (`>= 2` in this 2-commit model; `8` in production).
///
/// Scope note (zero-hot-path-overhead protocol): proves pre-clear guard `(epoch = 1)` is
/// immediately invalidated by reset #1, stale `epoch = 1` samples can never pollute `epoch >= 2`,
/// and mid-clear `epoch = 2` samples are wiped by reset #2. Already-copied local booleans inside
/// an active call (`src/db.rs`) or an entire threshold burst completing strictly between reset #1
/// and reset #2 remain outside single-atomic invalidation.
#[test]
fn loom_s9_warm_streak_two_reset_clear_cache_and_stale_samples() {
    let pre_clear_rejected = Witness::new();
    let mid_clear_ep2_recorded_then_wiped = Witness::new();
    let mid_clear_ep2_rejected = Witness::new();
    let post_clear_ep3_committed = Witness::new();
    let fresh_session_blocked = Witness::new();

    let builder = s9_loom_builder(Some(2));
    {
        let pre_clear_rejected = pre_clear_rejected.clone();
        let mid_clear_ep2_recorded_then_wiped = mid_clear_ep2_recorded_then_wiped.clone();
        let mid_clear_ep2_rejected = mid_clear_ep2_rejected.clone();
        let post_clear_ep3_committed = post_clear_ep3_committed.clone();
        let fresh_session_blocked = fresh_session_blocked.clone();
        builder.check(move || {
            // Warm steady state: epoch = 1, streak = 8 (>= EXEC_WARM_PREF_SKIP_MIN_STREAK).
            let warm_streak_state = Arc::new(AtomicU64::new((1u64 << 16) | 8u64));

            // Thread 1: `Database::clear_cache()` — resets warm_streak BEFORE and AFTER clearing caches.
            let ws_clr = warm_streak_state.clone();
            let clearer = thread::spawn(move || {
                model_reset_warm_streak(&ws_clr);
                // Pre-clear guard `(epoch = 1)` is guaranteed inactive before cache clearing begins.
                assert!(
                    !model_is_warm_pref_skip_active(&ws_clr, 1),
                    "pre-clear guard remained active after reset #1"
                );
                // Model cache-clear work interleaving with concurrent commits/sessions.
                thread::yield_now();
                model_reset_warm_streak(&ws_clr);
            });

            // Thread 2: Pre-clear block commit holding stale `sample_epoch = 1`.
            let ws_pre = warm_streak_state.clone();
            let pre_rejected = pre_clear_rejected.clone();
            let pre_commit = thread::spawn(move || {
                if !model_record_warm_streak_sample(&ws_pre, 1, true) {
                    pre_rejected.inc();
                }
            });

            // Thread 3: Concurrent commit sampling current `(ep, _)` dynamically + fresh session check.
            let ws_mid = warm_streak_state.clone();
            let fresh_blk = fresh_session_blocked.clone();
            let mid_commit = thread::spawn(move || -> (u64, bool) {
                let s0 = ws_mid.load(Ordering::Acquire);
                let sampled_ep = s0 >> 16;
                let committed = model_record_warm_streak_sample(&ws_mid, sampled_ep, true);
                // Fresh session checking whether it can arm a warm guard (threshold = 2 here; 8 in prod).
                let s1 = ws_mid.load(Ordering::Acquire);
                let cur_ep = s1 >> 16;
                let cur_streak = (s1 & 0xffff) as u32;
                if cur_ep >= 2 {
                    assert!(
                        cur_streak < 2,
                        "a single mid/post-clear sample must never reach warm-skip threshold!"
                    );
                    fresh_blk.inc();
                }
                (sampled_ep, committed)
            });

            clearer.join().unwrap();
            pre_commit.join().unwrap();
            let (sampled_ep, committed) = mid_commit.join().unwrap();

            let final_state = warm_streak_state.load(Ordering::Acquire);
            let final_ep = final_state >> 16;
            let final_streak = (final_state & 0xffff) as u32;
            assert_eq!(
                final_ep, 3,
                "clear_cache must advance epoch twice (1 -> 2 -> 3)"
            );
            // Exact post-quiescence invariant: `final_streak` MUST be `1` IF AND ONLY IF a
            // post-clear epoch-3 sample committed; any pre-clear (ep=1) or mid-clear (ep=2)
            // sample MUST result in `final_streak == 0` (catches any defective reset #2)!
            let expected_streak = u32::from(sampled_ep == 3 && committed);
            assert_eq!(
                final_streak, expected_streak,
                "mid-clear/pre-clear sample survived reset #2 (sampled_ep={sampled_ep}, committed={committed}, final_streak={final_streak})"
            );
            if sampled_ep == 2 && committed {
                mid_clear_ep2_recorded_then_wiped.inc();
            } else if sampled_ep == 2 && !committed {
                mid_clear_ep2_rejected.inc();
            } else if sampled_ep == 3 && committed {
                post_clear_ep3_committed.inc();
            }
            assert!(!model_is_warm_pref_skip_active(&warm_streak_state, 1));
            assert!(!model_is_warm_pref_skip_active(&warm_streak_state, 2));
        });
    }

    assert!(pre_clear_rejected.get() > 0);
    assert!(
        mid_clear_ep2_recorded_then_wiped.get() > 0,
        "positive witness: a committed epoch-2 sample must be erased by reset #2 to final_streak=0"
    );
    assert!(mid_clear_ep2_rejected.get() > 0);
    assert!(post_clear_ep3_committed.get() > 0);
    assert!(fresh_session_blocked.get() > 0);
}

/// S9 Proof 2 (`src/db.rs` — `save_hot_page_hints_inner` entry + post-publication epoch
/// invalidation, external cancel, publication failure vs post-rename fsync failure, and
/// `Database::shutdown()` drain barrier):
///
/// Default CI bound: `preemption_bound = Some(2)` (override via `LOOM_MAX_PREEMPTIONS`).
///
/// Covers three production outcomes for the authoritative save:
/// - `AuthOutcome::Success`: atomic rename succeeds, `hot_pages_epoch` advances under lock.
/// - `AuthOutcome::FsyncErrAfterRename`: atomic rename succeeds and `hot_pages_epoch` STILL
///   advances under lock even though subsequent `fsync` returns an error.
/// - `AuthOutcome::RenameFailed`: atomic rename fails, so no second epoch increment occurs.
///
/// Proves with positive witnesses across all interleavings:
/// 1. No periodic cancellable save that started before authoritative publication completed
///    (`observed_epoch < auth_pub_epoch`) can EVER overwrite the authoritative file.
/// 2. No periodic save can publish after `shutdown()` completes its `hot_pages_save` barrier
///    (`shutdown_drained` recorded INSIDE the barrier critical section).
/// 3. External `cancel` flag stops periodic publication cleanly, while non-overlapping periodic
///    saves CAN still publish (`periodic_published > 0`).
#[test]
fn loom_s9_save_hot_page_hints_epoch_invalidation_and_shutdown() {
    use loom::sync::atomic::AtomicBool;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum AuthOutcome {
        Success,
        FsyncErrAfterRename,
        RenameFailed,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ThirdActor {
        Shutdown,
        ExternalCancelOnly,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum CancelReason {
        ExternalFlag,
        ShutdownClosed,
        EpochChanged,
    }

    let auth_published_ok = Witness::new();
    let auth_published_fsync_err = Witness::new();
    let auth_rename_failed = Witness::new();
    let periodic_published = Witness::new();
    let periodic_cancelled_by_pub_epoch = Witness::new();
    let periodic_cancelled_by_ext_flag_only = Witness::new();
    let periodic_cancelled_by_shutdown = Witness::new();

    for (auth_outcome, third_actor) in [
        (AuthOutcome::Success, ThirdActor::Shutdown),
        (AuthOutcome::FsyncErrAfterRename, ThirdActor::Shutdown),
        (AuthOutcome::RenameFailed, ThirdActor::Shutdown),
        (AuthOutcome::Success, ThirdActor::ExternalCancelOnly),
    ] {
        let auth_published_ok = auth_published_ok.clone();
        let auth_published_fsync_err = auth_published_fsync_err.clone();
        let auth_rename_failed = auth_rename_failed.clone();
        let periodic_published = periodic_published.clone();
        let periodic_cancelled_by_pub_epoch = periodic_cancelled_by_pub_epoch.clone();
        let periodic_cancelled_by_ext_flag_only = periodic_cancelled_by_ext_flag_only.clone();
        let periodic_cancelled_by_shutdown = periodic_cancelled_by_shutdown.clone();
        let builder = s9_loom_builder(Some(2));
        builder.check(move || {
            let hot_pages_epoch = Arc::new(AtomicU64::new(0));
            let tip_index_closed = Arc::new(AtomicBool::new(false));
            let ext_cancel = Arc::new(AtomicBool::new(false));
            let shutdown_drained = Arc::new(AtomicBool::new(false));
            let hot_pages_save = Arc::new(Mutex::new(()));
            // Published hint file state: `Some((kind, epoch))` where kind `1 = periodic`, `2 = auth`.
            let published_file: Arc<Mutex<Option<(u8, u64)>>> = Arc::new(Mutex::new(None));

            // Thread 1: Periodic cancellable hint save (`cancel = Some(&ext_cancel)`).
            let ep_p = hot_pages_epoch.clone();
            let cl_p = tip_index_closed.clone();
            let ec_p = ext_cancel.clone();
            let sd_p = shutdown_drained.clone();
            let lk_p = hot_pages_save.clone();
            let pf_p = published_file.clone();
            let pp_cnt = periodic_published.clone();
            let pc_pub_cnt = periodic_cancelled_by_pub_epoch.clone();
            let pc_ext_cnt = periodic_cancelled_by_ext_flag_only.clone();
            let pc_sd_cnt = periodic_cancelled_by_shutdown.clone();
            let periodic = thread::spawn(move || {
                let observed_epoch = ep_p.load(Ordering::Acquire);
                // Capture the exact cancellation cause ONCE at the decision point (never reload).
                let cancel_reason = || -> Option<CancelReason> {
                    if ec_p.load(Ordering::Acquire) {
                        Some(CancelReason::ExternalFlag)
                    } else if cl_p.load(Ordering::Acquire) {
                        Some(CancelReason::ShutdownClosed)
                    } else if ep_p.load(Ordering::Acquire) != observed_epoch {
                        Some(CancelReason::EpochChanged)
                    } else {
                        None
                    }
                };
                if let Some(reason) = cancel_reason() {
                    match reason {
                        CancelReason::ExternalFlag => pc_ext_cnt.inc(),
                        CancelReason::ShutdownClosed => pc_sd_cnt.inc(),
                        CancelReason::EpochChanged => {}
                    }
                    return;
                }
                // Temp-file preparation strictly outside `hot_pages_save`.
                thread::yield_now();
                let Ok(_guard) = lk_p.try_lock() else {
                    return;
                };
                // Final authoritative check under `hot_pages_save` right before atomic rename!
                if let Some(reason) = cancel_reason() {
                    match reason {
                        CancelReason::EpochChanged if observed_epoch == 1 => pc_pub_cnt.inc(),
                        CancelReason::ExternalFlag => pc_ext_cnt.inc(),
                        CancelReason::ShutdownClosed => pc_sd_cnt.inc(),
                        CancelReason::EpochChanged => {}
                    }
                    return;
                }
                assert!(
                    !sd_p.load(Ordering::Acquire),
                    "periodic hint save published AFTER shutdown() completed its hot_pages_save barrier!"
                );
                let mut f = pf_p.lock().unwrap();
                if let Some((2, auth_pub_epoch)) = *f {
                    assert!(
                        observed_epoch >= auth_pub_epoch,
                        "overlapping periodic save (observed_epoch={observed_epoch}) overwrote authoritative save (auth_pub_epoch={auth_pub_epoch})!"
                    );
                }
                *f = Some((1, observed_epoch));
                pp_cnt.inc();
            });

            // Thread 2: Authoritative non-cancellable graceful hint save (`cancel = None`).
            let ep_a = hot_pages_epoch.clone();
            let lk_a = hot_pages_save.clone();
            let pf_a = published_file.clone();
            let ap_ok = auth_published_ok.clone();
            let ap_fs = auth_published_fsync_err.clone();
            let ap_rf = auth_rename_failed.clone();
            let authoritative = thread::spawn(move || -> Result<(), ()> {
                ep_a.fetch_add(1, Ordering::AcqRel);
                thread::yield_now();
                let _guard = lk_a.lock().unwrap();
                match auth_outcome {
                    AuthOutcome::Success => {
                        let pub_ep = ep_a.fetch_add(1, Ordering::AcqRel) + 1;
                        *pf_a.lock().unwrap() = Some((2, pub_ep));
                        ap_ok.inc();
                        Ok(())
                    }
                    AuthOutcome::FsyncErrAfterRename => {
                        // Mirror `src/db.rs`: atomic rename succeeds and `hot_pages_epoch` STILL
                        // advances under `hot_pages_save` even when subsequent `fsync` returns Err!
                        let pub_ep = ep_a.fetch_add(1, Ordering::AcqRel) + 1;
                        *pf_a.lock().unwrap() = Some((2, pub_ep));
                        ap_fs.inc();
                        Err(())
                    }
                    AuthOutcome::RenameFailed => {
                        // Rename failed before publication: no second epoch increment.
                        ap_rf.inc();
                        Err(())
                    }
                }
            });

            // Thread 3: Either `Database::shutdown()` OR an independent external-cancel actor.
            let cl_s = tip_index_closed.clone();
            let ec_s = ext_cancel.clone();
            let sd_s = shutdown_drained.clone();
            let lk_s = hot_pages_save.clone();
            let actor3 = thread::spawn(move || match third_actor {
                ThirdActor::Shutdown => {
                    cl_s.store(true, Ordering::Release);
                    let _barrier = lk_s.lock().unwrap();
                    sd_s.store(true, Ordering::Release);
                }
                ThirdActor::ExternalCancelOnly => {
                    ec_s.store(true, Ordering::Release);
                }
            });

            periodic.join().unwrap();
            let auth_res = authoritative.join().unwrap();
            actor3.join().unwrap();

            let final_pub = *published_file.lock().unwrap();
            match auth_outcome {
                AuthOutcome::Success => {
                    assert!(auth_res.is_ok());
                    assert!(
                        final_pub == Some((2, 2)) || final_pub == Some((1, 2)),
                        "stale periodic save survived over authoritative save: {final_pub:?}"
                    );
                }
                AuthOutcome::FsyncErrAfterRename => {
                    assert!(auth_res.is_err());
                    assert!(
                        final_pub == Some((2, 2)) || final_pub == Some((1, 2)),
                        "post-rename fsync error failed to protect published authoritative file: {final_pub:?}"
                    );
                }
                AuthOutcome::RenameFailed => {
                    assert!(auth_res.is_err());
                    assert!(
                        final_pub.is_none()
                            || final_pub == Some((1, 0))
                            || final_pub == Some((1, 1)),
                        "unexpected state on rename failure: {final_pub:?}"
                    );
                }
            }
        });
    }

    assert!(auth_published_ok.get() > 0);
    assert!(auth_published_fsync_err.get() > 0);
    assert!(auth_rename_failed.get() > 0);
    assert!(
        periodic_published.get() > 0,
        "non-overlapping periodic save witness must be reachable"
    );
    assert!(
        periodic_cancelled_by_pub_epoch.get() > 0,
        "mid-prep overlapping periodic save caught by under-lock epoch bump must be witnessed"
    );
    assert!(
        periodic_cancelled_by_ext_flag_only.get() > 0,
        "isolated external-cancel witness (without shutdown) must be reachable"
    );
    assert!(
        periodic_cancelled_by_shutdown.get() > 0,
        "shutdown-closed witness must be reachable"
    );
}

/// S9 Proof 3a (`src/cache.rs` — `S3FifoPageCache::refresh_upper_pin_snapshot` vs `clear()`,
/// competing single-flight refresh CAS, concurrent upper-branch `insert()`, and `cache_gen`):
///
/// Default CI bound: `preemption_bound = Some(2)` (override via `LOOM_MAX_PREEMPTIONS`).
///
/// Proves under strict lock order `upper_pin_lock -> shard_lock` with immutable `Arc<Vec<u64>>`
/// snapshot publication:
/// 1. Competing `maybe_refresh_upper_pin_snapshot` callers synchronize via `upper_pin_refreshing`
///    CAS (`cas_skipped > 0`), and `upper_pin_refreshing` always returns to `false`.
/// 2. After `clear()` completes alongside concurrent refreshes and upper-branch insertion:
///    - If `insert(300)` ran strictly BEFORE `clear()`, `clear()` wins and `upper_pin_snapshot`
///      is `None` (zero pre-`clear()` resurrection!).
///    - If `insert(300)` ran strictly AFTER `clear()`, `upper_pin_snapshot` can contain at most
///      post-`clear()` entry `[300]` — NEVER pre-`clear()` entry `100`!
/// 3. `cache_gen` is strictly monotonic (`g2 >= g1`), and readers witness both pre-clear `Some`
///    and post-clear `None` snapshots.
#[test]
fn loom_s9_s3fifo_upper_pin_refresh_vs_clear_and_cache_gen() {
    use loom::sync::RwLock;
    use loom::sync::atomic::AtomicBool;

    let saw_some_snap = Witness::new();
    let saw_none_snap = Witness::new();
    let cas_skipped = Witness::new();

    let builder = s9_loom_builder(Some(2));
    {
        let saw_some_snap = saw_some_snap.clone();
        let saw_none_snap = saw_none_snap.clone();
        let cas_skipped = cas_skipped.clone();
        builder.check(move || {
        let upper_pin_lock = Arc::new(Mutex::new(()));
        let upper_pin_refreshing = Arc::new(AtomicBool::new(false));
        // Immutable snapshot publication abstraction (`Arc<Vec<u64>>` swapped atomically).
        let upper_pin_snapshot: Arc<Mutex<Option<Arc<Vec<u64>>>>> =
            Arc::new(Mutex::new(Some(Arc::new(vec![100]))));
        let next_cache_gen = Arc::new(AtomicU64::new(2));
        let cache_gen = Arc::new(AtomicU64::new(1));
        let shard0 = Arc::new(RwLock::new(vec![100u64]));
        let shard1 = Arc::new(RwLock::new(Vec::<u64>::new()));

        let do_maybe_refresh = |upl: &Mutex<()>,
                                upr: &AtomicBool,
                                ups: &Mutex<Option<Arc<Vec<u64>>>>,
                                s0: &RwLock<Vec<u64>>,
                                s1: &RwLock<Vec<u64>>,
                                skipped: &Witness| {
            if upr
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_err()
            {
                skipped.inc();
                return;
            }
            {
                let _pub_guard = upl.lock().unwrap();
                let mut entries = Vec::new();
                entries.extend_from_slice(&s0.read().unwrap());
                entries.extend_from_slice(&s1.read().unwrap());
                let next_snap = if entries.is_empty() {
                    None
                } else {
                    Some(Arc::new(entries))
                };
                *ups.lock().unwrap() = next_snap;
            }
            upr.store(false, Ordering::Release);
        };

        // Thread 1: Concurrent upper-branch `insert(300)` into shard1 (releases shard lock FIRST,
        // then calls `maybe_refresh_upper_pin_snapshot` respecting `upper_pin_lock -> shard_lock`!).
        let upl_1 = upper_pin_lock.clone();
        let upr_1 = upper_pin_refreshing.clone();
        let ups_1 = upper_pin_snapshot.clone();
        let s0_1 = shard0.clone();
        let s1_1 = shard1.clone();
        let sk_1 = cas_skipped.clone();
        let inserter_refresher = thread::spawn(move || {
            {
                s1_1.write().unwrap().push(300);
            }
            do_maybe_refresh(&upl_1, &upr_1, &ups_1, &s0_1, &s1_1, &sk_1);
        });

        // Thread 2: Second competing `maybe_refresh_upper_pin_snapshot` caller.
        let upl_2 = upper_pin_lock.clone();
        let upr_2 = upper_pin_refreshing.clone();
        let ups_2 = upper_pin_snapshot.clone();
        let s0_2 = shard0.clone();
        let s1_2 = shard1.clone();
        let sk_2 = cas_skipped.clone();
        let refresher2 = thread::spawn(move || {
            do_maybe_refresh(&upl_2, &upr_2, &ups_2, &s0_2, &s1_2, &sk_2);
        });

        // Thread 3: `S3FifoPageCache::clear()` (`upper_pin_lock -> cache_gen Release -> snap=None -> shard.write()`).
        let upl_c = upper_pin_lock.clone();
        let ups_c = upper_pin_snapshot.clone();
        let ncg_c = next_cache_gen.clone();
        let cg_c = cache_gen.clone();
        let s0_c = shard0.clone();
        let s1_c = shard1.clone();
        let clearer = thread::spawn(move || {
            let _pub_guard = upl_c.lock().unwrap();
            let ng = ncg_c.fetch_add(1, Ordering::Relaxed);
            cg_c.store(ng, Ordering::Release);
            *ups_c.lock().unwrap() = None;
            s0_c.write().unwrap().clear();
            s1_c.write().unwrap().clear();
        });

        // Thread 4: Concurrent reader validating `cache_gen` monotonicity and snapshot contents.
        let cg_l = cache_gen.clone();
        let ups_l = upper_pin_snapshot.clone();
        let some_cnt = saw_some_snap.clone();
        let none_cnt = saw_none_snap.clone();
        let reader = thread::spawn(move || {
            let g1 = cg_l.load(Ordering::Acquire);
            let snap = ups_l.lock().unwrap().clone();
            let g2 = cg_l.load(Ordering::Acquire);
            assert!(g2 >= g1, "cache_gen regressed: {g1} -> {g2}");
            match snap {
                Some(entries) => {
                    some_cnt.inc();
                    assert!(
                        *entries == vec![100]
                            || *entries == vec![100, 300]
                            || *entries == vec![300],
                        "unexpected upper_pin_snapshot contents: {entries:?}"
                    );
                }
                None => {
                    none_cnt.inc();
                }
            }
        });

        inserter_refresher.join().unwrap();
        refresher2.join().unwrap();
        clearer.join().unwrap();
        reader.join().unwrap();

        // Pre-clear entry `100` can NEVER survive in shard0 or be resurrected in `upper_pin_snapshot`!
        assert!(shard0.read().unwrap().is_empty());
        assert!(!upper_pin_refreshing.load(Ordering::Acquire));
        assert_eq!(cache_gen.load(Ordering::Acquire), 2);
        let final_snap = upper_pin_snapshot.lock().unwrap().clone();
        if let Some(entries) = final_snap {
            assert!(
                !entries.contains(&100),
                "clear() resurrection bug: pre-clear entry 100 survived in upper_pin_snapshot: {entries:?}"
            );
            assert_eq!(*entries, vec![300]);
            assert_eq!(*shard1.read().unwrap(), vec![300]);
        }
        });
    }

    assert!(saw_some_snap.get() > 0);
    assert!(saw_none_snap.get() > 0);
    assert!(cas_skipped.get() > 0);
}

/// S9 Proof 3b (`src/cache.rs` — `bump_freq_saturating` lock-free `Relaxed` CAS loop):
///
/// Runs BOTH:
/// - **UNBOUNDED** (`preemption_bound = None`) exhaustive exploration for 2 concurrent readers
///   starting from `init in [0, 2]`, AND
/// - 3 concurrent readers with default CI bound `preemption_bound = Some(2)` (override via
///   `LOOM_MAX_PREEMPTIONS`) starting from `init in [0, 2]`.
///
/// Exercises the exact production `compare_exchange_weak(..., Relaxed, Relaxed)` loop on the same
/// slot's `AtomicU8`, proving zero lost updates below `3`, zero overflow past `3`, and monotonic
/// saturation.
#[test]
fn loom_s9_s3fifo_bump_freq_saturating_concurrent_readers() {
    use loom::sync::atomic::AtomicU8;

    fn model_bump_freq_saturating(freq: &AtomicU8) {
        let mut cur = freq.load(Ordering::Relaxed);
        while cur < 3 {
            match freq.compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    // 1. Unbounded (`preemption_bound = None`) for 2 concurrent readers.
    for init in [0u8, 2u8] {
        let builder = s9_loom_builder(None);
        builder.check(move || {
            let freq = Arc::new(AtomicU8::new(init));
            let f1 = freq.clone();
            let f2 = freq.clone();
            let t1 = thread::spawn(move || {
                model_bump_freq_saturating(&f1);
                assert!(f1.load(Ordering::Relaxed) <= 3);
            });
            let t2 = thread::spawn(move || {
                model_bump_freq_saturating(&f2);
                assert!(f2.load(Ordering::Relaxed) <= 3);
            });
            t1.join().unwrap();
            t2.join().unwrap();
            assert_eq!(freq.load(Ordering::Acquire), (init + 2).min(3));
        });
    }

    // 2. 3 concurrent readers (default CI bound `Some(2)`, overridable via `LOOM_MAX_PREEMPTIONS`).
    for init in [0u8, 2u8] {
        let builder = s9_loom_builder(Some(2));
        builder.check(move || {
            let freq = Arc::new(AtomicU8::new(init));
            let f1 = freq.clone();
            let f2 = freq.clone();
            let f3 = freq.clone();
            let t1 = thread::spawn(move || {
                model_bump_freq_saturating(&f1);
                assert!(f1.load(Ordering::Relaxed) <= 3);
            });
            let t2 = thread::spawn(move || {
                model_bump_freq_saturating(&f2);
                assert!(f2.load(Ordering::Relaxed) <= 3);
            });
            let t3 = thread::spawn(move || {
                model_bump_freq_saturating(&f3);
                assert!(f3.load(Ordering::Relaxed) <= 3);
            });
            t1.join().unwrap();
            t2.join().unwrap();
            t3.join().unwrap();
            assert_eq!(freq.load(Ordering::Acquire), (init + 3).min(3));
        });
    }
}

/// S9 Proof 3c (`src/cache.rs` — `S3FifoPageCache` shard concurrent `RwLock::read()` hits
/// racing with `RwLock::write()` ordinary, `PinnedLeaf`, `PinnedUpper`, and warmed admissions):
///
/// Default CI bound: `preemption_bound = Some(2)` (override via `LOOM_MAX_PREEMPTIONS`).
///
/// Models ALL four production admission paths (ordinary `Small`/`Main`, `PinnedLeaf`,
/// `PinnedUpper`, and `insert_warmed_bytes`, all clearing stale `ghost_set` entries per our
/// `src/cache.rs` fix) and verifies **exact bijective slot membership** across every queue
/// (`free`, `small`, `main`, `pinned_leaves`, `pinned_upper`), reverse `index` consistency,
/// `freq <= 3`, and ZERO resident keys simultaneously present in `ghost_set`!
#[test]
fn loom_s9_s3fifo_shard_concurrent_bump_freq_promote_and_ghost_evict() {
    use loom::sync::RwLock;
    use std::collections::{HashMap, VecDeque};

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum QKind {
        Free,
        Small,
        Main,
        PinnedLeaf,
        PinnedUpper,
    }

    const CAP: usize = 3;

    struct MiniShard {
        keys: [u64; CAP],
        queues: [QKind; CAP],
        // Per-slot frequency counters synchronized under a mutex (the lock-free `AtomicU8`
        // `Relaxed` CAS itself is unboundedly verified in
        // `loom_s9_s3fifo_bump_freq_saturating_concurrent_readers` to avoid upstream `loom-0.7.3`
        // `RwLock` + interior `Atomic` `VersionVec` bug `atomic.rs:751`).
        freqs: Mutex<[u8; CAP]>,
        free: Vec<usize>,
        small: VecDeque<usize>,
        main: VecDeque<usize>,
        pinned_leaves: VecDeque<usize>,
        pinned_upper: VecDeque<usize>,
        upper_pin_cap: usize,
        index: HashMap<u64, usize>,
        // Generation-tagged ghost queue/map matching `src/cache.rs:714-728` (P2-05/P2-09).
        ghost_queue: VecDeque<(u64, u64)>,
        ghost_set: HashMap<u64, u64>,
        ghost_seq: u64,
        ghost_cap: usize,
    }

    impl MiniShard {
        fn new_with_key(k: u64) -> Self {
            let mut index = HashMap::new();
            index.insert(k, 0);
            let mut small = VecDeque::new();
            small.push_back(0);
            Self {
                keys: [k, 0, 0],
                queues: [QKind::Small, QKind::Free, QKind::Free],
                freqs: Mutex::new([0; CAP]),
                free: vec![2, 1],
                small,
                main: VecDeque::new(),
                pinned_leaves: VecDeque::new(),
                pinned_upper: VecDeque::new(),
                upper_pin_cap: 1,
                index,
                ghost_queue: VecDeque::new(),
                ghost_set: HashMap::new(),
                ghost_seq: 0,
                ghost_cap: 2,
            }
        }

        fn pinned_total(&self) -> usize {
            self.pinned_upper.len() + self.pinned_leaves.len()
        }

        fn bump_freq(&self, slot: usize) -> u8 {
            let mut f = self.freqs.lock().unwrap();
            if f[slot] < 3 {
                f[slot] += 1;
            }
            f[slot]
        }

        fn release_slot(&mut self, slot: usize) -> usize {
            let old_key = self.keys[slot];
            self.index.remove(&old_key);
            self.queues[slot] = QKind::Free;
            self.freqs.lock().unwrap()[slot] = 0;
            slot
        }

        fn evict_main(&mut self) -> Option<usize> {
            while let Some(slot) = self.main.pop_front() {
                let f = self.freqs.lock().unwrap()[slot];
                if f > 0 {
                    self.freqs.lock().unwrap()[slot] = f - 1;
                    self.main.push_back(slot);
                } else {
                    return Some(self.release_slot(slot));
                }
            }
            None
        }

        fn evict_pinned_leaf(&mut self) -> Option<usize> {
            while let Some(slot) = self.pinned_leaves.pop_front() {
                let f = self.freqs.lock().unwrap()[slot];
                if f > 0 {
                    self.freqs.lock().unwrap()[slot] = f - 1;
                    self.pinned_leaves.push_back(slot);
                } else {
                    return Some(self.release_slot(slot));
                }
            }
            None
        }

        fn evict_pinned_upper(&mut self) -> Option<usize> {
            while let Some(slot) = self.pinned_upper.pop_front() {
                let f = self.freqs.lock().unwrap()[slot];
                if f > 0 {
                    self.freqs.lock().unwrap()[slot] = f - 1;
                    self.pinned_upper.push_back(slot);
                } else {
                    return Some(self.release_slot(slot));
                }
            }
            None
        }

        fn push_ghost(&mut self, key: u64) {
            if self.ghost_cap == 0 || self.ghost_set.contains_key(&key) {
                return;
            }
            while self.ghost_queue.len() >= self.ghost_cap {
                if let Some((old, old_seq)) = self.ghost_queue.pop_front()
                    && self.ghost_set.get(&old) == Some(&old_seq)
                {
                    self.ghost_set.remove(&old);
                }
            }
            self.ghost_seq = self.ghost_seq.wrapping_add(1);
            let seq = self.ghost_seq;
            self.ghost_queue.push_back((key, seq));
            self.ghost_set.insert(key, seq);
        }

        fn evict_small(&mut self, main_cap: usize) -> Option<usize> {
            while let Some(slot) = self.small.pop_front() {
                if self.freqs.lock().unwrap()[slot] > 0 && main_cap > 0 {
                    self.freqs.lock().unwrap()[slot] = 0;
                    let evicted_main = if self.main.len() >= main_cap {
                        self.evict_main()
                    } else {
                        None
                    };
                    self.queues[slot] = QKind::Main;
                    self.main.push_back(slot);
                    if let Some(ev) = evicted_main {
                        return Some(ev);
                    }
                } else {
                    let key = self.keys[slot];
                    let ev = self.release_slot(slot);
                    self.push_ghost(key);
                    return Some(ev);
                }
            }
            None
        }

        fn insert(&mut self, key: u64, level: u8, pinned_leaf: bool) {
            if let Some(&slot) = self.index.get(&key) {
                let mut freqs = self.freqs.lock().unwrap();
                if freqs[slot] < 3 {
                    freqs[slot] += 1;
                }
                drop(freqs);
                self.assert_invariants();
                return;
            }
            let leaf_avail = CAP.saturating_sub(self.pinned_total());
            let eff_small_cap = if leaf_avail >= 2 { 1 } else { leaf_avail };
            let eff_main_cap = leaf_avail.saturating_sub(eff_small_cap);

            // PinnedUpper path (`src/cache.rs:787-850`, clearing stale ghost membership).
            if level >= 1 && self.upper_pin_cap > 0 {
                let slot_opt = if self.pinned_total() >= self.upper_pin_cap {
                    self.evict_pinned_leaf()
                        .or_else(|| self.evict_pinned_upper())
                        .or_else(|| self.free.pop())
                        .or_else(|| self.evict_small(eff_main_cap))
                        .or_else(|| self.evict_main())
                } else {
                    self.free
                        .pop()
                        .or_else(|| self.evict_small(eff_main_cap))
                        .or_else(|| self.evict_main())
                };
                if let Some(slot) = slot_opt {
                    self.keys[slot] = key;
                    self.freqs.lock().unwrap()[slot] = 3;
                    self.queues[slot] = QKind::PinnedUpper;
                    self.pinned_upper.push_back(slot);
                    self.ghost_set.remove(&key);
                    self.index.insert(key, slot);
                }
                self.assert_invariants();
                return;
            }

            // PinnedLeaf path (`src/cache.rs:857-896`, clearing stale ghost membership).
            if level == 0 && pinned_leaf && self.upper_pin_cap > 0 {
                let slot_opt = if self.pinned_total() >= self.upper_pin_cap {
                    self.evict_pinned_leaf()
                        .or_else(|| self.evict_pinned_upper())
                        .or_else(|| self.free.pop())
                        .or_else(|| self.evict_small(eff_main_cap))
                        .or_else(|| self.evict_main())
                } else {
                    self.free
                        .pop()
                        .or_else(|| self.evict_small(eff_main_cap))
                        .or_else(|| self.evict_main())
                };
                if let Some(slot) = slot_opt {
                    self.keys[slot] = key;
                    self.freqs.lock().unwrap()[slot] = 1;
                    self.queues[slot] = QKind::PinnedLeaf;
                    self.pinned_leaves.push_back(slot);
                    self.ghost_set.remove(&key);
                    self.index.insert(key, slot);
                }
                self.assert_invariants();
                return;
            }

            // Standard S3-FIFO leaf admission (`src/cache.rs:899-947`).
            let in_ghost = self.ghost_set.remove(&key).is_some();
            let target_main = in_ghost && eff_main_cap > 0;
            let slot = if let Some(free) = self.free.pop() {
                free
            } else if target_main {
                if self.main.len() >= eff_main_cap {
                    self.evict_main()
                        .or_else(|| self.evict_small(eff_main_cap))
                        .unwrap()
                } else {
                    self.evict_small(eff_main_cap)
                        .or_else(|| self.evict_main())
                        .unwrap()
                }
            } else if self.small.len() >= eff_small_cap && eff_small_cap > 0 {
                self.evict_small(eff_main_cap)
                    .or_else(|| self.evict_main())
                    .unwrap()
            } else {
                self.evict_main()
                    .or_else(|| self.evict_small(eff_main_cap))
                    .unwrap()
            };
            self.keys[slot] = key;
            self.freqs.lock().unwrap()[slot] = 0;
            if target_main {
                self.queues[slot] = QKind::Main;
                self.main.push_back(slot);
            } else {
                self.queues[slot] = QKind::Small;
                self.small.push_back(slot);
            }
            self.index.insert(key, slot);
            self.assert_invariants();
        }

        /// Non-evicting direct-to-tier warmed admission (`src/cache.rs:956-1019`), clearing any
        /// stale ghost membership for the admitted key.
        fn insert_warmed(&mut self, key: u64, admit_main: bool) -> bool {
            if self.index.contains_key(&key) {
                return false;
            }
            let Some(slot) = self.free.pop() else {
                return false;
            };
            let leaf_avail = CAP.saturating_sub(self.pinned_total());
            let eff_small_cap = if leaf_avail >= 2 { 1 } else { leaf_avail };
            let eff_main_cap = leaf_avail.saturating_sub(eff_small_cap);
            let queue = if admit_main && eff_main_cap > 0 && self.main.len() < eff_main_cap {
                self.main.push_back(slot);
                QKind::Main
            } else if self.small.len() < eff_small_cap || eff_main_cap == 0 {
                self.small.push_back(slot);
                QKind::Small
            } else {
                self.main.push_back(slot);
                QKind::Main
            };
            self.keys[slot] = key;
            self.queues[slot] = queue;
            self.freqs.lock().unwrap()[slot] = 0;
            self.ghost_set.remove(&key);
            self.index.insert(key, slot);
            self.assert_invariants();
            true
        }

        fn release_one_to_free(&mut self) {
            if let Some(slot) = self.evict_small(1).or_else(|| self.evict_main()) {
                self.free.push(slot);
            }
            self.assert_invariants();
        }

        fn assert_invariants(&self) {
            // Exact bijective slot partition: EVERY slot `0..CAP` must appear in EXACTLY ONE queue
            // with its matching `QueueKind`!
            let mut seen = [false; CAP];
            let mut mark = |slot: usize, expected: QKind| {
                assert!(slot < CAP, "slot {slot} out of bounds");
                assert!(!seen[slot], "duplicate slot {slot} across shard queues!");
                assert_eq!(
                    self.queues[slot], expected,
                    "slot {slot} queue kind mismatch"
                );
                seen[slot] = true;
            };
            for &s in &self.free {
                mark(s, QKind::Free);
            }
            for &s in &self.small {
                mark(s, QKind::Small);
            }
            for &s in &self.main {
                mark(s, QKind::Main);
            }
            for &s in &self.pinned_leaves {
                mark(s, QKind::PinnedLeaf);
            }
            for &s in &self.pinned_upper {
                mark(s, QKind::PinnedUpper);
            }
            assert!(
                seen.iter().all(|&x| x),
                "leaked shard slot missing from all queues: {seen:?}"
            );

            // Reverse index bijection: every non-Free slot maps 1-to-1 in `self.index`.
            let resident_count = CAP - self.free.len();
            assert_eq!(self.index.len(), resident_count);
            for slot in 0..CAP {
                if self.queues[slot] != QKind::Free {
                    let k = self.keys[slot];
                    assert_eq!(
                        self.index.get(&k).copied(),
                        Some(slot),
                        "reverse index mismatch for resident slot {slot} key {k}"
                    );
                }
            }

            assert!(
                self.ghost_queue.len() <= self.ghost_cap
                    && self.ghost_set.len() <= self.ghost_queue.len(),
                "ghost queue/set bounds violated: set={} queue={} cap={}",
                self.ghost_set.len(),
                self.ghost_queue.len(),
                self.ghost_cap
            );
            let freqs = self.freqs.lock().unwrap();
            for (&k, &slot) in &self.index {
                assert_eq!(self.keys[slot], k);
                assert_ne!(self.queues[slot], QKind::Free);
                assert!(freqs[slot] <= 3, "freq exceeded saturation cap 3");
                assert!(
                    !self.ghost_set.contains_key(&k),
                    "resident key {k} simultaneously present in ghost_set!"
                );
            }
        }
    }

    let builder = s9_loom_builder(Some(2));
    builder.check(|| {
        let shard = Arc::new(RwLock::new(MiniShard::new_with_key(10)));

        // Two concurrent readers hitting key 10 under shared `RwLock::read()` and bumping `freq`.
        let s_r1 = shard.clone();
        let r1 = thread::spawn(move || {
            let g = s_r1.read().unwrap();
            if let Some(&slot) = g.index.get(&10) {
                assert!(g.bump_freq(slot) <= 3);
            }
        });

        let s_r2 = shard.clone();
        let r2 = thread::spawn(move || {
            let g = s_r2.read().unwrap();
            if let Some(&slot) = g.index.get(&10) {
                assert!(g.bump_freq(slot) <= 3);
            }
        });

        // Concurrent writer exercising ordinary insertion -> ghost eviction ->
        // `PinnedLeaf` re-admission (ghost-clearing path 1), `PinnedUpper` re-admission on a
        // ghost-evicted key (path 2), AND non-evicting `insert_warmed` on a ghost-evicted key (path 3)!
        let s_w = shard.clone();
        let writer = thread::spawn(move || {
            s_w.write().unwrap().insert(20, 0, false);
            s_w.write().unwrap().insert(30, 0, false);
            s_w.write().unwrap().insert(40, 0, false);
            // Re-admit key 10 as PinnedLeaf (whether key 10 was promoted or evicted to ghost!).
            s_w.write().unwrap().insert(10, 0, true);
            // Push key 20 into ghost if not already, then re-admit key 20 via `PinnedUpper`.
            s_w.write().unwrap().insert(20, 2, false);
            // Free a slot and exercise non-evicting `insert_warmed` on an actually ghost-evicted
            // key (if `ghost_set` is non-empty, pop a ghost key so we directly test ghost-clearing
            // on warmed admission; otherwise warm a fresh non-resident key).
            {
                let mut g = s_w.write().unwrap();
                g.release_one_to_free();
                let warm_key = g.ghost_set.keys().copied().next().unwrap_or(99);
                assert!(
                    g.insert_warmed(warm_key, true),
                    "insert_warmed must succeed when a free slot is available"
                );
                assert!(g.index.contains_key(&warm_key));
                assert!(
                    !g.ghost_set.contains_key(&warm_key),
                    "insert_warmed must clear stale ghost membership"
                );
            }
        });

        r1.join().unwrap();
        r2.join().unwrap();
        writer.join().unwrap();

        let g = shard.read().unwrap();
        g.assert_invariants();
        assert!(g.index.contains_key(&20));
        assert!(!g.ghost_set.contains_key(&20));
    });
}

/// Shared model of `ReorgRing`'s `Published` overlay + `OverlayTipIndex` metadata used by Proofs
/// 4a & 4b (`src/ring.rs:1629-1830`, `src/db.rs:8577-8663`).
#[derive(Clone, Debug)]
struct ModelTipPublished {
    disk_incarnation: u64,
    overlay_incarnations: Vec<u64>,
    tip: usize,
    rollback_floor: usize,
    // `(built_disk_inc, base_len, exact_indexed_incarnations)`
    tip_index: Option<(u64, usize, Vec<u64>)>,
}

impl ModelTipPublished {
    fn incarnation_at(&self, len: usize) -> u64 {
        if len == 0 {
            self.disk_incarnation
        } else {
            self.overlay_incarnations[len - 1]
        }
    }

    fn base_len(&self) -> usize {
        self.tip_index.as_ref().map_or(0, |t| t.1)
    }

    fn try_install_tip_index(
        &mut self,
        exp_disk_inc: u64,
        target_len: usize,
        target_inc: u64,
        built_incs: Vec<u64>,
    ) -> bool {
        if self.disk_incarnation != exp_disk_inc
            || target_len == 0
            || target_len > self.tip
            || target_len <= self.base_len()
            || self.incarnation_at(target_len) != target_inc
        {
            return false;
        }
        self.tip_index = Some((exp_disk_inc, target_len, built_incs));
        true
    }

    fn assert_tip_index_coherent(&self) {
        if let Some((idx_disk_inc, base_len, ref incs)) = self.tip_index {
            assert_eq!(
                idx_disk_inc, self.disk_incarnation,
                "stale OverlayTipIndex installed across disk_incarnation change!"
            );
            assert!(
                base_len > 0 && base_len <= self.tip,
                "OverlayTipIndex base_len {base_len} out of bounds for tip {}",
                self.tip
            );
            assert_eq!(
                incs.as_slice(),
                &self.overlay_incarnations[..base_len],
                "stale OverlayTipIndex installed across rolled-back fork!"
            );
        }
    }
}

/// S9 Proof 4a (`src/db.rs` + `src/ring.rs` — `OverlayTipIndex` background incremental extension
/// vs SEPARATE `rollback` & fork `append_overlay` + precomputed `rebase_after_checkpoint`):
///
/// Default CI bound: `preemption_bound = Some(2)` (override via `LOOM_MAX_PREEMPTIONS`).
///
/// Addresses non-vacuity explicitly with positive cross-schedule witnesses:
/// - `bg_installed > 0` (proves valid incremental extension `base_len 1 -> 2` actually installs!)
/// - `bg_rejected_disk_inc > 0` (proves `cur.disk_incarnation != exp_disk_inc` guard fires!)
/// - `bg_rejected_target_inc > 0` (proves `cur.incarnation_at(target_len) != target_inc` fires!)
/// - `rebase_installed_precomputed > 0` (proves precomputed rebased index installation in
///   `rebase_after_checkpoint` works safely when matching and fails closed on fork mismatch!).
#[test]
fn loom_s9_overlay_tip_index_background_refresh_vs_rollback_and_rebase() {
    use loom::sync::atomic::AtomicBool;

    let bg_installed_incremental = Witness::new();
    let bg_installed_fresh = Witness::new();
    let bg_rejected_disk_inc = Witness::new();
    let bg_rejected_len = Witness::new();
    let bg_rejected_target_inc = Witness::new();
    let rebase_installed_precomputed = Witness::new();
    let rebase_rejected_mismatched_precomputed = Witness::new();

    let builder = s9_loom_builder(Some(2));
    {
        let bg_installed_incremental = bg_installed_incremental.clone();
        let bg_installed_fresh = bg_installed_fresh.clone();
        let bg_rejected_disk_inc = bg_rejected_disk_inc.clone();
        let bg_rejected_len = bg_rejected_len.clone();
        let bg_rejected_target_inc = bg_rejected_target_inc.clone();
        let rebase_installed_precomputed = rebase_installed_precomputed.clone();
        let rebase_rejected_mismatched_precomputed = rebase_rejected_mismatched_precomputed.clone();
        builder.check(move || {
            // Start with existing `tip_index` at `base_len = 1` (`[1]`), unindexed overlay `2` on top,
            // `rollback_floor = 1` (overlay 0 sealed for checkpoint), `tip = 2`.
            let published = Arc::new(Mutex::new(ModelTipPublished {
                disk_incarnation: 0,
                overlay_incarnations: vec![1, 2],
                tip: 2,
                rollback_floor: 1,
                tip_index: Some((0, 1, vec![1])),
            }));
            let pub_lock = Arc::new(Mutex::new(()));
            let refresh_in_flight = Arc::new(AtomicBool::new(false));

            // Thread 1: Background `maybe_schedule_tip_index_refresh` cloning existing `tip_index`
            // and incrementally extending ONLY `prev_base..target_len` (`src/db.rs:8633-8643`)!
            let p_bg = published.clone();
            let l_bg = pub_lock.clone();
            let rf_bg = refresh_in_flight.clone();
            let inst_inc_cnt = bg_installed_incremental.clone();
            let inst_fresh_cnt = bg_installed_fresh.clone();
            let rej_disk_cnt = bg_rejected_disk_inc.clone();
            let rej_len_cnt = bg_rejected_len.clone();
            let rej_tgt_cnt = bg_rejected_target_inc.clone();
            let bg_worker = thread::spawn(move || {
                if rf_bg
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    return;
                }
                struct Guard(Arc<AtomicBool>);
                impl Drop for Guard {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _guard = Guard(rf_bg);

                // Mirror `src/db.rs:8621-8643`: clone existing `tip_index` when `prev_base <= target_len`
                // and extend ONLY `prev_base..target_len` strictly OUTSIDE `pub_lock`!
                let snap = p_bg.lock().unwrap().clone();
                let target_len = snap.tip;
                let prev_base = if snap.tip_index.is_some() && snap.base_len() <= target_len {
                    snap.base_len()
                } else {
                    0
                };
                if target_len <= prev_base {
                    return;
                }
                let exp_disk_inc = snap.disk_incarnation;
                let target_inc = snap.incarnation_at(target_len);
                let mut built_incs = if prev_base > 0 {
                    snap.tip_index
                        .as_ref()
                        .map(|t| t.2.clone())
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                built_incs.extend_from_slice(&snap.overlay_incarnations[prev_base..target_len]);

                thread::yield_now();

                // Acquire `pub_lock` and run exact `ReorgRing::install_tip_index` guard!
                let _pg = l_bg.lock().unwrap();
                let mut cur = p_bg.lock().unwrap();
                if cur.disk_incarnation != exp_disk_inc {
                    rej_disk_cnt.inc();
                } else if target_len == 0
                    || target_len > cur.tip
                    || target_len <= cur.base_len()
                {
                    rej_len_cnt.inc();
                } else if cur.incarnation_at(target_len) != target_inc {
                    rej_tgt_cnt.inc();
                } else {
                    cur.tip_index = Some((exp_disk_inc, target_len, built_incs));
                    if prev_base > 0 {
                        inst_inc_cnt.inc();
                    } else {
                        inst_fresh_cnt.inc();
                    }
                }
                cur.assert_tip_index_coherent();
            });

            // Thread 2: SEPARATE `rollback(1)` critical section followed by SEPARATE fork `append_overlay(3)`.
            let p_rb = published.clone();
            let l_rb = pub_lock.clone();
            let reorg_thread = thread::spawn(move || {
                // Critical section 1: `rollback(1)` pops incarnation `2`.
                {
                    let _pg = l_rb.lock().unwrap();
                    let mut cur = p_rb.lock().unwrap();
                    let avail = cur.tip.saturating_sub(cur.rollback_floor);
                    if avail >= 1 {
                        let new_tip = cur.tip - 1;
                        cur.tip = new_tip;
                        if cur.tip_index.as_ref().is_some_and(|t| new_tip < t.1) {
                            cur.tip_index = None;
                        }
                    }
                    cur.assert_tip_index_coherent();
                }
                // Yield between `rollback()` and the replacement `commit_flat_v2()`!
                thread::yield_now();
                // Critical section 2: `append_overlay(3)` appends unique monotonic incarnation `3`.
                {
                    let _pg = l_rb.lock().unwrap();
                    let mut cur = p_rb.lock().unwrap();
                    let tip = cur.tip;
                    let new_tip = tip + 1;
                    cur.overlay_incarnations.truncate(tip);
                    cur.overlay_incarnations.push(3);
                    cur.tip = new_tip;
                    cur.assert_tip_index_coherent();
                }
            });

            // Thread 3: `rebase_after_checkpoint` sealing overlay 0 (inc 1), with precomputed
            // rebased `OverlayTipIndex` computed outside `pub_lock` (`src/db.rs:3097-3104` +
            // `src/ring.rs:1814-1830`).
            let p_ck = published.clone();
            let l_ck = pub_lock.clone();
            let reb_pre_cnt = rebase_installed_precomputed.clone();
            let reb_rej_cnt = rebase_rejected_mismatched_precomputed.clone();
            let ckpt_thread = thread::spawn(move || {
                let sealed_count = 1usize;
                // Precompute rebased tip index outside `pub_lock` from current suffix!
                let pre = p_ck.lock().unwrap().clone();
                let precomputed = if pre.tip > sealed_count {
                    let suffix = pre.overlay_incarnations[sealed_count..pre.tip].to_vec();
                    Some((suffix.clone(), suffix.len(), suffix))
                } else {
                    None
                };
                thread::yield_now();

                let _pg = l_ck.lock().unwrap();
                let mut cur = p_ck.lock().unwrap();
                assert!(sealed_count <= cur.rollback_floor && sealed_count <= cur.tip);
                let next_disk_inc = cur.overlay_incarnations[sealed_count - 1];
                let rem_incs = cur.overlay_incarnations[sealed_count..cur.tip].to_vec();
                let rem_tip = rem_incs.len();
                cur.disk_incarnation = next_disk_inc;
                cur.overlay_incarnations = rem_incs.clone();
                cur.tip = rem_tip;
                cur.rollback_floor -= sealed_count;
                cur.tip_index = if rem_tip == 0 {
                    None
                } else if let Some((pre_incs, pre_base_len, pre_tip)) = precomputed {
                    if pre_base_len > 0
                        && pre_base_len <= rem_tip
                        && pre_base_len <= pre_incs.len()
                        && rem_incs[pre_base_len - 1] == pre_incs[pre_base_len - 1]
                    {
                        reb_pre_cnt.inc();
                        Some((next_disk_inc, pre_base_len, pre_tip))
                    } else {
                        reb_rej_cnt.inc();
                        None
                    }
                } else {
                    None
                };
                cur.assert_tip_index_coherent();
            });

            bg_worker.join().unwrap();
            reorg_thread.join().unwrap();
            ckpt_thread.join().unwrap();

            assert!(!refresh_in_flight.load(Ordering::Acquire));
            let final_pub = published.lock().unwrap();
            final_pub.assert_tip_index_coherent();
            assert_eq!(final_pub.disk_incarnation, 1);
            assert_eq!(final_pub.overlay_incarnations, vec![3]);
            assert_eq!(final_pub.tip, 1);
        });
    }

    assert!(
        bg_installed_incremental.get() > 0,
        "positive witness: incremental 1 -> 2 extension must actually install in valid schedules"
    );
    let _ = bg_installed_fresh.get();
    assert!(
        bg_rejected_disk_inc.get() > 0,
        "positive witness: disk_incarnation guard must fire"
    );
    assert!(
        bg_rejected_len.get() > 0,
        "positive witness: target_len > cur.tip guard must fire when rollback shortened tip"
    );
    assert!(
        bg_rejected_target_inc.get() > 0,
        "positive witness: target_inc stale-fork guard must fire"
    );
    assert!(
        rebase_installed_precomputed.get() > 0,
        "positive witness: precomputed rebased OverlayTipIndex must install when matching"
    );
    assert!(
        rebase_rejected_mismatched_precomputed.get() > 0,
        "positive witness: mismatched precomputed rebased OverlayTipIndex must be rejected"
    );
}

/// S9 Proof 4b (`src/db.rs:8577-8663` + `src/ring.rs:1569-1663` — Competing `OverlayTipIndex`
/// refresh schedulers, exact `append_overlay()` preserving `tip_index` / `base_len`, and
/// `Database::shutdown()` setting `tip_index_closed` while holding `pub_lock`):
///
/// Default CI bound: `preemption_bound = Some(2)` (override via `LOOM_MAX_PREEMPTIONS`).
/// Uses reduced stride `MODEL_STRIDE = 1` (production `TIP_INDEX_STRIDE = 8`) to keep the state
/// space compact while mirroring every production scheduling & shutdown check:
/// - pre-CAS `closed` check + preliminary eligibility check (`src/db.rs:8578-8595`)
/// - single-flight `tip_index_refresh_in_flight` CAS (`cas_skipped > 0`)
/// - worker-side post-CAS `closed` check (`worker_pre_build_shutdown_blocked`)
/// - post-build pre-lock `closed` check and under-`pub_lock` `closed` check
/// - faithful `append_overlay(3)` preserving existing `tip_index` & `base_len` (`src/ring.rs:1570`)
/// - valid prefix installation AFTER concurrent append (`installed_prefix_after_append > 0`)
/// - plus a separate explicit stale-candidate defensive check proving `target_len <= cur.base_len()`
///   rejects shorter/equal installs even if invoked directly without single-flight CAS.
#[test]
fn loom_s9_overlay_tip_index_competing_refresh_and_shutdown() {
    use loom::sync::atomic::AtomicBool;

    const MODEL_STRIDE: usize = 1;

    let cas_skipped = Witness::new();
    let installed_prefix_after_append = Witness::new();
    let pre_cas_shutdown_blocked = Witness::new();
    let under_lock_shutdown_blocked = Witness::new();

    let builder = s9_loom_builder(Some(2));
    {
        let cas_skipped = cas_skipped.clone();
        let installed_prefix_after_append = installed_prefix_after_append.clone();
        let pre_cas_shutdown_blocked = pre_cas_shutdown_blocked.clone();
        let under_lock_shutdown_blocked = under_lock_shutdown_blocked.clone();
        builder.check(move || {
            let published = Arc::new(Mutex::new(ModelTipPublished {
                disk_incarnation: 0,
                overlay_incarnations: vec![1, 2],
                tip: 2,
                rollback_floor: 0,
                tip_index: None,
            }));
            let pub_lock = Arc::new(Mutex::new(()));
            let refresh_in_flight = Arc::new(AtomicBool::new(false));
            let closed = Arc::new(AtomicBool::new(false));
            let shutdown_drained = Arc::new(AtomicBool::new(false));

            // Identical production `maybe_schedule_tip_index_refresh` + worker body (`src/db.rs:8577-8663`).
            let spawn_scheduler_and_worker = |p: Arc<Mutex<ModelTipPublished>>,
                                              l: Arc<Mutex<()>>,
                                              rf: Arc<AtomicBool>,
                                              cl: Arc<AtomicBool>,
                                              sd: Arc<AtomicBool>| {
                let cs = cas_skipped.clone();
                let ins_after_app = installed_prefix_after_append.clone();
                let pcsb = pre_cas_shutdown_blocked.clone();
                let ulsb = under_lock_shutdown_blocked.clone();
                thread::spawn(move || {
                    // 1. Pre-CAS shutdown & preliminary eligibility check (`src/db.rs:8578-8595`).
                    if cl.load(Ordering::Acquire) {
                        pcsb.inc();
                        return;
                    }
                    {
                        let pre_snap = p.lock().unwrap().clone();
                        let pre_target = pre_snap.tip;
                        let pre_base = pre_snap.base_len();
                        if pre_target < MODEL_STRIDE
                            || pre_target.saturating_sub(pre_base) < MODEL_STRIDE
                        {
                            return;
                        }
                    }
                    if rf
                        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                        .is_err()
                    {
                        cs.inc();
                        return;
                    }
                    struct Guard(Arc<AtomicBool>);
                    impl Drop for Guard {
                        fn drop(&mut self) {
                            self.0.store(false, Ordering::Release);
                        }
                    }
                    let _guard = Guard(rf);

                    // 2. Worker-side post-CAS shutdown check (`src/db.rs:8618`).
                    if cl.load(Ordering::Acquire) {
                        return;
                    }
                    let snap = p.lock().unwrap().clone();
                    let target_len = snap.tip;
                    let prev_base = if snap.tip_index.is_some() && snap.base_len() <= target_len {
                        snap.base_len()
                    } else {
                        0
                    };
                    if target_len < MODEL_STRIDE
                        || target_len.saturating_sub(prev_base) < MODEL_STRIDE
                    {
                        return;
                    }
                    let exp_disk_inc = snap.disk_incarnation;
                    let target_inc = snap.incarnation_at(target_len);
                    let mut built_incs = if prev_base > 0 {
                        snap.tip_index
                            .as_ref()
                            .map(|t| t.2.clone())
                            .unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                    built_incs.extend_from_slice(&snap.overlay_incarnations[prev_base..target_len]);

                    // 3. Post-build pre-lock shutdown check (`src/db.rs:8644`).
                    if cl.load(Ordering::Acquire) {
                        return;
                    }
                    thread::yield_now();

                    // 4. Under-`pub_lock` shutdown check (`src/db.rs:8654`) + `install_tip_index`.
                    let _pg = l.lock().unwrap();
                    if cl.load(Ordering::Acquire) {
                        ulsb.inc();
                        return;
                    }
                    assert!(
                        !sd.load(Ordering::Acquire),
                        "OverlayTipIndex installed AFTER shutdown() completed its pub_lock barrier!"
                    );
                    let mut cur = p.lock().unwrap();
                    if cur.try_install_tip_index(exp_disk_inc, target_len, target_inc, built_incs)
                        && target_len == 2
                        && cur.tip == 3
                    {
                        ins_after_app.inc();
                    }
                    cur.assert_tip_index_coherent();
                })
            };

            let w1 = spawn_scheduler_and_worker(
                published.clone(),
                pub_lock.clone(),
                refresh_in_flight.clone(),
                closed.clone(),
                shutdown_drained.clone(),
            );
            let w2 = spawn_scheduler_and_worker(
                published.clone(),
                pub_lock.clone(),
                refresh_in_flight.clone(),
                closed.clone(),
                shutdown_drained.clone(),
            );

            // Thread 3: Faithful `append_overlay(3)` (preserving existing `tip_index` & `base_len`
            // per `src/ring.rs:1570-1584`!), followed by `Database::shutdown()` setting
            // `tip_index_closed = true` while holding `pub_lock` (`src/db.rs:3828-3857`).
            let p_s = published.clone();
            let cl_s = closed.clone();
            let l_s = pub_lock.clone();
            let sd_s = shutdown_drained.clone();
            let append_then_shutdown = thread::spawn(move || {
                {
                    let _pg = l_s.lock().unwrap();
                    let mut cur = p_s.lock().unwrap();
                    cur.overlay_incarnations.push(3);
                    cur.tip = 3;
                    // Production `append_overlay()` preserves `cur.tip_index` & `base_len` as-is!
                    cur.assert_tip_index_coherent();
                }
                thread::yield_now();
                {
                    let _pg = l_s.lock().unwrap();
                    cl_s.store(true, Ordering::Release);
                    sd_s.store(true, Ordering::Release);
                }
            });

            w1.join().unwrap();
            w2.join().unwrap();
            append_then_shutdown.join().unwrap();

            assert!(!refresh_in_flight.load(Ordering::Acquire));
            published.lock().unwrap().assert_tip_index_coherent();
        });
    }

    assert!(cas_skipped.get() > 0);
    assert!(
        installed_prefix_after_append.get() > 0,
        "positive witness: valid 2-overlay prefix must still install cleanly after concurrent append grew tip to 3"
    );
    assert!(
        pre_cas_shutdown_blocked.get() > 0,
        "positive witness: pre-CAS tip_index_closed check must fire"
    );
    assert!(
        under_lock_shutdown_blocked.get() > 0,
        "positive witness: under-pub_lock tip_index_closed check must fire"
    );

    // Explicit defensive guard check (`target_len <= cur.base_len()`) exercising the shared
    // `try_install_tip_index` helper with both shorter (`2 < 3`) and equal (`3 == 3`) candidates!
    let mut cur = ModelTipPublished {
        disk_incarnation: 0,
        overlay_incarnations: vec![1, 2, 3],
        tip: 3,
        rollback_floor: 0,
        tip_index: Some((0, 3, vec![1, 2, 3])),
    };
    assert!(
        !cur.try_install_tip_index(0, 2, 2, vec![1, 2]),
        "defensive base_len monotonicity guard must reject shorter candidate"
    );
    assert!(
        !cur.try_install_tip_index(0, 3, 3, vec![1, 2, 3]),
        "defensive base_len monotonicity guard must reject equal-length candidate"
    );
    assert_eq!(cur.tip_index, Some((0, 3, vec![1, 2, 3])));
    cur.assert_tip_index_coherent();
}

/// S9 Proof 5 (`src/db.rs` + `src/alloc.rs` — MVCC `ReadSnapshot` `Arc`/`Weak<DiskVersion>`
/// pinning + `CheckpointState::compute_safe_floor` + `EpochAllocator` quarantine reuse rule):
///
/// Default CI bound: `preemption_bound = Some(2)` (override via `LOOM_MAX_PREEMPTIONS`).
///
/// Faithfully models:
/// - Exact double-buffered root-slot parity: generation `g` lives in slot `g % 2`, so initial
///   durable `gen = 1` lives in slot 1 (`valid_slot_gens = [None, Some(1)]`)!
/// - Exact `std::sync::Arc`/`Weak` strong refcount ordering (`Relaxed` initial load +
///   `Acquire`/`Relaxed` CAS in `Weak::upgrade`, `Release` `fetch_sub(1)` + `Acquire` fence on
///   last-strong drop).
/// - Production checkpoint commit ordering (`src/db.rs:3052-3057`): retire `prev_page` with
///   `death_generation = new_gen`, register `Weak<DiskVersion>`, update root slot `new_gen % 2`,
///   then publish `new_disk`.
///
/// Proves across all interleavings with positive witnesses:
/// 1. Durable root slot 1 protects `P0` (`death_generation = 2`) during `gen = 3` EVEN without any
///    concurrent reader (`slot_protected_p0_at_gen3 > 0`).
/// 2. A live `ReadSnapshot` pinning `gen = 1` protects `P0` through `gen = 4`
///    (`reader_protected_p0_at_gen4 > 0`) — ZERO use-after-recycle!
/// 3. When no reader pins `gen = 1` at `gen = 4`, `safe_floor == 2 >= death_generation(2)` and
///    `EpochAllocator` ACTUALLY reuses `P0` (`reused_p0_at_gen4 > 0`) — proving liveness of
///    reclamation and ruling out a trivial always-extending allocator!
#[test]
fn loom_s9_read_snapshot_pin_and_epoch_allocator_quarantine_never_recycles_live_page() {
    use loom::sync::atomic::{AtomicUsize, fence};

    #[derive(Debug)]
    struct ModelDiskVersion {
        generation: u64,
        root_page: usize,
        strong: AtomicUsize,
    }

    struct StrongPin(Arc<ModelDiskVersion>);

    impl StrongPin {
        fn new(ver: Arc<ModelDiskVersion>) -> Self {
            ver.strong.fetch_add(1, Ordering::Relaxed);
            Self(ver)
        }

        fn clone_pin(&self) -> Self {
            self.0.strong.fetch_add(1, Ordering::Relaxed);
            Self(Arc::clone(&self.0))
        }
    }

    impl Drop for StrongPin {
        fn drop(&mut self) {
            if self.0.strong.fetch_sub(1, Ordering::Release) == 1 {
                fence(Ordering::Acquire);
            }
        }
    }

    struct WeakRef(Arc<ModelDiskVersion>);

    impl WeakRef {
        fn upgrade(&self) -> Option<StrongPin> {
            // Matches `std::sync::Weak::upgrade`: `Relaxed` initial load, `Acquire`/`Relaxed` CAS.
            let mut cur = self.0.strong.load(Ordering::Relaxed);
            loop {
                if cur == 0 {
                    return None;
                }
                match self.0.strong.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return Some(StrongPin(Arc::clone(&self.0))),
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    struct Extent {
        page: usize,
        death_generation: u64,
    }

    fn compute_safe_floor(
        valid_slot_gens: [Option<u64>; 2],
        live_versions: &mut Vec<WeakRef>,
    ) -> (u64, bool) {
        let mut floor = u64::MAX;
        for g in valid_slot_gens.into_iter().flatten() {
            floor = floor.min(g);
        }
        let mut gen1_reader_pinned = false;
        live_versions.retain(|w| {
            if let Some(pin) = w.upgrade() {
                if pin.0.generation == 1 {
                    gen1_reader_pinned = true;
                }
                floor = floor.min(pin.0.generation);
                true
            } else {
                false
            }
        });
        (if floor == u64::MAX { 0 } else { floor }, gen1_reader_pinned)
    }

    let slot_protected_p0_at_gen3 = Witness::new();
    let reader_protected_p0_at_gen4 = Witness::new();
    let reused_p0_at_gen4 = Witness::new();

    let builder = s9_loom_builder(Some(2));
    {
        let slot_protected_p0_at_gen3 = slot_protected_p0_at_gen3.clone();
        let reader_protected_p0_at_gen4 = reader_protected_p0_at_gen4.clone();
        let reused_p0_at_gen4 = reused_p0_at_gen4.clone();
        builder.check(move || {
        let pages: Arc<Vec<AtomicU64>> = Arc::new(vec![
            AtomicU64::new(1), // page 0 owned by gen=1
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
        ]);

        let gen1_raw = Arc::new(ModelDiskVersion {
            generation: 1,
            root_page: 0,
            strong: AtomicUsize::new(0),
        });
        let gen1_weak = WeakRef(Arc::clone(&gen1_raw));
        let published_disk = Arc::new(Mutex::new(StrongPin::new(gen1_raw)));

        // Thread 1: Concurrent MVCC `ReadSnapshot` reader pinning whichever `DiskVersion` is live.
        let pd_r = published_disk.clone();
        let pg_r = pages.clone();
        let reader = thread::spawn(move || {
            let pinned = pd_r.lock().unwrap().clone_pin();
            thread::yield_now();
            let observed_owner = pg_r[pinned.0.root_page].load(Ordering::Acquire);
            assert_eq!(
                observed_owner, pinned.0.generation,
                "USE-AFTER-RECYCLE: page {} pinned by gen={} was overwritten by gen={observed_owner}!",
                pinned.0.root_page, pinned.0.generation
            );
            drop(pinned);
        });

        // Thread 2: Checkpointer advancing `gen 1 -> 2 -> 3 -> 4` with exact `g % 2` slot parity!
        let pd_c = published_disk.clone();
        let pg_c = pages.clone();
        let sp3 = slot_protected_p0_at_gen3.clone();
        let rp4 = reader_protected_p0_at_gen4.clone();
        let ru4 = reused_p0_at_gen4.clone();
        let checkpointer = thread::spawn(move || {
            // Generation 1 lives in slot `1 % 2 == 1` (`[None, Some(1)]`), matching `src/db.rs`!
            let mut valid_slot_gens: [Option<u64>; 2] = [None, Some(1)];
            let mut live_versions: Vec<WeakRef> = vec![gen1_weak];
            let mut extents: Vec<Extent> = Vec::new();
            let mut next_page = 1usize;
            let mut prev_page = 0usize;

            for new_gen in 2u64..=4u64 {
                let (safe_floor, gen1_reader_pinned) =
                    compute_safe_floor(valid_slot_gens, &mut live_versions);
                if new_gen == 3 {
                    // Slot 1 still holds gen=1 -> `safe_floor` MUST be 1, protecting P0 (death=2)!
                    assert_eq!(
                        safe_floor, 1,
                        "durable root slot 1 must keep safe_floor == 1 at gen=3"
                    );
                    // Only count the isolated slot-protection witness when generation 1 contributed
                    // ZERO live pins during the actual `compute_safe_floor()` call (zero timing gap!).
                    if !gen1_reader_pinned {
                        sp3.inc();
                    }
                }
                let alloc_page = if let Some(pos) =
                    extents.iter().position(|e| e.death_generation <= safe_floor)
                {
                    let recycled = extents.swap_remove(pos).page;
                    if new_gen == 4 && recycled == 0 {
                        ru4.inc();
                    }
                    recycled
                } else {
                    if new_gen == 4 {
                        // P0 (death_gen=2) was NOT eligible at gen=4 -> must be pinned by a gen=1 reader!
                        assert_eq!(safe_floor, 1);
                        rp4.inc();
                    }
                    let p = next_page;
                    next_page += 1;
                    p
                };

                // Write new generation's immutable page before root-slot publication.
                pg_c[alloc_page].store(new_gen, Ordering::Release);

                // Mirror `src/db.rs:3052-3057`: retire `prev_page` into allocator extents,
                // register `Weak<DiskVersion>`, update root slot `new_gen % 2`, then publish!
                extents.push(Extent {
                    page: prev_page,
                    death_generation: new_gen,
                });
                let new_raw = Arc::new(ModelDiskVersion {
                    generation: new_gen,
                    root_page: alloc_page,
                    strong: AtomicUsize::new(0),
                });
                let new_weak = WeakRef(Arc::clone(&new_raw));
                let new_pin = StrongPin::new(new_raw);
                live_versions.push(new_weak);
                valid_slot_gens[(new_gen as usize) % 2] = Some(new_gen);
                *pd_c.lock().unwrap() = new_pin;
                prev_page = alloc_page;
            }
        });

        reader.join().unwrap();
        checkpointer.join().unwrap();

        let final_disk = published_disk.lock().unwrap().clone_pin();
        assert_eq!(final_disk.0.generation, 4);
        assert_eq!(pages[final_disk.0.root_page].load(Ordering::Acquire), 4);
        });
    }

    assert!(slot_protected_p0_at_gen3.get() > 0);
    assert!(
        reader_protected_p0_at_gen4.get() > 0,
        "positive witness: gen=1 ReadSnapshot must protect P0 at gen=4"
    );
    assert!(
        reused_p0_at_gen4.get() > 0,
        "positive witness: EpochAllocator must actually reuse P0 at gen=4 when unpinned"
    );
}

/// S9 Proof 6 (`src/db.rs:830-856, 6737-6742, 7048-7060` + `src/io/posix.rs:154-162, 253-273` —
/// `open_read_only` shared file-lock (`LOCK_SH`) / exclusive-writer (`LOCK_EX`) + `StoreLease`
/// handoff across `ReadSnapshot` lifetimes):
///
/// Default CI bound: `preemption_bound = Some(2)` (override via `LOOM_MAX_PREEMPTIONS`).
///
/// Models:
/// - OS advisory `flock(LOCK_SH | LOCK_NB)` / `flock(LOCK_EX | LOCK_NB)` on a shared backing file
///   (`shared_holders: usize`, `exclusive_holder: bool`),
/// - `StoreLease` (`ACTIVE_STORES` per-`instance_id` mutex) held by BOTH `Database` AND every
///   outstanding `ReadSnapshot` (so dropping `Database` while a `ReadSnapshot` survives keeps
///   BOTH the `StoreLease` and `LOCK_SH` alive until the last `ReadSnapshot` drops!),
/// - Two concurrent read-only openers (`instance_id = 1, 2`) creating `ReadSnapshot`s that
///   outlive their `Database` handles, racing with an exclusive writer (`LOCK_EX`) and a
///   duplicate-lease attempt on the same `instance_id`!
///
/// Proves across all interleavings with positive witnesses:
/// 1. Multiple read-only openers can hold `LOCK_SH` concurrently (`both_readers_active > 0`).
/// 2. An exclusive writer NEVER acquires `LOCK_EX` while ANY reader or `ReadSnapshot` holds
///    `LOCK_SH` (`assert_eq!(shared_holders, 0)` on `LOCK_EX`), and readers NEVER acquire
///    `LOCK_SH` while a writer holds `LOCK_EX`.
/// 3. Once the last `ReadSnapshot` releases its `Arc<FileLockHandle>`, the exclusive writer CAN
///    acquire `LOCK_EX` (`writer_acquired > 0`).
/// 4. `StoreLease` rejects duplicate `Database` ownership on an active `instance_id`
///    (`duplicate_lease_rejected > 0`).
#[test]
fn loom_s9_read_only_shared_lock_and_store_lease_handoff() {
    use std::collections::HashSet;

    struct ModelFlock {
        shared_holders: usize,
        exclusive_holder: bool,
        completed_readers: usize,
    }

    struct SharedLockHandle {
        flock: Arc<Mutex<ModelFlock>>,
    }

    impl Drop for SharedLockHandle {
        fn drop(&mut self) {
            let mut g = self.flock.lock().unwrap();
            assert!(!g.exclusive_holder, "exclusive lock held while releasing LOCK_SH!");
            assert!(g.shared_holders > 0);
            g.shared_holders -= 1;
            g.completed_readers += 1;
        }
    }

    struct ExclusiveLockHandle {
        flock: Arc<Mutex<ModelFlock>>,
    }

    impl Drop for ExclusiveLockHandle {
        fn drop(&mut self) {
            let mut g = self.flock.lock().unwrap();
            assert!(g.exclusive_holder);
            assert_eq!(g.shared_holders, 0, "LOCK_SH active during LOCK_EX release!");
            g.exclusive_holder = false;
        }
    }

    struct ModelStoreLease {
        instance_id: u64,
        active: Arc<Mutex<HashSet<u64>>>,
    }

    impl Drop for ModelStoreLease {
        fn drop(&mut self) {
            self.active.lock().unwrap().remove(&self.instance_id);
        }
    }

    fn try_acquire_lease(
        active: &Arc<Mutex<HashSet<u64>>>,
        instance_id: u64,
    ) -> Option<Arc<ModelStoreLease>> {
        let mut g = active.lock().unwrap();
        if !g.insert(instance_id) {
            return None;
        }
        Some(Arc::new(ModelStoreLease {
            instance_id,
            active: Arc::clone(active),
        }))
    }

    let both_readers_active = Witness::new();
    let writer_acquired_after_both_readers = Witness::new();
    let writer_blocked = Witness::new();
    let duplicate_lease_rejected = Witness::new();

    let builder = s9_loom_builder(Some(2));
    {
        let both_readers_active = both_readers_active.clone();
        let writer_acquired_after_both_readers = writer_acquired_after_both_readers.clone();
        let writer_blocked = writer_blocked.clone();
        let duplicate_lease_rejected = duplicate_lease_rejected.clone();
        builder.check(move || {
        let flock = Arc::new(Mutex::new(ModelFlock {
            shared_holders: 0,
            exclusive_holder: false,
            completed_readers: 0,
        }));
        let active_stores: Arc<Mutex<HashSet<u64>>> = Arc::new(Mutex::new(HashSet::new()));

        let spawn_ro_reader = |inst_id: u64,
                               fl: Arc<Mutex<ModelFlock>>,
                               act: Arc<Mutex<HashSet<u64>>>,
                               check_dup_lease: bool| {
            let bra = both_readers_active.clone();
            let dlr = duplicate_lease_rejected.clone();
            thread::spawn(move || {
                // Acquire `LOCK_SH | LOCK_NB` (independent store `instance_id`).
                let store_lock = {
                    let mut g = fl.lock().unwrap();
                    if g.exclusive_holder {
                        return;
                    }
                    g.shared_holders += 1;
                    if g.shared_holders >= 2 {
                        bra.inc();
                    }
                    Arc::new(SharedLockHandle {
                        flock: Arc::clone(&fl),
                    })
                };
                let db_lease = try_acquire_lease(&act, inst_id).expect("unique ro instance_id");

                // Snapshot clones BOTH `Arc<SharedLockHandle>` (via `PageStore`) and `Arc<StoreLease>`.
                let snap_lock = Arc::clone(&store_lock);
                let snap_lease = Arc::clone(&db_lease);

                // Drop `Database` BEFORE dropping `ReadSnapshot`!
                drop(db_lease);
                drop(store_lock);

                if check_dup_lease {
                    // While `ReadSnapshot` still lives, reusing `inst_id` MUST fail closed!
                    assert!(
                        try_acquire_lease(&act, inst_id).is_none(),
                        "StoreLease allowed duplicate owner while ReadSnapshot held lease!"
                    );
                    dlr.inc();
                }

                thread::yield_now();

                // Verify `LOCK_SH` is STILL held and no exclusive writer has entered!
                {
                    let g = fl.lock().unwrap();
                    assert!(!g.exclusive_holder, "writer entered while ReadSnapshot held LOCK_SH!");
                    assert!(g.shared_holders >= 1);
                }

                // Release `ReadSnapshot` (drops last `SharedLockHandle` + `StoreLease` for `inst_id`).
                drop(snap_lease);
                drop(snap_lock);
            })
        };

        let r1 = spawn_ro_reader(1, flock.clone(), active_stores.clone(), true);
        let r2 = spawn_ro_reader(2, flock.clone(), active_stores.clone(), false);

        // Exclusive writer attempting `LOCK_EX | LOCK_NB` racing with readers & snapshot drops.
        let fl_w = flock.clone();
        let act_w = active_stores.clone();
        let wa_after = writer_acquired_after_both_readers.clone();
        let wb = writer_blocked.clone();
        let writer = thread::spawn(move || {
            let (ex_lock, completed_before_writer) = {
                let mut g = fl_w.lock().unwrap();
                if g.exclusive_holder || g.shared_holders > 0 {
                    wb.inc();
                    return;
                }
                g.exclusive_holder = true;
                (
                    ExclusiveLockHandle {
                        flock: Arc::clone(&fl_w),
                    },
                    g.completed_readers,
                )
            };
            let _lease = try_acquire_lease(&act_w, 3).expect("unique writer instance_id");
            if completed_before_writer == 2 {
                wa_after.inc();
            }
            thread::yield_now();
            // While writer holds `LOCK_EX`, shared readers MUST be strictly 0!
            {
                let g = fl_w.lock().unwrap();
                assert!(g.exclusive_holder);
                assert_eq!(g.shared_holders, 0);
            }
            drop(ex_lock);
        });

        r1.join().unwrap();
        r2.join().unwrap();
        writer.join().unwrap();

        // After all readers, snapshots, and writer drop: zero leaked locks or leases!
        let g = flock.lock().unwrap();
        assert_eq!(g.shared_holders, 0);
        assert!(!g.exclusive_holder);
        assert!(active_stores.lock().unwrap().is_empty());
        });
    }

    assert!(
        both_readers_active.get() > 0,
        "positive witness: two read-only openers must hold LOCK_SH concurrently"
    );
    assert!(
        writer_acquired_after_both_readers.get() > 0,
        "positive witness: exclusive writer must acquire LOCK_EX specifically AFTER both readers and their surviving ReadSnapshots release LOCK_SH"
    );
    assert!(
        writer_blocked.get() > 0,
        "positive witness: exclusive writer must fail closed while LOCK_SH is held"
    );
    assert!(
        duplicate_lease_rejected.get() > 0,
        "positive witness: StoreLease must reject duplicate owner while ReadSnapshot holds lease"
    );
}

/// S9 Proof 7 (`src/db/proofs.rs`, `UpperStateTrie::branch_rlps` in `src/merkle_v2.rs`):
///
/// Default CI bound: `preemption_bound = Some(3)` (override via `LOOM_MAX_PREEMPTIONS`).
///
/// Models one `PreparedProofsV2` of generation 1 shared by two provers while a checkpointer
/// publishes generation 2 and recycles generation 1's page once nothing pins it:
/// - each prover takes the shared upper branch node from a `OnceLock`-style cell, encoding it on
///   first use, then reads its leaf page from "disk",
/// - the branch payload is written and read with `Relaxed`, so only the cell's `Release` /
///   `Acquire` pair makes it visible,
/// - dropping the last clone of the prepared proofs releases the generation's pin.
///
/// Proves across all interleavings:
/// 1. The node is encoded exactly once and never observed half written.
/// 2. A prover never reads a recycled page, whether or not generation 2 is already published.
/// 3. The page is recycled in some interleavings and kept back by the pin in others.
#[test]
fn loom_s9_prepared_proofs_lazy_nodes_and_snapshot_pin_across_checkpoint() {
    use loom::sync::atomic::AtomicUsize;

    const ANCHOR: u64 = 7;
    const LEAF: u64 = 11;
    const RECYCLED: u64 = 99;

    /// `OnceLock` over a two-word payload.
    struct LazyNode {
        ready: AtomicUsize,
        init: Mutex<()>,
        words: [AtomicU64; 2],
        encodings: AtomicUsize,
    }

    impl LazyNode {
        fn get_or_init(&self, anchor: u64) -> [u64; 2] {
            if self.ready.load(Ordering::Acquire) == 0 {
                let _guard = self.init.lock().unwrap();
                if self.ready.load(Ordering::Acquire) == 0 {
                    self.encodings.fetch_add(1, Ordering::Relaxed);
                    self.words[0].store(anchor, Ordering::Relaxed);
                    self.words[1].store(anchor * 2, Ordering::Relaxed);
                    self.ready.store(1, Ordering::Release);
                }
            }
            [
                self.words[0].load(Ordering::Relaxed),
                self.words[1].load(Ordering::Relaxed),
            ]
        }
    }

    /// The pin a `ReadSnapshot` holds on its `DiskVersion`.
    struct VersionPin(Arc<AtomicUsize>);

    impl Drop for VersionPin {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }

    struct Prepared {
        anchor: u64,
        node: LazyNode,
        page: usize,
        _pin: VersionPin,
    }

    let recycled = Witness::new();
    let held_back = Witness::new();
    let proved_after_publish = Witness::new();

    let builder = s9_loom_builder(Some(3));
    {
        let (recycled, held_back) = (recycled.clone(), held_back.clone());
        let proved_after_publish = proved_after_publish.clone();
        builder.check(move || {
            let pages = Arc::new([AtomicU64::new(LEAF), AtomicU64::new(0)]);
            // `(generation, page)` of the published version, and the pins on generation 1.
            let published = Arc::new(Mutex::new((1u64, 0usize)));
            let gen1_pins = Arc::new(AtomicUsize::new(1));

            let page = published.lock().unwrap().1;
            let prepared = Arc::new(Prepared {
                anchor: ANCHOR,
                node: LazyNode {
                    ready: AtomicUsize::new(0),
                    init: Mutex::new(()),
                    words: [AtomicU64::new(0), AtomicU64::new(0)],
                    encodings: AtomicUsize::new(0),
                },
                page,
                _pin: VersionPin(gen1_pins.clone()),
            });

            let provers: Vec<_> = (0..2)
                .map(|_| {
                    let (prepared, pages) = (prepared.clone(), pages.clone());
                    let published = published.clone();
                    let proved_after_publish = proved_after_publish.clone();
                    thread::spawn(move || {
                        let node = prepared.node.get_or_init(prepared.anchor);
                        assert_eq!(node, [ANCHOR, ANCHOR * 2], "torn or foreign branch node");
                        if published.lock().unwrap().0 == 2 {
                            proved_after_publish.inc();
                        }
                        let leaf = pages[prepared.page].load(Ordering::Acquire);
                        assert_eq!(leaf, LEAF, "proof read a recycled page");
                        assert_eq!(prepared.node.encodings.load(Ordering::Relaxed), 1);
                    })
                })
                .collect();
            drop(prepared);

            let checkpointer = {
                let (pages, published) = (pages.clone(), published.clone());
                let gen1_pins = gen1_pins.clone();
                let (recycled, held_back) = (recycled.clone(), held_back.clone());
                thread::spawn(move || {
                    pages[1].store(LEAF + 1, Ordering::Release);
                    *published.lock().unwrap() = (2, 1);
                    // No new pin on generation 1 can appear once it is no longer published.
                    if gen1_pins.load(Ordering::Acquire) == 0 {
                        pages[0].store(RECYCLED, Ordering::Release);
                        recycled.inc();
                    } else {
                        held_back.inc();
                    }
                })
            };
            for prover in provers {
                prover.join().unwrap();
            }
            checkpointer.join().unwrap();
            assert_eq!(gen1_pins.load(Ordering::Acquire), 0, "leaked snapshot pin");
        });
    }
    assert!(
        recycled.get() > 0,
        "the page must be recycled once unpinned"
    );
    assert!(held_back.get() > 0, "the pin must hold the page back");
    assert!(
        proved_after_publish.get() > 0,
        "a prover must run after generation 2 is published"
    );
}

/// How the modelled `bulk_load` ends.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LoadEnd {
    Commits,
    SyncFails,
    /// Planted bug: records are indexed as they are written, before the sync.
    PublishesEarly,
    /// Planted bug: synced records are indexed one shard at a time, each lock released before the
    /// next is taken.
    PublishesShardByShard,
}

/// How the modelled reader looks up the two records of a load, which sit in different shards.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LoadReader {
    /// One after the other, as separate `CodeSlab::get` calls.
    Gets([usize; 2]),
    /// Under both shard locks at once, as `CodeSlab::index_read_guards` does.
    BothShards,
}

/// S9 Proof 8 (`CodeSlab::bulk_load`, `put` and `get` in `src/code_slab.rs`):
///
/// Default CI bound: `preemption_bound = Some(3)` (override via `LOOM_MAX_PREEMPTIONS`).
///
/// The loader holds the writer lock throughout, looks each record up under a shard's read lock,
/// writes and syncs both records and only then indexes them, under the write locks of both their
/// shards. Its source reads the slab from inside the load. Meanwhile one thread reads and another
/// appends a record of its own.
///
/// Record bytes and the synced length are written with `Relaxed`, so a reader sees them only
/// through the shard lock that published their offset.
///
/// Visibility is all or nothing: a reader holding both shards finds both records or neither, and
/// one that finds either record finds the other afterwards.
fn run_bulk_load_model(end: LoadEnd, reads: LoadReader) {
    use loom::sync::RwLock;

    const OLD: usize = 0;
    let bytes_of = |code: usize| 100 + code as u64;

    struct Writer {
        write_offset: usize,
        tainted: bool,
    }

    struct Slab {
        writer: Mutex<Writer>,
        /// Shard `i` maps code `i` to its record's offset.
        index: [RwLock<Option<usize>>; 4],
        records: [AtomicU64; 4],
        synced_len: AtomicU64,
    }

    impl Slab {
        /// `CodeSlab::get`: shard read lock, then the file, never the writer lock.
        fn get(&self, code: usize) -> Option<(usize, u64)> {
            let offset = (*self.index[code].read().unwrap())?;
            Some((offset, self.records[offset].load(Ordering::Relaxed)))
        }
    }

    let read_during_load = Witness::new();
    let saw_loaded = Witness::new();
    let saw_nothing = Witness::new();
    let put_before = Witness::new();
    let put_after = Witness::new();
    let put_refused = Witness::new();

    let builder = s9_loom_builder(Some(3));
    {
        let read_during_load = read_during_load.clone();
        let (saw_loaded, saw_nothing) = (saw_loaded.clone(), saw_nothing.clone());
        let (put_before, put_after) = (put_before.clone(), put_after.clone());
        let put_refused = put_refused.clone();
        builder.check(move || {
            let slab = Arc::new(Slab {
                writer: Mutex::new(Writer {
                    write_offset: 1,
                    tainted: false,
                }),
                index: [
                    RwLock::new(Some(0)),
                    RwLock::new(None),
                    RwLock::new(None),
                    RwLock::new(None),
                ],
                records: [
                    AtomicU64::new(bytes_of(OLD)),
                    AtomicU64::new(0),
                    AtomicU64::new(0),
                    AtomicU64::new(0),
                ],
                synced_len: AtomicU64::new(1),
            });

            let loader = {
                let slab = slab.clone();
                let read_during_load = read_during_load.clone();
                thread::spawn(move || {
                    let mut ws = slab.writer.lock().unwrap();
                    let start = ws.write_offset;
                    let mut staged = Vec::new();
                    for code in [1usize, 2] {
                        // The source reads the slab it is loading into.
                        assert_eq!(slab.get(OLD), Some((0, bytes_of(OLD))));
                        read_during_load.inc();
                        assert!(slab.index[code].read().unwrap().is_none());
                        let offset = start + staged.len();
                        slab.records[offset].store(bytes_of(code), Ordering::Relaxed);
                        if end == LoadEnd::PublishesEarly {
                            *slab.index[code].write().unwrap() = Some(offset);
                        }
                        staged.push((code, offset));
                    }
                    if end == LoadEnd::SyncFails {
                        for &(_, offset) in &staged {
                            slab.records[offset].store(0, Ordering::Relaxed);
                        }
                        ws.tainted = true;
                        return;
                    }
                    ws.write_offset = start + staged.len();
                    slab.synced_len
                        .store(ws.write_offset as u64, Ordering::Relaxed);
                    if end == LoadEnd::PublishesShardByShard {
                        for (code, offset) in staged {
                            *slab.index[code].write().unwrap() = Some(offset);
                        }
                        return;
                    }
                    // `index_write_guards`: every touched shard, in ascending order.
                    let mut guards: Vec<_> = staged
                        .iter()
                        .map(|&(code, _)| slab.index[code].write().unwrap())
                        .collect();
                    for (guard, (_, offset)) in guards.iter_mut().zip(staged) {
                        **guard = Some(offset);
                    }
                    // The first shard is released first, like the elements of an array.
                    guards.into_iter().for_each(drop);
                })
            };

            let reader = {
                let slab = slab.clone();
                let saw_loaded = saw_loaded.clone();
                let saw_nothing = saw_nothing.clone();
                thread::spawn(move || {
                    let check = |code: usize, found: Option<(usize, u64)>| {
                        let Some((offset, bytes)) = found else {
                            return false;
                        };
                        assert_eq!(bytes, bytes_of(code), "read a record before its bytes");
                        assert!(
                            (offset as u64) < slab.synced_len.load(Ordering::Relaxed),
                            "read a record before it was synced"
                        );
                        true
                    };
                    let [first, second] = match reads {
                        LoadReader::Gets(codes) => codes.map(|code| check(code, slab.get(code))),
                        LoadReader::BothShards => {
                            let guards = [1usize, 2].map(|code| slab.index[code].read().unwrap());
                            let found = [1usize, 2].map(|code| {
                                let offset = *guards[code - 1];
                                offset.map(|o| (o, slab.records[o].load(Ordering::Relaxed)))
                            });
                            assert_eq!(
                                found[0].is_some(),
                                found[1].is_some(),
                                "a load is visible in part"
                            );
                            [check(1, found[0]), check(2, found[1])]
                        }
                    };
                    assert!(!first || second, "a load is visible in part");
                    if first {
                        saw_loaded.inc();
                    } else {
                        saw_nothing.inc();
                    }
                    assert!(check(OLD, slab.get(OLD)), "a stored record disappeared");
                })
            };

            let putter = {
                let slab = slab.clone();
                let (put_before, put_after) = (put_before.clone(), put_after.clone());
                let put_refused = put_refused.clone();
                thread::spawn(move || {
                    let mut ws = slab.writer.lock().unwrap();
                    if ws.tainted {
                        put_refused.inc();
                        return;
                    }
                    let offset = ws.write_offset;
                    assert!(offset == 1 || offset == 3, "append inside a running load");
                    if offset == 1 {
                        put_before.inc();
                    } else {
                        put_after.inc();
                    }
                    slab.records[offset].store(bytes_of(3), Ordering::Relaxed);
                    ws.write_offset = offset + 1;
                    *slab.index[3].write().unwrap() = Some(offset);
                })
            };

            loader.join().unwrap();
            reader.join().unwrap();
            putter.join().unwrap();

            let loaded = [slab.get(1), slab.get(2)];
            if end == LoadEnd::SyncFails {
                assert_eq!(loaded, [None, None], "a failed load indexes nothing");
            } else {
                let offsets: Vec<usize> = (0..4).map(|c| slab.get(c).unwrap().0).collect();
                let mut distinct = offsets.clone();
                distinct.sort_unstable();
                assert_eq!(distinct, [0, 1, 2, 3], "records overlap: {offsets:?}");
                for code in 0..4 {
                    assert_eq!(slab.get(code).unwrap().1, bytes_of(code));
                }
            }
        });
    }
    assert!(read_during_load.get() > 0);
    assert!(put_before.get() > 0, "a put must win the writer lock first");
    assert!(saw_nothing.get() > 0, "a reader must run before the load");
    if end == LoadEnd::SyncFails {
        assert_eq!(saw_loaded.get(), 0);
        assert!(
            put_refused.get() > 0,
            "a put after the failed sync is refused"
        );
    } else {
        assert!(saw_loaded.get() > 0, "a reader must see loaded records");
        assert!(put_after.get() > 0, "a put must follow the load");
    }
}

#[test]
fn loom_s9_code_slab_bulk_load_publishes_synced_records_at_once() {
    run_bulk_load_model(LoadEnd::Commits, LoadReader::BothShards);
}

#[test]
fn loom_s9_code_slab_bulk_load_is_whole_for_readers_in_either_order() {
    for codes in [[1, 2], [2, 1]] {
        run_bulk_load_model(LoadEnd::Commits, LoadReader::Gets(codes));
    }
}

#[test]
fn loom_s9_code_slab_bulk_load_with_a_failed_sync_publishes_nothing() {
    run_bulk_load_model(LoadEnd::SyncFails, LoadReader::BothShards);
}

#[test]
#[should_panic(expected = "read a record before")]
fn loom_s9_code_slab_model_catches_early_publication() {
    run_bulk_load_model(LoadEnd::PublishesEarly, LoadReader::Gets([2, 1]));
}

#[test]
#[should_panic(expected = "a load is visible in part")]
fn loom_s9_code_slab_model_catches_shard_by_shard_publication_across_both_shards() {
    run_bulk_load_model(LoadEnd::PublishesShardByShard, LoadReader::BothShards);
}

#[test]
#[should_panic(expected = "a load is visible in part")]
fn loom_s9_code_slab_model_catches_shard_by_shard_publication_across_gets() {
    run_bulk_load_model(LoadEnd::PublishesShardByShard, LoadReader::Gets([1, 2]));
}
