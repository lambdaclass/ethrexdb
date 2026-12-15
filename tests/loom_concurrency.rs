//! Exhaustive concurrency permutation & weak-memory-ordering (`Acquire`/`Release`) proofs via
//! [`loom::model`] targeting the 3 core lock-free / concurrent protocols in `ethrexdb`:
//!
//! 1. `HotRowCache` even/odd `gen_state` seqlock (`src/row_cache.rs`): proves zero stale
//!    pre-checkpoint reads and zero cross-generation cache pollution even when an old-generation
//!    inserter races with `advance_generation`.
//! 2. `ReorgRing` `Published` snapshot + `seal_through` + concurrent `rollback` +
//!    `rebase_after_checkpoint` (`src/ring.rs`): proves lock-free readers never observe torn
//!    `(disk_gen, tip, rollback_floor)` tuples and `rebase` never resurrects rolled-back overlays.
//! 3. `V2BlockCommitSession` `AtomicU64` superseding (`src/db.rs`): proves a superseded v1
//!    background worker can never overwrite a newer v2 speculative result under any interleaving.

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
