//! Small v6 history checks using the same model as the crash tests.
use super::*;
use ethrexdb::{InjectedFault, ReadSnapshot, sim::SimRng};
use std::sync::{
    Barrier,
    atomic::{AtomicUsize, Ordering},
};

#[derive(Clone, Debug, PartialEq, Eq)]
struct View {
    block: BlockId,
    values: [Option<U256>; 3],
}

impl View {
    fn expected(m: &Model) -> Self {
        Self {
            block: m.block,
            values: [0, 1, 42].map(|i| m.slots.get(&(owner(), slot(i))).copied()),
        }
    }
    fn read(s: &ReadSnapshot) -> Self {
        Self {
            block: s.block(),
            values: [0, 1, 42].map(|i| s.storage(owner(), slot(i)).unwrap()),
        }
    }
}

// A single writer changes the head exactly once per history. There must be
// one cut in its interval separating every old read from every new read.
// This also rules out a completed new read followed by a later old read.
#[derive(Debug)]
struct Read {
    start: usize,
    end: usize,
    view: View,
}
fn linearizable(old: &View, new: &View, write: (usize, usize), reads: &[Read]) -> bool {
    let (mut low, mut high) = write;
    for r in reads {
        if r.view == *old {
            low = low.max(r.start);
        } else if r.view == *new {
            high = high.min(r.end);
        } else {
            return false;
        }
    }
    low < high
}

fn race(db: &Database, old: &Model, change: impl FnOnce() -> Model) -> Model {
    let pinned = db.begin_read(At::Head).unwrap();
    let clock = AtomicUsize::new(0);
    let tick = || clock.fetch_add(1, Ordering::SeqCst);
    let read = || {
        let start = tick();
        let snap = db.begin_read(At::Head).unwrap();
        let end = tick(); // Snapshot acquisition is the operation under test.
        Read {
            start,
            end,
            view: View::read(&snap),
        }
    };
    let gate = Barrier::new(3);
    let mut reads = vec![read()];
    let (new, interval) = std::thread::scope(|scope| {
        let readers = [(); 2].map(|_| {
            scope.spawn(|| {
                gate.wait();
                (0..8).map(|_| read()).collect::<Vec<_>>()
            })
        });
        gate.wait();
        let start = tick();
        let new = change();
        let end = tick();
        for t in readers {
            reads.extend(t.join().unwrap());
        }
        (new, (start, end))
    });
    reads.push(read());
    assert_eq!(View::read(&pinned), View::expected(old));
    assert!(
        linearizable(
            &View::expected(old),
            &View::expected(&new),
            interval,
            &reads
        ),
        "write={interval:?} reads={reads:?}"
    );
    new
}

#[test]
fn jepsen_style_v6_snapshot_histories_across_fork_switches() {
    let (media, base) = seed();
    let db = Database::open(Arc::new(media), config().cache_bytes(1 << 20)).unwrap();
    db.build_leaf_directory().unwrap();
    for op in OPS {
        let (expected, update) = base.prepare(op);
        let fork = race(&db, &base, || {
            assert_eq!(
                db.commit_flat_v2(update).unwrap().visible.block,
                expected.block
            );
            expected
        });
        race(&db, &fork, || {
            assert!(db.rollback_if_head(fork.block).unwrap());
            base.clone()
        });
    }
    // Negative controls for a stale read, a real-time inversion and a torn view.
    let old = View::expected(&base);
    let new = View::expected(&base.apply(&db, Op::Wipe));
    let read = |start, view: &View| Read {
        start,
        end: start + 1,
        view: view.clone(),
    };
    assert!(!linearizable(&old, &new, (1, 3), &[read(4, &old)]));
    assert!(!linearizable(
        &old,
        &new,
        (1, 8),
        &[read(2, &new), read(5, &old)]
    ));
    let mut torn = new.clone();
    torn.values = old.values;
    assert!(!linearizable(&old, &new, (1, 5), &[read(2, &torn)]));
}

#[test]
fn same_seed_across_configurations_must_make_durable_progress_after_faults() {
    // Bound a stalled retry or drain. The clock is a watchdog only, never
    // an input to the generated operation history.
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        run_profiles();
        tx.send(()).unwrap();
    });
    match rx.recv_timeout(std::time::Duration::from_secs(120)) {
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            panic!("v6 recovery did not drain in 120s")
        }
        _ => worker.join().unwrap(),
    }
}

fn run_profiles() {
    // Generate once, before choosing any physical configuration. Each
    // history contains every fault type and a final fault-free suffix.
    let (media, base) = seed();
    for seed in 0..12 {
        let mut rng = SimRng::new(seed);
        let ops: Vec<_> = (0..12).map(|_| OPS[rng.gen_range(OPS.len())]).collect();
        let mut reference = None;
        for (name, cfg) in [
            ("uncached", config()),
            (
                "tiny",
                config().cache_bytes(32 << 10).row_cache_bytes(4 << 10),
            ),
            (
                "indexed",
                config().cache_bytes(4 << 20).row_cache_bytes(1 << 20),
            ),
        ] {
            eprintln!("seed={seed} profile={name} ops={ops:?}");
            let store = Arc::new(media.crash_drop_all_unsynced());
            let db = Database::open(store.clone(), cfg).unwrap();
            if name == "indexed" {
                db.build_leaf_directory().unwrap();
            }
            let mut state = base.clone();
            let mut history = vec![];
            for (step, &op) in ops.iter().enumerate() {
                let next = state.apply(&db, op);
                if step < 9 {
                    match (seed as usize + step) % 3 {
                        0 => store.set_offline(true),
                        1 => store.push_write_fault(Some(InjectedFault::NoSpace)),
                        _ => {
                            store.push_sync_fault(Some(InjectedFault::IoError("first sync".into())))
                        }
                    }
                    assert!(db.checkpoint_through(next.block.hash).is_err());
                    assert_eq!(db.durable_head().block, state.block);
                    store.set_offline(false);
                    store.clear_faults();
                }
                // No restart to rescue a stuck writer. Even the first retry
                // has to succeed once a pre-publication fault has cleared.
                let durable = db.checkpoint_through(next.block.hash).unwrap();
                assert_eq!(durable.block, next.block);
                let observed = View::read(&db.begin_read(At::Head).unwrap());
                assert_eq!(observed, View::expected(&next));
                history.push((observed, durable));
                state = next;
            }
            db.wait_idle().unwrap();
            assert_eq!(db.pending_sealed_count(), 0);
            assert_eq!(db.soundness_runtime_counters(), (0, 0));
            state.check_recovery(store.crash_drop_all_unsynced(), true);
            if let Some(expected) = &reference {
                assert_eq!(&history, expected);
            } else {
                reference = Some(history);
            }
        }
    }
}
