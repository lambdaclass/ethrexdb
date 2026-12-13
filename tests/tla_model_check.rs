//! Exhaustive BFS Formal State-Space Model Checker mirroring `specs/DoubleRootAndEpochAlloc.tla`
//! and `specs/AsyncCheckpointAndReorg.tla` 1-to-1 in pure Rust!
//!
//! Explores **100% of reachable states** on every `cargo test --release` run (zero external JVM
//! dependency required!) and mathematically proves every TLA+ safety invariant:
//! - `DoubleRootAndEpochAlloc`: `AtLeastOneValidRoot`, `CrashRecoverability`, `ReaderPinSafety`,
//!   `NoPrematurePageReuse`, `ZeroPageLeaks` across arbitrary power cuts, torn roots, and MVCC pins.
//! - `AsyncCheckpointAndReorg`: `RollbackFloorSafety`, `InFlightBoundedByFloor`,
//!   `CleanShutdownNoStrandedWork`, and zero unintended deadlocks across commits, rollbacks,
//!   offline storage toggles, transient retries, and clean shutdown.

use std::collections::{HashSet, VecDeque};

// ============================================================================
// Model 1: specs/DoubleRootAndEpochAlloc.tla (exhaustive BFS over bitsets)
// ============================================================================

const MAX_PAGES: u32 = 8; // PageIds = 2..=8 (bit i represents page i)
const MAX_GEN: u8 = 5;

#[inline]
fn bit(p: u32) -> u16 {
    1u16 << p
}

#[inline]
fn universe_mask(next_id: u32) -> u16 {
    let mut m = 0u16;
    for p in 2..next_id {
        m |= bit(p);
    }
    m
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RootRec {
    valid: bool,
    generation: u8,
    tree: u16,
    next_id: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum AllocPhase {
    Idle,
    WritingOrdinary,
    Synced1,
    WritingRoot,
    Crashed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DoubleRootState {
    durable_pages: u16,
    durable_root: [RootRec; 2],
    pending_pages: u16,
    pending_root_slot: i8, // -1, 0, or 1
    pending_root_val: RootRec,
    phase: AllocPhase,
    cur_gen: u8,
    next_id: u32,
    free_set: u16,
    quarantine: [u8; 10], // death_gen per page ID 0..10 (0 = not quarantined)
    staged_new: u16,
    staged_retired: u16,
    reader_pin: [i8; 2], // -1 = idle, else pinned gen
    reader_pages: [u16; 2],
}

impl DoubleRootState {
    fn init() -> Self {
        let invalid = RootRec {
            valid: false,
            generation: 0,
            tree: 0,
            next_id: 2,
        };
        Self {
            durable_pages: bit(2),
            durable_root: [
                RootRec {
                    valid: true,
                    generation: 0,
                    tree: bit(2),
                    next_id: 3,
                },
                invalid,
            ],
            pending_pages: 0,
            pending_root_slot: -1,
            pending_root_val: invalid,
            phase: AllocPhase::Idle,
            cur_gen: 0,
            next_id: 3,
            free_set: 0,
            quarantine: [0; 10],
            staged_new: 0,
            staged_retired: 0,
            reader_pin: [-1, -1],
            reader_pages: [0, 0],
        }
    }

    fn active_slot(&self) -> usize {
        (self.cur_gen as usize) & 1
    }

    fn alt_slot(&self) -> usize {
        ((self.cur_gen as usize) + 1) & 1
    }

    fn quarantined_mask(&self) -> u16 {
        let mut m = 0u16;
        for p in 2..=MAX_PAGES {
            if self.quarantine[p as usize] > 0 {
                m |= bit(p);
            }
        }
        m
    }

    fn min_reader_gen(&self) -> u8 {
        let mut min_g = self.cur_gen + 1;
        for &pin in &self.reader_pin {
            if pin >= 0 {
                min_g = min_g.min(pin as u8);
            }
        }
        min_g
    }

    fn check_invariants(&self) {
        // 1. AtLeastOneValidRoot
        assert!(
            self.durable_root[0].valid || self.durable_root[1].valid,
            "AtLeastOneValidRoot violated: {self:?}"
        );

        // 2. CrashRecoverability: every page in ANY valid durable root MUST already be durable!
        for s in 0..2 {
            if self.durable_root[s].valid {
                assert_eq!(
                    self.durable_root[s].tree & !self.durable_pages,
                    0,
                    "CrashRecoverability violated on slot {s}: {self:?}"
                );
            }
        }

        // 3. ReaderPinSafety: no live reader pin overlaps freeSet or stagedNewPages!
        for r in 0..2 {
            if self.reader_pin[r] >= 0 {
                assert_eq!(
                    self.reader_pages[r] & self.free_set,
                    0,
                    "ReaderPinSafety(freeSet) violated for reader {r}: {self:?}"
                );
                assert_eq!(
                    self.reader_pages[r] & self.staged_new,
                    0,
                    "ReaderPinSafety(stagedNew) violated for reader {r}: {self:?}"
                );
            }
        }

        // 4. NoPrematurePageReuse
        let active_tree = self.durable_root[self.active_slot()].tree;
        assert_eq!(
            active_tree & self.free_set,
            0,
            "NoPrematurePageReuse(active/free) violated: {self:?}"
        );
        assert_eq!(
            active_tree & self.staged_new,
            0,
            "NoPrematurePageReuse(active/staged) violated: {self:?}"
        );
        if self.phase != AllocPhase::Crashed && self.durable_root[self.alt_slot()].valid {
            assert_eq!(
                self.durable_root[self.alt_slot()].tree & self.staged_new,
                0,
                "NoPrematurePageReuse(alt/staged) violated: {self:?}"
            );
        }

        // 5. ZeroPageLeaks (exact pairwise-disjoint partition of [2, next_id) in Idle state)
        if self.phase == AllocPhase::Idle {
            let tree = active_tree;
            let qset = self.quarantined_mask();
            let univ = universe_mask(self.next_id);
            assert_eq!(
                tree | self.free_set | qset,
                univ,
                "ZeroPageLeaks(union != universe) violated: {self:?}"
            );
            assert_eq!(tree & self.free_set, 0, "ZeroPageLeaks(tree & free)");
            assert_eq!(tree & qset, 0, "ZeroPageLeaks(tree & qset)");
            assert_eq!(self.free_set & qset, 0, "ZeroPageLeaks(free & qset)");
        }
    }

    fn successors(&self) -> Vec<Self> {
        let mut out = Vec::new();

        // ReaderBegin / ReaderEnd
        for r in 0..2 {
            if self.phase != AllocPhase::Crashed && self.reader_pin[r] == -1 {
                let mut n = *self;
                n.reader_pin[r] = self.cur_gen as i8;
                n.reader_pages[r] = self.durable_root[self.active_slot()].tree;
                out.push(n);
            }
            if self.reader_pin[r] >= 0 {
                let mut n = *self;
                n.reader_pin[r] = -1;
                n.reader_pages[r] = 0;
                out.push(n);
            }
        }

        // PromoteQuarantine
        if self.phase == AllocPhase::Idle {
            let min_rg = self.min_reader_gen();
            let mut eligible = 0u16;
            for p in 2..=MAX_PAGES {
                let dg = self.quarantine[p as usize];
                if dg > 0 && dg + 2 <= self.cur_gen && dg < min_rg {
                    eligible |= bit(p);
                }
            }
            if eligible != 0 {
                let mut n = *self;
                n.free_set |= eligible;
                for p in 2..=MAX_PAGES {
                    if (eligible & bit(p)) != 0 {
                        n.quarantine[p as usize] = 0;
                    }
                }
                out.push(n);
            }
        }

        // StartCheckpointWriteOrdinary
        if self.phase == AllocPhase::Idle && self.cur_gen < MAX_GEN {
            let use_free = self.free_set != 0;
            if use_free || self.next_id <= MAX_PAGES {
                let pid = if use_free {
                    self.free_set.trailing_zeros()
                } else {
                    self.next_id
                };
                let old_tree = self.durable_root[self.active_slot()].tree;
                let retired_pid = old_tree.trailing_zeros();
                let mut n = *self;
                if use_free {
                    n.free_set &= !bit(pid);
                } else {
                    n.next_id += 1;
                }
                n.pending_pages |= bit(pid);
                n.staged_new = bit(pid);
                n.staged_retired = bit(retired_pid);
                n.phase = AllocPhase::WritingOrdinary;
                out.push(n);
            }
        }

        // SyncBarrier1
        if self.phase == AllocPhase::WritingOrdinary {
            let mut n = *self;
            n.durable_pages |= n.pending_pages;
            n.pending_pages = 0;
            n.phase = AllocPhase::Synced1;
            out.push(n);
        }

        // WriteAlternateRoot
        if self.phase == AllocPhase::Synced1 {
            let mut n = *self;
            let new_gen = self.cur_gen + 1;
            let new_tree =
                (self.durable_root[self.active_slot()].tree & !self.staged_retired) | self.staged_new;
            n.pending_root_slot = self.alt_slot() as i8;
            n.pending_root_val = RootRec {
                valid: true,
                generation: new_gen,
                tree: new_tree,
                next_id: self.next_id,
            };
            n.phase = AllocPhase::WritingRoot;
            out.push(n);
        }

        // SyncBarrier2
        if self.phase == AllocPhase::WritingRoot {
            let mut n = *self;
            let new_gen = self.cur_gen + 1;
            n.durable_root[self.pending_root_slot as usize] = self.pending_root_val;
            n.pending_root_slot = -1;
            n.cur_gen = new_gen;
            for p in 2..=MAX_PAGES {
                if (self.staged_retired & bit(p)) != 0 {
                    n.quarantine[p as usize] = new_gen;
                }
            }
            n.staged_new = 0;
            n.staged_retired = 0;
            n.phase = AllocPhase::Idle;
            out.push(n);
        }

        // PowerCut (3 outcomes for pending root: drops, persists cleanly, or tears!)
        if self.phase != AllocPhase::Crashed {
            for (clean, tear) in [(false, false), (true, false), (false, true)] {
                let mut n = *self;
                if self.pending_root_slot != -1 {
                    let s = self.pending_root_slot as usize;
                    if clean {
                        n.durable_root[s] = self.pending_root_val;
                    } else if tear {
                        n.durable_root[s] = RootRec {
                            valid: false,
                            generation: 0,
                            tree: 0,
                            next_id: 2,
                        };
                    }
                }
                n.pending_pages = 0;
                n.pending_root_slot = -1;
                n.phase = AllocPhase::Crashed;
                n.reader_pin = [-1, -1];
                n.reader_pages = [0, 0];
                out.push(n);
            }
        }

        // Recover
        if self.phase == AllocPhase::Crashed {
            let best_slot = match (self.durable_root[0].valid, self.durable_root[1].valid) {
                (true, false) => 0,
                (false, true) => 1,
                (true, true) => {
                    if self.durable_root[0].generation >= self.durable_root[1].generation {
                        0
                    } else {
                        1
                    }
                }
                (false, false) => panic!("both roots invalid during Recover!"),
            };
            let best = self.durable_root[best_slot];
            let dead = universe_mask(best.next_id) & !best.tree;
            let mut n = *self;
            n.cur_gen = best.generation;
            n.next_id = best.next_id;
            n.free_set = 0;
            n.quarantine = [0; 10];
            for p in 2..=MAX_PAGES {
                if (dead & bit(p)) != 0 {
                    // Quarantine dead pages at `best.generation` (matching ethrexdb's real
                    // `FreeListPage` quarantine reload so alternate root pages are never reused
                    // prematurely!).
                    n.quarantine[p as usize] = best.generation.max(1);
                }
            }
            n.staged_new = 0;
            n.staged_retired = 0;
            n.phase = AllocPhase::Idle;
            out.push(n);
        }

        out
    }
}

#[test]
fn tla_exhaustive_bfs_double_root_and_epoch_allocator() {
    let init = DoubleRootState::init();
    let mut visited: HashSet<DoubleRootState> = HashSet::new();
    let mut queue: VecDeque<DoubleRootState> = VecDeque::new();
    visited.insert(init);
    queue.push_back(init);

    let mut transitions = 0usize;
    let mut crashed_states = 0usize;
    let mut reused_states = 0usize;

    while let Some(st) = queue.pop_front() {
        st.check_invariants();
        if st.phase == AllocPhase::Crashed {
            crashed_states += 1;
        }
        if st.free_set != 0 && st.cur_gen >= 2 {
            reused_states += 1;
        }
        let nexts = st.successors();
        assert!(!nexts.is_empty(), "unexpected deadlock in DoubleRootState: {st:?}");
        for nxt in nexts {
            transitions += 1;
            if visited.insert(nxt) {
                queue.push_back(nxt);
            }
        }
    }

    assert!(
        visited.len() >= 1_000,
        "expected rich reachable state space, explored {}",
        visited.len()
    );
    assert!(crashed_states >= 100);
    assert!(reused_states >= 50);
    assert!(transitions > visited.len());
}

// ============================================================================
// Model 2: specs/AsyncCheckpointAndReorg.tla (exhaustive BFS)
// ============================================================================

const MAX_BLOCKS: u8 = 5;
const RING_CAP: u8 = 3;
const CHECKPOINT_LAG: u8 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ActorState {
    Idle,
    Flushing,
    Retrying,
    Stopped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct AsyncCkptState {
    durable_block: u8,
    tip: u8,
    rollback_floor: u8,
    worker_state: ActorState,
    in_flight_count: u8,
    storage_offline: bool,
    closing: bool,
    tainted: bool,
    stopped_clean: bool,
}

impl AsyncCkptState {
    fn init() -> Self {
        Self {
            durable_block: 0,
            tip: 0,
            rollback_floor: 0,
            worker_state: ActorState::Idle,
            in_flight_count: 0,
            storage_offline: false,
            closing: false,
            tainted: false,
            stopped_clean: false,
        }
    }

    fn check_invariants(&self) {
        // 1. RollbackFloorSafety
        assert!(
            self.rollback_floor <= self.tip && self.tip <= RING_CAP,
            "RollbackFloorSafety violated: {self:?}"
        );
        // 2. InFlightBoundedByFloor
        assert!(
            self.in_flight_count <= self.rollback_floor,
            "InFlightBoundedByFloor violated: {self:?}"
        );
        // 3. CleanShutdownNoStrandedWork
        if self.stopped_clean {
            assert_eq!(
                self.rollback_floor, 0,
                "CleanShutdownNoStrandedWork violated: {self:?}"
            );
        }
    }

    fn successors(&self) -> Vec<Self> {
        let mut out = Vec::new();

        // CommitBlock
        if !self.closing && !self.tainted && self.durable_block + self.tip < MAX_BLOCKS && self.tip < RING_CAP {
            let mut n = *self;
            let new_tip = self.tip + 1;
            n.tip = new_tip;
            if new_tip > CHECKPOINT_LAG {
                n.rollback_floor = self.rollback_floor.max(new_tip - CHECKPOINT_LAG);
            }
            out.push(n);
        }

        // Rollback
        if !self.closing && !self.tainted && self.tip > self.rollback_floor {
            for d in 1..=(self.tip - self.rollback_floor) {
                let mut n = *self;
                n.tip -= d;
                out.push(n);
            }
        }

        // ExplicitSeal
        if !self.closing && !self.tainted && self.tip > self.rollback_floor {
            let mut n = *self;
            n.rollback_floor = self.tip;
            out.push(n);
        }

        // ActorStartFlush
        if matches!(self.worker_state, ActorState::Idle | ActorState::Retrying)
            && !self.tainted
            && self.rollback_floor > 0
        {
            let mut n = *self;
            n.worker_state = ActorState::Flushing;
            n.in_flight_count = self.rollback_floor;
            out.push(n);
        }

        // ActorCompleteFlush
        if self.worker_state == ActorState::Flushing && !self.storage_offline {
            let mut n = *self;
            n.durable_block += self.in_flight_count;
            n.tip -= self.in_flight_count;
            n.rollback_floor -= self.in_flight_count;
            n.in_flight_count = 0;
            n.worker_state = ActorState::Idle;
            out.push(n);
        }

        // ActorTransientFailure
        if self.worker_state == ActorState::Flushing && self.storage_offline {
            let mut n = *self;
            n.in_flight_count = 0;
            n.worker_state = ActorState::Retrying;
            out.push(n);
        }

        // ToggleOffline
        {
            let mut n = *self;
            n.storage_offline = !self.storage_offline;
            out.push(n);
        }

        // RequestShutdown
        if !self.closing {
            let mut n = *self;
            n.closing = true;
            out.push(n);
        }

        // ActorStop
        if self.closing
            && matches!(self.worker_state, ActorState::Idle | ActorState::Retrying)
            && (self.rollback_floor == 0 || self.storage_offline || self.tainted)
        {
            let mut n = *self;
            n.worker_state = ActorState::Stopped;
            n.stopped_clean = !self.storage_offline && !self.tainted;
            out.push(n);
        }

        out
    }
}

#[test]
fn tla_exhaustive_bfs_async_checkpoint_and_reorg() {
    let init = AsyncCkptState::init();
    let mut visited: HashSet<AsyncCkptState> = HashSet::new();
    let mut queue: VecDeque<AsyncCkptState> = VecDeque::new();
    visited.insert(init);
    queue.push_back(init);

    let mut clean_stops = 0usize;
    let mut retries = 0usize;

    while let Some(st) = queue.pop_front() {
        st.check_invariants();
        if st.stopped_clean {
            clean_stops += 1;
        }
        if st.worker_state == ActorState::Retrying {
            retries += 1;
        }
        let nexts = st.successors();
        assert!(!nexts.is_empty(), "unexpected deadlock in AsyncCkptState: {st:?}");
        for nxt in nexts {
            if visited.insert(nxt) {
                queue.push_back(nxt);
            }
        }
    }

    assert!(
        visited.len() >= 200,
        "expected thorough AsyncCkptState exploration, got {}",
        visited.len()
    );
    assert!(clean_stops >= 10);
    assert!(retries >= 10);
}

// ============================================================================
// Model 3: specs/CompactionAndTailTruncate.tla (exhaustive BFS)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CompactTruncateState {
    file_pages: u32,
    durable_root: [RootRec; 2],
    cur_gen: u8,
    reader_pin: [i8; 2],
    reader_pages: [u16; 2],
    crashed: bool,
}

fn max_page_in_mask(mask: u16) -> u32 {
    if mask == 0 {
        2
    } else {
        15 - mask.leading_zeros()
    }
}

impl CompactTruncateState {
    fn init() -> Self {
        let invalid = RootRec {
            valid: false,
            generation: 0,
            tree: 0,
            next_id: 2,
        };
        Self {
            file_pages: 6,
            durable_root: [
                RootRec {
                    valid: true,
                    generation: 0,
                    tree: bit(2) | bit(5),
                    next_id: 6,
                },
                invalid,
            ],
            cur_gen: 0,
            reader_pin: [-1, -1],
            reader_pages: [0, 0],
            crashed: false,
        }
    }

    fn active_slot(&self) -> usize {
        (self.cur_gen as usize) & 1
    }

    fn alt_slot(&self) -> usize {
        ((self.cur_gen as usize) + 1) & 1
    }

    fn safe_truncate_target(&self) -> u32 {
        let r0 = if self.durable_root[0].valid {
            self.durable_root[0].next_id
        } else {
            2
        };
        let r1 = if self.durable_root[1].valid {
            self.durable_root[1].next_id
        } else {
            2
        };
        let mut target = r0.max(r1);
        for r in 0..2 {
            if self.reader_pin[r] >= 0 && self.reader_pages[r] != 0 {
                target = target.max(max_page_in_mask(self.reader_pages[r]) + 1);
            }
        }
        target
    }

    fn check_invariants(&self) {
        // 1. TruncateNeverClipsValidRoot
        for s in 0..2 {
            if self.durable_root[s].valid {
                assert!(
                    self.durable_root[s].next_id <= self.file_pages,
                    "TruncateNeverClipsValidRoot(next_id) violated on slot {s}: {self:?}"
                );
                let tree = self.durable_root[s].tree;
                assert!(
                    max_page_in_mask(tree) < self.file_pages,
                    "TruncateNeverClipsValidRoot(page) violated on slot {s}: {self:?}"
                );
                // 3. CompactionPreservesCardinality
                assert_eq!(tree.count_ones(), 2, "CompactionPreservesCardinality violated");
            }
        }
        // 2. TruncateNeverClipsLiveReader
        for r in 0..2 {
            if self.reader_pin[r] >= 0 && self.reader_pages[r] != 0 {
                assert!(
                    max_page_in_mask(self.reader_pages[r]) < self.file_pages,
                    "TruncateNeverClipsLiveReader violated for reader {r}: {self:?}"
                );
            }
        }
    }

    fn successors(&self) -> Vec<Self> {
        let mut out = Vec::new();
        if self.crashed {
            let best_slot = match (self.durable_root[0].valid, self.durable_root[1].valid) {
                (true, false) => 0,
                (false, true) => 1,
                (true, true) => {
                    if self.durable_root[0].generation >= self.durable_root[1].generation {
                        0
                    } else {
                        1
                    }
                }
                (false, false) => panic!("no valid root on recovery"),
            };
            let mut n = *self;
            n.cur_gen = self.durable_root[best_slot].generation;
            n.crashed = false;
            out.push(n);
            return out;
        }

        // ReaderBegin / ReaderEnd
        for r in 0..2 {
            if self.reader_pin[r] == -1 {
                let mut n = *self;
                n.reader_pin[r] = self.cur_gen as i8;
                n.reader_pages[r] = self.durable_root[self.active_slot()].tree;
                out.push(n);
            } else {
                let mut n = *self;
                n.reader_pin[r] = -1;
                n.reader_pages[r] = 0;
                out.push(n);
            }
        }

        // CompactRelocate
        if self.cur_gen < 4 {
            let active_tree = self.durable_root[self.active_slot()].tree;
            let alt_tree = if self.durable_root[self.alt_slot()].valid {
                self.durable_root[self.alt_slot()].tree
            } else {
                0
            };
            let forbidden = active_tree | alt_tree | self.reader_pages[0] | self.reader_pages[1];
            let src = max_page_in_mask(active_tree);
            let mut dst = None;
            for p in 2..src {
                if (forbidden & bit(p)) == 0 {
                    dst = Some(p);
                    break;
                }
            }
            if let Some(d) = dst {
                let new_tree = (active_tree & !bit(src)) | bit(d);
                let new_next_id = max_page_in_mask(new_tree) + 1;
                let new_gen = self.cur_gen + 1;
                let mut n = *self;
                n.durable_root[self.alt_slot()] = RootRec {
                    valid: true,
                    generation: new_gen,
                    tree: new_tree,
                    next_id: new_next_id,
                };
                n.cur_gen = new_gen;
                out.push(n);
            }

            // AdvanceCleanRoot
            let new_next_id = max_page_in_mask(active_tree) + 1;
            let new_gen = self.cur_gen + 1;
            let mut n = *self;
            n.durable_root[self.alt_slot()] = RootRec {
                valid: true,
                generation: new_gen,
                tree: active_tree,
                next_id: new_next_id,
            };
            n.cur_gen = new_gen;
            out.push(n);
        }

        // TruncateTail
        let safe_t = self.safe_truncate_target();
        if safe_t < self.file_pages {
            let mut n = *self;
            n.file_pages = safe_t;
            out.push(n);
        }

        // PowerCut
        {
            let mut n = *self;
            n.crashed = true;
            n.reader_pin = [-1, -1];
            n.reader_pages = [0, 0];
            out.push(n);
        }

        out
    }
}

#[test]
fn tla_exhaustive_bfs_compaction_and_tail_truncate() {
    let init = CompactTruncateState::init();
    let mut visited: HashSet<CompactTruncateState> = HashSet::new();
    let mut queue: VecDeque<CompactTruncateState> = VecDeque::new();
    visited.insert(init);
    queue.push_back(init);

    let mut shrunk_states = 0usize;
    while let Some(st) = queue.pop_front() {
        st.check_invariants();
        if st.file_pages < 6 {
            shrunk_states += 1;
        }
        let nexts = st.successors();
        assert!(!nexts.is_empty(), "deadlock in CompactTruncateState: {st:?}");
        for nxt in nexts {
            if visited.insert(nxt) {
                queue.push_back(nxt);
            }
        }
    }

    assert!(visited.len() >= 200, "explored {} states", visited.len());
    assert!(
        shrunk_states >= 20,
        "expected tail truncation states, got {shrunk_states}"
    );
}

/// Generic temporal liveness proof helper: given the complete reachable state graph `(states,
/// edges)` and a `is_good(state)` predicate (e.g. `Idle` / `!crashed`), performs a reverse BFS
/// from all good states and asserts that **100% of reachable states** have a finite path to a
/// good state (proving deadlock-freedom + zero livelock traps + eventual recovery!).
fn assert_always_eventually_good<S: Copy + Eq + std::hash::Hash + std::fmt::Debug>(
    edges: &[(S, Vec<S>)],
    is_good: impl Fn(&S) -> bool,
    model_name: &str,
) {
    let mut rev: std::collections::HashMap<S, Vec<S>> =
        std::collections::HashMap::with_capacity(edges.len());
    let mut can_reach_good: HashSet<S> = HashSet::new();
    let mut q: VecDeque<S> = VecDeque::new();

    for (u, succs) in edges {
        if is_good(u) && can_reach_good.insert(*u) {
            q.push_back(*u);
        }
        for v in succs {
            rev.entry(*v).or_default().push(*u);
        }
    }

    while let Some(v) = q.pop_front() {
        if let Some(preds) = rev.get(&v) {
            for &u in preds {
                if can_reach_good.insert(u) {
                    q.push_back(u);
                }
            }
        }
    }

    for (u, _) in edges {
        assert!(
            can_reach_good.contains(u),
            "{model_name}: LIVENESS violation — reachable state cannot ever reach a good/recovered state: {u:?}"
        );
    }
}

// ============================================================================
// Model 4: specs/FormatV4DualTreeCommit.tla (Safety + Liveness BFS Proof)
// ============================================================================

const V4_MAX_PAGES: u32 = 7; // PageIds = 2..=7
const V4_MAX_GEN: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct V4RootRec {
    valid: bool,
    generation: u8,
    phys_tree: u16,
    merkle_tree: u16,
    next_id: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum V4Phase {
    Idle,
    WritingTrees,
    Synced1,
    WritingRoot,
    Crashed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FormatV4State {
    durable_pages: u16,
    durable_root: [V4RootRec; 2],
    pending_pages: u16,
    pending_root_slot: i8,
    pending_root_val: V4RootRec,
    phase: V4Phase,
    cur_gen: u8,
    next_id: u32,
    free_set: u16,
    quarantine: [u8; 9],
    staged_phys: u16,
    staged_merkle: u16,
    staged_retired: u16,
    reader_pin: [i8; 2],
    reader_pages: [u16; 2],
}

impl FormatV4State {
    fn init() -> Self {
        let invalid = V4RootRec {
            valid: false,
            generation: 0,
            phys_tree: 0,
            merkle_tree: 0,
            next_id: 2,
        };
        Self {
            durable_pages: bit(2) | bit(3),
            durable_root: [
                V4RootRec {
                    valid: true,
                    generation: 0,
                    phys_tree: bit(2),
                    merkle_tree: bit(3),
                    next_id: 4,
                },
                invalid,
            ],
            pending_pages: 0,
            pending_root_slot: -1,
            pending_root_val: invalid,
            phase: V4Phase::Idle,
            cur_gen: 0,
            next_id: 4,
            free_set: 0,
            quarantine: [0; 9],
            staged_phys: 0,
            staged_merkle: 0,
            staged_retired: 0,
            reader_pin: [-1, -1],
            reader_pages: [0, 0],
        }
    }

    fn active_slot(&self) -> usize {
        (self.cur_gen as usize) & 1
    }

    fn alt_slot(&self) -> usize {
        ((self.cur_gen as usize) + 1) & 1
    }

    fn quarantined_mask(&self) -> u16 {
        let mut m = 0u16;
        for p in 2..=V4_MAX_PAGES {
            if self.quarantine[p as usize] > 0 {
                m |= bit(p);
            }
        }
        m
    }

    fn min_reader_gen(&self) -> u8 {
        let mut m = self.cur_gen + 1;
        for &pin in &self.reader_pin {
            if pin >= 0 {
                m = m.min(pin as u8);
            }
        }
        m
    }

    fn check_invariants(&self) {
        // 1. AtLeastOneValidRoot
        assert!(
            self.durable_root[0].valid || self.durable_root[1].valid,
            "V4 AtLeastOneValidRoot violated: {self:?}"
        );

        // 2. DualTreeDisjointness & 3. DualTreeCrashRecoverable
        for s in 0..2 {
            let r = self.durable_root[s];
            if r.valid {
                assert_eq!(
                    r.phys_tree & r.merkle_tree,
                    0,
                    "V4 DualTreeDisjointness violated on slot {s}: {self:?}"
                );
                assert_ne!(r.phys_tree, 0, "V4 empty phys_tree on valid slot {s}");
                assert_ne!(r.merkle_tree, 0, "V4 empty merkle_tree on valid slot {s}");
                assert_eq!(
                    (r.phys_tree | r.merkle_tree) & !self.durable_pages,
                    0,
                    "V4 DualTreeCrashRecoverable violated on slot {s}: {self:?}"
                );
            }
        }

        // 4. ReaderPinSafety
        for r in 0..2 {
            if self.reader_pin[r] >= 0 {
                assert_eq!(
                    self.reader_pages[r] & self.free_set,
                    0,
                    "V4 ReaderPinSafety(free) violated: {self:?}"
                );
                assert_eq!(
                    self.reader_pages[r] & (self.staged_phys | self.staged_merkle),
                    0,
                    "V4 ReaderPinSafety(staged) violated: {self:?}"
                );
            }
        }

        // 5. DualTreeZeroLeaks (on Idle)
        if self.phase == V4Phase::Idle {
            let active = self.durable_root[self.active_slot()];
            let live = active.phys_tree | active.merkle_tree;
            let q = self.quarantined_mask();
            assert_eq!(live & self.free_set, 0, "V4 live/free overlap: {self:?}");
            assert_eq!(live & q, 0, "V4 live/quarantine overlap: {self:?}");
            assert_eq!(self.free_set & q, 0, "V4 free/quarantine overlap: {self:?}");
            assert_eq!(
                live | self.free_set | q,
                universe_mask(self.next_id),
                "V4 DualTreeZeroLeaks violated: {self:?}"
            );
        }
    }

    fn successors(&self) -> Vec<Self> {
        let mut out = Vec::new();
        let invalid = V4RootRec {
            valid: false,
            generation: 0,
            phys_tree: 0,
            merkle_tree: 0,
            next_id: 2,
        };

        if self.phase == V4Phase::Crashed {
            let best_slot = if self.durable_root[0].valid && self.durable_root[1].valid {
                if self.durable_root[0].generation >= self.durable_root[1].generation {
                    0
                } else {
                    1
                }
            } else if self.durable_root[0].valid {
                0
            } else {
                1
            };
            let best = self.durable_root[best_slot];
            let alt = self.durable_root[1 - best_slot];
            let live = best.phys_tree | best.merkle_tree;
            let alt_keep = if alt.valid {
                (alt.phys_tree | alt.merkle_tree) & !live
            } else {
                0
            };
            let mut n = *self;
            n.cur_gen = best.generation;
            n.next_id = best.next_id;
            n.quarantine = [0; 9];
            for p in 2..=V4_MAX_PAGES {
                if (alt_keep & bit(p)) != 0 {
                    n.quarantine[p as usize] = best.generation.max(1);
                }
            }
            n.free_set = universe_mask(best.next_id) & !(live | alt_keep);
            n.phase = V4Phase::Idle;
            out.push(n);
            return out;
        }

        // Acquire / Release readers
        for r in 0..2 {
            if self.reader_pin[r] < 0 {
                let active = self.durable_root[self.active_slot()];
                let mut n = *self;
                n.reader_pin[r] = self.cur_gen as i8;
                n.reader_pages[r] = active.phys_tree | active.merkle_tree;
                out.push(n);
            } else {
                let mut n = *self;
                n.reader_pin[r] = -1;
                n.reader_pages[r] = 0;
                out.push(n);
            }
        }

        match self.phase {
            V4Phase::Idle => {
                if self.cur_gen < V4_MAX_GEN {
                    let mut avail: Vec<u32> = Vec::new();
                    for p in 2..=V4_MAX_PAGES {
                        if (self.free_set & bit(p)) != 0 {
                            avail.push(p);
                        }
                    }
                    if self.next_id <= V4_MAX_PAGES {
                        avail.push(self.next_id);
                    }
                    if self.next_id < V4_MAX_PAGES {
                        avail.push(self.next_id + 1);
                    }
                    // Pick first two distinct available pages deterministically (+ reversed pair)
                    // so physical_root and merkle_root exercise both free-reuse & bump allocation!
                    if avail.len() >= 2 {
                        let active = self.durable_root[self.active_slot()];
                        for &(p_new, m_new) in &[(avail[0], avail[1]), (avail[1], avail[0])] {
                            let used_free = (bit(p_new) | bit(m_new)) & self.free_set;
                            let max_a = p_new.max(m_new);
                            let new_next = if max_a >= self.next_id {
                                max_a + 1
                            } else {
                                self.next_id
                            };
                            if new_next <= V4_MAX_PAGES + 1 {
                                let mut n = *self;
                                n.free_set &= !used_free;
                                n.next_id = new_next;
                                n.staged_phys = bit(p_new);
                                n.staged_merkle = bit(m_new);
                                n.staged_retired = active.phys_tree | active.merkle_tree;
                                n.pending_pages |= bit(p_new) | bit(m_new);
                                n.phase = V4Phase::WritingTrees;
                                out.push(n);
                            }
                        }
                    }
                }
            }
            V4Phase::WritingTrees => {
                let mut n = *self;
                n.durable_pages |= n.pending_pages;
                n.pending_pages = 0;
                n.phase = V4Phase::Synced1;
                out.push(n);
            }
            V4Phase::Synced1 => {
                let mut n = *self;
                n.pending_root_slot = self.alt_slot() as i8;
                n.pending_root_val = V4RootRec {
                    valid: true,
                    generation: self.cur_gen + 1,
                    phys_tree: self.staged_phys,
                    merkle_tree: self.staged_merkle,
                    next_id: self.next_id,
                };
                n.phase = V4Phase::WritingRoot;
                out.push(n);
            }
            V4Phase::WritingRoot => {
                let new_gen = self.cur_gen + 1;
                let mut n = *self;
                n.durable_root[self.pending_root_slot as usize] = self.pending_root_val;
                n.pending_root_slot = -1;
                n.pending_root_val = invalid;
                n.cur_gen = new_gen;
                for p in 2..=V4_MAX_PAGES {
                    if (self.staged_retired & bit(p)) != 0 {
                        n.quarantine[p as usize] = new_gen;
                    }
                }
                let safe_floor = self.min_reader_gen().min(new_gen);
                for p in 2..=V4_MAX_PAGES {
                    if n.quarantine[p as usize] > 0 && n.quarantine[p as usize] < safe_floor {
                        n.quarantine[p as usize] = 0;
                        n.free_set |= bit(p);
                    }
                }
                n.staged_phys = 0;
                n.staged_merkle = 0;
                n.staged_retired = 0;
                n.phase = V4Phase::Idle;
                out.push(n);
            }
            V4Phase::Crashed => unreachable!(),
        }

        // Crash at ANY barrier (with optional persisted or torn alternate root!)
        for &(persist_root, tear_root) in &[(false, false), (true, false), (false, true)] {
            let mut n = *self;
            if self.phase == V4Phase::WritingRoot && self.pending_root_slot >= 0 {
                let s = self.pending_root_slot as usize;
                if tear_root {
                    n.durable_root[s] = invalid;
                } else if persist_root {
                    n.durable_root[s] = self.pending_root_val;
                }
            }
            n.pending_pages = 0;
            n.pending_root_slot = -1;
            n.pending_root_val = invalid;
            n.staged_phys = 0;
            n.staged_merkle = 0;
            n.staged_retired = 0;
            n.reader_pin = [-1, -1];
            n.reader_pages = [0, 0];
            n.phase = V4Phase::Crashed;
            out.push(n);
        }

        out
    }
}

#[test]
fn tla_exhaustive_bfs_format_v4_dual_tree_commit() {
    let init = FormatV4State::init();
    let mut visited: HashSet<FormatV4State> = HashSet::new();
    let mut queue: VecDeque<FormatV4State> = VecDeque::new();
    let mut edges: Vec<(FormatV4State, Vec<FormatV4State>)> = Vec::new();
    visited.insert(init);
    queue.push_back(init);

    let mut crashed_states = 0usize;
    let mut max_gen_seen = 0u8;
    while let Some(st) = queue.pop_front() {
        st.check_invariants();
        if st.phase == V4Phase::Crashed {
            crashed_states += 1;
        }
        max_gen_seen = max_gen_seen.max(st.cur_gen);
        let nexts = st.successors();
        assert!(!nexts.is_empty(), "deadlock in FormatV4State: {st:?}");
        for &nxt in &nexts {
            if visited.insert(nxt) {
                queue.push_back(nxt);
            }
        }
        edges.push((st, nexts));
    }

    assert_always_eventually_good(
        &edges,
        |s| s.phase == V4Phase::Idle,
        "FormatV4DualTreeCommit",
    );
    assert!(visited.len() >= 1_000, "explored {} states", visited.len());
    assert!(crashed_states >= 100);
    assert_eq!(max_gen_seen, V4_MAX_GEN);
}

// ============================================================================
// Model 5: specs/StorageFilterAndWipeCoherence.tla (Safety + Liveness Proof)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FilterCkptPhase {
    Idle,
    FilterUpdated,
    InvalidatingCache,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FilterWipeState {
    disk_gen: u8,
    disk_owner_gen: u8,
    disk_slot_gen: [u8; 2],
    disk_slot_val: [u8; 2],
    overlay_len: u8,
    ov_owner_gen: u8,
    ov_wiped: bool,
    ov_slots: [i8; 2], // -1 = untouched, 0 = deleted, 1..2 = written
    filter_bits: u8,   // bitmask over slots 0..2
    row_seqlock: u8,
    row_cached_gen: [u8; 2],
    row_cached_val: [u8; 2],
    ckpt_phase: FilterCkptPhase,
    next_block: u8,
}

impl FilterWipeState {
    fn init() -> Self {
        Self {
            disk_gen: 0,
            disk_owner_gen: 1,
            disk_slot_gen: [0, 0],
            disk_slot_val: [0, 0],
            overlay_len: 0,
            ov_owner_gen: 0,
            ov_wiped: false,
            ov_slots: [-1, -1],
            filter_bits: 0,
            row_seqlock: 0,
            row_cached_gen: [0, 0],
            row_cached_val: [0, 0],
            ckpt_phase: FilterCkptPhase::Idle,
            next_block: 1,
        }
    }

    fn disk_logical_val(&self, s: usize) -> u8 {
        if self.disk_slot_gen[s] == self.disk_owner_gen {
            self.disk_slot_val[s]
        } else {
            0
        }
    }

    fn check_invariants(&self) {
        // 1. ZeroFalseNegatives: EVERY live durable disk slot MUST have its bit set in `.sflt`!
        for s in 0..2 {
            if self.disk_logical_val(s) > 0 {
                assert_ne!(
                    self.filter_bits & (1u8 << s),
                    0,
                    "StorageFilter ZeroFalseNegatives violated on slot {s}: {self:?}"
                );
            }
        }

        // 2. WipeGenerationMonotonicity
        for s in 0..2 {
            if self.disk_slot_gen[s] > 0 {
                assert!(
                    self.disk_slot_gen[s] <= self.disk_owner_gen,
                    "WipeGenerationMonotonicity violated on slot {s}: {self:?}"
                );
            }
        }

        // 3. RowCacheSeqlockSoundness
        if self.row_seqlock == self.disk_gen * 2 {
            for s in 0..2 {
                if self.row_cached_gen[s] == self.disk_owner_gen {
                    assert_eq!(
                        self.row_cached_val[s],
                        self.disk_logical_val(s),
                        "RowCacheSeqlockSoundness violated on slot {s}: {self:?}"
                    );
                }
            }
        }
    }

    fn successors(&self) -> Vec<Self> {
        let mut out = Vec::new();
        const MAX_BLOCK: u8 = 4;

        // Reader populates HotRowCache when seqlock is even and matches disk_gen.
        if self.row_seqlock == self.disk_gen * 2 {
            for s in 0..2 {
                let mut n = *self;
                n.row_cached_gen[s] = self.disk_owner_gen;
                n.row_cached_val[s] = self.disk_logical_val(s);
                out.push(n);
            }
        }

        match self.ckpt_phase {
            FilterCkptPhase::Idle => {
                if self.overlay_len < 2 && self.next_block <= MAX_BLOCK {
                    for s in 0..2 {
                        for v in 0..=2i8 {
                            // CommitWrite
                            let mut n = *self;
                            n.overlay_len += 1;
                            n.ov_slots[s] = v;
                            n.next_block += 1;
                            out.push(n);

                            // CommitWipeAndRecreate
                            let mut w = *self;
                            let base_g = self.ov_owner_gen.max(self.disk_owner_gen);
                            let new_inc = base_g.max(self.next_block) + 1;
                            w.overlay_len += 1;
                            w.ov_owner_gen = new_inc;
                            w.ov_wiped = true;
                            w.ov_slots = [-1, -1];
                            w.ov_slots[s] = v;
                            w.next_block += 1;
                            out.push(w);
                        }
                    }
                }
                if self.overlay_len > 0 {
                    // RollbackOverlay
                    let mut rb = *self;
                    rb.overlay_len = 0;
                    rb.ov_owner_gen = 0;
                    rb.ov_wiped = false;
                    rb.ov_slots = [-1, -1];
                    out.push(rb);

                    // CkptStep1UpdateFilter (release-before-publish!)
                    let mut ck = *self;
                    for (s, &slot_val) in self.ov_slots.iter().enumerate() {
                        if slot_val > 0 {
                            ck.filter_bits |= 1u8 << s;
                        }
                    }
                    ck.ckpt_phase = FilterCkptPhase::FilterUpdated;
                    out.push(ck);
                }
            }
            FilterCkptPhase::FilterUpdated => {
                let mut n = *self;
                n.row_seqlock = self.disk_gen * 2 + 1;
                n.ckpt_phase = FilterCkptPhase::InvalidatingCache;
                out.push(n);
            }
            FilterCkptPhase::InvalidatingCache => {
                let mut n = *self;
                let new_owner = self.ov_owner_gen.max(self.disk_owner_gen);
                n.disk_gen += 1;
                n.disk_owner_gen = new_owner;
                for s in 0..2 {
                    if self.ov_slots[s] > 0 {
                        n.disk_slot_gen[s] = new_owner;
                        n.disk_slot_val[s] = self.ov_slots[s] as u8;
                    } else if self.ov_slots[s] == 0 {
                        n.disk_slot_gen[s] = 0;
                        n.disk_slot_val[s] = 0;
                    }
                    if self.ov_wiped || self.ov_slots[s] >= 0 {
                        n.row_cached_gen[s] = 0;
                        n.row_cached_val[s] = 0;
                    }
                }
                n.overlay_len = 0;
                n.ov_owner_gen = 0;
                n.ov_wiped = false;
                n.ov_slots = [-1, -1];
                n.row_seqlock = n.disk_gen * 2;
                n.ckpt_phase = FilterCkptPhase::Idle;
                out.push(n);
            }
        }

        out
    }
}

#[test]
fn tla_exhaustive_bfs_storage_filter_and_wipe_coherence() {
    let init = FilterWipeState::init();
    let mut visited: HashSet<FilterWipeState> = HashSet::new();
    let mut queue: VecDeque<FilterWipeState> = VecDeque::new();
    let mut edges: Vec<(FilterWipeState, Vec<FilterWipeState>)> = Vec::new();
    visited.insert(init);
    queue.push_back(init);

    let mut wipe_states = 0usize;
    while let Some(st) = queue.pop_front() {
        st.check_invariants();
        if st.disk_owner_gen > 1 {
            wipe_states += 1;
        }
        let nexts = st.successors();
        for &nxt in &nexts {
            if visited.insert(nxt) {
                queue.push_back(nxt);
            }
        }
        edges.push((st, nexts));
    }

    assert_always_eventually_good(
        &edges,
        |s| s.ckpt_phase == FilterCkptPhase::Idle,
        "StorageFilterAndWipeCoherence",
    );
    assert!(visited.len() >= 1_000, "explored {} states", visited.len());
    assert!(wipe_states >= 500, "expected wipe states, got {wipe_states}");
}

// ============================================================================
// Model 6: specs/CodeSlabCrashRecovery.tla (Safety + Liveness Proof)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CodeSlabState {
    durable_count: u8,
    pending_count: u8,
    torn_tail: bool,
    cidx_valid: bool,
    cidx_bound_count: u8,
    tmp_cidx_count: i8, // -1 = none
    synced_watermark: u8,
    crashed: bool,
}

impl CodeSlabState {
    fn init() -> Self {
        Self {
            durable_count: 0,
            pending_count: 0,
            torn_tail: false,
            cidx_valid: true,
            cidx_bound_count: 0,
            tmp_cidx_count: -1,
            synced_watermark: 0,
            crashed: false,
        }
    }

    fn check_invariants(&self) {
        const MAX_CODES: u8 = 4;
        // 1. SyncedCodesNeverLost
        assert!(
            self.durable_count >= self.synced_watermark,
            "CodeSlab SyncedCodesNeverLost violated: {self:?}"
        );
        // 2. CidxBindingSoundness
        if self.cidx_valid
            && !self.torn_tail
            && self.cidx_bound_count == self.durable_count + self.pending_count
        {
            assert!(
                self.cidx_bound_count >= self.synced_watermark
                    && self.cidx_bound_count <= MAX_CODES,
                "CodeSlab CidxBindingSoundness violated: {self:?}"
            );
        }
        // 3. RecoveryPrefixLinearizable
        if !self.crashed {
            assert!(!self.torn_tail, "uncrashed state has torn tail: {self:?}");
            assert!(self.durable_count >= self.synced_watermark);
        }
    }

    fn successors(&self) -> Vec<Self> {
        const MAX_CODES: u8 = 4;
        let mut out = Vec::new();
        if self.crashed {
            let mut n = *self;
            if self.cidx_valid && !self.torn_tail && self.cidx_bound_count == self.durable_count {
                n.crashed = false;
            } else {
                n.torn_tail = false;
                n.cidx_valid = true;
                n.cidx_bound_count = self.durable_count;
                n.crashed = false;
            }
            out.push(n);
            return out;
        }

        // AppendCode
        if self.durable_count + self.pending_count < MAX_CODES {
            let mut n = *self;
            n.pending_count += 1;
            out.push(n);
        }
        // SyncData
        if self.pending_count > 0 {
            let mut n = *self;
            n.durable_count += n.pending_count;
            n.pending_count = 0;
            out.push(n);
        }
        // WriteAndSyncTmpCidx
        if self.pending_count == 0 {
            let mut n = *self;
            n.tmp_cidx_count = self.durable_count as i8;
            out.push(n);
        }
        // AtomicRenameCidx
        if self.tmp_cidx_count >= 0 {
            let mut n = *self;
            let c = self.tmp_cidx_count as u8;
            n.cidx_valid = true;
            n.cidx_bound_count = c;
            n.tmp_cidx_count = -1;
            n.synced_watermark = self.synced_watermark.max(c);
            out.push(n);
        }
        // Crash with arbitrary persisted pending subset, torn tail, and `.cidx` corruption!
        for kp in 0..=self.pending_count {
            for inject_tear in [false, true] {
                for corrupt_cidx in [false, true] {
                    let mut n = *self;
                    n.durable_count += kp;
                    n.pending_count = 0;
                    n.torn_tail = inject_tear
                        && (kp < self.pending_count || self.durable_count + kp < MAX_CODES);
                    if corrupt_cidx {
                        n.cidx_valid = false;
                    }
                    n.tmp_cidx_count = -1;
                    n.crashed = true;
                    out.push(n);
                }
            }
        }
        out
    }
}

#[test]
fn tla_exhaustive_bfs_code_slab_crash_recovery() {
    let init = CodeSlabState::init();
    let mut visited: HashSet<CodeSlabState> = HashSet::new();
    let mut queue: VecDeque<CodeSlabState> = VecDeque::new();
    let mut edges: Vec<(CodeSlabState, Vec<CodeSlabState>)> = Vec::new();
    visited.insert(init);
    queue.push_back(init);

    let mut torn_recoveries = 0usize;
    while let Some(st) = queue.pop_front() {
        st.check_invariants();
        if st.crashed && st.torn_tail {
            torn_recoveries += 1;
        }
        let nexts = st.successors();
        assert!(!nexts.is_empty(), "deadlock in CodeSlabState: {st:?}");
        for &nxt in &nexts {
            if visited.insert(nxt) {
                queue.push_back(nxt);
            }
        }
        edges.push((st, nexts));
    }

    assert_always_eventually_good(&edges, |s| !s.crashed, "CodeSlabCrashRecovery");
    assert!(visited.len() >= 100, "explored {} states", visited.len());
    assert!(torn_recoveries >= 20);
}
