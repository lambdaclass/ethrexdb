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
    dirty: bool,
    synced_since_open: bool,
    tainted: bool,
    crashed: bool,
    taint_marked: bool,
    pages_lost: bool,
    open_refused: bool,
}

/// A bug planted in the transition relation, to show that the invariants catch it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CodeSlabBug {
    None,
    /// An append leaves the writer looking clean.
    AppendKeepsClean,
    /// A failed append is rolled back without marking the writer dirty or syncing the cut.
    RollbackKeepsClean,
    /// The first clean sync after open acknowledges data it never synced.
    CleanSkipWithoutFirstSync,
    /// A sync that is about to save the index does not sync the data.
    SaveWithoutDataSync,
    /// The writer counts as clean once `.cidx.tmp` is written, before the rename.
    CleanBeforeRename,
    /// A failed index save clears the dirty flag.
    FailedSaveClears,
    /// A tainted writer keeps syncing and saving.
    TaintIgnored,
    /// A failed data sync taints the open slab but leaves no record for the next open.
    SyncFailureUnrecorded,
    /// So does a failed cut of an append.
    FailedCutUnrecorded,
    /// The data sync of a recovery scan fails and leaves no record.
    OpenSyncFailureUnrecorded,
    /// An open recovers from the page cache although a writeback failure is on record.
    OpensDespiteRecord,
    /// The failure is acknowledged while the cached pages are still there.
    AcknowledgedTooEarly,
    /// An open rebuilds `.cidx` over fewer records than it covered.
    OpensBelowWatermark,
    /// An open is refused although nothing is wrong.
    RefusesWithoutCause,
}

/// Every reachable state with its successors.
type CodeSlabEdges = Vec<(CodeSlabState, Vec<CodeSlabState>)>;

impl CodeSlabState {
    const MAX_CODES: u8 = 4;

    /// A new slab, and the files of a build that could save `.cidx` before syncing the data.
    fn initial_states() -> Vec<Self> {
        let fresh = Self {
            durable_count: 0,
            pending_count: 0,
            torn_tail: false,
            cidx_valid: true,
            cidx_bound_count: 0,
            tmp_cidx_count: -1,
            synced_watermark: 0,
            dirty: false,
            synced_since_open: true,
            tainted: false,
            crashed: false,
            taint_marked: false,
            pages_lost: false,
            open_refused: false,
        };
        let mut out = vec![fresh];
        for durable_count in 0..=Self::MAX_CODES {
            for pending_count in 0..=Self::MAX_CODES - durable_count {
                out.push(Self {
                    durable_count,
                    pending_count,
                    cidx_bound_count: durable_count + pending_count,
                    synced_since_open: false,
                    crashed: true,
                    ..fresh
                });
            }
        }
        out
    }

    fn total(&self) -> u8 {
        self.durable_count + self.pending_count
    }

    fn cidx_current(&self) -> bool {
        self.cidx_valid && self.cidx_bound_count == self.total()
    }

    fn watermark_ahead(&self) -> bool {
        self.cidx_valid && self.cidx_bound_count > self.total()
    }

    fn violated_invariant(&self) -> Option<&'static str> {
        if self.durable_count < self.synced_watermark {
            return Some("SyncedCodesNeverLost");
        }
        if self.pages_lost && !(self.taint_marked && (self.crashed || self.tainted)) {
            return Some("LostPagesStayClosed");
        }
        if self.open_refused
            && !(self.crashed
                && (self.taint_marked
                    || (self.cidx_valid && self.cidx_bound_count > self.durable_count)))
        {
            return Some("RefusalIsExplained");
        }
        if self.cidx_current()
            && !self.torn_tail
            && (self.cidx_bound_count < self.synced_watermark
                || self.cidx_bound_count > Self::MAX_CODES)
        {
            return Some("CidxBindingSoundness");
        }
        if !self.crashed && (self.torn_tail || self.durable_count < self.synced_watermark) {
            return Some("RecoveryPrefixLinearizable");
        }
        if !self.crashed
            && !self.tainted
            && !self.dirty
            && (self.cidx_bound_count != self.total()
                || (self.synced_since_open && self.pending_count != 0))
        {
            return Some("CleanSkipOnlyWhenSyncedAndClean");
        }
        if self.tainted
            && (self.tmp_cidx_count != -1
                || (self.synced_since_open && self.cidx_bound_count > self.durable_count))
        {
            return Some("TaintedNeverPublishesCidx");
        }
        None
    }

    /// The action property, checked on every edge.
    fn violated_property(&self, next: &Self) -> Option<&'static str> {
        (self.crashed && !next.crashed && self.watermark_ahead())
            .then_some("OpenNeverBelowWatermark")
    }

    /// A failed data sync or cut: this slab stops writing and the failure goes on record.
    fn fail_writeback(&mut self, recorded: bool) {
        self.taint_marked |= recorded;
        self.pages_lost = self.pending_count > 0;
    }

    fn successors(&self, bug: CodeSlabBug) -> Vec<Self> {
        let mut out = Vec::new();
        if self.crashed {
            self.closed_successors(bug, &mut out);
        } else {
            self.open_successors(bug, &mut out);
        }
        // PowerCut with arbitrary persisted pending subset, torn tail, `.cidx` corruption, and a
        // lost `.taint` file!
        for kp in 0..=self.pending_count {
            for inject_tear in [false, true] {
                for corrupt_cidx in [false, true] {
                    for lose_mark in [false, true]
                        .into_iter()
                        .take(1 + usize::from(self.taint_marked))
                    {
                        let durable_count = self.durable_count + kp;
                        out.push(Self {
                            durable_count,
                            pending_count: 0,
                            torn_tail: inject_tear
                                && (kp < self.pending_count || durable_count < Self::MAX_CODES),
                            cidx_valid: self.cidx_valid && !corrupt_cidx,
                            tmp_cidx_count: -1,
                            dirty: false,
                            synced_since_open: false,
                            tainted: false,
                            crashed: true,
                            taint_marked: self.taint_marked && !lose_mark,
                            pages_lost: false,
                            open_refused: false,
                            ..*self
                        });
                    }
                }
            }
        }
        out
    }

    /// `open_or_create` and `acknowledge_writeback_recovery`.
    fn closed_successors(&self, bug: CodeSlabBug, out: &mut Vec<Self>) {
        let marked = self.taint_marked && bug != CodeSlabBug::OpensDespiteRecord;
        let below = self.watermark_ahead() && bug != CodeSlabBug::OpensBelowWatermark;
        let loads = self.cidx_current() && !self.torn_tail;
        if !marked && !below {
            // Recover
            let mut n = *self;
            n.crashed = false;
            n.open_refused = false;
            if !loads {
                n.durable_count = self.total();
                n.pending_count = 0;
                n.torn_tail = false;
                n.cidx_valid = true;
                n.cidx_bound_count = self.total();
                n.synced_since_open = true;
                if self.pages_lost {
                    // Only with a bug planted: the sync succeeds without writing these records.
                    n.durable_count = self.durable_count;
                    n.pending_count = self.pending_count;
                }
            }
            out.push(n);
            // RecoverSyncFails
            if !loads {
                let mut n = *self;
                n.fail_writeback(bug != CodeSlabBug::OpenSyncFailureUnrecorded);
                out.push(n);
            }
        }
        // RefuseOpen
        if marked || below || bug == CodeSlabBug::RefusesWithoutCause {
            let mut n = *self;
            n.open_refused = true;
            out.push(n);
        }
        // AcknowledgeRecovery
        if self.taint_marked && (!self.pages_lost || bug == CodeSlabBug::AcknowledgedTooEarly) {
            let mut n = *self;
            n.taint_marked = false;
            n.open_refused = false;
            out.push(n);
        }
    }

    fn open_successors(&self, bug: CodeSlabBug, out: &mut Vec<Self>) {
        let refused = self.tainted && bug != CodeSlabBug::TaintIgnored;
        let writable = !refused && self.tmp_cidx_count == -1;
        if writable && self.total() < Self::MAX_CODES {
            // AppendCode
            let mut n = *self;
            n.pending_count += 1;
            n.dirty = self.dirty || bug != CodeSlabBug::AppendKeepsClean;
            out.push(n);
            // FailedAppendRollback
            let mut n = *self;
            if bug == CodeSlabBug::RollbackKeepsClean {
                n.pending_count += 1;
            } else {
                n.durable_count = self.total();
                n.pending_count = 0;
                n.dirty = true;
            }
            out.push(n);
            // FailedAppendTaint
            let mut n = *self;
            n.dirty = true;
            n.tainted = true;
            n.fail_writeback(bug != CodeSlabBug::FailedCutUnrecorded);
            out.push(n);
        }
        // SyncAndSaveClean
        if writable && !self.dirty && self.cidx_current() {
            let mut n = *self;
            if !self.synced_since_open && bug != CodeSlabBug::CleanSkipWithoutFirstSync {
                n.durable_count = self.total();
                n.pending_count = 0;
            }
            n.synced_since_open = true;
            n.synced_watermark = self.synced_watermark.max(self.total());
            out.push(n);
        }
        // SyncData
        if writable && (self.dirty || !self.cidx_current()) {
            let mut n = *self;
            if bug != CodeSlabBug::SaveWithoutDataSync {
                n.durable_count = self.total();
                n.pending_count = 0;
            }
            n.dirty = true;
            n.synced_since_open = true;
            out.push(n);
        }
        // SyncDataFails
        if writable && (self.dirty || !self.cidx_current() || !self.synced_since_open) {
            let mut n = *self;
            n.tainted = true;
            n.fail_writeback(bug != CodeSlabBug::SyncFailureUnrecorded);
            out.push(n);
        }
        // WriteAndSyncTmpCidx
        let data_synced = self.pending_count == 0 || bug == CodeSlabBug::SaveWithoutDataSync;
        if writable && self.dirty && self.synced_since_open && data_synced {
            let mut n = *self;
            n.tmp_cidx_count = self.total() as i8;
            n.dirty = bug != CodeSlabBug::CleanBeforeRename;
            out.push(n);
        }
        if self.tmp_cidx_count >= 0 {
            let staged = self.tmp_cidx_count as u8;
            // AtomicRenameCidx
            let mut n = *self;
            n.cidx_valid = true;
            n.cidx_bound_count = staged;
            n.tmp_cidx_count = -1;
            n.synced_watermark = self.synced_watermark.max(staged);
            n.dirty = false;
            out.push(n);
            // IndexSaveFails
            for renamed in [false, true] {
                let mut n = *self;
                if renamed {
                    n.cidx_valid = true;
                    n.cidx_bound_count = staged;
                }
                n.tmp_cidx_count = -1;
                n.dirty = self.dirty && bug != CodeSlabBug::FailedSaveClears;
                out.push(n);
            }
        }
        // DamageCidx
        if self.cidx_valid {
            let mut n = *self;
            n.cidx_valid = false;
            out.push(n);
        }
        // ProcessRestart, or ProcessRestartAfterTaint with and without leftover bytes.
        for leftover in [false, true]
            .into_iter()
            .take(1 + usize::from(self.tainted))
        {
            let mut n = *self;
            n.tmp_cidx_count = -1;
            n.dirty = false;
            n.synced_since_open = false;
            n.tainted = false;
            n.crashed = true;
            if self.tainted {
                n.torn_tail = leftover && self.total() < Self::MAX_CODES;
            }
            out.push(n);
        }
    }

    /// Every edge reachable with `bug` planted, or the first violated invariant or property.
    fn explore(bug: CodeSlabBug) -> Result<CodeSlabEdges, (&'static str, Self)> {
        let mut visited: HashSet<Self> = HashSet::new();
        let mut queue: VecDeque<Self> = VecDeque::new();
        for init in Self::initial_states() {
            assert!(visited.insert(init), "duplicate initial state {init:?}");
            queue.push_back(init);
        }
        let mut edges = Vec::new();
        while let Some(st) = queue.pop_front() {
            if let Some(invariant) = st.violated_invariant() {
                return Err((invariant, st));
            }
            let nexts = st.successors(bug);
            assert!(!nexts.is_empty(), "deadlock in CodeSlabState: {st:?}");
            for &nxt in &nexts {
                if let Some(property) = st.violated_property(&nxt) {
                    return Err((property, st));
                }
                if visited.insert(nxt) {
                    queue.push_back(nxt);
                }
            }
            edges.push((st, nexts));
        }
        Ok(edges)
    }
}

#[test]
fn tla_exhaustive_bfs_code_slab_crash_recovery() {
    let edges = CodeSlabState::explore(CodeSlabBug::None)
        .unwrap_or_else(|(violated, st)| panic!("CodeSlab {violated} violated: {st:?}"));
    assert_always_eventually_good(&edges, |s| !s.crashed, "CodeSlabCrashRecovery");

    // Same bounds and transitions as the TLC run, so the counts match it exactly.
    let generated: usize = CodeSlabState::initial_states().len()
        + edges.iter().map(|(_, nexts)| nexts.len()).sum::<usize>();
    assert_eq!((generated, edges.len()), (24_622, 1_667));

    let count = |f: fn(&CodeSlabState) -> bool| edges.iter().filter(|(s, _)| f(s)).count();
    assert!(count(|s| s.crashed && s.torn_tail) >= 20);
    assert!(count(|s| s.tainted) >= 100);
    assert!(count(|s| !s.crashed && !s.synced_since_open && s.pending_count > 0) >= 10);
    // Both causes of a refusal are reached, each on its own.
    assert!(count(|s| s.open_refused && s.taint_marked && !s.watermark_ahead()) >= 50);
    assert!(count(|s| s.open_refused && !s.taint_marked && s.watermark_ahead()) >= 10);
    // So is a restart that finds lost records still in the page cache.
    assert!(count(|s| s.crashed && s.pages_lost) >= 50);
    // It opens only after a power cut or an acknowledgement, never directly.
    for (st, nexts) in &edges {
        if st.pages_lost {
            assert!(nexts.iter().all(|n| n.crashed || !st.crashed), "{st:?}");
        }
    }
}

#[test]
fn code_slab_model_invariants_catch_planted_bugs() {
    for (bug, expected) in [
        (
            CodeSlabBug::AppendKeepsClean,
            "CleanSkipOnlyWhenSyncedAndClean",
        ),
        (
            CodeSlabBug::RollbackKeepsClean,
            "CleanSkipOnlyWhenSyncedAndClean",
        ),
        (
            CodeSlabBug::CleanSkipWithoutFirstSync,
            "SyncedCodesNeverLost",
        ),
        (CodeSlabBug::SaveWithoutDataSync, "SyncedCodesNeverLost"),
        (
            CodeSlabBug::CleanBeforeRename,
            "CleanSkipOnlyWhenSyncedAndClean",
        ),
        (
            CodeSlabBug::FailedSaveClears,
            "CleanSkipOnlyWhenSyncedAndClean",
        ),
        (CodeSlabBug::TaintIgnored, "TaintedNeverPublishesCidx"),
        (CodeSlabBug::SyncFailureUnrecorded, "LostPagesStayClosed"),
        (CodeSlabBug::FailedCutUnrecorded, "LostPagesStayClosed"),
        (
            CodeSlabBug::OpenSyncFailureUnrecorded,
            "LostPagesStayClosed",
        ),
        (CodeSlabBug::OpensDespiteRecord, "LostPagesStayClosed"),
        (CodeSlabBug::AcknowledgedTooEarly, "LostPagesStayClosed"),
        (CodeSlabBug::OpensBelowWatermark, "OpenNeverBelowWatermark"),
        (CodeSlabBug::RefusesWithoutCause, "RefusalIsExplained"),
    ] {
        match CodeSlabState::explore(bug) {
            Err((violated, _)) => assert_eq!(violated, expected, "{bug:?}"),
            Ok(edges) => panic!("{bug:?} survived {} states", edges.len()),
        }
    }
}

// ============================================================================
// Model 7: specs/LeafDirAndHotBucketCoherence.tla (Safety + Liveness Proof)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PhysicalLeafPage {
    birth_gen: u8,
    row_gen: u8,
    val: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DirEntry {
    pid: u8,
    birth_gen: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CachedBucket {
    present: bool,
    owner_gen: u8,
    val: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PinnedReader {
    active: bool,
    snap_gen: u8,
    snap_owner_gen: u8,
    snap_pid: [u8; 2], // PageId references ONLY (1..=4), NOT copied contents!
    snap_lidx_attached: bool,
    snap_lidx_snap_gen: u8,
    snap_lidx_bound_root: u8,
    snap_lidx_dir: [DirEntry; 2],
    snap_retired_mask: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum HotBucketCkptPhase {
    Idle,
    SeqlockOdd,
    CacheAdvanced,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct LeafDirHotBucketState {
    disk_gen: u8,
    disk_owner_gen: u8,
    disk_page: [PhysicalLeafPage; 4], // Reusable PagePool Pids = {1, 2, 3, 4} (0-indexed!)
    live_pid: [u8; 2],
    lidx_attached: bool,
    lidx_snap_gen: u8,
    lidx_bound_root: u8,
    lidx_max_pid: u8,
    lidx_dir: [DirEntry; 2],
    retired_mask: u8,
    sidecar_valid: bool,
    sidecar_snap_gen: u8,
    sidecar_root: u8,
    sidecar_dir: [DirEntry; 2],
    ov_wiped: bool,
    ov_owner_gen: u8,
    ov_dirty_mask: u8,
    ov_vals: [u8; 2],
    cache_seqlock: u8,
    cache_entry: [CachedBucket; 2],
    prev_epoch_valid_for: i8,
    prev_epoch_wiped: bool,
    prev_epoch_dirty_mask: u8,
    ckpt_phase: HotBucketCkptPhase,
    reader: PinnedReader,
    crashed: bool,
}

impl LeafDirHotBucketState {
    const MAX_GEN: u8 = 2;
    const MAX_RETIRED: u32 = 1;

    #[inline]
    fn page(&self, pid: u8) -> PhysicalLeafPage {
        self.disk_page[(pid - 1) as usize]
    }

    #[inline]
    fn canonical_val(&self, pid: u8, owner_gen: u8) -> u8 {
        let pg = self.page(pid);
        if pg.row_gen == owner_gen { pg.val } else { 0 }
    }

    #[inline]
    fn empty_cache() -> [CachedBucket; 2] {
        [
            CachedBucket {
                present: false,
                owner_gen: 0,
                val: 0,
            };
            2
        ]
    }

    #[inline]
    fn init_pages() -> [PhysicalLeafPage; 4] {
        let live = PhysicalLeafPage {
            birth_gen: 0,
            row_gen: 1,
            val: 1,
        };
        let free = PhysicalLeafPage {
            birth_gen: 0,
            row_gen: 1,
            val: 0,
        };
        [live, live, free, free]
    }

    #[inline]
    fn init_dir() -> [DirEntry; 2] {
        [
            DirEntry {
                pid: 1,
                birth_gen: 0,
            },
            DirEntry {
                pid: 2,
                birth_gen: 0,
            },
        ]
    }

    #[inline]
    fn idle_reader() -> PinnedReader {
        PinnedReader {
            active: false,
            snap_gen: 0,
            snap_owner_gen: 1,
            snap_pid: [1, 2],
            snap_lidx_attached: false,
            snap_lidx_snap_gen: 0,
            snap_lidx_bound_root: 0,
            snap_lidx_dir: Self::init_dir(),
            snap_retired_mask: 0,
        }
    }

    fn init() -> Self {
        Self {
            disk_gen: 0,
            disk_owner_gen: 1,
            disk_page: Self::init_pages(),
            live_pid: [1, 2],
            lidx_attached: true,
            lidx_snap_gen: 0,
            lidx_bound_root: 0,
            lidx_max_pid: 2,
            lidx_dir: Self::init_dir(),
            retired_mask: 0,
            sidecar_valid: true,
            sidecar_snap_gen: 0,
            sidecar_root: 0,
            sidecar_dir: Self::init_dir(),
            ov_wiped: false,
            ov_owner_gen: 0,
            ov_dirty_mask: 0,
            ov_vals: [0, 0],
            cache_seqlock: 0,
            cache_entry: Self::empty_cache(),
            prev_epoch_valid_for: -1,
            prev_epoch_wiped: false,
            prev_epoch_dirty_mask: 0,
            ckpt_phase: HotBucketCkptPhase::Idle,
            reader: Self::idle_reader(),
            crashed: false,
        }
    }

    #[inline]
    fn free_pid_mask(&self) -> u8 {
        let mut pinned = (1u8 << self.live_pid[0]) | (1u8 << self.live_pid[1]);
        if self.reader.active {
            pinned |= (1u8 << self.reader.snap_pid[0]) | (1u8 << self.reader.snap_pid[1]);
        }
        0b11110u8 & !pinned // bits 1..=4 represent Pids {1, 2, 3, 4}
    }

    #[inline]
    fn min_free_pid(mask: u8) -> u8 {
        debug_assert!(mask != 0);
        mask.trailing_zeros() as u8
    }

    #[inline]
    fn max_live_pid(&self) -> u8 {
        self.live_pid[0].max(self.live_pid[1])
    }

    #[inline]
    fn cache_hit_accepted(&self, snap_gen: u8, snap_owner_gen: u8, b: usize) -> bool {
        if !self.cache_seqlock.is_multiple_of(2)
            || !self.cache_entry[b].present
            || self.cache_entry[b].owner_gen != snap_owner_gen
        {
            return false;
        }
        let cache_gen = self.cache_seqlock / 2;
        if snap_gen == cache_gen {
            return true;
        }
        snap_gen + 1 == cache_gen
            && self.prev_epoch_valid_for == snap_gen as i8
            && !self.prev_epoch_wiped
            && (self.prev_epoch_dirty_mask & (1u8 << b)) == 0
    }

    #[allow(clippy::too_many_arguments)]
    fn assert_snapshot_lidx_safe(
        &self,
        attached: bool,
        l_snap_gen: u8,
        bound_root: u8,
        dir: [DirEntry; 2],
        ret_mask: u8,
        snap_gen: u8,
        pids: [u8; 2],
        ctx: &str,
    ) {
        if attached {
            assert_eq!(
                bound_root, snap_gen,
                "LiveLeafInteriorTheorem ({ctx}): boundRoot != snapGen"
            );
        }
        for b in 0..2 {
            assert!(
                self.page(pids[b]).birth_gen <= snap_gen,
                "LiveLeafInteriorTheorem ({ctx}): pinned page overwritten with future birth_gen"
            );
            let retired = (ret_mask & (1u8 << dir[b].pid)) != 0;
            if attached && bound_root == snap_gen && !retired {
                assert_eq!(
                    pids[b], dir[b].pid,
                    "LiveLeafInteriorTheorem ({ctx}): stale/recycled pid on bucket {b}"
                );
                assert_eq!(
                    self.page(dir[b].pid).birth_gen,
                    dir[b].birth_gen,
                    "LiveLeafInteriorTheorem ({ctx}): recycled birth_gen mismatch on bucket {b}"
                );
                assert!(
                    dir[b].birth_gen <= l_snap_gen,
                    "LiveLeafInteriorTheorem ({ctx}): birth_gen > lidxSnapGen on bucket {b}"
                );
            }
        }
    }

    fn check_invariants(&self) {
        // 1. LiveLeafInteriorTheorem
        self.assert_snapshot_lidx_safe(
            self.lidx_attached,
            self.lidx_snap_gen,
            self.lidx_bound_root,
            self.lidx_dir,
            self.retired_mask,
            self.disk_gen,
            self.live_pid,
            "head",
        );
        if self.reader.active {
            self.assert_snapshot_lidx_safe(
                self.reader.snap_lidx_attached,
                self.reader.snap_lidx_snap_gen,
                self.reader.snap_lidx_bound_root,
                self.reader.snap_lidx_dir,
                self.reader.snap_retired_mask,
                self.reader.snap_gen,
                self.reader.snap_pid,
                "reader",
            );
        }

        // 2. NoStaleHotBucketCacheAuth (NON-TAUTOLOGICAL!)
        for b in 0..2 {
            let pg = self.page(self.live_pid[b]);
            assert!(
                pg.row_gen <= self.disk_owner_gen,
                "NoStaleHotBucketCacheAuth: row_gen > disk_owner_gen: {self:?}"
            );
            if self.ov_wiped {
                assert!(
                    pg.row_gen < self.ov_owner_gen,
                    "NoStaleHotBucketCacheAuth: overlay wipe failed to separate row_gen: {self:?}"
                );
            }
            if self.cache_hit_accepted(self.disk_gen, self.disk_owner_gen, b) {
                assert_eq!(
                    self.cache_entry[b].val,
                    self.canonical_val(self.live_pid[b], self.disk_owner_gen),
                    "NoStaleHotBucketCacheAuth: stale head cache hit (phase={:?}): {self:?}",
                    self.ckpt_phase
                );
            }
        }
        if self.reader.active {
            for b in 0..2 {
                if self.cache_hit_accepted(self.reader.snap_gen, self.reader.snap_owner_gen, b) {
                    assert_eq!(
                        self.cache_entry[b].val,
                        self.canonical_val(self.reader.snap_pid[b], self.reader.snap_owner_gen),
                        "NoStaleHotBucketCacheAuth: stale reader cache hit: {self:?}"
                    );
                }
            }
        }

        // 3. LidxIdentityBindingSoundness
        if self.lidx_attached {
            assert_eq!(
                self.lidx_bound_root, self.disk_gen,
                "LidxIdentityBindingSoundness: bound_root != disk_gen: {self:?}"
            );
            assert!(
                self.lidx_snap_gen <= self.disk_gen,
                "LidxIdentityBindingSoundness: snap_gen > disk_gen: {self:?}"
            );
            assert!(
                self.retired_mask.count_ones() <= Self::MAX_RETIRED,
                "LidxIdentityBindingSoundness: retired cap exceeded: {self:?}"
            );
            for b in 0..2 {
                if self.lidx_dir[b].pid != self.live_pid[b]
                    || self.page(self.lidx_dir[b].pid).birth_gen != self.lidx_dir[b].birth_gen
                {
                    assert!(
                        (self.retired_mask & (1u8 << self.lidx_dir[b].pid)) != 0,
                        "LidxIdentityBindingSoundness: replaced/recycled leaf not in retired bitmap: {self:?}"
                    );
                }
            }
        }

        // 4. CompactionDetachesLidxSafely
        for b in 0..2 {
            assert!(
                self.page(self.live_pid[b]).birth_gen <= self.disk_gen,
                "CompactionDetachesLidxSafely: leaf birth_gen > disk_gen: {self:?}"
            );
            if self.lidx_attached && self.page(self.live_pid[b]).birth_gen > self.lidx_snap_gen {
                assert!(
                    (self.retired_mask & (1u8 << self.lidx_dir[b].pid)) != 0,
                    "CompactionDetachesLidxSafely: unretired leaf modified after lidxSnapGen: {self:?}"
                );
            }
        }
        if self.crashed {
            assert!(
                !self.lidx_attached,
                "CompactionDetachesLidxSafely: lidx still attached during crash: {self:?}"
            );
        }
    }

    fn successors(&self) -> Vec<Self> {
        let mut out = Vec::new();
        if self.crashed {
            // Recover
            let mut n = *self;
            let can_attach = self.sidecar_valid
                && self.sidecar_snap_gen == self.disk_gen
                && self.sidecar_root == self.disk_gen;
            n.lidx_attached = can_attach;
            if can_attach {
                n.lidx_snap_gen = self.sidecar_snap_gen;
                n.lidx_bound_root = self.disk_gen;
                n.lidx_max_pid = self.max_live_pid();
                n.lidx_dir = self.sidecar_dir;
            }
            n.retired_mask = 0;
            n.crashed = false;
            out.push(n);
            return out;
        }

        // ReaderBegin / ReaderEnd
        if self.ckpt_phase == HotBucketCkptPhase::Idle && !self.reader.active {
            let mut n = *self;
            n.reader = PinnedReader {
                active: true,
                snap_gen: self.disk_gen,
                snap_owner_gen: self.disk_owner_gen,
                snap_pid: self.live_pid,
                snap_lidx_attached: self.lidx_attached,
                snap_lidx_snap_gen: self.lidx_snap_gen,
                snap_lidx_bound_root: self.lidx_bound_root,
                snap_lidx_dir: self.lidx_dir,
                snap_retired_mask: self.retired_mask,
            };
            out.push(n);
        }
        if self.reader.active {
            let mut n = *self;
            n.reader = Self::idle_reader();
            out.push(n);
        }

        match self.ckpt_phase {
            HotBucketCkptPhase::Idle => {
                // OverlayWrite & OverlayWipeAndRecreate
                if self.disk_gen < Self::MAX_GEN {
                    for b in 0..2 {
                        if (self.ov_dirty_mask & (1u8 << b)) == 0 {
                            for v in 0..=2u8 {
                                let mut n = *self;
                                n.ov_dirty_mask |= 1u8 << b;
                                n.ov_vals[b] = v;
                                out.push(n);
                            }
                        }
                        if !self.ov_wiped {
                            for v in 0..=1u8 {
                                let mut n = *self;
                                n.ov_wiped = true;
                                n.ov_owner_gen = self.disk_owner_gen + 1;
                                n.ov_dirty_mask = 1u8 << b;
                                n.ov_vals = [0, 0];
                                n.ov_vals[b] = v;
                                out.push(n);
                            }
                        }
                    }
                }

                // RollbackOverlay
                if self.ov_wiped || self.ov_dirty_mask != 0 {
                    let mut n = *self;
                    n.ov_wiped = false;
                    n.ov_owner_gen = 0;
                    n.ov_dirty_mask = 0;
                    n.ov_vals = [0, 0];
                    out.push(n);
                }

                // CachePopulate
                if self.cache_seqlock == 2 * self.disk_gen {
                    for b in 0..2 {
                        if !self.cache_entry[b].present
                            || self.cache_entry[b].owner_gen != self.disk_owner_gen
                        {
                            let mut n = *self;
                            n.cache_entry[b] = CachedBucket {
                                present: true,
                                owner_gen: self.disk_owner_gen,
                                val: self.canonical_val(self.live_pid[b], self.disk_owner_gen),
                            };
                            out.push(n);
                        }
                    }
                }

                // RebuildAndAttachLidx (in-memory only!)
                if !self.lidx_attached {
                    let mut n = *self;
                    n.lidx_attached = true;
                    n.lidx_snap_gen = self.disk_gen;
                    n.lidx_bound_root = self.disk_gen;
                    n.lidx_max_pid = self.max_live_pid();
                    n.lidx_dir = [
                        DirEntry {
                            pid: self.live_pid[0],
                            birth_gen: self.page(self.live_pid[0]).birth_gen,
                        },
                        DirEntry {
                            pid: self.live_pid[1],
                            birth_gen: self.page(self.live_pid[1]).birth_gen,
                        },
                    ];
                    n.retired_mask = 0;
                    out.push(n);
                }

                // SaveLidxSidecar (separate atomic persistence!)
                if self.lidx_attached
                    && self.retired_mask == 0
                    && (!self.sidecar_valid
                        || self.sidecar_snap_gen != self.lidx_snap_gen
                        || self.sidecar_root != self.lidx_bound_root)
                {
                    let mut n = *self;
                    n.sidecar_valid = true;
                    n.sidecar_snap_gen = self.lidx_snap_gen;
                    n.sidecar_root = self.lidx_bound_root;
                    n.sidecar_dir = self.lidx_dir;
                    out.push(n);
                }

                // CkptBegin
                let free_mask = self.free_pid_mask();
                if self.disk_gen < Self::MAX_GEN
                    && (self.ov_wiped || self.ov_dirty_mask != 0)
                    && self.ov_dirty_mask.count_ones() <= free_mask.count_ones()
                {
                    let mut n = *self;
                    n.cache_seqlock = 2 * self.disk_gen + 1;
                    n.ckpt_phase = HotBucketCkptPhase::SeqlockOdd;
                    out.push(n);
                }

                // CompactAndTruncate
                if self.disk_gen < Self::MAX_GEN
                    && !self.ov_wiped
                    && self.ov_dirty_mask == 0
                    && free_mask.count_ones() >= 2
                {
                    let mut n = *self;
                    let new_gen = self.disk_gen + 1;
                    let p1 = Self::min_free_pid(free_mask);
                    let p2 = Self::min_free_pid(free_mask & !(1u8 << p1));
                    let mut pg1 = self.page(self.live_pid[0]);
                    pg1.birth_gen = new_gen;
                    let mut pg2 = self.page(self.live_pid[1]);
                    pg2.birth_gen = new_gen;
                    n.disk_page[(p1 - 1) as usize] = pg1;
                    n.disk_page[(p2 - 1) as usize] = pg2;
                    n.disk_gen = new_gen;
                    n.live_pid = [p1, p2];
                    n.lidx_attached = false;
                    n.lidx_snap_gen = 0;
                    n.lidx_bound_root = 0;
                    n.lidx_max_pid = 0;
                    n.lidx_dir = Self::init_dir();
                    n.retired_mask = 0;
                    n.prev_epoch_valid_for = self.disk_gen as i8;
                    n.prev_epoch_wiped = false;
                    n.prev_epoch_dirty_mask = 0;
                    n.cache_seqlock = 2 * new_gen;
                    out.push(n);
                }
            }
            HotBucketCkptPhase::SeqlockOdd => {
                // CkptAdvanceCache (advances cache BEFORE diskGen descriptor publishes!)
                let mut n = *self;
                n.prev_epoch_valid_for = self.disk_gen as i8;
                n.prev_epoch_wiped = self.ov_wiped;
                n.prev_epoch_dirty_mask = self.ov_dirty_mask;
                for (b, entry) in n.cache_entry.iter_mut().enumerate() {
                    if self.ov_wiped || (self.ov_dirty_mask & (1u8 << b)) != 0 {
                        *entry = CachedBucket {
                            present: false,
                            owner_gen: 0,
                            val: 0,
                        };
                    }
                }
                n.cache_seqlock = 2 * (self.disk_gen + 1);
                n.ckpt_phase = HotBucketCkptPhase::CacheAdvanced;
                out.push(n);
            }
            HotBucketCkptPhase::CacheAdvanced => {
                // CkptPublishDisk
                let mut n = *self;
                let new_gen = self.disk_gen + 1;
                let new_owner = if self.ov_wiped {
                    self.ov_owner_gen
                } else {
                    self.disk_owner_gen
                };
                let free_mask = self.free_pid_mask();
                let mut rem = free_mask;
                let mut next_retired = self.retired_mask;
                for b in 0..2 {
                    if (self.ov_dirty_mask & (1u8 << b)) != 0 {
                        let old_pid = self.live_pid[b];
                        if old_pid <= self.lidx_max_pid {
                            next_retired |= 1u8 << old_pid;
                        }
                        let new_pid = Self::min_free_pid(rem);
                        rem &= !(1u8 << new_pid);
                        n.live_pid[b] = new_pid;
                        n.disk_page[(new_pid - 1) as usize] = PhysicalLeafPage {
                            birth_gen: new_gen,
                            row_gen: new_owner,
                            val: self.ov_vals[b],
                        };
                    }
                }
                let keep_lidx =
                    self.lidx_attached && next_retired.count_ones() <= Self::MAX_RETIRED;
                n.disk_gen = new_gen;
                n.disk_owner_gen = new_owner;
                n.lidx_attached = keep_lidx;
                if keep_lidx {
                    n.lidx_bound_root = new_gen;
                    n.retired_mask = next_retired;
                } else {
                    n.lidx_snap_gen = 0;
                    n.lidx_bound_root = 0;
                    n.lidx_max_pid = 0;
                    n.lidx_dir = Self::init_dir();
                    n.retired_mask = 0;
                }
                n.ov_wiped = false;
                n.ov_owner_gen = 0;
                n.ov_dirty_mask = 0;
                n.ov_vals = [0, 0];
                n.ckpt_phase = HotBucketCkptPhase::Idle;
                out.push(n);
            }
        }

        // PowerCut(corruptSidecar)
        for corrupt in [false, true] {
            if corrupt && !self.sidecar_valid {
                continue;
            }
            let mut n = *self;
            n.crashed = true;
            n.lidx_attached = false;
            n.lidx_snap_gen = 0;
            n.lidx_bound_root = 0;
            n.lidx_max_pid = 0;
            n.lidx_dir = Self::init_dir();
            n.retired_mask = 0;
            if corrupt {
                n.sidecar_valid = false;
                n.sidecar_snap_gen = 0;
                n.sidecar_root = 0;
                n.sidecar_dir = Self::init_dir();
            }
            n.ov_wiped = false;
            n.ov_owner_gen = 0;
            n.ov_dirty_mask = 0;
            n.ov_vals = [0, 0];
            n.cache_seqlock = 2 * self.disk_gen;
            n.cache_entry = Self::empty_cache();
            n.prev_epoch_valid_for = -1;
            n.prev_epoch_wiped = false;
            n.prev_epoch_dirty_mask = 0;
            n.ckpt_phase = HotBucketCkptPhase::Idle;
            n.reader = Self::idle_reader();
            out.push(n);
        }

        out
    }
}

#[test]
fn tla_exhaustive_bfs_leaf_dir_and_hot_bucket_coherence() {
    let init = LeafDirHotBucketState::init();
    let mut visited: HashSet<LeafDirHotBucketState> = HashSet::new();
    let mut queue: VecDeque<LeafDirHotBucketState> = VecDeque::new();
    let mut edges: Vec<(LeafDirHotBucketState, Vec<LeafDirHotBucketState>)> = Vec::new();
    visited.insert(init);
    queue.push_back(init);

    let mut retired_states = 0usize;
    let mut cache_advanced_window_states = 0usize;
    let mut recycled_page_states = 0usize;
    let mut value_two_overwrite_states = 0usize;
    let mut wipe_gen_separated_states = 0usize;

    while let Some(st) = queue.pop_front() {
        st.check_invariants();
        if st.lidx_attached && st.retired_mask != 0 {
            retired_states += 1;
        }
        if st.ckpt_phase == HotBucketCkptPhase::CacheAdvanced {
            cache_advanced_window_states += 1;
        }
        if st.disk_page.iter().any(|p| p.birth_gen >= 2) {
            recycled_page_states += 1;
        }
        if st.disk_page.iter().any(|p| p.val == 2) {
            value_two_overwrite_states += 1;
        }
        if st.page(st.live_pid[0]).row_gen < st.disk_owner_gen
            || st.page(st.live_pid[1]).row_gen < st.disk_owner_gen
        {
            wipe_gen_separated_states += 1;
        }
        let nexts = st.successors();
        assert!(!nexts.is_empty(), "deadlock in LeafDirHotBucketState: {st:?}");
        for &nxt in &nexts {
            if visited.insert(nxt) {
                queue.push_back(nxt);
            }
        }
        edges.push((st, nexts));
    }

    assert_always_eventually_good(
        &edges,
        |s| {
            !s.crashed
                && s.ckpt_phase == HotBucketCkptPhase::Idle
                && s.cache_seqlock == 2 * s.disk_gen
        },
        "LeafDirAndHotBucketCoherence (AlwaysEventuallyQuiescent)",
    );
    // Exact 1-to-1 state-space equivalence with TLC (`376,546` distinct states)!
    assert_eq!(
        visited.len(),
        376_546,
        "Rust BFS state count diverged from TLC (expected 376,546)"
    );
    assert!(retired_states > 1_000, "retired_states={retired_states}");
    assert!(
        cache_advanced_window_states > 1_000,
        "cache_advanced_window_states={cache_advanced_window_states}"
    );
    assert!(
        recycled_page_states > 1_000,
        "recycled_page_states={recycled_page_states}"
    );
    assert!(
        value_two_overwrite_states > 1_000,
        "value_two_overwrite_states={value_two_overwrite_states}"
    );
    assert!(
        wipe_gen_separated_states > 1_000,
        "wipe_gen_separated_states={wipe_gen_separated_states}"
    );
}

// ============================================================================
// Model 8: specs/BlockJournalCrashAndReorg.tla (Exact 1-to-1 Safety + Liveness)
// ============================================================================

const BJ_MAX_BLOCKS: usize = 3;
const BJ_MAX_FORKS: u8 = 2;
const BJ_RING_SLOTS: u8 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SmallSeq {
    len: u8,
    elems: [u8; BJ_MAX_BLOCKS],
}

impl SmallSeq {
    const fn empty() -> Self {
        Self {
            len: 0,
            elems: [0; BJ_MAX_BLOCKS],
        }
    }

    fn as_slice(&self) -> &[u8] {
        &self.elems[..self.len as usize]
    }

    fn append(mut self, v: u8) -> Self {
        self.elems[self.len as usize] = v;
        self.len += 1;
        self
    }

    fn prefix(self, n: usize) -> Self {
        let mut out = Self::empty();
        out.len = n as u8;
        out.elems[..n].copy_from_slice(&self.elems[..n]);
        out
    }

    fn suffix_from(self, start: usize) -> Self {
        let mut out = Self::empty();
        let count = (self.len as usize).saturating_sub(start);
        out.len = count as u8;
        out.elems[..count].copy_from_slice(&self.elems[start..start + count]);
        out
    }

    fn concat(mut self, other: Self) -> Self {
        let a = self.len as usize;
        let b = other.len as usize;
        self.elems[a..a + b].copy_from_slice(&other.elems[..b]);
        self.len = (a + b) as u8;
        self
    }

    fn packed_slots(n: usize) -> Self {
        let mut out = Self::empty();
        out.len = n as u8;
        for (i, slot) in out.elems.iter_mut().enumerate().take(n) {
            *slot = i as u8;
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum BjPendingOp {
    None,
    Commit,
    Rollback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BlockJournalState {
    db_durable: SmallSeq,
    db_visible: SmallSeq,
    journal_base: u8,
    journal_entries: SmallSeq,
    entry_slots: SmallSeq,
    head_slot: u8,
    write_slot: u8,
    ring_wrapped: bool,
    ack_chain: SmallSeq,
    ambiguous_commit: u8,
    pending_op: BjPendingOp,
    pending_val: u8,
    torn_tail: bool,
    corrupt_idx: u8,
    tainted: bool,
    pending_sb_base: i8,
    crashed: bool,
}

impl BlockJournalState {
    fn init() -> Self {
        Self {
            db_durable: SmallSeq::empty(),
            db_visible: SmallSeq::empty(),
            journal_base: 0,
            journal_entries: SmallSeq::empty(),
            entry_slots: SmallSeq::empty(),
            head_slot: 0,
            write_slot: 0,
            ring_wrapped: false,
            ack_chain: SmallSeq::empty(),
            ambiguous_commit: 0,
            pending_op: BjPendingOp::None,
            pending_val: 0,
            torn_tail: false,
            corrupt_idx: 0,
            tainted: false,
            pending_sb_base: -1,
            crashed: false,
        }
    }

    #[inline]
    fn next_slot(s: u8) -> u8 {
        (s + 1) % BJ_RING_SLOTS
    }

    #[inline]
    fn ring_has_space(&self) -> bool {
        if !self.ring_wrapped {
            (self.write_slot + 1 < BJ_RING_SLOTS) || (self.head_slot > 0)
        } else {
            self.write_slot + 1 < self.head_slot
        }
    }

    fn apply_prune_base(&self, new_base: u8) -> (SmallSeq, SmallSeq, u8, bool) {
        let drop_n = (new_base - self.journal_base) as usize;
        let new_jent = self.journal_entries.suffix_from(drop_n);
        let new_slots = self.entry_slots.suffix_from(drop_n);
        let new_head = if new_slots.len > 0 {
            new_slots.elems[0]
        } else {
            self.write_slot
        };
        let new_wrapped = if new_slots.len == 0 || (self.ring_wrapped && new_head < self.head_slot)
        {
            false
        } else {
            self.ring_wrapped
        };
        (new_jent, new_slots, new_head, new_wrapped)
    }

    fn check_invariants(&self) {
        let dur = self.db_durable.as_slice();
        let vis = self.db_visible.as_slice();
        let jent = self.journal_entries.as_slice();
        let slots = self.entry_slots.as_slice();
        let ack = self.ack_chain.as_slice();
        let jbase = self.journal_base as usize;

        // 1. PreconfirmedBlocksNeverLost
        let safe_len = if self.pending_op == BjPendingOp::Rollback {
            ack.len() - self.pending_val as usize
        } else {
            ack.len()
        };
        assert!(
            jbase <= dur.len() && dur.len() <= jbase + jent.len(),
            "PreconfirmedBlocksNeverLost (lineage bounds) violated: {self:?}"
        );
        let rec = self
            .db_durable
            .concat(self.journal_entries.suffix_from(dur.len() - jbase));
        let rec_slice = rec.as_slice();
        assert!(
            rec_slice.len() >= safe_len && rec_slice[..safe_len] == ack[..safe_len],
            "PreconfirmedBlocksNeverLost violated: {self:?}"
        );
        if self.ambiguous_commit > 0 {
            assert!(
                rec_slice.len() == ack.len() + 1
                    && rec_slice[rec_slice.len() - 1] == self.ambiguous_commit,
                "PreconfirmedBlocksNeverLost (ambiguousCommit bound) violated: {self:?}"
            );
        }
        if !self.crashed && self.pending_op == BjPendingOp::None && self.ambiguous_commit == 0 {
            assert!(
                jbase + jent.len() == ack.len() && jent == &ack[jbase..],
                "PreconfirmedBlocksNeverLost (quiescent journal alignment) violated: {self:?}"
            );
        }

        // 2. DurableJournalOverlapExact (in EVERY state, including crashed/mid-op!)
        let overlap = dur.len() - jbase;
        assert_eq!(
            &jent[..overlap],
            &dur[jbase..],
            "DurableJournalOverlapExact violated: {self:?}"
        );

        // 3. VisibleStateMatchesAckChain
        if !self.crashed && self.pending_op == BjPendingOp::None {
            assert!(
                !self.torn_tail
                    && self.corrupt_idx == 0
                    && vis.len() <= ack.len()
                    && vis == &ack[..vis.len()],
                "VisibleStateMatchesAckChain (prefix) violated: {self:?}"
            );
            if vis.len() == jbase + jent.len() {
                assert!(
                    vis == ack && self.ambiguous_commit == 0,
                    "VisibleStateMatchesAckChain (full replay) violated: {self:?}"
                );
            }
        }

        // 4. PruneNeverDropsUncheckpointedBlocks
        assert!(jbase <= dur.len());
        if self.pending_sb_base >= 0 {
            let pb = self.pending_sb_base as usize;
            assert!(
                pb > jbase && pb <= dur.len(),
                "PruneNeverDropsUncheckpointedBlocks violated: {self:?}"
            );
        }

        // 5. MidFileBitRotFailsClosed
        if self.corrupt_idx > 0 {
            let amb_extra = usize::from(self.ambiguous_commit > 0);
            assert!(
                self.crashed
                    && (self.corrupt_idx as usize) < jent.len()
                    && jbase + jent.len() == ack.len() + amb_extra,
                "MidFileBitRotFailsClosed violated: {self:?}"
            );
        }

        // 6. RingNeverOverwritesLiveEntries
        assert!(
            self.head_slot < BJ_RING_SLOTS && self.write_slot < BJ_RING_SLOTS,
            "RingNeverOverwritesLiveEntries (slot range) violated: {self:?}"
        );
        if !self.ring_wrapped {
            assert!(
                self.head_slot <= self.write_slot,
                "RingNeverOverwritesLiveEntries (unwrapped order) violated: {self:?}"
            );
        } else {
            assert!(
                self.write_slot < self.head_slot,
                "RingNeverOverwritesLiveEntries (wrapped guard page) violated: {self:?}"
            );
        }
        assert_eq!(
            slots.len(),
            jent.len(),
            "RingNeverOverwritesLiveEntries (slot count) violated: {self:?}"
        );
        for (i, &s) in slots.iter().enumerate() {
            assert!(s < BJ_RING_SLOTS);
            let in_arc = if !self.ring_wrapped {
                s >= self.head_slot && s < self.write_slot
            } else {
                s >= self.head_slot || s < self.write_slot
            };
            assert!(
                in_arc,
                "RingNeverOverwritesLiveEntries (slot {s} outside active arc) violated: {self:?}"
            );
            for &s2 in &slots[i + 1..] {
                assert_ne!(
                    s, s2,
                    "RingNeverOverwritesLiveEntries (live slot collision) violated: {self:?}"
                );
            }
        }
    }

    fn successors(&self) -> Vec<Self> {
        let mut out = Vec::new();
        let dur_len = self.db_durable.len as usize;
        let vis_len = self.db_visible.len as usize;
        let jbase = self.journal_base as usize;
        let jent_len = self.journal_entries.len as usize;
        let ack_len = self.ack_chain.len as usize;
        let has_space = self.ring_has_space();

        // 1. BeginCommitL2(fork)
        if !self.crashed
            && !self.tainted
            && !self.torn_tail
            && self.corrupt_idx == 0
            && self.pending_sb_base == -1
            && self.pending_op == BjPendingOp::None
            && self.ambiguous_commit == 0
            && vis_len < BJ_MAX_BLOCKS
            && vis_len == jbase + jent_len
        {
            for f in 1..=BJ_MAX_FORKS {
                let mut n = *self;
                n.db_visible = n.db_visible.append(f);
                n.pending_op = BjPendingOp::Commit;
                n.pending_val = f;
                out.push(n);
            }
        }

        // 2. FinishCommitL2
        if !self.crashed && !self.tainted && self.pending_op == BjPendingOp::Commit && has_space {
            let mut n = *self;
            n.journal_entries = n.journal_entries.append(self.pending_val);
            n.entry_slots = n.entry_slots.append(self.write_slot);
            n.write_slot = Self::next_slot(self.write_slot);
            n.ring_wrapped = self.ring_wrapped || (self.write_slot + 1 == BJ_RING_SLOTS);
            n.ack_chain = n.ack_chain.append(self.pending_val);
            n.pending_op = BjPendingOp::None;
            n.pending_val = 0;
            out.push(n);
        }

        // 3. AbortCommitL2CleanWriteFault
        if !self.crashed
            && !self.tainted
            && self.pending_op == BjPendingOp::Commit
            && vis_len > dur_len
        {
            let mut n = *self;
            n.db_visible = n.db_visible.prefix(vis_len - 1);
            n.pending_op = BjPendingOp::None;
            n.pending_val = 0;
            out.push(n);
        }

        // 4. AbortCommitL2SyncFault
        if !self.crashed
            && !self.tainted
            && self.pending_op == BjPendingOp::Commit
            && has_space
            && vis_len > dur_len
        {
            let mut n = *self;
            n.db_visible = n.db_visible.prefix(vis_len - 1);
            n.tainted = true;
            out.push(n);
        }

        // 5. BeginRollbackL2(depth)
        if !self.crashed
            && !self.tainted
            && !self.torn_tail
            && self.corrupt_idx == 0
            && self.pending_sb_base == -1
            && self.pending_op == BjPendingOp::None
            && self.ambiguous_commit == 0
            && vis_len == jbase + jent_len
        {
            for d in 1..=BJ_MAX_BLOCKS {
                if d <= vis_len - dur_len {
                    let mut n = *self;
                    n.db_visible = n.db_visible.prefix(vis_len - d);
                    n.pending_op = BjPendingOp::Rollback;
                    n.pending_val = d as u8;
                    out.push(n);
                }
            }
        }

        // 6. FinishRollbackL2
        if !self.crashed && !self.tainted && self.pending_op == BjPendingOp::Rollback && has_space {
            let d = self.pending_val as usize;
            let mut n = *self;
            n.journal_entries = n.journal_entries.prefix(jent_len - d);
            n.entry_slots = n.entry_slots.prefix(jent_len - d);
            n.write_slot = Self::next_slot(self.write_slot);
            n.ring_wrapped = self.ring_wrapped || (self.write_slot + 1 == BJ_RING_SLOTS);
            n.ack_chain = n.ack_chain.prefix(ack_len - d);
            n.pending_op = BjPendingOp::None;
            n.pending_val = 0;
            out.push(n);
        }

        // 7. AbortRollbackL2SyncFault
        if !self.crashed && !self.tainted && self.pending_op == BjPendingOp::Rollback && has_space {
            let mut n = *self;
            n.tainted = true;
            out.push(n);
        }

        // 8. AsyncCheckpoint (bounded by checkpoint_lag >= 1: never promotes un-journaled tip!)
        if !self.crashed
            && dur_len < vis_len
            && (!(self.pending_op == BjPendingOp::Commit && !self.tainted)
                || dur_len + 1 < vis_len)
        {
            let mut n = *self;
            n.db_durable = n.db_visible.prefix(dur_len + 1);
            out.push(n);
        }

        // 9. StagePruneSuperblock
        if !self.crashed
            && !self.tainted
            && !self.torn_tail
            && self.corrupt_idx == 0
            && self.pending_sb_base == -1
            && self.pending_op == BjPendingOp::None
            && jbase < dur_len
        {
            let mut n = *self;
            n.pending_sb_base = dur_len as i8;
            out.push(n);
        }

        // 10. SyncPruneSuperblock
        if !self.crashed
            && !self.tainted
            && !self.torn_tail
            && self.corrupt_idx == 0
            && self.pending_sb_base > self.journal_base as i8
            && (self.pending_sb_base as usize) <= dur_len
            && self.pending_op == BjPendingOp::None
        {
            let pb = self.pending_sb_base as u8;
            let (new_jent, new_slots, new_head, new_wrapped) = self.apply_prune_base(pb);
            let mut n = *self;
            n.journal_base = pb;
            n.journal_entries = new_jent;
            n.entry_slots = new_slots;
            n.head_slot = new_head;
            n.ring_wrapped = new_wrapped;
            n.pending_sb_base = -1;
            out.push(n);
        }

        // 11. FailPruneSuperblockSync
        if !self.crashed
            && !self.tainted
            && !self.torn_tail
            && self.corrupt_idx == 0
            && self.pending_sb_base > self.journal_base as i8
            && (self.pending_sb_base as usize) <= dur_len
            && self.pending_op == BjPendingOp::None
        {
            let mut n = *self;
            n.tainted = true;
            out.push(n);
        }

        // 12. GrowRing
        if !self.crashed
            && !self.tainted
            && !self.torn_tail
            && self.corrupt_idx == 0
            && self.pending_sb_base == -1
            && !has_space
        {
            let mut n = *self;
            n.head_slot = 0;
            n.write_slot = jent_len as u8;
            n.ring_wrapped = false;
            n.entry_slots = SmallSeq::packed_slots(jent_len);
            out.push(n);
        }

        // 13. FailGrowPostRenameDirSync
        if !self.crashed
            && !self.tainted
            && !self.torn_tail
            && self.corrupt_idx == 0
            && self.pending_sb_base == -1
            && !has_space
            && (self.pending_op != BjPendingOp::Commit || vis_len > dur_len)
        {
            let mut n = *self;
            if self.pending_op == BjPendingOp::Commit {
                n.db_visible = n.db_visible.prefix(vis_len - 1);
            }
            n.pending_op = BjPendingOp::None;
            n.pending_val = 0;
            n.head_slot = 0;
            n.write_slot = jent_len as u8;
            n.ring_wrapped = false;
            n.entry_slots = SmallSeq::packed_slots(jent_len);
            n.tainted = true;
            out.push(n);
        }

        // 14. InjectMidFileBitRot(idx)
        if !self.crashed
            && self.corrupt_idx == 0
            && self.pending_op == BjPendingOp::None
            && self.pending_sb_base == -1
            && jent_len >= 2
        {
            for idx in 1..=BJ_MAX_BLOCKS {
                if idx < jent_len {
                    let mut n = *self;
                    n.db_visible = n.db_durable;
                    n.corrupt_idx = idx as u8;
                    n.tainted = false;
                    n.crashed = true;
                    out.push(n);
                }
            }
        }

        // 15. PowerCut(persistPending, injectTear)
        if !self.crashed {
            for persist_pending in [false, true] {
                if self.pending_op == BjPendingOp::None
                    && self.pending_sb_base == -1
                    && persist_pending
                {
                    continue;
                }
                if self.pending_op != BjPendingOp::None && !has_space && persist_pending {
                    continue;
                }
                for inject_tear in [false, true] {
                    let prune_lands = self.pending_sb_base >= 0 && persist_pending;
                    let (p_jent, p_slots, p_head, p_wrapped) = if prune_lands {
                        self.apply_prune_base(self.pending_sb_base as u8)
                    } else {
                        (
                            self.journal_entries,
                            self.entry_slots,
                            self.head_slot,
                            self.ring_wrapped,
                        )
                    };
                    let mut n = *self;
                    n.db_visible = n.db_durable;
                    n.journal_base = if prune_lands {
                        self.pending_sb_base as u8
                    } else {
                        self.journal_base
                    };
                    n.journal_entries = match (self.pending_op, persist_pending) {
                        (BjPendingOp::Commit, true) => self.journal_entries.append(self.pending_val),
                        (BjPendingOp::Rollback, true) => {
                            self.journal_entries.prefix(jent_len - self.pending_val as usize)
                        }
                        _ => p_jent,
                    };
                    n.entry_slots = match (self.pending_op, persist_pending) {
                        (BjPendingOp::Commit, true) => self.entry_slots.append(self.write_slot),
                        (BjPendingOp::Rollback, true) => {
                            self.entry_slots.prefix(jent_len - self.pending_val as usize)
                        }
                        _ => p_slots,
                    };
                    n.head_slot = if prune_lands { p_head } else { self.head_slot };
                    n.write_slot = if self.pending_op != BjPendingOp::None && persist_pending {
                        Self::next_slot(self.write_slot)
                    } else {
                        self.write_slot
                    };
                    n.ring_wrapped = if prune_lands {
                        p_wrapped
                    } else if self.pending_op != BjPendingOp::None && persist_pending {
                        self.ring_wrapped || (self.write_slot + 1 == BJ_RING_SLOTS)
                    } else {
                        self.ring_wrapped
                    };
                    n.ack_chain = match (self.pending_op, persist_pending) {
                        (BjPendingOp::Rollback, true) => {
                            self.ack_chain.prefix(ack_len - self.pending_val as usize)
                        }
                        _ => self.ack_chain,
                    };
                    n.ambiguous_commit = match (self.pending_op, persist_pending) {
                        (BjPendingOp::Commit, true) => self.pending_val,
                        _ => self.ambiguous_commit,
                    };
                    n.pending_op = BjPendingOp::None;
                    n.pending_val = 0;
                    n.torn_tail = n.torn_tail || inject_tear;
                    n.tainted = false;
                    n.pending_sb_base = -1;
                    n.crashed = true;
                    out.push(n);
                }
            }
        }

        // 16. Attach (phase 1 of crash recovery — strictly disabled on mid-ring corruption!)
        if self.crashed && self.corrupt_idx == 0 {
            let mut n = *self;
            n.torn_tail = false;
            n.tainted = false;
            n.pending_sb_base = -1;
            n.crashed = false;
            out.push(n);
        }

        // 17. ReplayOne (phase 2a: replay one pending journaled block)
        if !self.crashed
            && !self.tainted
            && !self.torn_tail
            && self.corrupt_idx == 0
            && self.pending_sb_base == -1
            && self.pending_op == BjPendingOp::None
            && vis_len < jbase + jent_len
        {
            let next_idx = vis_len - jbase;
            let next_blk = self.journal_entries.as_slice()[next_idx];
            let adopting_amb = vis_len == ack_len && self.ambiguous_commit > 0;
            let mut n = *self;
            n.db_visible = n.db_visible.append(next_blk);
            if adopting_amb {
                n.ack_chain = n.ack_chain.append(next_blk);
                n.ambiguous_commit = 0;
            }
            out.push(n);
        }

        // 18. RollbackUnreplayed (phase 2b: `rollback_l2_to_block(dbVisible)`)
        if !self.crashed
            && !self.tainted
            && !self.torn_tail
            && self.corrupt_idx == 0
            && self.pending_sb_base == -1
            && self.pending_op == BjPendingOp::None
            && has_space
            && vis_len < jbase + jent_len
        {
            let mut n = *self;
            n.journal_entries = n.journal_entries.prefix(vis_len - jbase);
            n.entry_slots = n.entry_slots.prefix(vis_len - jbase);
            n.write_slot = Self::next_slot(self.write_slot);
            n.ring_wrapped = self.ring_wrapped || (self.write_slot + 1 == BJ_RING_SLOTS);
            n.ack_chain = n.ack_chain.prefix(vis_len);
            n.ambiguous_commit = 0;
            out.push(n);
        }

        // 19. OperatorRestore (external recovery after fail-closed mid-ring bit-rot)
        if self.crashed && self.corrupt_idx > 0 {
            let mut n = *self;
            n.torn_tail = false;
            n.corrupt_idx = 0;
            n.tainted = false;
            n.pending_sb_base = -1;
            n.crashed = false;
            out.push(n);
        }

        out
    }
}

#[test]
fn tla_exhaustive_bfs_block_journal_crash_and_reorg() {
    let init = BlockJournalState::init();
    let mut visited: HashSet<BlockJournalState> = HashSet::new();
    let mut queue: VecDeque<BlockJournalState> = VecDeque::new();
    let mut edges: Vec<(BlockJournalState, Vec<BlockJournalState>)> = Vec::new();
    visited.insert(init);
    queue.push_back(init);

    let mut generated: usize = 1;
    let mut mid_rot_states = 0usize;
    let mut torn_states = 0usize;
    let mut pruned_states = 0usize;
    let mut wrapped_states = 0usize;
    let mut full_ring_states = 0usize;
    let mut case3_states = 0usize;
    let mut mid_op_states = 0usize;
    let mut partial_replay_states = 0usize;
    let mut ambiguous_states = 0usize;
    let mut rollback_taint_states = 0usize;
    let mut sb_sync_taint_states = 0usize;
    while let Some(st) = queue.pop_front() {
        st.check_invariants();
        if st.corrupt_idx > 0 {
            mid_rot_states += 1;
        }
        if st.torn_tail {
            torn_states += 1;
        }
        if st.journal_base > 0 {
            pruned_states += 1;
        }
        if st.ring_wrapped {
            wrapped_states += 1;
        }
        if !st.ring_has_space() {
            full_ring_states += 1;
        }
        if st.pending_op != BjPendingOp::None {
            mid_op_states += 1;
        }
        if !st.crashed
            && st.pending_op == BjPendingOp::None
            && (st.db_visible.len as usize)
                < (st.journal_base as usize + st.journal_entries.len as usize)
        {
            partial_replay_states += 1;
        }
        if st.ambiguous_commit > 0 {
            ambiguous_states += 1;
        }
        if st.tainted && st.pending_op == BjPendingOp::Rollback {
            rollback_taint_states += 1;
        }
        if st.tainted && st.pending_sb_base >= 0 {
            sb_sync_taint_states += 1;
        }
        if st.crashed
            && st.corrupt_idx == 0
            && (st.journal_base as usize + st.journal_entries.len as usize)
                < st.db_durable.len as usize
        {
            case3_states += 1;
        }
        let nexts = st.successors();
        assert!(!nexts.is_empty(), "deadlock in BlockJournalState: {st:?}");
        // Verify zero duplicate successors from a single state (guarantees 1-to-1 TLC parity).
        let unique_nexts: HashSet<BlockJournalState> = nexts.iter().copied().collect();
        assert_eq!(
            unique_nexts.len(),
            nexts.len(),
            "duplicate successor edge breaks 1-to-1 TLC generated count parity in state: {st:?}"
        );
        generated += nexts.len();
        for &nxt in &nexts {
            if visited.insert(nxt) {
                queue.push_back(nxt);
            }
        }
        edges.push((st, nexts));
    }

    assert_always_eventually_good(
        &edges,
        |s| {
            !s.crashed
                && s.pending_op == BjPendingOp::None
                && s.pending_sb_base == -1
                && s.ambiguous_commit == 0
                && !s.tainted
                && !s.torn_tail
                && s.corrupt_idx == 0
                && (s.db_visible.len as usize)
                    == (s.journal_base as usize + s.journal_entries.len as usize)
        },
        "BlockJournalCrashAndReorg (GoodStateReachableFromEveryState)",
    );
    // Exact 1-to-1 generated-edge and distinct-state parity with Java TLC!
    assert_eq!(generated, 32_179, "generated state count diverged from TLC");
    assert_eq!(
        visited.len(),
        8_461,
        "distinct state count diverged from TLC"
    );
    assert_eq!(case3_states, 0, "H4 eliminates all Case-3 mid-commit states");
    assert!(mid_rot_states > 0);
    assert!(torn_states > 0);
    assert!(pruned_states > 0);
    assert!(wrapped_states > 0, "circular ring wrap states must be reached");
    assert!(full_ring_states > 0, "ring full -> GrowRing states must be reached");
    assert!(mid_op_states > 0);
    assert!(partial_replay_states > 0);
    assert!(ambiguous_states > 0);
    assert!(rollback_taint_states > 0);
    assert!(sb_sync_taint_states > 0);
}
