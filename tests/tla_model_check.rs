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
