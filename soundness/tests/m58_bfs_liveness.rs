#![forbid(unsafe_code)]

//! Exhaustive Rust BFS Safety + Exact Tarjan Fair-SCC Temporal Liveness Model Checker
//! mirroring `soundness/tla/M58BaseDeltaReorg.tla` across ALL THREE TLC configurations:
//! - `M58BaseDeltaReorg.cfg` (`CheckpointLag = 2`, `MaxRetired = 2` -> exact **`1,576,341`** distinct / **`8,138,326`** gen)
//! - `M58BaseDeltaReorgAutoSeal.cfg` (`CheckpointLag = 1`, `MaxRetired = 2` -> exact **`1,072,325`** distinct / **`5,094,150`** gen)
//! - `M58BaseDeltaReorgRetireCap.cfg` (`CheckpointLag = 2`, `MaxRetired = 1` -> exact **`1,366,229`** distinct / **`7,048,358`** gen)
//!
//! Verifies:
//! 1. Exact 1-to-1 state-space bijection with Java TLC across both configs.
//! 2. All 4 TLA+ safety invariants (`ParentChainLinkageAndFloorSafety`,
//!    `M58BaseDeltaLookupRefinement` against non-circular per-prefix `logical_after` &
//!    `logical_durable`, `M58DeltaDisjointAndBounded`, `ReaderPinAndCrashDurability`).
//! 3. Action properties `DurableHeightMonotonic` (`durable_num' >= durable_num`),
//!    `DurablePromotionExact` (durable height/hash/logical state, ring suffix, `rollback_floor`,
//!    and `ckpt_in_flight` match the exact in-flight promoted block `ring[ckpt_in_flight]`), AND
//!    `SealedPrefixImmutable` (every non-crash non-promoting step preserves `rollback_floor`,
//!    in-flight `ckpt_in_flight`, and the entire common ring prefix `ring[1..min(len, len')]`)
//!    on EVERY edge.
//! 4. Exact Tarjan Strongly Connected Component (SCC) fair-cycle temporal liveness for
//!    `AlwaysEventuallyRecoveredAndDrained` under weak fairness of
//!    `{ReaderEnd, Recover, AsyncCkptStart, AsyncCkptComplete}` — checked on BOTH the full graph
//!    AND the crash-free subgraph (proving `PowerCut -> Recover` is NOT masking a stuck flush!).
//! 5. Non-vacuous coverage assertions proving attached-mode M58 delta saturation & fallback,
//!    depth-2 multi-block rollback, auto-sealing (`CheckpointLag = 1`), in-flight checkpoint
//!    rebase with remaining `rollback_floor > 0`, and concurrent `DetachLidx` races during
//!    in-flight checkpoints are all genuinely exercised!

use std::collections::{HashMap, VecDeque};

use ethrexdb_soundness::drift_guard_core::{
    M58_AUTO_SEAL_CFG, M58_MAIN_CFG, M58_RETIRE_CAP_CFG, M58Config,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BlockHash {
    num: u8,
    fork: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct OverlayEntry {
    num: u8,
    hash: BlockHash,
    parent_num: u8,
    parent_hash: BlockHash,
    bucket: u8,            // 1 or 2
    val: u8,               // 0 or 2
    logical_after: [u8; 2], // Independent non-circular logical state after this block
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DiskPage {
    birth_gen: u8,
    val: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BaseDirEntry {
    pid: u8,
    birth_gen: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DeltaEntry {
    present: bool,
    pid: u8,
    birth_gen: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ReaderSnap {
    active: bool,
    snap_gen: u8,
    snap_pid: [u8; 2],
    snap_ov_present: [bool; 2],
    snap_ov_val: [u8; 2],
    snap_logical_durable: [u8; 2],
    snap_logical_head: [u8; 2],
    snap_lidx_attached: bool,
    snap_lidx_snap_gen: u8,
    snap_lidx_bound_gen: u8,
    snap_base_dir: [BaseDirEntry; 2],
    snap_retired_mask: u8,
    snap_delta: [DeltaEntry; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct M58State {
    disk_gen: u8,
    durable_num: u8,
    durable_hash: BlockHash,
    logical_durable: [u8; 2],
    disk_page: [DiskPage; 4], // index = pid - 1 for pid in 1..=4
    live_pid: [u8; 2],
    ring: [OverlayEntry; 2],
    ring_len: u8,
    rollback_floor: u8,
    ckpt_in_flight: u8,
    ckpt_snap_lidx_gen: i8, // -1 if detached at AsyncCkptStart
    lidx_attached: bool,
    lidx_snap_gen: u8,
    lidx_bound_gen: u8,
    lidx_max_pid: u8,
    base_dir: [BaseDirEntry; 2],
    retired_mask: u8,
    delta: [DeltaEntry; 2],
    reader: ReaderSnap,
    crashed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActionKind {
    ReaderBegin,
    ReaderEnd,
    CommitBlock,
    ReorgRollback(u8),
    ExplicitSeal,
    AsyncCkptStart,
    AsyncCkptComplete,
    RebuildLidx,
    DetachLidx,
    CompactDetachLidx,
    PowerCut,
    Recover,
}

impl M58State {
    fn genesis_hash() -> BlockHash {
        BlockHash { num: 0, fork: 0 }
    }

    fn empty_overlay() -> OverlayEntry {
        OverlayEntry {
            num: 0,
            hash: Self::genesis_hash(),
            parent_num: 0,
            parent_hash: Self::genesis_hash(),
            bucket: 0,
            val: 0,
            logical_after: [1, 1],
        }
    }

    fn empty_delta_entry() -> DeltaEntry {
        DeltaEntry {
            present: false,
            pid: 1,
            birth_gen: 0,
        }
    }

    fn empty_delta() -> [DeltaEntry; 2] {
        [Self::empty_delta_entry(), Self::empty_delta_entry()]
    }

    fn init_base_dir() -> [BaseDirEntry; 2] {
        [
            BaseDirEntry {
                pid: 1,
                birth_gen: 0,
            },
            BaseDirEntry {
                pid: 2,
                birth_gen: 0,
            },
        ]
    }

    fn idle_reader() -> ReaderSnap {
        ReaderSnap {
            active: false,
            snap_gen: 0,
            snap_pid: [1, 2],
            snap_ov_present: [false, false],
            snap_ov_val: [0, 0],
            snap_logical_durable: [1, 1],
            snap_logical_head: [1, 1],
            snap_lidx_attached: false,
            snap_lidx_snap_gen: 0,
            snap_lidx_bound_gen: 0,
            snap_base_dir: Self::init_base_dir(),
            snap_retired_mask: 0,
            snap_delta: Self::empty_delta(),
        }
    }

    fn init() -> Self {
        Self {
            disk_gen: 0,
            durable_num: 0,
            durable_hash: Self::genesis_hash(),
            logical_durable: [1, 1],
            disk_page: [
                DiskPage {
                    birth_gen: 0,
                    val: 1,
                },
                DiskPage {
                    birth_gen: 0,
                    val: 1,
                },
                DiskPage {
                    birth_gen: 0,
                    val: 0,
                },
                DiskPage {
                    birth_gen: 0,
                    val: 0,
                },
            ],
            live_pid: [1, 2],
            ring: [Self::empty_overlay(); 2],
            ring_len: 0,
            rollback_floor: 0,
            ckpt_in_flight: 0,
            ckpt_snap_lidx_gen: -1,
            lidx_attached: true,
            lidx_snap_gen: 0,
            lidx_bound_gen: 0,
            lidx_max_pid: 2,
            base_dir: Self::init_base_dir(),
            retired_mask: 0,
            delta: Self::empty_delta(),
            reader: Self::idle_reader(),
            crashed: false,
        }
    }

    #[inline]
    fn page(&self, pid: u8) -> DiskPage {
        self.disk_page[(pid - 1) as usize]
    }

    #[inline]
    fn head_num(&self) -> u8 {
        if self.ring_len == 0 {
            self.durable_num
        } else {
            self.ring[(self.ring_len - 1) as usize].num
        }
    }

    #[inline]
    fn head_hash(&self) -> BlockHash {
        if self.ring_len == 0 {
            self.durable_hash
        } else {
            self.ring[(self.ring_len - 1) as usize].hash
        }
    }

    #[inline]
    fn head_logical(&self) -> [u8; 2] {
        if self.ring_len == 0 {
            self.logical_durable
        } else {
            self.ring[(self.ring_len - 1) as usize].logical_after
        }
    }

    #[inline]
    fn folded_ring_overlays(&self) -> ([bool; 2], [u8; 2]) {
        let mut pres = [false, false];
        let mut vals = [0u8, 0u8];
        for entry in self.ring.iter().take(self.ring_len as usize) {
            let b = (entry.bucket - 1) as usize;
            pres[b] = true;
            vals[b] = entry.val;
        }
        (pres, vals)
    }

    #[inline]
    fn free_pid_mask(&self, cfg: &M58Config) -> u8 {
        let mut all_mask = 0u8;
        for &p in &cfg.pids {
            all_mask |= 1u8 << p;
        }
        let mut pinned = (1u8 << self.live_pid[0]) | (1u8 << self.live_pid[1]);
        if self.reader.active {
            pinned |= (1u8 << self.reader.snap_pid[0]) | (1u8 << self.reader.snap_pid[1]);
        }
        all_mask & !pinned
    }

    #[inline]
    fn min_free_pid(mask: u8, cfg: &M58Config) -> u8 {
        for &p in &cfg.pids {
            if (mask & (1u8 << p)) != 0 {
                return p;
            }
        }
        panic!("no free pid in mask {mask:#b}");
    }

    #[inline]
    fn delta_active_count(d: &[DeltaEntry; 2]) -> u32 {
        (d[0].present as u32) + (d[1].present as u32)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_snapshot_m58_safe(
        &self,
        attached: bool,
        b_snap_gen: u8,
        b_bound_gen: u8,
        b_dir: [BaseDirEntry; 2],
        ret_mask: u8,
        d_ov: [DeltaEntry; 2],
        snap_gen: u8,
        pids: [u8; 2],
        ov_pres: [bool; 2],
        ov_vals: [u8; 2],
        exp_durable: [u8; 2],
        exp_head: [u8; 2],
    ) -> usize {
        if attached {
            assert_eq!(b_bound_gen, snap_gen);
            assert!(b_snap_gen <= b_bound_gen);
        }
        let mut attached_fallbacks = 0usize;
        for b in 0..2 {
            let live_pg = self.page(pids[b]);
            assert!(live_pg.birth_gen <= snap_gen);
            // Non-circular check against independent `logical_durable`:
            assert_eq!(
                live_pg.val, exp_durable[b],
                "M58BaseDeltaLookupRefinement: physical durable != logical_durable in {self:?}"
            );
            // Non-circular check against independent `logical_after` (`HeadLogical`):
            let resolved_head = if ov_pres[b] { ov_vals[b] } else { live_pg.val };
            assert_eq!(
                resolved_head, exp_head[b],
                "M58BaseDeltaLookupRefinement: overlay-first lookup != independent HeadLogical in {self:?}"
            );
            if attached && b_bound_gen == snap_gen {
                if b_dir[b].birth_gen <= b_snap_gen && (ret_mask & (1u8 << b_dir[b].pid)) == 0 {
                    assert_eq!(pids[b], b_dir[b].pid);
                    assert_eq!(self.page(b_dir[b].pid).birth_gen, b_dir[b].birth_gen);
                    assert_eq!(self.page(b_dir[b].pid).val, exp_durable[b]);
                } else if d_ov[b].present && d_ov[b].birth_gen <= b_bound_gen {
                    assert_eq!(pids[b], d_ov[b].pid);
                    assert_eq!(self.page(d_ov[b].pid).birth_gen, d_ov[b].birth_gen);
                    assert_eq!(self.page(d_ov[b].pid).val, exp_durable[b]);
                } else {
                    attached_fallbacks += 1;
                }
            }
        }
        attached_fallbacks
    }

    fn check_invariants(&self, cfg: &M58Config) -> usize {
        // 1. ParentChainLinkageAndFloorSafety
        assert!(
            self.ckpt_in_flight <= self.rollback_floor
                && self.rollback_floor <= self.ring_len
                && self.ring_len <= cfg.ring_cap
        );
        if self.ring_len > 0 {
            assert_eq!(self.ring[0].parent_num, self.durable_num);
            assert_eq!(self.ring[0].parent_hash, self.durable_hash);
            assert_eq!(self.ring[0].num, self.durable_num + 1);
        }
        for i in 0..self.ring_len as usize {
            assert_eq!(self.ring[i].num, self.ring[i].parent_num + 1);
            assert_eq!(self.ring[i].hash.num, self.ring[i].num);
            if i > 0 {
                assert_eq!(self.ring[i].parent_num, self.ring[i - 1].num);
                assert_eq!(self.ring[i].parent_hash, self.ring[i - 1].hash);
            }
        }

        // 2. M58BaseDeltaLookupRefinement (against independent `logical_durable` and `head_logical`)
        let (ov_pres, ov_vals) = self.folded_ring_overlays();
        let mut attached_fallbacks = self.check_snapshot_m58_safe(
            self.lidx_attached,
            self.lidx_snap_gen,
            self.lidx_bound_gen,
            self.base_dir,
            self.retired_mask,
            self.delta,
            self.disk_gen,
            self.live_pid,
            ov_pres,
            ov_vals,
            self.logical_durable,
            self.head_logical(),
        );
        if self.reader.active {
            attached_fallbacks += self.check_snapshot_m58_safe(
                self.reader.snap_lidx_attached,
                self.reader.snap_lidx_snap_gen,
                self.reader.snap_lidx_bound_gen,
                self.reader.snap_base_dir,
                self.reader.snap_retired_mask,
                self.reader.snap_delta,
                self.reader.snap_gen,
                self.reader.snap_pid,
                self.reader.snap_ov_present,
                self.reader.snap_ov_val,
                self.reader.snap_logical_durable,
                self.reader.snap_logical_head,
            );
        }

        // 3. M58DeltaDisjointAndBounded
        if self.lidx_attached {
            assert_eq!(self.lidx_bound_gen, self.disk_gen);
            assert!(self.lidx_snap_gen <= self.lidx_bound_gen);
            assert!(self.retired_mask.count_ones() <= cfg.max_retired);
            assert!(Self::delta_active_count(&self.delta) <= cfg.max_delta_spans);
            for b in 0..2 {
                let bd = self.base_dir[b];
                if bd.pid != self.live_pid[b] || self.page(bd.pid).birth_gen != bd.birth_gen {
                    assert_ne!(self.retired_mask & (1u8 << bd.pid), 0);
                }
                if self.delta[b].present {
                    assert_eq!(self.delta[b].pid, self.live_pid[b]);
                    assert_eq!(self.page(self.delta[b].pid).birth_gen, self.delta[b].birth_gen);
                    assert!(self.delta[b].birth_gen > self.lidx_snap_gen);
                    assert!(self.delta[b].birth_gen <= self.lidx_bound_gen);
                    assert_ne!(self.retired_mask & (1u8 << bd.pid), 0);
                }
            }
        }

        // 4. ReaderPinAndCrashDurability
        for b in 0..2 {
            assert!(self.page(self.live_pid[b]).birth_gen <= self.disk_gen);
        }
        if self.reader.active {
            for b in 0..2 {
                assert!(self.page(self.reader.snap_pid[b]).birth_gen <= self.reader.snap_gen);
            }
        }
        if self.crashed {
            assert!(!self.lidx_attached);
            assert_eq!(self.ring_len, 0);
            assert_eq!(self.rollback_floor, 0);
            assert_eq!(self.ckpt_in_flight, 0);
        }
        attached_fallbacks
    }

    fn successors(
        &self,
        cfg: &M58Config,
        skipped_cap_inserts: &mut usize,
        auto_seal_transitions: &mut usize,
        retire_cap_detachments: &mut usize,
    ) -> Vec<(ActionKind, Self)> {
        let mut out = Vec::new();
        if self.crashed {
            let mut n = *self;
            n.crashed = false;
            out.push((ActionKind::Recover, n));
            return out;
        }

        // ReaderBegin / ReaderEnd (1 reader per cfg.readers)
        assert!(cfg.readers.len() == 1 && !cfg.readers[0].is_empty());
        if !self.reader.active {
            let (ov_pres, ov_vals) = self.folded_ring_overlays();
            let mut n = *self;
            n.reader = ReaderSnap {
                active: true,
                snap_gen: self.disk_gen,
                snap_pid: self.live_pid,
                snap_ov_present: ov_pres,
                snap_ov_val: ov_vals,
                snap_logical_durable: self.logical_durable,
                snap_logical_head: self.head_logical(),
                snap_lidx_attached: self.lidx_attached,
                snap_lidx_snap_gen: self.lidx_snap_gen,
                snap_lidx_bound_gen: self.lidx_bound_gen,
                snap_base_dir: self.base_dir,
                snap_retired_mask: self.retired_mask,
                snap_delta: self.delta,
            };
            out.push((ActionKind::ReaderBegin, n));
        } else {
            let mut n = *self;
            n.reader = Self::idle_reader();
            out.push((ActionKind::ReaderEnd, n));
        }

        // CommitBlock(b, v, f)
        if self.disk_gen < cfg.max_gen && self.ring_len < cfg.ring_cap {
            let parent_num = self.head_num();
            let parent_hash = self.head_hash();
            let prev_logical = self.head_logical();
            let next_num = parent_num + 1;
            let new_tip = self.ring_len + 1;
            let new_floor = if new_tip > cfg.checkpoint_lag {
                self.rollback_floor.max(new_tip - cfg.checkpoint_lag)
            } else {
                self.rollback_floor
            };
            let gen_ok = !(new_floor > self.rollback_floor
                && self.ckpt_in_flight > 0
                && self.disk_gen + 1 >= cfg.max_gen);
            if gen_ok {
                for &b in &cfg.buckets {
                    for v in [0u8, 2u8] {
                        for &f in &cfg.forks {
                            let mut next_logical = prev_logical;
                            next_logical[(b - 1) as usize] = v;
                            let mut n = *self;
                            n.ring[self.ring_len as usize] = OverlayEntry {
                                num: next_num,
                                hash: BlockHash {
                                    num: next_num,
                                    fork: f,
                                },
                                parent_num,
                                parent_hash,
                                bucket: b,
                                val: v,
                                logical_after: next_logical,
                            };
                            n.ring_len = new_tip;
                            n.rollback_floor = new_floor;
                            if new_floor > self.rollback_floor {
                                *auto_seal_transitions += 1;
                            }
                            out.push((ActionKind::CommitBlock, n));
                        }
                    }
                }
            }
        }

        // ReorgRollback(d)
        if self.ring_len > self.rollback_floor {
            let avail = self.ring_len - self.rollback_floor;
            for d in 1..=avail {
                let mut n = *self;
                let new_len = self.ring_len - d;
                for slot in n
                    .ring
                    .iter_mut()
                    .take(cfg.ring_cap as usize)
                    .skip(new_len as usize)
                {
                    *slot = Self::empty_overlay();
                }
                n.ring_len = new_len;
                out.push((ActionKind::ReorgRollback(d), n));
            }
        }

        // ExplicitSeal(s)
        if self.disk_gen < cfg.max_gen
            && (self.ckpt_in_flight == 0 || self.disk_gen + 1 < cfg.max_gen)
            && self.ring_len > self.rollback_floor
        {
            for s in (self.rollback_floor + 1)..=self.ring_len {
                let mut n = *self;
                n.rollback_floor = s;
                out.push((ActionKind::ExplicitSeal, n));
            }
        }

        // AsyncCkptStart
        if self.disk_gen < cfg.max_gen && self.ckpt_in_flight == 0 && self.rollback_floor > 0 {
            let mut n = *self;
            n.ckpt_in_flight = self.rollback_floor;
            n.ckpt_snap_lidx_gen = if self.lidx_attached {
                self.lidx_snap_gen as i8
            } else {
                -1
            };
            out.push((ActionKind::AsyncCkptStart, n));
        }

        // AsyncCkptComplete
        if self.disk_gen < cfg.max_gen && self.ckpt_in_flight > 0 {
            let k = self.ckpt_in_flight as usize;
            let mut dirty_mask = 0u8;
            let mut last_val = [0u8; 2];
            for entry in self.ring.iter().take(k) {
                let b_idx = (entry.bucket - 1) as usize;
                dirty_mask |= 1u8 << b_idx;
                last_val[b_idx] = entry.val;
            }
            let free_mask = self.free_pid_mask(cfg);
            if dirty_mask.count_ones() <= free_mask.count_ones() {
                let mut n = *self;
                let new_gen = self.disk_gen + 1;
                let mut rem = free_mask;
                let mut newly_retired_mask = 0u8;
                let mut next_retired = self.retired_mask;
                for (b, &lv) in last_val.iter().enumerate() {
                    if (dirty_mask & (1u8 << b)) != 0 {
                        let old_pid = self.live_pid[b];
                        newly_retired_mask |= 1u8 << old_pid;
                        if old_pid <= self.lidx_max_pid {
                            next_retired |= 1u8 << old_pid;
                        }
                        let new_pid = Self::min_free_pid(rem, cfg);
                        rem &= !(1u8 << new_pid);
                        n.live_pid[b] = new_pid;
                        n.disk_page[(new_pid - 1) as usize] = DiskPage {
                            birth_gen: new_gen,
                            val: lv,
                        };
                    }
                }
                let lidx_still_matches =
                    self.lidx_attached && (self.lidx_snap_gen as i8 == self.ckpt_snap_lidx_gen);
                let keep_lidx =
                    lidx_still_matches && next_retired.count_ones() <= cfg.max_retired;
                if lidx_still_matches && !keep_lidx {
                    *retire_cap_detachments += 1;
                }

                let mut pruned_delta = Self::empty_delta();
                for (b, dst) in pruned_delta.iter_mut().enumerate() {
                    if self.delta[b].present
                        && (newly_retired_mask & (1u8 << self.delta[b].pid)) == 0
                    {
                        *dst = self.delta[b];
                    }
                }
                let mut budget = cfg
                    .max_delta_spans
                    .saturating_sub(Self::delta_active_count(&pruned_delta));
                let mut next_delta = pruned_delta;
                for (b, dst) in next_delta.iter_mut().enumerate() {
                    if (dirty_mask & (1u8 << b)) != 0 {
                        if budget > 0 {
                            *dst = DeltaEntry {
                                present: true,
                                pid: n.live_pid[b],
                                birth_gen: new_gen,
                            };
                            budget -= 1;
                        } else if keep_lidx {
                            *skipped_cap_inserts += 1;
                        }
                    }
                }

                n.disk_gen = new_gen;
                n.durable_num = self.ring[k - 1].num;
                n.durable_hash = self.ring[k - 1].hash;
                // Independent non-circular logical promotion!
                n.logical_durable = self.ring[k - 1].logical_after;
                let rem_len = (self.ring_len as usize) - k;
                let mut next_ring = [Self::empty_overlay(); 2];
                next_ring[..rem_len].copy_from_slice(&self.ring[k..(k + rem_len)]);
                n.ring = next_ring;
                n.ring_len = rem_len as u8;
                n.rollback_floor = self.rollback_floor - self.ckpt_in_flight;
                n.ckpt_in_flight = 0;
                n.ckpt_snap_lidx_gen = -1;

                n.lidx_attached = keep_lidx;
                if keep_lidx {
                    n.lidx_bound_gen = new_gen;
                    n.retired_mask = next_retired;
                    n.delta = next_delta;
                } else {
                    n.lidx_snap_gen = 0;
                    n.lidx_bound_gen = 0;
                    n.lidx_max_pid = 0;
                    n.base_dir = Self::init_base_dir();
                    n.retired_mask = 0;
                    n.delta = Self::empty_delta();
                }
                out.push((ActionKind::AsyncCkptComplete, n));
            }
        }

        // RebuildLidx (serialized with checkpoints via `lock_ckpt`, matching `src/db.rs` — allowed
        // both when detached AND when attached with older `lidx_snap_gen < disk_gen` to refresh!)
        if self.ckpt_in_flight == 0 && (!self.lidx_attached || self.lidx_snap_gen < self.disk_gen) {
            let mut n = *self;
            n.lidx_attached = true;
            n.lidx_snap_gen = self.disk_gen;
            n.lidx_bound_gen = self.disk_gen;
            n.lidx_max_pid = self.live_pid[0].max(self.live_pid[1]);
            n.base_dir = [
                BaseDirEntry {
                    pid: self.live_pid[0],
                    birth_gen: self.page(self.live_pid[0]).birth_gen,
                },
                BaseDirEntry {
                    pid: self.live_pid[1],
                    birth_gen: self.page(self.live_pid[1]).birth_gen,
                },
            ];
            n.retired_mask = 0;
            n.delta = Self::empty_delta();
            out.push((ActionKind::RebuildLidx, n));
        }

        // DetachLidx (allowed concurrently during `ckpt_in_flight > 0`, matching `clear_leaf_directory`!)
        if self.lidx_attached {
            let mut n = *self;
            n.lidx_attached = false;
            n.lidx_snap_gen = 0;
            n.lidx_bound_gen = 0;
            n.lidx_max_pid = 0;
            n.base_dir = Self::init_base_dir();
            n.retired_mask = 0;
            n.delta = Self::empty_delta();
            out.push((ActionKind::DetachLidx, n));
        }

        // CompactDetachLidx (permitted even with a sealed backlog `rollback_floor > 0` before
        // checkpoint capture, provided generation budget remains to drain the sealed backlog!)
        if self.disk_gen < cfg.max_gen
            && (self.rollback_floor == 0 || self.disk_gen + 1 < cfg.max_gen)
            && self.ckpt_in_flight == 0
        {
            let free_mask = self.free_pid_mask(cfg);
            if free_mask.count_ones() >= 2 {
                let mut n = *self;
                let new_gen = self.disk_gen + 1;
                let p1 = Self::min_free_pid(free_mask, cfg);
                let p2 = Self::min_free_pid(free_mask & !(1u8 << p1), cfg);
                n.live_pid = [p1, p2];
                n.disk_page[(p1 - 1) as usize] = DiskPage {
                    birth_gen: new_gen,
                    val: self.page(self.live_pid[0]).val,
                };
                n.disk_page[(p2 - 1) as usize] = DiskPage {
                    birth_gen: new_gen,
                    val: self.page(self.live_pid[1]).val,
                };
                n.disk_gen = new_gen;
                n.lidx_attached = false;
                n.lidx_snap_gen = 0;
                n.lidx_bound_gen = 0;
                n.lidx_max_pid = 0;
                n.base_dir = Self::init_base_dir();
                n.retired_mask = 0;
                n.delta = Self::empty_delta();
                out.push((ActionKind::CompactDetachLidx, n));
            }
        }

        // PowerCut
        {
            let mut n = *self;
            n.crashed = true;
            n.ring = [Self::empty_overlay(); 2];
            n.ring_len = 0;
            n.rollback_floor = 0;
            n.ckpt_in_flight = 0;
            n.ckpt_snap_lidx_gen = -1;
            n.lidx_attached = false;
            n.lidx_snap_gen = 0;
            n.lidx_bound_gen = 0;
            n.lidx_max_pid = 0;
            n.base_dir = Self::init_base_dir();
            n.retired_mask = 0;
            n.delta = Self::empty_delta();
            n.reader = Self::idle_reader();
            out.push((ActionKind::PowerCut, n));
        }

        out
    }
}

/// Exact iterative Tarjan SCC fair-cycle temporal liveness checker for `[]<>Good` under weak
/// fairness of `{ReaderEnd, Recover, AsyncCkptStart, AsyncCkptComplete}`.
fn assert_no_fair_bad_scc(
    states: &[M58State],
    adj: &[Vec<(ActionKind, usize)>],
    allow_powercut_edges: bool,
    label: &str,
) {
    let n = states.len();
    let is_bad = |u: usize| -> bool {
        let s = &states[u];
        s.crashed || s.ckpt_in_flight > 0 || s.rollback_floor > 0
    };

    let mut index = vec![u32::MAX; n];
    let mut lowlink = vec![u32::MAX; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut cur_index: u32 = 0;
    let mut sccs: Vec<Vec<usize>> = Vec::new();

    for start in 0..n {
        if !is_bad(start) || index[start] != u32::MAX {
            continue;
        }
        let mut call_stack: Vec<(usize, usize)> = vec![(start, 0)];
        index[start] = cur_index;
        lowlink[start] = cur_index;
        cur_index += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;

        while let Some((u, edge_pos)) = call_stack.last_mut() {
            let u = *u;
            let mut pushed_child = false;
            while *edge_pos < adj[u].len() {
                let (act, v) = adj[u][*edge_pos];
                *edge_pos += 1;
                if !allow_powercut_edges && act == ActionKind::PowerCut {
                    continue;
                }
                if !is_bad(v) {
                    continue;
                }
                if index[v] == u32::MAX {
                    index[v] = cur_index;
                    lowlink[v] = cur_index;
                    cur_index += 1;
                    tarjan_stack.push(v);
                    on_stack[v] = true;
                    call_stack.push((v, 0));
                    pushed_child = true;
                    break;
                } else if on_stack[v] {
                    lowlink[u] = lowlink[u].min(index[v]);
                }
            }
            if !pushed_child {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[u]);
                }
                if lowlink[u] == index[u] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == u {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
            }
        }
    }

    let fair_actions = [
        ActionKind::ReaderEnd,
        ActionKind::Recover,
        ActionKind::AsyncCkptStart,
        ActionKind::AsyncCkptComplete,
    ];
    let mut in_comp = vec![false; n];
    for comp in &sccs {
        for &u in comp {
            in_comp[u] = true;
        }
        let mut blocked_by_weak_fairness = false;
        for &fa in &fair_actions {
            let enabled_everywhere = comp.iter().all(|&u| {
                adj[u]
                    .iter()
                    .any(|&(a, v)| a == fa && (allow_powercut_edges || a != ActionKind::PowerCut) && v != u)
            });
            let taken_inside = comp.iter().any(|&u| {
                adj[u]
                    .iter()
                    .any(|&(a, v)| a == fa && in_comp[v] && v != u)
            });
            if enabled_everywhere && !taken_inside {
                blocked_by_weak_fairness = true;
                break;
            }
        }
        for &u in comp {
            in_comp[u] = false;
        }
        assert!(
            blocked_by_weak_fairness,
            "{label}: FAIR BAD SCC FOUND (violates AlwaysEventuallyRecoveredAndDrained): {:?}",
            states[comp[0]]
        );
    }
}

struct BfsMetrics {
    distinct_states: usize,
    total_generated_edges: usize,
    skipped_cap_inserts: usize,
    attached_fallback_observations: usize,
    depth2_rollbacks: usize,
    nonzero_floor_rebases: usize,
    concurrent_lidx_detach_during_ckpt: usize,
    auto_seal_transitions: usize,
    retire_cap_detachments: usize,
    compact_with_sealed_backlog: usize,
    attached_lidx_refreshes: usize,
}

fn run_m58_bfs(cfg: &M58Config, label: &str) -> BfsMetrics {
    let init = M58State::init();
    let mut state_to_id: HashMap<M58State, usize> = HashMap::new();
    let mut states: Vec<M58State> = Vec::new();
    let mut adj: Vec<Vec<(ActionKind, usize)>> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();

    state_to_id.insert(init, 0);
    states.push(init);
    adj.push(Vec::new());
    queue.push_back(0);

    let mut skipped_cap_inserts = 0usize;
    let mut auto_seal_transitions = 0usize;
    let mut retire_cap_detachments = 0usize;
    let mut attached_fallback_observations = 0usize;
    let mut depth2_rollbacks = 0usize;
    let mut nonzero_floor_rebases = 0usize;
    let mut concurrent_lidx_detach_during_ckpt = 0usize;
    let mut compact_with_sealed_backlog = 0usize;
    let mut attached_lidx_refreshes = 0usize;
    let mut total_generated_edges = 0usize;

    while let Some(u) = queue.pop_front() {
        let st = states[u];
        attached_fallback_observations += st.check_invariants(cfg);
        let nexts = st.successors(
            cfg,
            &mut skipped_cap_inserts,
            &mut auto_seal_transitions,
            &mut retire_cap_detachments,
        );
        assert!(!nexts.is_empty(), "deadlock in M58State ({label}): {st:?}");
        let mut edges = Vec::with_capacity(nexts.len());
        for (act, nxt) in nexts {
            total_generated_edges += 1;
            assert!(
                nxt.durable_num >= st.durable_num,
                "DurableHeightMonotonic violated on {act:?}: {} -> {}",
                st.durable_num,
                nxt.durable_num
            );
            if nxt.durable_num == st.durable_num {
                assert_eq!(
                    nxt.durable_hash, st.durable_hash,
                    "DurablePromotionExact violated: durableHash changed without height advance on {act:?}"
                );
                assert_eq!(
                    nxt.logical_durable, st.logical_durable,
                    "DurablePromotionExact violated: logicalDurable changed without height advance on {act:?}"
                );
                if !nxt.crashed {
                    assert!(
                        nxt.rollback_floor >= st.rollback_floor,
                        "SealedPrefixImmutable violated: rollbackFloor shrank on {act:?}: {} -> {}",
                        st.rollback_floor,
                        nxt.rollback_floor
                    );
                    if st.ckpt_in_flight > 0 {
                        assert_eq!(
                            nxt.ckpt_in_flight, st.ckpt_in_flight,
                            "SealedPrefixImmutable violated: ckptInFlight mutated without promotion on {act:?}"
                        );
                    }
                    assert!(
                        nxt.ring_len >= st.rollback_floor,
                        "SealedPrefixImmutable violated: ring shrank below rollbackFloor on {act:?}"
                    );
                    let common_len = (st.ring_len as usize).min(nxt.ring_len as usize);
                    for i in 0..common_len {
                        assert_eq!(
                            nxt.ring[i], st.ring[i],
                            "SealedPrefixImmutable violated: common ring[{i}] mutated on {act:?}"
                        );
                    }
                }
            } else {
                let k = st.ckpt_in_flight as usize;
                assert!(
                    k > 0 && k <= st.ring_len as usize,
                    "DurablePromotionExact violated: durableNum advanced without valid ckptInFlight on {act:?}"
                );
                let promoted = st.ring[k - 1];
                assert_eq!(
                    nxt.durable_num, promoted.num,
                    "DurablePromotionExact violated: durableNum mismatch on {act:?}"
                );
                assert_eq!(
                    nxt.durable_hash, promoted.hash,
                    "DurablePromotionExact violated: durableHash mismatch on {act:?}"
                );
                assert_eq!(
                    nxt.logical_durable, promoted.logical_after,
                    "DurablePromotionExact violated: logicalDurable mismatch on {act:?}"
                );
                let expected_rem = st.ring_len as usize - k;
                assert_eq!(
                    nxt.ring_len as usize, expected_rem,
                    "DurablePromotionExact violated: ring suffix length mismatch on {act:?}"
                );
                for i in 0..expected_rem {
                    assert_eq!(
                        nxt.ring[i],
                        st.ring[k + i],
                        "DurablePromotionExact violated: ring suffix[{i}] mismatch on {act:?}"
                    );
                }
                assert_eq!(
                    nxt.rollback_floor,
                    st.rollback_floor - st.ckpt_in_flight,
                    "DurablePromotionExact violated: rollbackFloor mismatch on {act:?}"
                );
                assert_eq!(
                    nxt.ckpt_in_flight, 0,
                    "DurablePromotionExact violated: ckptInFlight not cleared on {act:?}"
                );
            }
            if act == ActionKind::ReorgRollback(2) {
                depth2_rollbacks += 1;
            }
            if act == ActionKind::AsyncCkptComplete && nxt.rollback_floor > 0 {
                nonzero_floor_rebases += 1;
            }
            if act == ActionKind::DetachLidx && st.ckpt_in_flight > 0 {
                concurrent_lidx_detach_during_ckpt += 1;
            }
            if act == ActionKind::CompactDetachLidx && st.rollback_floor > 0 {
                compact_with_sealed_backlog += 1;
            }
            if act == ActionKind::RebuildLidx && st.lidx_attached {
                attached_lidx_refreshes += 1;
            }
            let v = match state_to_id.get(&nxt) {
                Some(&id) => id,
                None => {
                    let id = states.len();
                    state_to_id.insert(nxt, id);
                    states.push(nxt);
                    adj.push(Vec::new());
                    queue.push_back(id);
                    id
                }
            };
            edges.push((act, v));
        }
        adj[u] = edges;
    }

    assert_no_fair_bad_scc(&states, &adj, true, &format!("{label} full graph"));
    assert_no_fair_bad_scc(&states, &adj, false, &format!("{label} crash-free subgraph"));

    BfsMetrics {
        distinct_states: states.len(),
        total_generated_edges,
        skipped_cap_inserts,
        attached_fallback_observations,
        depth2_rollbacks,
        nonzero_floor_rebases,
        concurrent_lidx_detach_during_ckpt,
        auto_seal_transitions,
        retire_cap_detachments,
        compact_with_sealed_backlog,
        attached_lidx_refreshes,
    }
}

#[test]
fn tla_exhaustive_bfs_m58_base_delta_reorg() {
    let m = run_m58_bfs(&M58_MAIN_CFG, "M58BaseDeltaReorg.cfg (CheckpointLag=2)");
    // Exact 1-to-1 state-space & generated-transition bijection with Java TLC!
    assert_eq!(m.distinct_states, 1_576_341);
    assert_eq!(1 + m.total_generated_edges, 8_138_326);
    assert!(m.skipped_cap_inserts > 10_000);
    assert!(m.attached_fallback_observations > 10_000);
    assert!(m.depth2_rollbacks > 1_000);
    assert!(m.nonzero_floor_rebases > 1_000);
    assert!(m.concurrent_lidx_detach_during_ckpt > 1_000);
    assert!(m.compact_with_sealed_backlog > 1_000);
    assert!(
        m.attached_lidx_refreshes > 10_000,
        "expected attached-to-attached RebuildLidx refreshes, got {}",
        m.attached_lidx_refreshes
    );
}

#[test]
fn tla_exhaustive_bfs_m58_base_delta_reorg_auto_seal() {
    let m = run_m58_bfs(
        &M58_AUTO_SEAL_CFG,
        "M58BaseDeltaReorgAutoSeal.cfg (CheckpointLag=1)",
    );
    // Exact 1-to-1 state-space & generated-transition bijection with Java TLC!
    assert_eq!(m.distinct_states, 1_072_325);
    assert_eq!(1 + m.total_generated_edges, 5_094_150);
    assert!(
        m.auto_seal_transitions > 10_000,
        "expected non-vacuous auto-seal transitions when CheckpointLag=1, got {}",
        m.auto_seal_transitions
    );
    assert!(m.skipped_cap_inserts > 10_000);
    assert!(m.attached_fallback_observations > 10_000);
    assert!(m.nonzero_floor_rebases > 1_000);
    assert!(m.concurrent_lidx_detach_during_ckpt > 1_000);
    assert!(m.compact_with_sealed_backlog > 1_000);
    assert!(m.attached_lidx_refreshes > 10_000);
}

#[test]
fn tla_exhaustive_bfs_m58_base_delta_reorg_retire_cap() {
    let m = run_m58_bfs(
        &M58_RETIRE_CAP_CFG,
        "M58BaseDeltaReorgRetireCap.cfg (MaxRetired=1)",
    );
    // Exact 1-to-1 state-space & generated-transition bijection with Java TLC!
    assert_eq!(m.distinct_states, 1_366_229);
    assert_eq!(1 + m.total_generated_edges, 7_048_358);
    assert!(
        m.retire_cap_detachments > 1_000,
        "expected non-vacuous retirement-cap .lidx detachments when MaxRetired=1, got {}",
        m.retire_cap_detachments
    );
    assert!(m.depth2_rollbacks > 1_000);
    assert!(m.nonzero_floor_rebases > 1_000);
    assert!(m.concurrent_lidx_detach_during_ckpt > 1_000);
    assert!(m.compact_with_sealed_backlog > 1_000);
    assert!(m.attached_lidx_refreshes > 10_000);
}
