//! Private, authenticated continuations of a pinned canonical snapshot.
use super::{
    At, BlockId, CachedTipL3, CommitOverlay, Database, DbError, DiffError, FlatBlockUpdate, H256,
    L3BaseIndex, L3Delta, L3Overrides, OverlayBloom, ReadSnapshot, UpperLevels, V2WorkerPool,
    build_v2_inline_merkle_overlay, collect_l3_overrides, merge_l3_delta,
};
use crate::page::{FORMAT_MAJOR_V2, FORMAT_MINOR, PageError};
use crate::ring::sum_overlay_bytes;
use std::sync::Arc;
use thiserror::Error;

/// Isolated, reusable worker pool for parallel state-bucket Merkleization on private
/// [`StateBranchCursor`] applications. Completely separate from the canonical writer's pool,
/// speculative bundles, and warm-streak heuristics.
#[derive(Clone)]
pub struct BranchExecutor {
    pub(super) pool: Arc<V2WorkerPool>,
    pub(super) min_dirty_buckets: usize,
}

impl BranchExecutor {
    /// Creates a bounded private branch executor with `workers` background threads (clamped to
    /// `1..=16`) that engages parallel state-bucket Merkleization whenever a private application
    /// touches at least `min_dirty_buckets` distinct depth-3 state buckets.
    pub fn new(workers: usize, min_dirty_buckets: usize) -> Self {
        let workers = workers.clamp(1, 16);
        Self {
            pool: Arc::new(V2WorkerPool::new(workers, workers, Some(0), false)),
            min_dirty_buckets: min_dirty_buckets.max(2),
        }
    }

    pub fn worker_count(&self) -> usize {
        self.pool.num_workers
    }
}

/// Admission limits along one branch, excluding the shared canonical prefix.
/// These are not a process memory limit. Callers must also bound live siblings.
#[derive(Clone, Copy, Debug)]
pub struct BranchLimits {
    /// Maximum number of private overlays on a path.
    pub max_depth: usize,
    /// Sum of private overlay estimates. Excludes temporary work and Merkle caches.
    pub max_overlay_bytes: usize,
}

impl Default for BranchLimits {
    fn default() -> Self {
        Self {
            max_depth: 32,
            max_overlay_bytes: 64 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Error)]
pub enum BranchError {
    #[error(transparent)]
    Database(#[from] DbError),
    #[error("branch depth limit reached ({limit})")]
    DepthLimit { limit: usize },
    #[error("branch overlay estimate exceeds {limit} bytes")]
    OverlayLimit { limit: usize },
    #[error("invalid candidate height {number} after {parent}")]
    InvalidHeight { parent: u64, number: u64 },
}

/// An immutable candidate prefix. Cloning is O(1) and holds a disk generation
/// pin until the last snapshot referencing that generation is dropped.
/// There is no route from this handle to database publication or checkpointing.
#[derive(Clone)]
#[must_use]
pub struct StateBranch(Arc<BranchState>);

#[derive(Clone)]
struct BranchState {
    snapshot: ReadSnapshot,
    /// Levels above `D = 3`. Their root is the state root of `snapshot`.
    upper: UpperLevels,
    /// Canonical `D = 3` overrides at the branch point. `None` if an index could not be packed, in
    /// which case each delta scans the overlays.
    l3_base: Option<Arc<L3BaseIndex>>,
    /// `D = 3` overrides written by this branch, on top of `l3_base`.
    l3_delta: L3Delta,
    limits: BranchLimits,
    depth: usize,
    overlay_bytes: usize,
}

/// The snapshot, its upper levels, and its index of `D = 3` overrides unless that index could not
/// be packed.
type BranchBase = (ReadSnapshot, UpperLevels, Option<Arc<L3BaseIndex>>);

impl Database {
    /// Pin the selected canonical state and prepare its Merkle anchors once.
    /// The initial anchor load can perform I/O. Subsequent forks share it.
    ///
    /// Fails with [`DiffError::StateRootMismatch`] when the anchors do not commit to the state root
    /// of that block, for example after [`Self::commit_block`], which publishes no anchors.
    pub fn begin_branch(&self, at: At, limits: BranchLimits) -> super::Result<StateBranch> {
        let (snapshot, upper, l3_base) = self.pin_branch_base(at)?;
        Ok(StateBranch(Arc::new(BranchState {
            snapshot,
            upper,
            l3_base,
            l3_delta: L3Delta::default(),
            limits,
            depth: 0,
            overlay_bytes: 0,
        })))
    }

    /// Pin a snapshot with its anchors loaded, its levels above `D = 3` and its index of overrides at
    /// `D = 3`. The anchors have to commit to the state root of the snapshot.
    pub(super) fn pin_branch_base(&self, at: At) -> super::Result<BranchBase> {
        let mut snapshot = self.begin_read(at)?;
        if snapshot.format_major < FORMAT_MAJOR_V2 {
            return Err(PageError::UnsupportedVersion {
                major: snapshot.format_major,
                minor: FORMAT_MINOR,
            }
            .into());
        }
        let disk = &snapshot.published.disk;
        if snapshot.v2_anchors.is_none() {
            snapshot.v2_anchors = Some(
                self.inner
                    .get_or_load_v2_anchors(disk, snapshot.jump_table.as_deref())?,
            );
        }
        let upper = self
            .inner
            .tip_l2_cache
            .load_full()
            .filter(|tip| tip.block == snapshot.block() && tip.physical_root == disk.physical_root)
            .map(|tip| tip.upper.clone());
        let l3_base = self.l3_base_index(&snapshot);
        let upper = match upper {
            Some(upper) => upper,
            None => base_upper_levels(&snapshot, l3_base.as_ref())?,
        };
        if upper.root != snapshot.state_root() {
            return Err(DiffError::StateRootMismatch {
                expected: snapshot.state_root(),
                actual: upper.root,
            }
            .into());
        }
        Ok((snapshot, upper, l3_base))
    }

    /// Index the canonical `D = 3` overrides visible to `snapshot`. Branches from the canonical tip
    /// share one cached index. Historical snapshots build their own.
    fn l3_base_index(&self, snapshot: &ReadSnapshot) -> Option<Arc<L3BaseIndex>> {
        if snapshot.overlay_end != snapshot.published.tip {
            return L3BaseIndex::build(snapshot).map(Arc::new);
        }
        let block = snapshot.block();
        let physical_root = snapshot.published.disk.physical_root;
        let overlay_end = snapshot.overlay_end;
        let incarnation = snapshot.incarnation();
        if let Some(tip) = self.inner.tip_l3_cache.load_full()
            && tip.block == block
            && tip.physical_root == physical_root
            && tip.overlay_end == overlay_end
            && tip.incarnation == incarnation
        {
            return Some(Arc::clone(&tip.index));
        }
        let index = Arc::new(L3BaseIndex::build(snapshot)?);
        self.inner.tip_l3_cache.store(Some(Arc::new(CachedTipL3 {
            block,
            physical_root,
            overlay_end,
            incarnation,
            index: Arc::clone(&index),
        })));
        Some(index)
    }
}

/// Combine the anchors of `snapshot` and the `D = 3` overrides of its overlays, which are scanned if
/// there is no index of them.
fn base_upper_levels(
    snapshot: &ReadSnapshot,
    l3_base: Option<&Arc<L3BaseIndex>>,
) -> super::Result<UpperLevels> {
    let anchors = snapshot
        .v2_anchors
        .as_deref()
        .ok_or(DbError::StateUnavailable)?;
    let l3 = match l3_base {
        Some(base) => L3Overrides::for_branch(base, &L3Delta::default()),
        None => collect_l3_overrides(snapshot),
    };
    Ok(anchors.compute_upper_levels(|| l3.iter(), |bucket| l3.get(&bucket), &[], None))
}

impl StateBranch {
    /// Share the current checkpoint without allocating a new overlay.
    pub fn fork(&self) -> Self {
        self.clone()
    }

    /// Read accounts, storage and proofs at this exact branch tip.
    pub fn snapshot(&self) -> &ReadSnapshot {
        &self.0.snapshot
    }

    pub fn block(&self) -> BlockId {
        self.snapshot().block()
    }

    pub fn state_root(&self) -> H256 {
        self.snapshot().state_root()
    }

    pub fn depth(&self) -> usize {
        self.0.depth
    }

    pub fn estimated_overlay_bytes(&self) -> usize {
        self.0.overlay_bytes
    }

    /// Compute a private child from a flat delta, leaving this branch unchanged.
    /// The first delta starts the next block. Later deltas may continue the
    /// same candidate height or start its successor. Use the returned block ID
    /// as the next parent, including its computed state root. The caller's
    /// block hash is a candidate label, not a validated Ethereum header hash.
    ///
    /// Each call computes a root. Batch transaction changes into meaningful
    /// checkpoints. No page writes, ring appends or canonical tip updates occur.
    pub fn apply(&self, update: &FlatBlockUpdate) -> Result<Self, BranchError> {
        self.apply_with(update, true)
    }

    /// `demand_only` lets a small delta resolve Merkle anchors on demand. The result is the same.
    fn apply_with(&self, update: &FlatBlockUpdate, demand_only: bool) -> Result<Self, BranchError> {
        let delta = self.0.build(update, demand_only, None)?;
        let mut state = BranchState::clone(&self.0);
        state.push(delta);
        Ok(Self(Arc::new(state)))
    }

    /// Advance this branch in place, with the same rules and result as [`Self::apply`]. An error
    /// leaves the branch unchanged. Forks and cloned snapshots keep their own state.
    ///
    /// Prefer this for a linear chain of blocks. The first delta copies the filters shared with the
    /// canonical head, and later ones reuse those copies while no fork or snapshot holds them.
    pub fn apply_mut(&mut self, update: &FlatBlockUpdate) -> Result<(), BranchError> {
        self.apply_mut_with(update, None)
    }

    fn apply_mut_with(
        &mut self,
        update: &FlatBlockUpdate,
        executor: Option<&BranchExecutor>,
    ) -> Result<(), BranchError> {
        let delta = self.0.build(update, true, executor)?;
        Arc::make_mut(&mut self.0).push(delta);
        Ok(())
    }

    /// Converts this branch into a [`StateBranchCursor`] that advances in place.
    pub fn into_cursor(self) -> Result<StateBranchCursor, BranchError> {
        Ok(StateBranchCursor { current: self })
    }
}

/// A validated child block that no branch contains yet.
struct BuiltDelta {
    overlay: CommitOverlay,
    upper: UpperLevels,
    /// Overlay estimate of the whole path including this block.
    overlay_bytes: usize,
}

impl BranchState {
    /// Validate `update` as the next delta and compute its overlay. This is the only step that can
    /// fail, and it changes nothing here.
    fn build(
        &self,
        update: &FlatBlockUpdate,
        demand_only: bool,
        executor: Option<&BranchExecutor>,
    ) -> Result<BuiltDelta, BranchError> {
        let snap = &self.snapshot;
        let parent = snap.block();
        if update.parent != parent {
            return Err(DbError::ParentMismatch {
                expected: Box::new(parent),
                got: Box::new(update.parent),
            }
            .into());
        }
        let continuation = self.depth != 0 && update.block_number == parent.number;
        if !continuation && parent.number.checked_add(1) != Some(update.block_number) {
            return Err(BranchError::InvalidHeight {
                parent: parent.number,
                number: update.block_number,
            });
        }
        if self.depth >= self.limits.max_depth {
            return Err(BranchError::DepthLimit {
                limit: self.limits.max_depth,
            });
        }
        let anchors = snap
            .v2_anchors
            .as_deref()
            .ok_or(DbError::StateUnavailable)?;
        // Candidate parallelism is caller-controlled via `executor` (an isolated pool).
        // Never enqueue work on the canonical writer's worker pool, reuse its speculative session,
        // or read/update canonical warm-streak heuristics.
        let l3 = self
            .l3_base
            .as_ref()
            .map(|base| L3Overrides::for_branch(base, &self.l3_delta));
        let (overlay, _, _, _, upper, _) = build_v2_inline_merkle_overlay(
            update,
            snap,
            anchors,
            l3.as_ref(),
            Some(&self.upper),
            None,
            executor,
            None,
            None,
            (0, 0),
            demand_only,
        )?;
        let limit = self.limits.max_overlay_bytes;
        let overlay_bytes = self
            .overlay_bytes
            .checked_add(overlay.approx_bytes)
            .filter(|&bytes| bytes <= limit)
            .ok_or(BranchError::OverlayLimit { limit })?;
        Ok(BuiltDelta {
            overlay,
            upper,
            overlay_bytes,
        })
    }

    /// Append a delta built on this exact state. Whatever another handle still shares is copied
    /// before it is written, and the rest is updated in place.
    fn push(&mut self, delta: BuiltDelta) {
        let overlay = delta.overlay;
        if !merge_l3_delta(&mut self.l3_delta, &overlay.state_anchors_l3) {
            self.l3_base = None;
            self.l3_delta = L3Delta::default();
        }
        let snap = &mut self.snapshot;
        let end = snap.overlay_end;
        let published = Arc::make_mut(&mut snap.published);
        if end != published.tip {
            // A historical descriptor also covers later canonical overlays. Its filters and index
            // do not describe the selected prefix.
            published.bloom = None;
            published.wide_flat_bloom = None;
            published.wide_flat_bloom_len = 0;
            published.tip_index = None;
            published.tip_index_base_len = 0;
            published.tip_tail_bloom = None;
            let bytes = |end: usize| {
                sum_overlay_bytes(published.overlays[..end].iter().map(|o| o.approx_bytes))
            };
            let durable = published.durable_prefix_len.min(end);
            (published.durable_prefix_bytes, published.active_bytes) = (bytes(durable), bytes(end));
            published.durable_prefix_len = durable;
        }
        if published.bloom.is_none() {
            published.bloom = OverlayBloom::from_overlays(&published.overlays[..end]);
        }
        Arc::make_mut(published.bloom.get_or_insert_default()).or_assign(&overlay.bloom);
        if published.tip_index.is_some() {
            Arc::make_mut(published.tip_tail_bloom.get_or_insert_default())
                .or_assign(&overlay.bloom);
        }
        // The canonical wide Bloom stays as it is. Lookups scan the private layers beyond its
        // length first.
        let added = overlay.approx_bytes;
        push_overlay(&mut published.overlays, end, Arc::new(overlay));
        published.tip = published.overlays.len();
        // A branch keeps the durable prefix and nothing else sealed. The folded chunks and the tip
        // positions describe canonical overlays only.
        published.rollback_floor = published.durable_prefix_len;
        published.active_bytes = published.active_bytes.saturating_add(added);
        published.l3_positions = None;
        if !published.chunks.is_empty() {
            published.chunks = Arc::default();
        }
        published.overlay_incarnations = vec![0; published.tip].into();
        snap.overlay_end = published.tip;
        self.upper = delta.upper;
        self.depth += 1;
        self.overlay_bytes = delta.overlay_bytes;
    }
}

/// Replace `overlays` with its first `end` handles plus `overlay`. The handles of an unshared list
/// are moved, so the reference counts of the overlays that all branches share stay untouched.
fn push_overlay(overlays: &mut Arc<[Arc<CommitOverlay>]>, end: usize, overlay: Arc<CommitOverlay>) {
    let last = std::iter::once(Arc::clone(&overlay));
    *overlays = match Arc::get_mut(overlays) {
        Some(owned) => owned[..end]
            .iter_mut()
            .map(|slot| std::mem::replace(slot, Arc::clone(&overlay)))
            .chain(last)
            .collect(),
        None => overlays[..end].iter().cloned().chain(last).collect(),
    };
}

/// Mutable sequential cursor over a private [`StateBranch`]. Each application advances the branch
/// in place and can dispatch wide state-bucket Merkleization to an isolated [`BranchExecutor`].
///
/// Failed applications leave the cursor unmodified.
pub struct StateBranchCursor {
    current: StateBranch,
}

impl StateBranchCursor {
    pub fn branch(&self) -> &StateBranch {
        &self.current
    }

    pub fn block(&self) -> BlockId {
        self.current.block()
    }

    pub fn state_root(&self) -> H256 {
        self.current.state_root()
    }

    pub fn apply(&mut self, update: &FlatBlockUpdate) -> Result<H256, BranchError> {
        self.apply_with_executor(update, None)
    }

    pub fn apply_with_executor(
        &mut self,
        update: &FlatBlockUpdate,
        executor: Option<&BranchExecutor>,
    ) -> Result<H256, BranchError> {
        self.current.apply_mut_with(update, executor)?;
        Ok(self.state_root())
    }
}

#[cfg(test)]
mod tests;
