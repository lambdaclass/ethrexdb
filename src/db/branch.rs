//! Private, authenticated continuations of a pinned canonical snapshot.
use super::{
    At, BlockId, Database, DbError, FlatBlockUpdate, H256, OverlayBloom, Published, ReadSnapshot,
    SubtreeSummary, build_v2_inline_merkle_overlay,
};
use crate::page::{FORMAT_MAJOR_V2, FORMAT_MINOR, PageError};
use std::sync::Arc;
use thiserror::Error;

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

struct BranchState {
    snapshot: ReadSnapshot,
    level2: Option<Arc<[SubtreeSummary; 256]>>,
    limits: BranchLimits,
    depth: usize,
    overlay_bytes: usize,
}

impl Database {
    /// Pin the selected canonical state and prepare its Merkle anchors once.
    /// The initial anchor load can perform I/O. Subsequent forks share it.
    pub fn begin_branch(&self, at: At, limits: BranchLimits) -> super::Result<StateBranch> {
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
        let level2 = self
            .inner
            .tip_l2_cache
            .load_full()
            .filter(|tip| tip.block == snapshot.block() && tip.physical_root == disk.physical_root)
            .map(|tip| Arc::clone(&tip.level2));
        Ok(StateBranch(Arc::new(BranchState {
            snapshot,
            level2,
            limits,
            depth: 0,
            overlay_bytes: 0,
        })))
    }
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
        let state = &self.0;
        let parent = self.block();
        if update.parent != parent {
            return Err(DbError::ParentMismatch {
                expected: Box::new(parent),
                got: Box::new(update.parent),
            }
            .into());
        }
        let continuation = state.depth != 0 && update.block_number == parent.number;
        if !continuation && parent.number.checked_add(1) != Some(update.block_number) {
            return Err(BranchError::InvalidHeight {
                parent: parent.number,
                number: update.block_number,
            });
        }
        if state.depth >= state.limits.max_depth {
            return Err(BranchError::DepthLimit {
                limit: state.limits.max_depth,
            });
        }
        let snap = &state.snapshot;
        let anchors = snap
            .v2_anchors
            .as_deref()
            .ok_or(DbError::StateUnavailable)?;
        // Candidate parallelism is caller-controlled. Do not enqueue work on
        // the canonical writer's worker pool, reuse its speculative session,
        // or read/update canonical warm-streak heuristics.
        let (overlay, _, _, _, level2, _) = build_v2_inline_merkle_overlay(
            update,
            snap,
            anchors,
            None,
            state.level2.as_ref().map(|l2| (parent.state_root, l2)),
            None,
            None,
            None,
            (0, 0),
        )?;
        let limit = state.limits.max_overlay_bytes;
        let overlay_bytes = state
            .overlay_bytes
            .checked_add(overlay.approx_bytes)
            .filter(|&bytes| bytes <= limit)
            .ok_or(BranchError::OverlayLimit { limit })?;

        // A historical snapshot may share a descriptor with later canonical
        // overlays. Include exactly the selected prefix, even after rollback.
        let mut layers = Vec::with_capacity(snap.overlay_end + 1);
        layers.extend_from_slice(snap.overlays());
        let mut bloom = snap.cumulative_bloom().cloned().unwrap_or_else(|| {
            let mut prefix = OverlayBloom::default();
            for layer in &layers {
                prefix.or_assign(&layer.bloom);
            }
            prefix
        });
        bloom.or_assign(&overlay.bloom);
        let mut wide_flat_bloom = if snap.overlay_end == snap.published.tip {
            snap.published
                .wide_flat_bloom
                .as_deref()
                .cloned()
                .unwrap_or_default()
        } else {
            let mut prefix = crate::ring::WideFlatOverlayBloom::default();
            for layer in &layers {
                prefix.add_overlay(layer);
            }
            prefix
        };
        wide_flat_bloom.add_overlay(&overlay);
        let (tip_index, tip_index_base_len, tip_tail_bloom) =
            if snap.overlay_end == snap.published.tip && snap.published.tip_index.is_some() {
                let mut tb = snap
                    .published
                    .tip_tail_bloom
                    .as_deref()
                    .cloned()
                    .unwrap_or_default();
                tb.or_assign(&overlay.bloom);
                (
                    snap.published.tip_index.clone(),
                    snap.published.tip_index_base_len,
                    Some(Arc::new(tb)),
                )
            } else {
                (None, 0, None)
            };
        layers.push(Arc::new(overlay));
        let tip = layers.len();
        let published = Published {
            disk: Arc::clone(&snap.published.disk),
            bloom: Some(Arc::new(bloom)),
            wide_flat_bloom: Some(Arc::new(wide_flat_bloom)),
            tip_index,
            tip_index_base_len,
            tip_tail_bloom,
            overlays: layers.into(),
            tip,
            rollback_floor: 0,
            lidx: snap.published.lidx.clone(),
            disk_incarnation: snap.published.disk_incarnation,
            overlay_incarnations: vec![0; tip].into(),
        };
        let mut snapshot = snap.clone();
        snapshot.published = Arc::new(published);
        snapshot.overlay_end = tip;
        Ok(Self(Arc::new(BranchState {
            snapshot,
            level2: Some(level2),
            limits: state.limits,
            depth: state.depth + 1,
            overlay_bytes,
        })))
    }
}
