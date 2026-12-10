#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use arc_swap::ArcSwap;
use thiserror::Error;

use crate::codec::{AccountState, FlatAccountRow, FlatStorageRow, NodeValue, StorageNodeRow};
use crate::key::{AccountHash, DbKey, H256, NibblePath, SlotHash};
use crate::merkle_v2::SubtreeSummary;
use crate::page::{PageId, PageRef};
use crate::tree::TreeOp;

/// Canonical block identity tying block height, block hash, and Ethereum state root.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct BlockId {
    pub number: u64,
    pub hash: H256,
    pub state_root: H256,
}

/// Immutable durable disk root version kept alive by readers via `Arc<DiskVersion>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskVersion {
    pub generation: u64,
    pub block: BlockId,
    pub physical_root: PageRef,
    pub free_list_head: PageRef,
    pub next_id: PageId,
}

/// Immutable per-block overlay delta stored inside the reorg ring.
#[derive(Clone, Debug)]
pub struct CommitOverlay {
    pub block: BlockId,
    pub parent: BlockId,
    pub state_nodes: HashMap<NibblePath, Option<NodeValue>>,
    pub accounts: HashMap<AccountHash, Option<FlatAccountRow>>,
    /// Owner accounts whose storage was wiped or deleted in this block.
    /// Value is the new `storage_generation` (`0` if the account was deleted).
    pub wiped_owners: HashMap<AccountHash, u64>,
    pub storage_nodes: HashMap<(AccountHash, NibblePath), Option<StorageNodeRow>>,
    pub storage_slots: HashMap<(AccountHash, SlotHash), Option<FlatStorageRow>>,
    /// Format v2 compact state inline-Merkle anchors (`Tag 4`).
    pub state_anchors: HashMap<NibblePath, Option<Vec<u8>>>,
    /// Format v2 compact storage inline-Merkle anchors (`Tag 5`: `storage_gen || summary`).
    pub storage_anchors: HashMap<(AccountHash, NibblePath), Option<Vec<u8>>>,
    /// Pre-sorted flat-account index (`(64-nibble path, Option<AccountState>)`) for O(log N)
    /// prefix range queries across arbitrary overlay depths (eliminates O(L * A) full scans!).
    pub accounts_sorted: Vec<(NibblePath, Option<AccountState>)>,
    /// Pre-grouped per-account sorted storage slot index (`acct -> sorted (slot_path, Option<row>)`)
    /// for O(1 + log K) per-contract overlay range lookups.
    pub storage_by_account: HashMap<AccountHash, Vec<(NibblePath, Option<FlatStorageRow>)>>,
    /// Pre-decoded `D = 3` state anchor deltas (`(bucket_idx, SubtreeSummary)`) so multi-overlay
    /// Format v2 commits apply `l3_overrides` in O(dirty) with zero wire decoding.
    pub state_anchors_l3: Vec<(usize, SubtreeSummary)>,
    pub approx_bytes: usize,
}

#[inline]
fn prefix_bounds_64(prefix: &NibblePath) -> (NibblePath, NibblePath) {
    let mut lo_packed = [0u8; 32];
    let mut hi_packed = [0xffu8; 32];
    let p_len = prefix.len().min(64);
    for i in 0..p_len {
        let nib = prefix.get(i);
        if (i & 1) == 0 {
            lo_packed[i >> 1] = nib << 4;
            hi_packed[i >> 1] = (nib << 4) | 0x0f;
        } else {
            lo_packed[i >> 1] |= nib;
            hi_packed[i >> 1] = (hi_packed[i >> 1] & 0xf0) | nib;
        }
    }
    (
        NibblePath::from_packed_checked(&lo_packed, 64).expect("64-nibble lo"),
        NibblePath::from_packed_checked(&hi_packed, 64).expect("64-nibble hi"),
    )
}

impl CommitOverlay {
    /// Populate `accounts_sorted` and `storage_by_account` from `accounts` and `storage_slots`
    /// once when publishing the immutable overlay.
    pub fn build_range_indexes(&mut self) {
        self.accounts_sorted.clear();
        self.accounts_sorted.reserve(self.accounts.len());
        for (&acct, row_opt) in &self.accounts {
            self.accounts_sorted
                .push((NibblePath::from_account(acct), row_opt.map(|r| r.account)));
        }
        self.accounts_sorted.sort_unstable_by_key(|(p, _)| *p);

        self.storage_by_account.clear();
        for (&(acct, slot), &row_opt) in &self.storage_slots {
            self.storage_by_account
                .entry(acct)
                .or_default()
                .push((NibblePath::from_h256(&slot.0), row_opt));
        }
        for vec in self.storage_by_account.values_mut() {
            vec.sort_unstable_by_key(|(p, _)| *p);
        }
    }

    /// O(log N) prefix slice over this overlay's modified accounts matching `prefix`.
    #[inline]
    pub fn accounts_in_prefix(&self, prefix: &NibblePath) -> &[(NibblePath, Option<AccountState>)] {
        if self.accounts_sorted.is_empty() {
            return &[];
        }
        if prefix.is_empty() {
            return &self.accounts_sorted;
        }
        let (lo, hi) = prefix_bounds_64(prefix);
        let start = self.accounts_sorted.partition_point(|(p, _)| *p < lo);
        let end = start + self.accounts_sorted[start..].partition_point(|(p, _)| *p <= hi);
        &self.accounts_sorted[start..end]
    }

    /// O(1 + log K) prefix slice over this overlay's modified storage slots for `(acct, prefix)`.
    #[inline]
    pub fn storage_in_prefix(
        &self,
        acct: AccountHash,
        prefix: &NibblePath,
    ) -> &[(NibblePath, Option<FlatStorageRow>)] {
        let Some(vec) = self.storage_by_account.get(&acct) else {
            return &[];
        };
        if prefix.is_empty() {
            return vec;
        }
        let (lo, hi) = prefix_bounds_64(prefix);
        let start = vec.partition_point(|(p, _)| *p < lo);
        let end = start + vec[start..].partition_point(|(p, _)| *p <= hi);
        &vec[start..end]
    }

    pub fn estimate_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>();
        total += self.accounts.len() * 128;
        total += self.accounts_sorted.len() * 160;
        total += self.wiped_owners.len() * 48;
        total += self.storage_slots.len() * 160;
        for (p, v) in &self.state_nodes {
            total += p.packed_len() + 64 + v.as_ref().map_or(0, |n| n.rlp.len() + 48);
        }
        for ((_, p), v) in &self.storage_nodes {
            total += 32 + p.packed_len() + 64 + v.as_ref().map_or(0, |n| n.node.rlp.len() + 56);
        }
        for (p, v) in &self.state_anchors {
            total += p.packed_len() + 48 + v.as_ref().map_or(0, Vec::len);
        }
        for ((_, p), v) in &self.storage_anchors {
            total += 32 + p.packed_len() + 48 + v.as_ref().map_or(0, Vec::len);
        }
        total
    }
}

/// Complete lock-free published descriptor read by `begin_read` via `ArcSwap`.
#[derive(Clone, Debug)]
pub struct Published {
    pub disk: Arc<DiskVersion>,
    pub overlays: Arc<[Arc<CommitOverlay>]>,
    /// Number of active overlays (`overlays[..tip]`); `0` means active head == `disk`.
    pub tip: usize,
    /// Sealed prefix length (`overlays[..rollback_floor]` cannot be rolled back).
    pub rollback_floor: usize,
}

impl Published {
    #[inline]
    pub fn head_block(&self) -> BlockId {
        if self.tip == 0 {
            self.disk.block
        } else {
            self.overlays[self.tip - 1].block
        }
    }

    #[inline]
    pub fn active_overlays(&self) -> &[Arc<CommitOverlay>] {
        &self.overlays[..self.tip]
    }

    #[inline]
    pub fn active_overlay_bytes(&self) -> usize {
        self.overlays[..self.tip]
            .iter()
            .map(|o| o.approx_bytes)
            .sum()
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum RingError {
    #[error("rollback depth {depth} exceeds rollbackable window {available}")]
    BeyondRollbackFloor { depth: usize, available: usize },
    #[error("block {0} is not retained in active reorg window")]
    BlockNotFound(H256),
    #[error("overlay memory budget exceeded ({used} > {budget} bytes)")]
    OverlayBudgetExceeded { used: usize, budget: usize },
}

/// Sealed checkpoint input: durable base version plus ordered overlays to flush.
pub type SealedPrefix = (Arc<DiskVersion>, Vec<Arc<CommitOverlay>>);

/// Lock-free MVCC publication & `O(1)` rollback ring (ARCHITECTURE.md §5).
///
/// All mutators are crate-private and MUST be called under `Database`'s `pub_lock` so concurrent
/// `rollback` and `rebase_after_checkpoint` are strictly serialized.
pub struct ReorgRing {
    published: ArcSwap<Published>,
    max_window: usize,
    overlay_budget_bytes: usize,
}

impl ReorgRing {
    pub(crate) fn new(
        disk: Arc<DiskVersion>,
        max_window: usize,
        overlay_budget_bytes: usize,
    ) -> Self {
        let initial = Published {
            disk,
            overlays: Arc::from([]),
            tip: 0,
            rollback_floor: 0,
        };
        Self {
            published: ArcSwap::from_pointee(initial),
            max_window,
            overlay_budget_bytes,
        }
    }

    #[inline]
    pub fn max_window(&self) -> usize {
        self.max_window
    }

    #[inline]
    pub fn overlay_budget_bytes(&self) -> usize {
        self.overlay_budget_bytes
    }

    /// Snapshot the sealed prefix through `target_hash` (which MUST lie within
    /// `overlays[..rollback_floor]`), or `None` if `rollback_floor == 0` or `target_hash` is
    /// already durable. Used by the background checkpoint worker under `pub_lock`.
    pub(crate) fn snapshot_sealed_through(&self, target_hash: H256) -> Option<SealedPrefix> {
        let cur = self.published.load_full();
        if cur.rollback_floor == 0 || cur.disk.block.hash == target_hash {
            return None;
        }
        let pos = cur.overlays[..cur.rollback_floor]
            .iter()
            .position(|o| o.block.hash == target_hash)?;
        let sealed: Vec<Arc<CommitOverlay>> = cur.overlays[..=pos].to_vec();
        Some((cur.disk.clone(), sealed))
    }

    /// Lock-free snapshot descriptor load.
    #[inline]
    pub fn load(&self) -> Arc<Published> {
        self.published.load_full()
    }

    /// Publish a new overlay on top of the active tip (caller holds `pub_lock`).
    /// Returns `(new_head, sealed_block_hash_if_overflowed)`.
    pub(crate) fn append_overlay(
        &self,
        overlay: Arc<CommitOverlay>,
    ) -> Result<(BlockId, Option<H256>), RingError> {
        let cur = self.published.load_full();
        let projected_bytes = cur.active_overlay_bytes() + overlay.approx_bytes;
        if self.overlay_budget_bytes > 0 && projected_bytes > self.overlay_budget_bytes {
            return Err(RingError::OverlayBudgetExceeded {
                used: projected_bytes,
                budget: self.overlay_budget_bytes,
            });
        }

        let mut next_vec = Vec::with_capacity(cur.tip + 1);
        next_vec.extend_from_slice(&cur.overlays[..cur.tip]);
        let head = overlay.block;
        next_vec.push(overlay);

        let new_tip = next_vec.len();
        let mut new_floor = cur.rollback_floor.min(new_tip);
        let mut overflow_seal_hash = None;
        if new_tip > self.max_window {
            let need_seal = new_tip - self.max_window;
            if need_seal > new_floor {
                new_floor = need_seal;
            }
            overflow_seal_hash = Some(next_vec[new_floor - 1].block.hash);
        }

        let next = Published {
            disk: cur.disk.clone(),
            overlays: Arc::from(next_vec.into_boxed_slice()),
            tip: new_tip,
            rollback_floor: new_floor,
        };
        self.published.store(Arc::new(next));
        Ok((head, overflow_seal_hash))
    }

    /// `O(1)` rollback sharing the immutable overlay array with a smaller `tip` index.
    /// Does not undo keys, touch disk, or synchronously drop discarded deltas.
    pub(crate) fn rollback(&self, depth: usize) -> Result<BlockId, RingError> {
        let cur = self.published.load_full();
        let available = cur.tip.saturating_sub(cur.rollback_floor);
        if depth > available {
            return Err(RingError::BeyondRollbackFloor { depth, available });
        }
        let new_tip = cur.tip - depth;
        let next = Published {
            disk: cur.disk.clone(),
            overlays: cur.overlays.clone(),
            tip: new_tip,
            rollback_floor: cur.rollback_floor,
        };
        let head = next.head_block();
        self.published.store(Arc::new(next));
        Ok(head)
    }

    /// Advance `rollback_floor` through `block_hash` without cloning the overlay slice.
    /// Returns `Ok(Some(pos))` if `block_hash` is at overlay index `pos` (`0`-based),
    /// or `Ok(None)` if `block_hash` is already `disk.block.hash`.
    pub(crate) fn seal_only_through(&self, block_hash: H256) -> Result<Option<usize>, RingError> {
        let cur = self.published.load_full();
        if cur.disk.block.hash == block_hash {
            return Ok(None);
        }
        let pos = cur.overlays[..cur.tip]
            .iter()
            .position(|o| o.block.hash == block_hash)
            .ok_or(RingError::BlockNotFound(block_hash))?;
        let seal_len = pos + 1;
        let new_floor = cur.rollback_floor.max(seal_len);

        if new_floor != cur.rollback_floor {
            let next = Published {
                disk: cur.disk.clone(),
                overlays: cur.overlays.clone(),
                tip: cur.tip,
                rollback_floor: new_floor,
            };
            self.published.store(Arc::new(next));
        }

        Ok(Some(pos))
    }

    /// Seal overlays through `block_hash`, advancing `rollback_floor` so concurrent rollbacks
    /// cannot discard them while checkpoint I/O runs.
    /// Returns `(base_disk, sealed_overlays)` if there are uncheckpointed blocks to flush,
    /// or `None` if `block_hash` is already durable at `disk.block`.
    pub(crate) fn seal_through(
        &self,
        block_hash: H256,
    ) -> Result<Option<SealedPrefix>, RingError> {
        let Some(pos) = self.seal_only_through(block_hash)? else {
            return Ok(None);
        };
        let cur = self.published.load_full();
        let sealed: Vec<Arc<CommitOverlay>> = cur.overlays[..=pos].to_vec();
        Ok(Some((cur.disk.clone(), sealed)))
    }

    /// Rebase the **current** active suffix onto `new_disk` after checkpoint durability succeeds.
    /// Crucially preserves any concurrent `rollback()` that shortened `tip` during checkpoint I/O!
    pub(crate) fn rebase_after_checkpoint(&self, new_disk: Arc<DiskVersion>, sealed_count: usize) {
        let cur = self.published.load_full();
        debug_assert!(sealed_count <= cur.rollback_floor);
        debug_assert!(sealed_count <= cur.tip);

        let remaining_tip = cur.tip.saturating_sub(sealed_count);
        let remaining_floor = cur.rollback_floor.saturating_sub(sealed_count);
        let remaining_overlays: Vec<Arc<CommitOverlay>> =
            cur.overlays[sealed_count..cur.tip].to_vec();

        let next = Published {
            disk: new_disk,
            overlays: Arc::from(remaining_overlays.into_boxed_slice()),
            tip: remaining_tip,
            rollback_floor: remaining_floor,
        };
        self.published.store(Arc::new(next));
    }

    /// Atomically swap the durable `DiskVersion` after an online compaction pass (which is a
    /// logical identity transformation preserving all active overlays and rollback floor).
    pub(crate) fn replace_disk_version(&self, new_disk: Arc<DiskVersion>) {
        let cur = self.published.load_full();
        let next = Published {
            disk: new_disk,
            overlays: cur.overlays.clone(),
            tip: cur.tip,
            rollback_floor: cur.rollback_floor,
        };
        self.published.store(Arc::new(next));
    }
}

// ============================================================================
// Overlay lookup resolution (enforcing post-wipe-before-barrier rule!)
// ============================================================================

/// Outcome of probing a snapshot's overlay slice before falling back to disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OverlayHit<T> {
    /// Resolved in overlays (`Some(v)` = present, `None` = tombstone or wipe barrier).
    Resolved(Option<T>),
    /// Not resolved in overlays; fall back to disk.
    Fallthrough,
}

pub fn lookup_account_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    account: AccountHash,
) -> OverlayHit<FlatAccountRow> {
    for layer in overlays.iter().rev() {
        if let Some(val) = layer.accounts.get(&account) {
            return OverlayHit::Resolved(*val);
        }
    }
    OverlayHit::Fallthrough
}

pub fn lookup_state_node_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    path: &NibblePath,
) -> OverlayHit<NodeValue> {
    for layer in overlays.iter().rev() {
        if let Some(val) = layer.state_nodes.get(path) {
            return OverlayHit::Resolved(val.clone());
        }
    }
    OverlayHit::Fallthrough
}

/// Resolve a storage slot in overlays: checks same-layer post-wipe writes BEFORE that layer's
/// wipe/delete barrier (ARCHITECTURE.md §2).
pub fn lookup_storage_slot_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    account: AccountHash,
    slot: SlotHash,
) -> OverlayHit<FlatStorageRow> {
    for layer in overlays.iter().rev() {
        if let Some(val) = layer.storage_slots.get(&(account, slot)) {
            return OverlayHit::Resolved(*val);
        }
        if layer.wiped_owners.contains_key(&account)
            || matches!(layer.accounts.get(&account), Some(None))
        {
            return OverlayHit::Resolved(None);
        }
    }
    OverlayHit::Fallthrough
}

/// Resolve a storage MPT node in overlays: checks same-layer post-wipe writes BEFORE barrier.
pub fn lookup_storage_node_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    account: AccountHash,
    path: &NibblePath,
) -> OverlayHit<StorageNodeRow> {
    for layer in overlays.iter().rev() {
        if let Some(val) = layer.storage_nodes.get(&(account, *path)) {
            return OverlayHit::Resolved(val.clone());
        }
        if layer.wiped_owners.contains_key(&account)
            || matches!(layer.accounts.get(&account), Some(None))
        {
            return OverlayHit::Resolved(None);
        }
    }
    OverlayHit::Fallthrough
}

/// Resolve a Format v2 state inline-Merkle anchor in overlays.
pub fn lookup_state_anchor_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    prefix: &NibblePath,
) -> OverlayHit<Vec<u8>> {
    for layer in overlays.iter().rev() {
        if let Some(val) = layer.state_anchors.get(prefix) {
            return OverlayHit::Resolved(val.clone());
        }
    }
    OverlayHit::Fallthrough
}

/// Resolve a Format v2 storage inline-Merkle anchor in overlays (respecting wipe barriers).
pub fn lookup_storage_anchor_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    account: AccountHash,
    prefix: &NibblePath,
) -> OverlayHit<Vec<u8>> {
    for layer in overlays.iter().rev() {
        if let Some(val) = layer.storage_anchors.get(&(account, *prefix)) {
            return OverlayHit::Resolved(val.clone());
        }
        if layer.wiped_owners.contains_key(&account)
            || matches!(layer.accounts.get(&account), Some(None))
        {
            return OverlayHit::Resolved(None);
        }
    }
    OverlayHit::Fallthrough
}

/// Fold a chronological slice of sealed `CommitOverlay`s into `(wiped_owners, sorted_tree_ops)`
/// for CoW B+ tree checkpoint application.
pub fn fold_overlays_for_checkpoint(
    overlays: &[Arc<CommitOverlay>],
) -> (Vec<AccountHash>, Vec<(DbKey, TreeOp)>) {
    let mut wiped_set: HashSet<AccountHash> = HashSet::new();
    let mut ops: BTreeMap<DbKey, TreeOp> = BTreeMap::new();

    for layer in overlays {
        // 1. Apply wipe/account-delete barriers FIRST: discard any prior staged storage rows
        //    for those owners and schedule physical range deletion on disk!
        for &owner in layer.wiped_owners.keys() {
            wiped_set.insert(owner);
            let (lo, hi) = DbKey::storage_range_bounds(owner);
            ops.retain(|k, _| *k < lo || *k > hi);
        }
        for (&owner, acc_opt) in &layer.accounts {
            if acc_opt.is_none() {
                wiped_set.insert(owner);
                let (lo, hi) = DbKey::storage_range_bounds(owner);
                ops.retain(|k, _| *k < lo || *k > hi);
            }
        }

        // 2. Apply state MPT nodes.
        for (path, val_opt) in &layer.state_nodes {
            let key = DbKey::state_node(*path).expect("validated state node path");
            match val_opt {
                Some(nv) => {
                    ops.insert(key, TreeOp::Put(nv.encode()));
                }
                None => {
                    ops.insert(key, TreeOp::Delete);
                }
            }
        }

        // 3. Apply flat account rows.
        for (&account, row_opt) in &layer.accounts {
            let key = DbKey::flat_account(account);
            match row_opt {
                Some(row) => {
                    ops.insert(key, TreeOp::Put(row.encode()));
                }
                None => {
                    ops.insert(key, TreeOp::Delete);
                }
            }
        }

        // 4. Apply surviving post-wipe storage MPT nodes.
        for ((account, path), row_opt) in &layer.storage_nodes {
            let key = DbKey::storage_node(*account, *path).expect("validated storage node path");
            match row_opt {
                Some(row) => {
                    ops.insert(key, TreeOp::Put(row.encode()));
                }
                None => {
                    ops.insert(key, TreeOp::Delete);
                }
            }
        }

        // 5. Apply surviving post-wipe flat storage slots.
        for ((account, slot), row_opt) in &layer.storage_slots {
            let key = DbKey::flat_storage(*account, *slot);
            match row_opt {
                Some(row) => {
                    let encoded = row.encode().expect("non-zero storage value");
                    ops.insert(key, TreeOp::Put(encoded));
                }
                None => {
                    ops.insert(key, TreeOp::Delete);
                }
            }
        }

        // 6. Apply Format v2 state inline-Merkle anchors (`Tag 4`).
        for (prefix, val_opt) in &layer.state_anchors {
            let key = DbKey::state_merkle_anchor(*prefix).expect("validated v2 state anchor");
            match val_opt {
                Some(bytes) => {
                    ops.insert(key, TreeOp::Put(bytes.clone()));
                }
                None => {
                    ops.insert(key, TreeOp::Delete);
                }
            }
        }

        // 7. Apply surviving post-wipe Format v2 storage inline-Merkle anchors (`Tag 5`).
        for ((account, prefix), val_opt) in &layer.storage_anchors {
            let key = DbKey::storage_merkle_anchor(*account, *prefix)
                .expect("validated v2 storage anchor");
            match val_opt {
                Some(bytes) => {
                    ops.insert(key, TreeOp::Put(bytes.clone()));
                }
                None => {
                    ops.insert(key, TreeOp::Delete);
                }
            }
        }
    }

    let mut wiped_owners: Vec<AccountHash> = wiped_set.into_iter().collect();
    wiped_owners.sort();
    let sorted_ops: Vec<(DbKey, TreeOp)> = ops.into_iter().collect();
    (wiped_owners, sorted_ops)
}
