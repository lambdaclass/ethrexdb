#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use arc_swap::ArcSwap;
use thiserror::Error;

use crate::cache::FastBuildHasher;
use crate::codec::{
    AccountState, FlatAccountRow, FlatStorageRow, NodeValue, StorageAnchorLoc, StorageNodeRow,
};
use crate::key::{AccountHash, CompactAnchorPrefix, DbKey, H256, NibblePath, SlotHash};
use crate::leaf_dir::PublishedLeafDir;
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
    /// Format v4 (`FORMAT_MAJOR_V4 = 4`) dedicated pure-anchor CoW Merkle subtree root (`Tag 4` /
    /// `Tag 5`). `PageRef::NULL` for Formats v1–v3 (where anchors live inside `physical_root`).
    pub merkle_root: PageRef,
    pub free_list_head: PageRef,
    pub next_id: PageId,
}

impl DiskVersion {
    /// Root `PageRef` holding `Tag 4` / `Tag 5` Merkle anchors (`merkle_root` in Format v4,
    /// `physical_root` in Formats v2–v3).
    #[inline]
    pub const fn effective_merkle_root(&self) -> PageRef {
        if self.merkle_root.is_null() {
            self.physical_root
        } else {
            self.merkle_root
        }
    }
}

/// Immutable per-block overlay delta stored inside the reorg ring.
#[derive(Clone, Debug)]
pub struct CommitOverlay {
    pub block: BlockId,
    pub parent: BlockId,
    pub state_nodes: HashMap<NibblePath, Option<NodeValue>, FastBuildHasher>,
    pub accounts: HashMap<AccountHash, Option<FlatAccountRow>, FastBuildHasher>,
    /// Owner accounts whose storage was wiped or deleted in this block.
    /// Value is the new `storage_generation` (`0` if the account was deleted).
    pub wiped_owners: HashMap<AccountHash, u64, FastBuildHasher>,
    pub storage_nodes: HashMap<(AccountHash, NibblePath), Option<StorageNodeRow>, FastBuildHasher>,
    pub storage_slots: HashMap<(AccountHash, SlotHash), Option<FlatStorageRow>, FastBuildHasher>,
    /// Format v2–v6 compact state inline-Merkle anchors (`Tag 4` in `merkle_root` for v4–v6,
    /// `physical_root` for v2–v3).
    /// Milestone 50 + 51: Keyed by 4-byte [`CompactAnchorPrefix`] (`65 B -> 4 B`) and stored
    /// directly as `Option<SubtreeSummary>` (encoded ONCE per dirty key asynchronously inside
    /// `fold_overlays_for_checkpoint[_v6]`!).
    pub state_anchors: HashMap<CompactAnchorPrefix, Option<SubtreeSummary>, FastBuildHasher>,
    /// Format v6 co-located leaf-split state anchors (`Tag 4` stored inside `physical_root`).
    pub state_anchors_colocated:
        HashMap<CompactAnchorPrefix, Option<SubtreeSummary>, FastBuildHasher>,
    /// Format v2–v6 compact storage inline-Merkle anchors (`Tag 5` in `merkle_root` for v4–v6,
    /// `physical_root` for v2–v3), keyed by 36-byte `(AccountHash, CompactAnchorPrefix)` and
    /// storing `(storage_generation, SubtreeSummary)` directly.
    pub storage_anchors:
        HashMap<(AccountHash, CompactAnchorPrefix), Option<(u64, SubtreeSummary)>, FastBuildHasher>,
    /// Format v6 co-located leaf-split storage anchors (`Tag 5` stored inside `physical_root`).
    pub storage_anchors_colocated:
        HashMap<(AccountHash, CompactAnchorPrefix), Option<(u64, SubtreeSummary)>, FastBuildHasher>,
    /// Format v6 2-bit `StorageAnchorLoc` hints for modified accounts in this block (`0 B` on disk).
    pub account_anchor_locs: HashMap<AccountHash, StorageAnchorLoc, FastBuildHasher>,
    /// Pre-sorted flat-account index (`(64-nibble path, Option<AccountState>)`) for O(1)/O(log N)
    /// prefix range queries across arbitrary overlay depths (eliminates O(L * A) full scans!).
    pub accounts_sorted: Vec<(NibblePath, Option<AccountState>)>,
    /// Milestone 55: Parallel compact 8-byte top-16-nibble prefix keys matching `accounts_sorted`
    /// (`8 B/entry` = 8 entries per L1 cache line instead of 160-byte stride).
    pub accounts_prefix_u64: Vec<u64>,
    /// Milestone 55: Exact `D = 2` (`256`-bucket) offset table over `accounts_sorted` (`1,028 B`),
    /// allocated when `accounts_sorted.len() > ACCOUNTS_D2_OFFSET_THRESHOLD` for O(1) `D = 1`/`D = 2`
    /// slicing and ~1 ns empty rejection at `D >= 2`.
    pub accounts_d2_offsets: Option<Box<[u32; 257]>>,
    /// Pre-grouped per-account compact sorted storage slot index (`acct -> AccountStorageSorted`)
    /// for 1-bit-test negative rejection & cache-dense `u64` prefix slicing.
    pub storage_by_account: HashMap<AccountHash, AccountStorageSorted, FastBuildHasher>,
    /// Pre-decoded `D = 3` state anchor deltas (`(bucket_idx, SubtreeSummary)`) so multi-overlay
    /// Format v2–v6 commits apply `l3_overrides` in O(dirty) without scanning `D >= 4` anchors.
    pub state_anchors_l3: Vec<(usize, SubtreeSummary)>,
    /// Cached `D = 1` (`16`-bucket) state summaries computed alongside `block.state_root`,
    /// enabling O(1) depth-1 root-summary extraction for proof-capable archives without
    /// rebuilding all 4,096 depth-3 buckets per block.
    pub state_level1: Option<Arc<[SubtreeSummary; 16]>>,
    /// L1-resident zero-hash Bloom filter covering this overlay's modified accounts, storage
    /// slots, wiped/deleted owners, and `Tag 4`/`Tag 5` Merkle anchors (built once outside
    /// `pub_lock`).
    pub bloom: Box<OverlayBloom>,
    pub approx_bytes: usize,
    /// Optional RAII byte-budget lease attached strictly to background-folded read chunks so
    /// `live_chunk_bytes` matches the true payload lifetime even while pinned by `sealed_cover`
    /// or `ReadSnapshot` after `ChunkSlot` drops.
    pub(crate) chunk_lease: Option<Arc<ChunkByteLease>>,
}

/// Milestone 50 + 51: O(1)-per-entry zero-deref RAM weight for a `state_anchors` /
/// `state_anchors_colocated` map (`4 B` key + `80 B` value + table slack = `96 B` + O(1)
/// `SubtreeSummary::heap_bytes()`), shared between `CommitOverlay::estimate_bytes` and off-Core-0
/// `build_state_anchor_maps_into` so accounting can never drift.
#[inline]
pub fn estimate_state_anchor_map_bytes(
    map: &HashMap<CompactAnchorPrefix, Option<SubtreeSummary>, FastBuildHasher>,
) -> usize {
    sum_overlay_bytes(
        [map.len().saturating_mul(96)]
            .into_iter()
            .chain(map.values().flatten().map(SubtreeSummary::heap_bytes)),
    )
}

/// Milestone 50 + 51: O(1)-per-entry zero-deref RAM weight for a `storage_anchors` /
/// `storage_anchors_colocated` map (`36 B` key + `88 B` value + table slack = `136 B` + O(1)
/// `SubtreeSummary::heap_bytes()`), shared between `CommitOverlay::estimate_bytes` and off-Core-0
/// `build_stor_anchor_maps_into` so accounting can never drift.
#[inline]
pub fn estimate_storage_anchor_map_bytes(
    map: &HashMap<
        (AccountHash, CompactAnchorPrefix),
        Option<(u64, SubtreeSummary)>,
        FastBuildHasher,
    >,
) -> usize {
    sum_overlay_bytes(
        [map.len().saturating_mul(136)]
            .into_iter()
            .chain(map.values().flatten().map(|(_, s)| s.heap_bytes())),
    )
}

#[inline]
fn estimate_state_l3_extra_bytes(l3: &[(usize, SubtreeSummary)]) -> usize {
    // `SplitBranch16` entries share their `Arc<[SubtreeSummary; 16]>` with `state_anchors`;
    // top-level `SingleLeaf` clones own an independent `SmallRlp::Heap` box.
    let leaf_heap_bytes = l3.iter().map(|(_, s)| match s {
        SubtreeSummary::SingleLeaf { value_rlp, .. } => value_rlp.heap_bytes(),
        _ => 0,
    });
    sum_overlay_bytes(
        [l3.len().saturating_mul(88)]
            .into_iter()
            .chain(leaf_heap_bytes),
    )
}

/// Threshold above which `CommitOverlay` allocates its 1,028-byte `D = 2` jump table.
/// Below this count, `accounts_prefix_u64` fits in `<= 1.5` L1 cache lines and linear-scans directly.
const ACCOUNTS_D2_OFFSET_THRESHOLD: usize = 12;

/// Pack the first 16 nibbles of `p` into a big-endian `u64` (zero-padded for shorter paths).
#[inline]
pub(crate) fn nibble_path_top16_u64(p: &NibblePath) -> u64 {
    let pb = p.packed_bytes();
    if pb.len() >= 8 {
        debug_assert!(p.len() != 15 || (pb[7] & 0x0f) == 0);
        u64::from_be_bytes([pb[0], pb[1], pb[2], pb[3], pb[4], pb[5], pb[6], pb[7]])
    } else {
        let mut buf = [0u8; 8];
        buf[..pb.len()].copy_from_slice(pb);
        u64::from_be_bytes(buf)
    }
}

/// Inclusive `(lo, hi)` top-16-nibble `u64` bounds matching `prefix` for `1 <= prefix.len() <= 16`.
#[inline]
fn prefix_u64_bounds(prefix: &NibblePath) -> (u64, u64) {
    let len = prefix.len();
    debug_assert!((1..=16).contains(&len));
    let lo = nibble_path_top16_u64(prefix);
    let hi = lo | if len == 16 { 0 } else { u64::MAX >> (len * 4) };
    (lo, hi)
}

/// Locate `[start..end)` of all elements in monotonically non-decreasing `keys` with `lo <= k <= hi`.
/// Linear-scans short slices (`<= 12` entries = `<= 1.5` L1 cache lines) to avoid branch mispredicts.
#[inline]
fn range_in_u64_slice(keys: &[u64], lo: u64, hi: u64) -> (usize, usize) {
    let n = keys.len();
    if n == 0 || keys[n - 1] < lo || keys[0] > hi {
        return (0, 0);
    }
    if n <= 12 {
        let mut start = 0usize;
        while start < n && keys[start] < lo {
            start += 1;
        }
        let mut end = start;
        while end < n && keys[end] <= hi {
            end += 1;
        }
        return (start, end);
    }
    let start = keys.partition_point(|&k| k < lo);
    let end = start + keys[start..].partition_point(|&k| k <= hi);
    (start, end)
}

/// Build the compact `accounts_prefix_u64` array and optional `D = 2` (`256`-bucket) offset table
/// from an already-sorted 64-nibble `accounts_sorted` slice.
pub(crate) fn build_account_prefix_index(
    accounts_sorted: &[(NibblePath, Option<AccountState>)],
) -> (Vec<u64>, Option<Box<[u32; 257]>>) {
    let n = accounts_sorted.len();
    assert!(
        n <= u32::MAX as usize,
        "accounts_sorted length {n} exceeds u32::MAX"
    );
    let mut prefix_u64 = Vec::with_capacity(n);
    if n <= ACCOUNTS_D2_OFFSET_THRESHOLD {
        for (p, _) in accounts_sorted {
            debug_assert_eq!(p.len(), 64);
            prefix_u64.push(nibble_path_top16_u64(p));
        }
        return (prefix_u64, None);
    }
    let mut offsets = Box::new([0u32; 257]);
    for (p, _) in accounts_sorted {
        debug_assert_eq!(p.len(), 64);
        let top = nibble_path_top16_u64(p);
        prefix_u64.push(top);
        let d2 = (top >> 56) as usize;
        offsets[d2 + 1] += 1;
    }
    let mut acc = 0u32;
    for slot in &mut offsets[1..] {
        acc += *slot;
        *slot = acc;
    }
    debug_assert_eq!(offsets[0], 0);
    debug_assert_eq!(offsets[256] as usize, n);
    (prefix_u64, Some(offsets))
}

/// Milestone 55: Compact per-account sorted storage slot index for 1-bit-test negative rejection
/// (`nibble0_mask` and 256-bit `nibble01_mask`) and cache-dense 8-byte-stride `prefix_u64` prefix
/// slicing.
#[derive(Clone, Debug, Default)]
pub struct AccountStorageSorted {
    pub nibble0_mask: u16,
    pub nibble01_mask: [u64; 4],
    pub prefix_u64: Vec<u64>,
    pub entries: Vec<(NibblePath, Option<FlatStorageRow>)>,
}

impl AccountStorageSorted {
    /// Construct from already-sorted 64-nibble storage entries.
    #[inline]
    pub fn from_sorted(entries: Vec<(NibblePath, Option<FlatStorageRow>)>) -> Self {
        let mut nibble0_mask = 0u16;
        let mut nibble01_mask = [0u64; 4];
        let mut prefix_u64 = Vec::with_capacity(entries.len());
        for (p, _) in &entries {
            debug_assert_eq!(p.len(), 64);
            let top = nibble_path_top16_u64(p);
            nibble0_mask |= 1u16 << ((top >> 60) as usize);
            let d2 = (top >> 56) as usize;
            nibble01_mask[d2 >> 6] |= 1u64 << (d2 & 63);
            prefix_u64.push(top);
        }
        Self {
            nibble0_mask,
            nibble01_mask,
            prefix_u64,
            entries,
        }
    }

    /// Sort `entries` ascending by 64-nibble path and rebuild `nibble0_mask` + `nibble01_mask` +
    /// `prefix_u64` in place.
    #[inline]
    pub fn sort_and_index_in_place(&mut self) {
        self.entries.sort_unstable_by_key(|(p, _)| *p);
        self.entries.shrink_to_fit();
        self.nibble0_mask = 0;
        self.nibble01_mask = [0u64; 4];
        self.prefix_u64.clear();
        self.prefix_u64.reserve_exact(self.entries.len());
        for (p, _) in &self.entries {
            debug_assert_eq!(p.len(), 64);
            let top = nibble_path_top16_u64(p);
            self.nibble0_mask |= 1u16 << ((top >> 60) as usize);
            let d2 = (top >> 56) as usize;
            self.nibble01_mask[d2 >> 6] |= 1u64 << (d2 & 63);
            self.prefix_u64.push(top);
        }
    }

    /// Prefix slice over this account's sorted storage entries matching `prefix`.
    #[inline]
    pub fn in_prefix(&self, prefix: &NibblePath) -> &[(NibblePath, Option<FlatStorageRow>)] {
        if self.entries.is_empty() {
            return &[];
        }
        let p_len = prefix.len();
        if p_len == 0 {
            return &self.entries;
        }
        if p_len > 64 {
            return &[];
        }
        if p_len == 1 {
            if (self.nibble0_mask & (1u16 << (prefix.get(0) as usize))) == 0 {
                return &[];
            }
        } else {
            let d2 = ((prefix.get(0) as usize) << 4) | (prefix.get(1) as usize);
            if (self.nibble01_mask[d2 >> 6] & (1u64 << (d2 & 63))) == 0 {
                return &[];
            }
        }
        debug_assert_eq!(self.prefix_u64.len(), self.entries.len());
        if p_len <= 16 {
            let (lo, hi) = prefix_u64_bounds(prefix);
            let (start, end) = range_in_u64_slice(&self.prefix_u64, lo, hi);
            return &self.entries[start..end];
        }
        let top16 = nibble_path_top16_u64(prefix);
        let (u_start, u_end) = range_in_u64_slice(&self.prefix_u64, top16, top16);
        if u_start == u_end {
            return &[];
        }
        let sub = &self.entries[u_start..u_end];
        let (lo, hi) = prefix_bounds_64(prefix);
        let s = sub.partition_point(|(p, _)| *p < lo);
        let e = s + sub[s..].partition_point(|(p, _)| *p <= hi);
        &sub[s..e]
    }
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
    /// Populate `accounts_sorted`, `accounts_prefix_u64`, `accounts_d2_offsets`,
    /// `storage_by_account`, and `bloom` from `accounts` and `storage_slots` once when publishing
    /// the immutable overlay.
    pub fn build_range_indexes(&mut self) {
        self.accounts_sorted.clear();
        self.accounts_sorted.reserve(self.accounts.len());
        for (&acct, row_opt) in &self.accounts {
            self.accounts_sorted
                .push((NibblePath::from_account(acct), row_opt.map(|r| r.account)));
        }
        self.accounts_sorted.sort_unstable_by_key(|(p, _)| *p);
        let (prefix_u64, d2_offsets) = build_account_prefix_index(&self.accounts_sorted);
        self.accounts_prefix_u64 = prefix_u64;
        self.accounts_d2_offsets = d2_offsets;

        self.storage_by_account.clear();
        for (&(acct, slot), &row_opt) in &self.storage_slots {
            self.storage_by_account
                .entry(acct)
                .or_default()
                .entries
                .push((NibblePath::from_h256(&slot.0), row_opt));
        }
        for sorted in self.storage_by_account.values_mut() {
            sorted.sort_and_index_in_place();
        }
        self.build_bloom();
    }

    /// Build the L1-resident zero-hash `OverlayBloom` for this layer once outside `pub_lock`.
    pub fn build_bloom(&mut self) {
        let mut b = OverlayBloom::default();
        for (&acct, row_opt) in &self.accounts {
            b.insert_account(acct);
            if row_opt.is_none() {
                b.insert_wiped(acct);
            }
        }
        for &owner in self.wiped_owners.keys() {
            b.insert_wiped(owner);
        }
        for &(acct, slot) in self.storage_slots.keys() {
            b.insert_slot(acct, slot);
        }
        for &prefix in self.state_anchors.keys() {
            b.insert_state_anchor(prefix);
        }
        for &prefix in self.state_anchors_colocated.keys() {
            b.insert_state_anchor(prefix);
        }
        for &(acct, prefix) in self.storage_anchors.keys() {
            b.insert_storage_anchor(acct, prefix);
        }
        for &(acct, prefix) in self.storage_anchors_colocated.keys() {
            b.insert_storage_anchor(acct, prefix);
        }
        *self.bloom = b;
    }

    /// O(1) / O(log K) prefix slice over this overlay's modified accounts matching `prefix`.
    #[inline]
    pub fn accounts_in_prefix(&self, prefix: &NibblePath) -> &[(NibblePath, Option<AccountState>)] {
        if self.accounts_sorted.is_empty() {
            return &[];
        }
        let p_len = prefix.len();
        if p_len == 0 {
            return &self.accounts_sorted;
        }
        if p_len > 64 {
            return &[];
        }
        if let Some(ref offsets) = self.accounts_d2_offsets {
            if p_len == 1 {
                let n0 = prefix.get(0) as usize;
                let start = offsets[n0 << 4] as usize;
                let end = offsets[(n0 + 1) << 4] as usize;
                return &self.accounts_sorted[start..end];
            }
            let d2 = ((prefix.get(0) as usize) << 4) | (prefix.get(1) as usize);
            let d2_start = offsets[d2] as usize;
            let d2_end = offsets[d2 + 1] as usize;
            if d2_start == d2_end {
                return &[];
            }
            if p_len == 2 {
                return &self.accounts_sorted[d2_start..d2_end];
            }
            if p_len <= 16 {
                let (lo, hi) = prefix_u64_bounds(prefix);
                let (rel_s, rel_e) =
                    range_in_u64_slice(&self.accounts_prefix_u64[d2_start..d2_end], lo, hi);
                return &self.accounts_sorted[d2_start + rel_s..d2_start + rel_e];
            }
            let top16 = nibble_path_top16_u64(prefix);
            let (rel_s, rel_e) =
                range_in_u64_slice(&self.accounts_prefix_u64[d2_start..d2_end], top16, top16);
            if rel_s == rel_e {
                return &[];
            }
            let sub = &self.accounts_sorted[d2_start + rel_s..d2_start + rel_e];
            let (lo, hi) = prefix_bounds_64(prefix);
            let s = sub.partition_point(|(p, _)| *p < lo);
            let e = s + sub[s..].partition_point(|(p, _)| *p <= hi);
            return &sub[s..e];
        }
        debug_assert_eq!(self.accounts_prefix_u64.len(), self.accounts_sorted.len());
        if p_len <= 16 {
            let (lo, hi) = prefix_u64_bounds(prefix);
            let (start, end) = range_in_u64_slice(&self.accounts_prefix_u64, lo, hi);
            return &self.accounts_sorted[start..end];
        }
        let top16 = nibble_path_top16_u64(prefix);
        let (u_start, u_end) = range_in_u64_slice(&self.accounts_prefix_u64, top16, top16);
        if u_start == u_end {
            return &[];
        }
        let sub = &self.accounts_sorted[u_start..u_end];
        let (lo, hi) = prefix_bounds_64(prefix);
        let s = sub.partition_point(|(p, _)| *p < lo);
        let e = s + sub[s..].partition_point(|(p, _)| *p <= hi);
        &sub[s..e]
    }

    /// O(1) negative-reject / O(log K) prefix slice over this overlay's modified storage slots for
    /// `(acct, prefix)`.
    #[inline]
    pub fn storage_in_prefix(
        &self,
        acct: AccountHash,
        prefix: &NibblePath,
    ) -> &[(NibblePath, Option<FlatStorageRow>)] {
        let Some(sorted) = self.storage_by_account.get(&acct) else {
            return &[];
        };
        sorted.in_prefix(prefix)
    }

    #[inline]
    fn estimate_non_anchor_bytes(&self) -> usize {
        let indexed_slots = if self.storage_by_account.is_empty() {
            0
        } else {
            self.storage_slots.len()
        };
        // `(entries, bytes per entry)` of each index.
        let tables = [
            (1, std::mem::size_of::<Self>()),
            (self.accounts.len(), 128),
            (self.accounts_sorted.len(), 160),
            (self.accounts_prefix_u64.len(), 8),
            (
                usize::from(self.accounts_d2_offsets.is_some()),
                std::mem::size_of::<[u32; 257]>(),
            ),
            (self.wiped_owners.len(), 48),
            (self.storage_slots.len(), 160),
            (self.storage_by_account.len(), 96),
            (indexed_slots, 128),
            (self.account_anchor_locs.len(), 40),
        ];
        let state_nodes = self.state_nodes.iter().map(|(p, v)| {
            let node = v.as_ref().map_or(0, |n| n.rlp.len().saturating_add(48));
            node.saturating_add(p.packed_len() + 64)
        });
        let storage_nodes = self.storage_nodes.iter().map(|((_, p), v)| {
            let node = v
                .as_ref()
                .map_or(0, |n| n.node.rlp.len().saturating_add(56));
            node.saturating_add(32 + p.packed_len() + 64)
        });
        let level1 = self.state_level1.as_ref().map_or(0, |l1| {
            let heap = sum_overlay_bytes(l1.iter().map(SubtreeSummary::heap_bytes));
            heap.saturating_add(std::mem::size_of::<[SubtreeSummary; 16]>())
        });
        sum_overlay_bytes(
            tables
                .into_iter()
                .map(|(entries, bytes)| entries.saturating_mul(bytes))
                .chain(state_nodes)
                .chain(storage_nodes)
                .chain([
                    estimate_state_l3_extra_bytes(&self.state_anchors_l3),
                    level1,
                ]),
        )
    }

    pub fn estimate_bytes(&self) -> usize {
        sum_overlay_bytes(
            [
                self.estimate_non_anchor_bytes(),
                estimate_state_anchor_map_bytes(&self.state_anchors),
                estimate_state_anchor_map_bytes(&self.state_anchors_colocated),
                estimate_storage_anchor_map_bytes(&self.storage_anchors),
                estimate_storage_anchor_map_bytes(&self.storage_anchors_colocated),
            ]
            .into_iter(),
        )
    }

    /// Milestone 49 + 50: Identical to [`Self::estimate_bytes`], reusing exact state/storage anchor
    /// byte totals computed off Core 0 inside parallel anchor-map builders (verified bit-exact
    /// via `debug_assert_eq!` against `self.estimate_bytes()`).
    pub fn estimate_bytes_with_precomputed(
        &self,
        state_anchor_bytes: usize,
        storage_anchor_bytes: usize,
    ) -> usize {
        let total = self
            .estimate_non_anchor_bytes()
            .saturating_add(state_anchor_bytes)
            .saturating_add(storage_anchor_bytes);
        debug_assert_eq!(total, self.estimate_bytes());
        total
    }
}

const ACCT_BLOOM_WORDS: usize = 512; // 32,768 bits = 4 KiB
const ACCT_BLOOM_MASK: usize = (ACCT_BLOOM_WORDS * 64) - 1;
const SLOT_BLOOM_WORDS: usize = 2048; // 131,072 bits = 16 KiB
const SLOT_BLOOM_MASK: usize = (SLOT_BLOOM_WORDS * 64) - 1;
const WIPED_BLOOM_WORDS: usize = 16; // 1,024 bits = 128 B
const WIPED_BLOOM_MASK: usize = (WIPED_BLOOM_WORDS * 64) - 1;
pub const STATE_ANCHOR_BLOOM_WORDS: usize = 256; // 16,384 bits = 2 KiB
const STATE_ANCHOR_BLOOM_MASK: usize = (STATE_ANCHOR_BLOOM_WORDS * 64) - 1;
pub const STOR_ANCHOR_BLOOM_WORDS: usize = 512; // 32,768 bits = 4 KiB
const STOR_ANCHOR_BLOOM_MASK: usize = (STOR_ANCHOR_BLOOM_WORDS * 64) - 1;

// Wide cumulative flat-state Bloom (8× wider than per-block `OverlayBloom`, attached to
// `Published` rather than per overlay = `160 KiB` per retained publication or private branch).
// Prevents cumulative Bloom saturation across 16–255 active overlays (drops FPR from 18–95% down
// to <0.05% at 16 overlays and <1.5% at 128 overlays!).
const WIDE_ACCT_BLOOM_WORDS: usize = 4096; // 262,144 bits = 32 KiB
const WIDE_ACCT_BLOOM_MASK: usize = (WIDE_ACCT_BLOOM_WORDS * 64) - 1;
const WIDE_SLOT_BLOOM_WORDS: usize = 16384; // 1,048,576 bits = 128 KiB
const WIDE_SLOT_BLOOM_MASK: usize = (WIDE_SLOT_BLOOM_WORDS * 64) - 1;

/// Wide DB-level cumulative flat-state Bloom attached to [`Published`].
#[derive(Clone, Debug)]
pub struct WideFlatOverlayBloom {
    acct_bits: Box<[u64; WIDE_ACCT_BLOOM_WORDS]>,
    slot_bits: Box<[u64; WIDE_SLOT_BLOOM_WORDS]>,
    has_accounts: bool,
    has_slots: bool,
}

impl Default for WideFlatOverlayBloom {
    fn default() -> Self {
        Self {
            acct_bits: vec![0u64; WIDE_ACCT_BLOOM_WORDS]
                .into_boxed_slice()
                .try_into()
                .expect("WIDE_ACCT_BLOOM_WORDS"),
            slot_bits: vec![0u64; WIDE_SLOT_BLOOM_WORDS]
                .into_boxed_slice()
                .try_into()
                .expect("WIDE_SLOT_BLOOM_WORDS"),
            has_accounts: false,
            has_slots: false,
        }
    }
}

impl WideFlatOverlayBloom {
    #[inline]
    fn acct_positions(a: AccountHash) -> (usize, usize, usize) {
        let b = a.0.as_bytes();
        let x0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let x1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let h1 = (x0 as usize) & WIDE_ACCT_BLOOM_MASK;
        let h2 = ((x0 >> 21) as usize) & WIDE_ACCT_BLOOM_MASK;
        let h3 = (x1 as usize) & WIDE_ACCT_BLOOM_MASK;
        (h1, h2, h3)
    }

    #[inline]
    fn slot_positions(a: AccountHash, s: SlotHash) -> (usize, usize, usize) {
        let ab = a.0.as_bytes();
        let sb = s.0.as_bytes();
        let x0 = u64::from_le_bytes(ab[0..8].try_into().unwrap())
            ^ u64::from_le_bytes(sb[0..8].try_into().unwrap());
        let x1 = u64::from_le_bytes(ab[8..16].try_into().unwrap())
            ^ u64::from_le_bytes(sb[8..16].try_into().unwrap());
        let h1 = (x0 as usize) & WIDE_SLOT_BLOOM_MASK;
        let h2 = ((x0 >> 20) as usize) & WIDE_SLOT_BLOOM_MASK;
        let h3 = (x1 as usize) & WIDE_SLOT_BLOOM_MASK;
        (h1, h2, h3)
    }

    #[inline]
    pub fn insert_account(&mut self, a: AccountHash) {
        self.has_accounts = true;
        let (h1, h2, h3) = Self::acct_positions(a);
        self.acct_bits[h1 >> 6] |= 1u64 << (h1 & 63);
        self.acct_bits[h2 >> 6] |= 1u64 << (h2 & 63);
        self.acct_bits[h3 >> 6] |= 1u64 << (h3 & 63);
    }

    #[inline]
    pub fn insert_slot(&mut self, a: AccountHash, s: SlotHash) {
        self.has_slots = true;
        let (h1, h2, h3) = Self::slot_positions(a, s);
        self.slot_bits[h1 >> 6] |= 1u64 << (h1 & 63);
        self.slot_bits[h2 >> 6] |= 1u64 << (h2 & 63);
        self.slot_bits[h3 >> 6] |= 1u64 << (h3 & 63);
    }

    pub fn add_overlay(&mut self, overlay: &CommitOverlay) {
        for &a in overlay.accounts.keys() {
            self.insert_account(a);
        }
        for &(a, s) in overlay.storage_slots.keys() {
            self.insert_slot(a, s);
        }
    }

    pub fn from_overlays(overlays: &[Arc<CommitOverlay>]) -> Option<Arc<Self>> {
        if overlays.is_empty() {
            return None;
        }
        let mut wide = Self::default();
        for layer in overlays {
            wide.add_overlay(layer);
        }
        Some(Arc::new(wide))
    }

    #[inline]
    pub fn might_contain_account(&self, a: AccountHash) -> bool {
        if !self.has_accounts {
            return false;
        }
        let (h1, h2, h3) = Self::acct_positions(a);
        ((self.acct_bits[h1 >> 6] >> (h1 & 63)) & 1) != 0
            && ((self.acct_bits[h2 >> 6] >> (h2 & 63)) & 1) != 0
            && ((self.acct_bits[h3 >> 6] >> (h3 & 63)) & 1) != 0
    }

    #[inline]
    pub fn might_contain_slot(&self, a: AccountHash, s: SlotHash) -> bool {
        if !self.has_slots {
            return false;
        }
        let (h1, h2, h3) = Self::slot_positions(a, s);
        ((self.slot_bits[h1 >> 6] >> (h1 & 63)) & 1) != 0
            && ((self.slot_bits[h2 >> 6] >> (h2 & 63)) & 1) != 0
            && ((self.slot_bits[h3 >> 6] >> (h3 & 63)) & 1) != 0
    }
}

/// Number of newly appended tail overlays before rebuilding the cumulative `OverlayTipIndex`
/// outside `pub_lock` (keeps tail scan bounded to `<= 7` overlays while amortizing incremental
/// index updates over 8 blocks!).
pub const TIP_INDEX_STRIDE: usize = 8;
/// Maximum overlay prefix length covered by `OverlayTipIndex`'s 256-bit `[u64; 4]` masks.
pub const TIP_INDEX_MAX_OVERLAYS: usize = 256;

/// O(1) cumulative index over `Published.overlays[..tip_index_base_len]` (refreshed asynchronously
/// off the commit critical path every [`TIP_INDEX_STRIDE`] blocks and on checkpoint rebase).
///
/// Eliminates `O(N_overlays)` reverse scans across 64–255 overlays for:
/// - `state_anchors` / `state_anchors_colocated` (`CompactAnchorPrefix -> latest overlay_idx`)
/// - `storage_anchors` / `storage_anchors_colocated` (`(AccountHash, CompactAnchorPrefix) -> latest overlay_idx`)
/// - Account lookups and state prefix merges (`state_b3_bits[b3]`, `state_b4_bits[b4]`: exact
///   256-bit overlay masks at `D=3` and `D=4`)
/// - Slot lookups and storage prefix merges (`storage_owner_bits`,
///   `storage_owner_nib0_bits`, `storage_owner_nib01_bits`, `storage_owner_nib012_bits`:
///   exact 256-bit overlay masks at `D=0..=3`)
/// - Wipe/delete barriers (`wiped_owners`: latest overlay index where an owner was wiped or deleted).
#[derive(Clone, Debug)]
pub struct OverlayTipIndex {
    pub(crate) state_b3_bits: Box<[[u64; 4]; 4096]>,
    /// 2 MiB. Only the background refresh and the checkpoint worker build or clone it.
    pub(crate) state_b4_bits: Box<[[u64; 4]; 65536]>,
    pub(crate) storage_owner_bits: HashMap<AccountHash, [u64; 4], FastBuildHasher>,
    pub(crate) storage_owner_nib0_bits: HashMap<(AccountHash, u8), [u64; 4], FastBuildHasher>,
    pub(crate) storage_owner_nib01_bits: HashMap<(AccountHash, u8), [u64; 4], FastBuildHasher>,
    pub(crate) storage_owner_nib012_bits: HashMap<(AccountHash, u16), [u64; 4], FastBuildHasher>,
    pub(crate) state_anchors: HashMap<CompactAnchorPrefix, u16, FastBuildHasher>,
    pub(crate) state_anchors_colocated: HashMap<CompactAnchorPrefix, u16, FastBuildHasher>,
    pub(crate) storage_anchors: HashMap<(AccountHash, CompactAnchorPrefix), u16, FastBuildHasher>,
    pub(crate) storage_anchors_colocated:
        HashMap<(AccountHash, CompactAnchorPrefix), u16, FastBuildHasher>,
    pub(crate) wiped_owners: HashMap<AccountHash, u16, FastBuildHasher>,
}

impl Default for OverlayTipIndex {
    fn default() -> Self {
        Self {
            state_b3_bits: vec![[0u64; 4]; 4096]
                .into_boxed_slice()
                .try_into()
                .expect("4096 state b3 buckets"),
            state_b4_bits: vec![[0u64; 4]; 65536]
                .into_boxed_slice()
                .try_into()
                .expect("65536 state b4 buckets"),
            storage_owner_bits: HashMap::with_hasher(FastBuildHasher),
            storage_owner_nib0_bits: HashMap::with_hasher(FastBuildHasher),
            storage_owner_nib01_bits: HashMap::with_hasher(FastBuildHasher),
            storage_owner_nib012_bits: HashMap::with_hasher(FastBuildHasher),
            state_anchors: HashMap::with_hasher(FastBuildHasher),
            state_anchors_colocated: HashMap::with_hasher(FastBuildHasher),
            storage_anchors: HashMap::with_hasher(FastBuildHasher),
            storage_anchors_colocated: HashMap::with_hasher(FastBuildHasher),
            wiped_owners: HashMap::with_hasher(FastBuildHasher),
        }
    }
}

#[inline]
fn set_mask_bit(mask: &mut [u64; 4], idx: usize) {
    debug_assert!(idx < TIP_INDEX_MAX_OVERLAYS);
    mask[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline]
pub(crate) fn account_b3_index(a: AccountHash) -> usize {
    let b = a.0.as_bytes();
    ((b[0] as usize) << 4) | ((b[1] as usize) >> 4)
}

#[inline]
pub(crate) fn account_b4_index(a: AccountHash) -> usize {
    let b = a.0.as_bytes();
    ((b[0] as usize) << 8) | (b[1] as usize)
}

impl OverlayTipIndex {
    /// Fold a single overlay at exact ring position `idx < TIP_INDEX_MAX_OVERLAYS` into this index.
    pub fn add_overlay(&mut self, idx: usize, overlay: &CommitOverlay) {
        if idx >= TIP_INDEX_MAX_OVERLAYS {
            return;
        }
        let idx_u16 = idx as u16;
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);

        for (&acct, row_opt) in &overlay.accounts {
            let b3 = account_b3_index(acct);
            self.state_b3_bits[b3][word] |= bit;
            self.state_b4_bits[account_b4_index(acct)][word] |= bit;
            if row_opt.is_none() {
                self.wiped_owners.insert(acct, idx_u16);
            }
        }
        for &acct in overlay.wiped_owners.keys() {
            self.wiped_owners.insert(acct, idx_u16);
        }

        if !overlay.storage_by_account.is_empty() {
            for (&acct, sorted) in &overlay.storage_by_account {
                if sorted.entries.is_empty() {
                    continue;
                }
                set_mask_bit(self.storage_owner_bits.entry(acct).or_insert([0; 4]), idx);
                let mut m = sorted.nibble0_mask;
                while m != 0 {
                    let nib0 = m.trailing_zeros() as u8;
                    m &= m - 1;
                    set_mask_bit(
                        self.storage_owner_nib0_bits
                            .entry((acct, nib0))
                            .or_insert([0; 4]),
                        idx,
                    );
                }
                let mut prev_b2 = u16::MAX;
                let mut prev_b3 = u16::MAX;
                for &top in &sorted.prefix_u64 {
                    let b2 = (top >> 56) as u16;
                    if b2 != prev_b2 {
                        prev_b2 = b2;
                        set_mask_bit(
                            self.storage_owner_nib01_bits
                                .entry((acct, b2 as u8))
                                .or_insert([0; 4]),
                            idx,
                        );
                    }
                    let b3 = (top >> 52) as u16;
                    if b3 != prev_b3 {
                        prev_b3 = b3;
                        set_mask_bit(
                            self.storage_owner_nib012_bits
                                .entry((acct, b3))
                                .or_insert([0; 4]),
                            idx,
                        );
                    }
                }
            }
        } else if !overlay.storage_slots.is_empty() {
            for &(acct, slot) in overlay.storage_slots.keys() {
                set_mask_bit(self.storage_owner_bits.entry(acct).or_insert([0; 4]), idx);
                let b = slot.0.as_bytes();
                let nib0 = b[0] >> 4;
                let b2 = b[0];
                let b3 = ((b[0] as u16) << 4) | ((b[1] as u16) >> 4);
                set_mask_bit(
                    self.storage_owner_nib0_bits
                        .entry((acct, nib0))
                        .or_insert([0; 4]),
                    idx,
                );
                set_mask_bit(
                    self.storage_owner_nib01_bits
                        .entry((acct, b2))
                        .or_insert([0; 4]),
                    idx,
                );
                set_mask_bit(
                    self.storage_owner_nib012_bits
                        .entry((acct, b3))
                        .or_insert([0; 4]),
                    idx,
                );
            }
        }

        for &cp in overlay.state_anchors.keys() {
            self.state_anchors.insert(cp, idx_u16);
        }
        for &cp in overlay.state_anchors_colocated.keys() {
            self.state_anchors_colocated.insert(cp, idx_u16);
        }
        for &k in overlay.storage_anchors.keys() {
            self.storage_anchors.insert(k, idx_u16);
        }
        for &k in overlay.storage_anchors_colocated.keys() {
            self.storage_anchors_colocated.insert(k, idx_u16);
        }
    }

    /// Build a fresh `OverlayTipIndex` covering `overlays[..overlays.len().min(TIP_INDEX_MAX_OVERLAYS)]`.
    pub fn from_overlays(overlays: &[Arc<CommitOverlay>]) -> Option<(usize, Arc<Self>)> {
        let len = overlays.len().min(TIP_INDEX_MAX_OVERLAYS);
        if len == 0 {
            return None;
        }
        let mut idx = Self::default();
        for (i, layer) in overlays[..len].iter().enumerate() {
            idx.add_overlay(i, layer);
        }
        Some((len, Arc::new(idx)))
    }

    #[inline]
    pub fn state_b3_mask(&self, b3: usize) -> [u64; 4] {
        self.state_b3_bits[b3]
    }

    #[inline]
    pub fn state_b4_mask(&self, b4: usize) -> [u64; 4] {
        self.state_b4_bits[b4]
    }

    #[inline]
    pub fn storage_owner_mask(&self, acct: AccountHash) -> Option<[u64; 4]> {
        self.storage_owner_bits.get(&acct).copied()
    }

    #[inline]
    pub fn storage_owner_prefix_mask(
        &self,
        acct: AccountHash,
        prefix: &NibblePath,
    ) -> Option<[u64; 4]> {
        match prefix.len() {
            0 => self.storage_owner_bits.get(&acct).copied(),
            1 => self
                .storage_owner_nib0_bits
                .get(&(acct, prefix.get(0)))
                .copied(),
            2 => {
                let b2 = (prefix.get(0) << 4) | prefix.get(1);
                self.storage_owner_nib01_bits.get(&(acct, b2)).copied()
            }
            _ => {
                let b3 = ((prefix.get(0) as u16) << 8)
                    | ((prefix.get(1) as u16) << 4)
                    | (prefix.get(2) as u16);
                self.storage_owner_nib012_bits.get(&(acct, b3)).copied()
            }
        }
    }

    #[inline]
    pub fn storage_owner_slot_mask(&self, acct: AccountHash, slot: SlotHash) -> Option<[u64; 4]> {
        let b = slot.0.as_bytes();
        let b3 = ((b[0] as u16) << 4) | ((b[1] as u16) >> 4);
        self.storage_owner_nib012_bits.get(&(acct, b3)).copied()
    }

    #[inline]
    pub fn wiped_overlay_idx(&self, acct: AccountHash) -> Option<usize> {
        if self.wiped_owners.is_empty() {
            return None;
        }
        self.wiped_owners.get(&acct).map(|&i| i as usize)
    }

    #[inline]
    pub fn state_anchor_idx(&self, prefix: CompactAnchorPrefix) -> Option<usize> {
        self.state_anchors.get(&prefix).map(|&i| i as usize)
    }

    #[inline]
    pub fn state_anchor_colocated_idx(&self, prefix: CompactAnchorPrefix) -> Option<usize> {
        self.state_anchors_colocated
            .get(&prefix)
            .map(|&i| i as usize)
    }

    #[inline]
    pub fn storage_anchor_idx(
        &self,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
    ) -> Option<usize> {
        self.storage_anchors
            .get(&(acct, prefix))
            .map(|&i| i as usize)
    }

    #[inline]
    pub fn storage_anchor_colocated_idx(
        &self,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
    ) -> Option<usize> {
        self.storage_anchors_colocated
            .get(&(acct, prefix))
            .map(|&i| i as usize)
    }
}

/// Milestone 58-W4: Lean 2 KiB state-anchor-only bloom slice returned from background
/// `pub_maps_guard` workers (avoiding allocating & moving a full `26.9 KiB` `OverlayBloom`!).
#[derive(Clone, Debug)]
pub struct StateAnchorBloomBits {
    pub bits: Box<[u64; STATE_ANCHOR_BLOOM_WORDS]>,
    pub has_any: bool,
}

impl Default for StateAnchorBloomBits {
    fn default() -> Self {
        Self {
            bits: Box::new([0u64; STATE_ANCHOR_BLOOM_WORDS]),
            has_any: false,
        }
    }
}

impl StateAnchorBloomBits {
    #[inline]
    pub fn insert(&mut self, prefix: CompactAnchorPrefix) {
        self.has_any = true;
        let (h1, h2) = OverlayBloom::state_anchor_positions(prefix);
        self.bits[h1 >> 6] |= 1u64 << (h1 & 63);
        self.bits[h2 >> 6] |= 1u64 << (h2 & 63);
    }
}

/// Milestone 58-W4: Lean 4 KiB storage-anchor-only bloom slice returned from background
/// `stor_maps_guard` workers (avoiding allocating & moving a full `26.9 KiB` `OverlayBloom`!).
#[derive(Clone, Debug)]
pub struct StorageAnchorBloomBits {
    pub bits: Box<[u64; STOR_ANCHOR_BLOOM_WORDS]>,
    pub has_any: bool,
}

impl Default for StorageAnchorBloomBits {
    fn default() -> Self {
        Self {
            bits: Box::new([0u64; STOR_ANCHOR_BLOOM_WORDS]),
            has_any: false,
        }
    }
}

impl StorageAnchorBloomBits {
    #[inline]
    pub fn insert(&mut self, a: AccountHash, prefix: CompactAnchorPrefix) {
        self.has_any = true;
        let (h1, h2) = OverlayBloom::storage_anchor_positions(a, prefix);
        self.bits[h1 >> 6] |= 1u64 << (h1 & 63);
        self.bits[h2 >> 6] |= 1u64 << (h2 & 63);
    }
}
const STOR_OWNER_BLOOM_WORDS: usize = 32; // 2,048 bits = 256 B
const STOR_OWNER_BLOOM_MASK: usize = (STOR_OWNER_BLOOM_WORDS * 64) - 1;
const DIRTY_B3_WORDS: usize = 64; // 4,096 bits = 512 B (exact D=3 state bucket bitmap!)

/// Ultra-fast L1-resident (~11.9 KiB) zero-hash Bloom filter exploiting the fact that Ethereum
/// `AccountHash` and `SlotHash` are already uniform Keccak-256 digests:
/// - **~1.5 ns negative lookup** skips ALL `16` overlay layers for ~98%+ of `SLOAD`/`BALANCE`,
///   Format v2–v6 `Tag 4`/`Tag 5` anchor lookups, and prefix-merge overlay scans!
/// - **~0.4 µs `append_overlay` merge** via pure bitwise-OR (zero `HashMap` cloning under `pub_lock`!).
#[derive(Clone, Debug)]
pub struct OverlayBloom {
    acct_bits: [u64; ACCT_BLOOM_WORDS],
    slot_bits: [u64; SLOT_BLOOM_WORDS],
    wiped_bits: [u64; WIPED_BLOOM_WORDS],
    state_anchor_bits: [u64; STATE_ANCHOR_BLOOM_WORDS],
    stor_anchor_bits: [u64; STOR_ANCHOR_BLOOM_WORDS],
    storage_owner_bits: [u64; STOR_OWNER_BLOOM_WORDS],
    dirty_b3_mask: [u64; DIRTY_B3_WORDS],
    pub has_wipes: bool,
    pub has_state_anchors: bool,
    pub has_stor_anchors: bool,
    pub has_storage_owners: bool,
}

impl Default for OverlayBloom {
    fn default() -> Self {
        Self {
            acct_bits: [0u64; ACCT_BLOOM_WORDS],
            slot_bits: [0u64; SLOT_BLOOM_WORDS],
            wiped_bits: [0u64; WIPED_BLOOM_WORDS],
            state_anchor_bits: [0u64; STATE_ANCHOR_BLOOM_WORDS],
            stor_anchor_bits: [0u64; STOR_ANCHOR_BLOOM_WORDS],
            storage_owner_bits: [0u64; STOR_OWNER_BLOOM_WORDS],
            dirty_b3_mask: [0u64; DIRTY_B3_WORDS],
            has_wipes: false,
            has_state_anchors: false,
            has_stor_anchors: false,
            has_storage_owners: false,
        }
    }
}

impl OverlayBloom {
    #[inline]
    fn acct_positions(a: AccountHash) -> (usize, usize, usize) {
        let b = a.0.as_bytes();
        let x0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let h1 = (x0 as usize) & ACCT_BLOOM_MASK;
        let h2 = ((x0 >> 16) as usize) & ACCT_BLOOM_MASK;
        let h3 = ((x0 >> 32) as usize) & ACCT_BLOOM_MASK;
        (h1, h2, h3)
    }

    #[inline]
    fn slot_positions(a: AccountHash, s: SlotHash) -> (usize, usize, usize) {
        let ab = a.0.as_bytes();
        let sb = s.0.as_bytes();
        let x0 = u64::from_le_bytes(ab[0..8].try_into().unwrap())
            ^ u64::from_le_bytes(sb[0..8].try_into().unwrap());
        let x1 = u64::from_le_bytes(ab[8..16].try_into().unwrap())
            ^ u64::from_le_bytes(sb[8..16].try_into().unwrap());
        let h1 = (x0 as usize) & SLOT_BLOOM_MASK;
        let h2 = ((x0 >> 21) as usize) & SLOT_BLOOM_MASK;
        let h3 = (x1 as usize) & SLOT_BLOOM_MASK;
        (h1, h2, h3)
    }

    #[inline]
    fn wiped_positions(a: AccountHash) -> (usize, usize) {
        let b = a.0.as_bytes();
        let h1 = (u16::from_le_bytes([b[4], b[5]]) as usize) & WIPED_BLOOM_MASK;
        let h2 = (u16::from_le_bytes([b[6], b[7]]) as usize) & WIPED_BLOOM_MASK;
        (h1, h2)
    }

    #[inline]
    fn storage_owner_positions(a: AccountHash) -> (usize, usize) {
        let b = a.0.as_bytes();
        let h1 = (u16::from_le_bytes([b[8], b[9]]) as usize) & STOR_OWNER_BLOOM_MASK;
        let h2 = (u16::from_le_bytes([b[10], b[11]]) as usize) & STOR_OWNER_BLOOM_MASK;
        (h1, h2)
    }

    #[inline]
    fn state_anchor_positions(prefix: CompactAnchorPrefix) -> (usize, usize) {
        let h = (prefix.raw_u32() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let h1 = ((h >> 32) as usize) & STATE_ANCHOR_BLOOM_MASK;
        let h2 = ((h >> 48) as usize) & STATE_ANCHOR_BLOOM_MASK;
        (h1, h2)
    }

    #[inline]
    fn storage_anchor_positions(a: AccountHash, prefix: CompactAnchorPrefix) -> (usize, usize) {
        let a0 = u64::from_le_bytes(a.0.as_bytes()[0..8].try_into().unwrap());
        let pv = prefix.raw_u32() as u64;
        let h = (a0 ^ pv.wrapping_mul(0xbf58_476d_1ce4_e5b9)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let h1 = ((h >> 32) as usize) & STOR_ANCHOR_BLOOM_MASK;
        let h2 = ((h >> 48) as usize) & STOR_ANCHOR_BLOOM_MASK;
        (h1, h2)
    }

    #[inline]
    pub fn insert_state_anchor(&mut self, prefix: CompactAnchorPrefix) {
        self.has_state_anchors = true;
        let (h1, h2) = Self::state_anchor_positions(prefix);
        self.state_anchor_bits[h1 >> 6] |= 1u64 << (h1 & 63);
        self.state_anchor_bits[h2 >> 6] |= 1u64 << (h2 & 63);
    }

    #[inline]
    pub fn insert_storage_anchor(&mut self, a: AccountHash, prefix: CompactAnchorPrefix) {
        self.has_stor_anchors = true;
        let (h1, h2) = Self::storage_anchor_positions(a, prefix);
        self.stor_anchor_bits[h1 >> 6] |= 1u64 << (h1 & 63);
        self.stor_anchor_bits[h2 >> 6] |= 1u64 << (h2 & 63);
    }

    #[inline]
    pub fn might_contain_state_anchor(&self, prefix: CompactAnchorPrefix) -> bool {
        if !self.has_state_anchors {
            return false;
        }
        let (h1, h2) = Self::state_anchor_positions(prefix);
        ((self.state_anchor_bits[h1 >> 6] >> (h1 & 63)) & 1) != 0
            && ((self.state_anchor_bits[h2 >> 6] >> (h2 & 63)) & 1) != 0
    }

    #[inline]
    pub fn might_contain_storage_anchor(
        &self,
        a: AccountHash,
        prefix: CompactAnchorPrefix,
    ) -> bool {
        if !self.has_stor_anchors {
            return false;
        }
        let (h1, h2) = Self::storage_anchor_positions(a, prefix);
        ((self.stor_anchor_bits[h1 >> 6] >> (h1 & 63)) & 1) != 0
            && ((self.stor_anchor_bits[h2 >> 6] >> (h2 & 63)) & 1) != 0
    }

    #[inline]
    pub fn insert_account(&mut self, a: AccountHash) {
        let (h1, h2, h3) = Self::acct_positions(a);
        self.acct_bits[h1 >> 6] |= 1u64 << (h1 & 63);
        self.acct_bits[h2 >> 6] |= 1u64 << (h2 & 63);
        self.acct_bits[h3 >> 6] |= 1u64 << (h3 & 63);
        let b = a.0.as_bytes();
        let b3 = ((b[0] as usize) << 4) | ((b[1] >> 4) as usize);
        self.dirty_b3_mask[b3 >> 6] |= 1u64 << (b3 & 63);
    }

    #[inline]
    fn insert_storage_owner(&mut self, a: AccountHash) {
        self.has_storage_owners = true;
        let (h1, h2) = Self::storage_owner_positions(a);
        self.storage_owner_bits[h1 >> 6] |= 1u64 << (h1 & 63);
        self.storage_owner_bits[h2 >> 6] |= 1u64 << (h2 & 63);
    }

    #[inline]
    pub fn insert_slot(&mut self, a: AccountHash, s: SlotHash) {
        let (h1, h2, h3) = Self::slot_positions(a, s);
        self.slot_bits[h1 >> 6] |= 1u64 << (h1 & 63);
        self.slot_bits[h2 >> 6] |= 1u64 << (h2 & 63);
        self.slot_bits[h3 >> 6] |= 1u64 << (h3 & 63);
        self.insert_storage_owner(a);
    }

    #[inline]
    pub fn insert_wiped(&mut self, a: AccountHash) {
        self.has_wipes = true;
        let (h1, h2) = Self::wiped_positions(a);
        self.wiped_bits[h1 >> 6] |= 1u64 << (h1 & 63);
        self.wiped_bits[h2 >> 6] |= 1u64 << (h2 & 63);
        self.insert_storage_owner(a);
    }

    /// Exact `O(1)` check for whether any account in `D = 3` bucket `b3` (`0..4096`) was modified
    /// in the overlay(s) summarized by this bloom (0% false positives at `D = 3`!).
    #[inline]
    pub fn has_dirty_state_b3(&self, b3: usize) -> bool {
        debug_assert!(b3 < 4096);
        ((self.dirty_b3_mask[b3 >> 6] >> (b3 & 63)) & 1) != 0
    }

    /// `O(1)` check for whether `a` had ANY storage write, storage wipe, or account deletion in
    /// the overlay(s) summarized by this bloom.
    #[inline]
    pub fn might_contain_storage_owner(&self, a: AccountHash) -> bool {
        if !self.has_storage_owners {
            return false;
        }
        let (h1, h2) = Self::storage_owner_positions(a);
        ((self.storage_owner_bits[h1 >> 6] >> (h1 & 63)) & 1) != 0
            && ((self.storage_owner_bits[h2 >> 6] >> (h2 & 63)) & 1) != 0
    }

    #[inline]
    pub fn might_contain_account(&self, a: AccountHash) -> bool {
        let (h1, h2, h3) = Self::acct_positions(a);
        ((self.acct_bits[h1 >> 6] >> (h1 & 63)) & 1) != 0
            && ((self.acct_bits[h2 >> 6] >> (h2 & 63)) & 1) != 0
            && ((self.acct_bits[h3 >> 6] >> (h3 & 63)) & 1) != 0
    }

    #[inline]
    pub fn might_contain_slot(&self, a: AccountHash, s: SlotHash) -> bool {
        let (h1, h2, h3) = Self::slot_positions(a, s);
        ((self.slot_bits[h1 >> 6] >> (h1 & 63)) & 1) != 0
            && ((self.slot_bits[h2 >> 6] >> (h2 & 63)) & 1) != 0
            && ((self.slot_bits[h3 >> 6] >> (h3 & 63)) & 1) != 0
    }

    #[inline]
    pub fn might_contain_wiped(&self, a: AccountHash) -> bool {
        if !self.has_wipes {
            return false;
        }
        let (h1, h2) = Self::wiped_positions(a);
        ((self.wiped_bits[h1 >> 6] >> (h1 & 63)) & 1) != 0
            && ((self.wiped_bits[h2 >> 6] >> (h2 & 63)) & 1) != 0
    }

    /// Merge only state-anchor bloom bits (2 KiB) from a parallel state-anchor builder.
    #[inline]
    pub fn or_state_anchors_from(&mut self, other: &Self) {
        if other.has_state_anchors {
            self.has_state_anchors = true;
            for (dst, &src) in self
                .state_anchor_bits
                .iter_mut()
                .zip(other.state_anchor_bits.iter())
            {
                *dst |= src;
            }
        }
    }

    /// Milestone 58-W4: Merge lean 2 KiB [`StateAnchorBloomBits`] into this `OverlayBloom`.
    #[inline]
    pub fn or_state_anchor_bits(&mut self, other: &StateAnchorBloomBits) {
        if other.has_any {
            self.has_state_anchors = true;
            for (dst, &src) in self.state_anchor_bits.iter_mut().zip(other.bits.iter()) {
                *dst |= src;
            }
        }
    }

    /// Merge only storage-anchor bloom bits (4 KiB) from a parallel storage-anchor builder.
    #[inline]
    pub fn or_storage_anchors_from(&mut self, other: &Self) {
        if other.has_stor_anchors {
            self.has_stor_anchors = true;
            for (dst, &src) in self
                .stor_anchor_bits
                .iter_mut()
                .zip(other.stor_anchor_bits.iter())
            {
                *dst |= src;
            }
        }
    }

    /// Milestone 58-W4: Merge lean 4 KiB [`StorageAnchorBloomBits`] into this `OverlayBloom`.
    #[inline]
    pub fn or_storage_anchor_bits(&mut self, other: &StorageAnchorBloomBits) {
        if other.has_any {
            self.has_stor_anchors = true;
            for (dst, &src) in self.stor_anchor_bits.iter_mut().zip(other.bits.iter()) {
                *dst |= src;
            }
        }
    }

    pub fn or_assign(&mut self, other: &Self) {
        for (dst, &src) in self.acct_bits.iter_mut().zip(other.acct_bits.iter()) {
            *dst |= src;
        }
        for (dst, &src) in self.slot_bits.iter_mut().zip(other.slot_bits.iter()) {
            *dst |= src;
        }
        if other.has_wipes {
            self.has_wipes = true;
            for (dst, &src) in self.wiped_bits.iter_mut().zip(other.wiped_bits.iter()) {
                *dst |= src;
            }
        }
        if other.has_state_anchors {
            self.has_state_anchors = true;
            for (dst, &src) in self
                .state_anchor_bits
                .iter_mut()
                .zip(other.state_anchor_bits.iter())
            {
                *dst |= src;
            }
        }
        for (dst, &src) in self
            .dirty_b3_mask
            .iter_mut()
            .zip(other.dirty_b3_mask.iter())
        {
            *dst |= src;
        }
        if other.has_storage_owners {
            self.has_storage_owners = true;
            for (dst, &src) in self
                .storage_owner_bits
                .iter_mut()
                .zip(other.storage_owner_bits.iter())
            {
                *dst |= src;
            }
        }
        if other.has_stor_anchors {
            self.has_stor_anchors = true;
            for (dst, &src) in self
                .stor_anchor_bits
                .iter_mut()
                .zip(other.stor_anchor_bits.iter())
            {
                *dst |= src;
            }
        }
    }

    pub fn from_overlays(overlays: &[Arc<CommitOverlay>]) -> Option<Arc<Self>> {
        if overlays.is_empty() {
            return None;
        }
        let mut combined = Self::default();
        for layer in overlays {
            combined.or_assign(&layer.bloom);
        }
        Some(Arc::new(combined))
    }
}

/// Storage anchors grouped by owner, so a wipe or delete barrier drops an owner's anchors at once.
/// `S` is [`SubtreeSummary`] or a borrow of it.
pub(crate) type StorageAnchorsByOwner<S> = HashMap<
    AccountHash,
    HashMap<CompactAnchorPrefix, Option<(u64, S)>, FastBuildHasher>,
    FastBuildHasher,
>;

/// Net flat-state snapshot folded off the critical path in `finalize_checkpoint` for `HotRowCache`
/// write-through at `new_gen`.
type NetFlatStorageSlots = HashMap<
    AccountHash,
    HashMap<SlotHash, Option<FlatStorageRow>, FastBuildHasher>,
    FastBuildHasher,
>;

pub(crate) struct NetFlatOverlay {
    pub(crate) accounts: HashMap<AccountHash, Option<FlatAccountRow>, FastBuildHasher>,
    pub(crate) account_anchor_locs: HashMap<AccountHash, StorageAnchorLoc, FastBuildHasher>,
    pub(crate) storage_slots: NetFlatStorageSlots,
}

impl NetFlatOverlay {
    pub(crate) fn from_overlays(
        overlays: &[Arc<CommitOverlay>],
        include_storage: bool,
    ) -> Option<Self> {
        if overlays.is_empty() {
            return None;
        }
        let mut accounts = HashMap::with_hasher(FastBuildHasher);
        let mut account_anchor_locs = HashMap::with_hasher(FastBuildHasher);
        let mut storage_slots: NetFlatStorageSlots = HashMap::with_hasher(FastBuildHasher);
        for layer in overlays {
            if include_storage && !storage_slots.is_empty() {
                for &acct in layer.wiped_owners.keys() {
                    storage_slots.remove(&acct);
                }
                for (&acct, row_opt) in &layer.accounts {
                    if row_opt.is_none() {
                        storage_slots.remove(&acct);
                    }
                }
            }
            for (&acct, &row_opt) in &layer.accounts {
                accounts.insert(acct, row_opt);
                if row_opt.is_some() {
                    let loc = layer
                        .account_anchor_locs
                        .get(&acct)
                        .copied()
                        .unwrap_or(StorageAnchorLoc::Unknown);
                    account_anchor_locs.insert(acct, loc);
                } else {
                    account_anchor_locs.remove(&acct);
                }
            }
            if include_storage {
                for (&(acct, slot), &row_opt) in &layer.storage_slots {
                    storage_slots
                        .entry(acct)
                        .or_insert_with(|| HashMap::with_hasher(FastBuildHasher))
                        .insert(slot, row_opt);
                }
            }
        }
        Some(Self {
            accounts,
            account_anchor_locs,
            storage_slots,
        })
    }
}

/// Snapshot of active speculative overlay ring occupancy and memory pressure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OverlayPressure {
    pub active_layers: usize,
    pub sealed_layers: usize,
    pub max_window: usize,
    pub active_bytes: usize,
    pub budget_bytes: usize,
    pub durable_block_number: u64,
    pub head_block_number: u64,
    pub chunks_ready: usize,
    pub chunks_total: usize,
    pub chunk_bytes: usize,
    pub reclaim_pending_bytes: usize,
}

/// Number of depth-3 state anchor buckets (`16^3`).
pub(crate) const L3_BUCKET_COUNT: usize = 4096;

/// Number of consecutive raw overlays folded into one immutable read chunk.
pub(crate) const READ_CHUNK_SIZE: usize = 32;
/// Floor RAM budget (512 MiB) for background-materialized read chunks across a `ReorgRing`.
/// Bulk rings scale this up to `overlay_budget_bytes / 2` so deep windows stay chunk-covered.
pub(crate) const READ_CHUNK_BUDGET_BYTES: usize = 512 * 1024 * 1024;
/// Bounded queue depth for non-blocking background chunk folding.
const READ_CHUNK_QUEUE_CAP: usize = 128;
/// Bounded queue depth for background checkpoint/overlay reclamation.
const RECLAIM_QUEUE_CAP: usize = 16;
/// Byte cap for queued background reclamation before falling back to inline drop.
const RECLAIM_MAX_PENDING_BYTES: usize = 3 * 1024 * 1024 * 1024;

const CHUNK_IDLE: u8 = 0;
const CHUNK_QUEUED: u8 = 1;
const CHUNK_READY: u8 = 2;
/// Terminal state for a span whose conservative working estimate exceeds the entire chunk budget;
/// prevents unbounded retry/allocation churn on permanently oversized spans.
const CHUNK_SKIPPED: u8 = 3;

/// RAII byte lease owned by a folded `CommitOverlay` payload so live chunk RAM accounting
/// releases strictly when the final `Arc<CommitOverlay>` drops.
#[derive(Debug)]
pub(crate) struct ChunkByteLease {
    tracker: Arc<std::sync::atomic::AtomicUsize>,
    bytes: usize,
}

impl Drop for ChunkByteLease {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.tracker
                .fetch_sub(self.bytes, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Reserve `bytes` in `tracker` without exceeding `budget`.
#[inline]
fn try_reserve_chunk_budget(
    tracker: &std::sync::atomic::AtomicUsize,
    bytes: usize,
    budget: usize,
) -> bool {
    if bytes == 0 {
        return true;
    }
    let mut cur = tracker.load(std::sync::atomic::Ordering::Relaxed);
    loop {
        if cur.saturating_add(bytes) > budget {
            return false;
        }
        match tracker.compare_exchange_weak(
            cur,
            cur + bytes,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Relaxed,
        ) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
}

/// Immutable background-materialized folded overlay slot with lock-free `Idle -> Queued -> Ready`
/// state machine so budget-rejected or queue-dropped spans automatically retry when space frees.
pub struct ChunkSlot {
    /// Exact raw `overlay_incarnations` sequence covered by this chunk (never keyed by BlockId).
    pub incarnations: Box<[u64]>,
    pub ready: std::sync::OnceLock<Arc<CommitOverlay>>,
    state: std::sync::atomic::AtomicU8,
}

impl std::fmt::Debug for ChunkSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChunkSlot")
            .field("len", &self.incarnations.len())
            .field("ready", &self.ready.get().is_some())
            .field(
                "state",
                &self.state.load(std::sync::atomic::Ordering::Relaxed),
            )
            .finish()
    }
}

impl ChunkSlot {
    fn new(incarnations: Box<[u64]>) -> Self {
        Self {
            incarnations,
            ready: std::sync::OnceLock::new(),
            state: std::sync::atomic::AtomicU8::new(CHUNK_IDLE),
        }
    }

    #[inline]
    fn is_idle(&self) -> bool {
        self.state.load(std::sync::atomic::Ordering::Acquire) == CHUNK_IDLE
    }

    #[inline]
    fn try_claim_queued(&self) -> bool {
        self.state
            .compare_exchange(
                CHUNK_IDLE,
                CHUNK_QUEUED,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .is_ok()
    }

    #[inline]
    fn reset_to_idle(&self) {
        let _ = self.state.compare_exchange(
            CHUNK_QUEUED,
            CHUNK_IDLE,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    #[inline]
    fn mark_skipped(&self) {
        self.state
            .store(CHUNK_SKIPPED, std::sync::atomic::Ordering::Release);
    }

    fn publish_folded_with_pre_lease(
        &self,
        mut folded: CommitOverlay,
        mut pre_lease: ChunkByteLease,
        tracker: &Arc<std::sync::atomic::AtomicUsize>,
        budget: usize,
    ) -> bool {
        let actual = folded.approx_bytes;
        if actual > budget {
            // Permanently oversized even against an empty budget; drop `pre_lease` and mark skipped.
            self.mark_skipped();
            return false;
        }
        if actual <= pre_lease.bytes {
            let excess = pre_lease.bytes - actual;
            if excess > 0 {
                tracker.fetch_sub(excess, std::sync::atomic::Ordering::Relaxed);
                pre_lease.bytes = actual;
            }
        } else {
            let extra = actual - pre_lease.bytes;
            if !try_reserve_chunk_budget(tracker, extra, budget) {
                return false;
            }
            pre_lease.bytes = actual;
        }
        folded.chunk_lease = Some(Arc::new(pre_lease));
        let arc = Arc::new(folded);
        if self.ready.set(arc).is_ok() {
            self.state
                .store(CHUNK_READY, std::sync::atomic::Ordering::Release);
            true
        } else {
            // Lost race (already ready); dropping `arc` releases the `ChunkByteLease`.
            false
        }
    }
}

/// RAII guard guaranteeing any `ChunkSlot` claimed as `CHUNK_QUEUED` resets to `CHUNK_IDLE`
/// unless explicitly marked published (handling budget skip, queue full, cancellation, or panic).
struct ChunkJobGuard {
    slot: Arc<ChunkSlot>,
    published: bool,
}

impl Drop for ChunkJobGuard {
    fn drop(&mut self) {
        if !self.published {
            self.slot.reset_to_idle();
        }
    }
}

/// Contiguous half-open interval `[start, end)` within `Published::overlays[..tip]` backed by
/// an immutable [`ChunkSlot`].
#[derive(Clone, Debug)]
pub struct ChunkSpan {
    pub start: usize,
    pub end: usize,
    pub slot: Arc<ChunkSlot>,
}

/// Zero-allocation exact non-overlapping cover of `overlays[0..overlay_end]` using ready
/// immutable folded chunks and raw overlays for incomplete or unready intervals.
#[derive(Clone)]
pub struct ReadLayers<'a> {
    overlays: &'a [Arc<CommitOverlay>],
    chunks: &'a [ChunkSpan],
    pos: usize,
    end: usize,
    chunk_front: usize,
    chunk_back: usize,
}

impl<'a> ReadLayers<'a> {
    #[inline]
    pub fn new(
        overlays: &'a [Arc<CommitOverlay>],
        chunks: &'a [ChunkSpan],
        range: std::ops::Range<usize>,
    ) -> Self {
        debug_assert!(range.start <= range.end && range.end <= overlays.len());
        let mut chunk_back = chunks.len();
        while chunk_back > 0 && chunks[chunk_back - 1].end > range.end {
            chunk_back -= 1;
        }
        Self {
            overlays,
            chunks,
            pos: range.start,
            end: range.end,
            chunk_front: 0,
            chunk_back,
        }
    }

    #[inline]
    pub fn from_slice(overlays: &'a [Arc<CommitOverlay>]) -> Self {
        Self {
            overlays,
            chunks: &[],
            pos: 0,
            end: overlays.len(),
            chunk_front: 0,
            chunk_back: 0,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pos >= self.end
    }
}

impl<'a> Iterator for ReadLayers<'a> {
    type Item = &'a CommitOverlay;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.end {
            return None;
        }
        while self.chunk_front < self.chunk_back && self.chunks[self.chunk_front].end <= self.pos {
            self.chunk_front += 1;
        }
        if self.chunk_front < self.chunk_back {
            let span = &self.chunks[self.chunk_front];
            if span.start == self.pos && span.end <= self.end {
                self.chunk_front += 1;
                if let Some(folded) = span.slot.ready.get() {
                    self.pos = span.end;
                    return Some(folded.as_ref());
                }
            }
        }
        let ov = self.overlays[self.pos].as_ref();
        self.pos += 1;
        Some(ov)
    }
}

impl<'a> DoubleEndedIterator for ReadLayers<'a> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.pos >= self.end {
            return None;
        }
        while self.chunk_back > self.chunk_front && self.chunks[self.chunk_back - 1].end > self.end
        {
            self.chunk_back -= 1;
        }
        if self.chunk_back > self.chunk_front {
            let span = &self.chunks[self.chunk_back - 1];
            if span.end == self.end && span.start >= self.pos {
                self.chunk_back -= 1;
                if let Some(folded) = span.slot.ready.get() {
                    self.end = span.start;
                    return Some(folded.as_ref());
                }
            }
        }
        self.end -= 1;
        Some(self.overlays[self.end].as_ref())
    }
}

/// Fold a chronological slice of consecutive `CommitOverlay`s (oldest -> newest) into a single
/// semantically equivalent immutable `CommitOverlay` chunk with rebuilt prefix indexes & Bloom.
///
/// Preserves exact owner wipe/delete barriers (even when an account is subsequently recreated),
/// exact materialized `storage_generation` values, independent upper vs co-located anchor maps,
/// exact `account_anchor_locs` winning-row hints, and `state_anchors_l3` tombstones.
pub(crate) fn fold_overlays_to_chunk_owned(overlays: &[Arc<CommitOverlay>]) -> CommitOverlay {
    assert!(!overlays.is_empty(), "cannot fold an empty overlay chunk");
    if overlays.len() == 1 {
        let mut owned = (*overlays[0]).clone();
        owned.chunk_lease = None;
        return owned;
    }
    let first = &overlays[0];
    let last = overlays.last().unwrap();

    let mut state_nodes: HashMap<NibblePath, Option<NodeValue>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut accounts: HashMap<AccountHash, Option<FlatAccountRow>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut wiped_owners: HashMap<AccountHash, u64, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut account_anchor_locs: HashMap<AccountHash, StorageAnchorLoc, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);

    // Group storage maps by owner during folding so wipe/delete barriers clear prior staged
    // storage in O(1) per owner rather than scanning the full map.
    let mut storage_slots_by_owner: HashMap<
        AccountHash,
        HashMap<SlotHash, Option<FlatStorageRow>, FastBuildHasher>,
        FastBuildHasher,
    > = HashMap::with_hasher(FastBuildHasher);
    let mut storage_nodes_by_owner: HashMap<
        AccountHash,
        HashMap<NibblePath, Option<StorageNodeRow>, FastBuildHasher>,
        FastBuildHasher,
    > = HashMap::with_hasher(FastBuildHasher);
    let mut storage_anchors_by_owner: StorageAnchorsByOwner<SubtreeSummary> =
        HashMap::with_hasher(FastBuildHasher);
    let mut storage_coloc_by_owner: StorageAnchorsByOwner<SubtreeSummary> =
        HashMap::with_hasher(FastBuildHasher);

    let mut state_anchors: HashMap<CompactAnchorPrefix, Option<SubtreeSummary>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut state_anchors_colocated: HashMap<
        CompactAnchorPrefix,
        Option<SubtreeSummary>,
        FastBuildHasher,
    > = HashMap::with_hasher(FastBuildHasher);
    let mut l3_map: HashMap<usize, SubtreeSummary, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);

    for ov in overlays {
        // 1. Apply owner wipe/delete barriers FIRST (evicting any older staged storage/anchors).
        for (&owner, &gen_val) in &ov.wiped_owners {
            wiped_owners.insert(owner, gen_val);
            storage_slots_by_owner.remove(&owner);
            storage_nodes_by_owner.remove(&owner);
            storage_anchors_by_owner.remove(&owner);
            storage_coloc_by_owner.remove(&owner);
        }
        for (&acct, &row_opt) in &ov.accounts {
            if row_opt.is_none() {
                // Account deletion is a storage barrier even if a later layer in this chunk
                // recreates the account.
                let gen_val = ov.wiped_owners.get(&acct).copied().unwrap_or(0);
                wiped_owners.insert(acct, gen_val);
                storage_slots_by_owner.remove(&acct);
                storage_nodes_by_owner.remove(&acct);
                storage_anchors_by_owner.remove(&acct);
                storage_coloc_by_owner.remove(&acct);
            }
        }

        // 2. Apply account rows and winning-row `StorageAnchorLoc` hints.
        for (&acct, &row_opt) in &ov.accounts {
            accounts.insert(acct, row_opt);
            match row_opt {
                None => {
                    account_anchor_locs.remove(&acct);
                }
                Some(_) => {
                    if let Some(&loc) = ov.account_anchor_locs.get(&acct) {
                        account_anchor_locs.insert(acct, loc);
                    } else {
                        account_anchor_locs.remove(&acct);
                    }
                }
            }
        }

        // 3. Apply post-barrier storage slots, storage nodes, and both storage-anchor namespaces.
        for (&(acct, slot), &row_opt) in &ov.storage_slots {
            storage_slots_by_owner
                .entry(acct)
                .or_insert_with(|| HashMap::with_hasher(FastBuildHasher))
                .insert(slot, row_opt);
        }
        for (&(acct, path), val_opt) in &ov.storage_nodes {
            storage_nodes_by_owner
                .entry(acct)
                .or_insert_with(|| HashMap::with_hasher(FastBuildHasher))
                .insert(path, val_opt.clone());
        }
        for (&(acct, prefix), val_opt) in &ov.storage_anchors {
            storage_anchors_by_owner
                .entry(acct)
                .or_insert_with(|| HashMap::with_hasher(FastBuildHasher))
                .insert(prefix, val_opt.clone());
        }
        for (&(acct, prefix), val_opt) in &ov.storage_anchors_colocated {
            storage_coloc_by_owner
                .entry(acct)
                .or_insert_with(|| HashMap::with_hasher(FastBuildHasher))
                .insert(prefix, val_opt.clone());
        }

        // 4. Apply state nodes, state anchors (upper & co-located separately), and L3 deltas.
        for (&path, val_opt) in &ov.state_nodes {
            state_nodes.insert(path, val_opt.clone());
        }
        for (&prefix, val_opt) in &ov.state_anchors {
            state_anchors.insert(prefix, val_opt.clone());
        }
        for (&prefix, val_opt) in &ov.state_anchors_colocated {
            state_anchors_colocated.insert(prefix, val_opt.clone());
        }
        if !ov.state_anchors_l3.is_empty() {
            for (b, summary) in &ov.state_anchors_l3 {
                l3_map.insert(*b, summary.clone());
            }
        } else {
            for (&prefix, val_opt) in &ov.state_anchors {
                if prefix.len() == crate::merkle_v2::DEFAULT_STATE_ANCHOR_DEPTH {
                    l3_map.insert(
                        prefix.bucket_index(),
                        val_opt.clone().unwrap_or(SubtreeSummary::Empty),
                    );
                }
            }
        }
    }

    let total_slots: usize = storage_slots_by_owner.values().map(HashMap::len).sum();
    let mut storage_slots = HashMap::with_capacity_and_hasher(total_slots, FastBuildHasher);
    for (acct, slots) in storage_slots_by_owner {
        for (slot, row_opt) in slots {
            storage_slots.insert((acct, slot), row_opt);
        }
    }

    let total_snodes: usize = storage_nodes_by_owner.values().map(HashMap::len).sum();
    let mut storage_nodes = HashMap::with_capacity_and_hasher(total_snodes, FastBuildHasher);
    for (acct, nodes) in storage_nodes_by_owner {
        for (path, val_opt) in nodes {
            storage_nodes.insert((acct, path), val_opt);
        }
    }

    let total_sanc: usize = storage_anchors_by_owner.values().map(HashMap::len).sum();
    let mut storage_anchors = HashMap::with_capacity_and_hasher(total_sanc, FastBuildHasher);
    for (acct, anc) in storage_anchors_by_owner {
        for (prefix, val_opt) in anc {
            storage_anchors.insert((acct, prefix), val_opt);
        }
    }

    let total_scoloc: usize = storage_coloc_by_owner.values().map(HashMap::len).sum();
    let mut storage_anchors_colocated =
        HashMap::with_capacity_and_hasher(total_scoloc, FastBuildHasher);
    for (acct, anc) in storage_coloc_by_owner {
        for (prefix, val_opt) in anc {
            storage_anchors_colocated.insert((acct, prefix), val_opt);
        }
    }

    let mut state_anchors_l3: Vec<(usize, SubtreeSummary)> = l3_map.into_iter().collect();
    state_anchors_l3.sort_unstable_by_key(|(b, _)| *b);

    let mut folded = CommitOverlay {
        block: last.block,
        parent: first.parent,
        state_nodes,
        accounts,
        wiped_owners,
        storage_nodes,
        storage_slots,
        state_anchors,
        state_anchors_colocated,
        storage_anchors,
        storage_anchors_colocated,
        account_anchor_locs,
        accounts_sorted: Vec::new(),
        accounts_prefix_u64: Vec::new(),
        accounts_d2_offsets: None,
        storage_by_account: HashMap::with_hasher(FastBuildHasher),
        state_anchors_l3,
        state_level1: last.state_level1.clone(),
        bloom: Box::default(),
        approx_bytes: 0,
        chunk_lease: None,
    };
    folded.build_range_indexes();
    folded.approx_bytes = folded.estimate_bytes();
    folded
}

/// Low-memory direct flat-map merge of a new folded delta run `delta` onto an existing durable
/// accumulator `prev` without constructing temporary per-owner nested `HashMap`s.
/// Semantically identical to `fold_overlays_to_chunk_owned(&[prev, delta])`.
pub(crate) fn merge_durable_overlays_low_ram(
    prev: &CommitOverlay,
    delta: &CommitOverlay,
) -> CommitOverlay {
    let mut state_nodes = prev.state_nodes.clone();
    let mut accounts = prev.accounts.clone();
    let mut wiped_owners = prev.wiped_owners.clone();
    let mut account_anchor_locs = prev.account_anchor_locs.clone();
    let mut storage_slots = prev.storage_slots.clone();
    let mut storage_nodes = prev.storage_nodes.clone();
    let mut state_anchors = prev.state_anchors.clone();
    let mut state_anchors_colocated = prev.state_anchors_colocated.clone();
    let mut storage_anchors = prev.storage_anchors.clone();
    let mut storage_anchors_colocated = prev.storage_anchors_colocated.clone();

    // 1. Collect owner wipe/delete barriers from `delta` and evict older staged storage/anchors.
    let mut barriers: std::collections::HashSet<AccountHash, FastBuildHasher> =
        std::collections::HashSet::with_hasher(FastBuildHasher);
    for (&owner, &gen_val) in &delta.wiped_owners {
        wiped_owners.insert(owner, gen_val);
        barriers.insert(owner);
    }
    for (&acct, &row_opt) in &delta.accounts {
        if row_opt.is_none() {
            let gen_val = delta.wiped_owners.get(&acct).copied().unwrap_or(0);
            wiped_owners.insert(acct, gen_val);
            barriers.insert(acct);
        }
    }
    if !barriers.is_empty() {
        storage_slots.retain(|(acct, _), _| !barriers.contains(acct));
        storage_nodes.retain(|(acct, _), _| !barriers.contains(acct));
        storage_anchors.retain(|(acct, _), _| !barriers.contains(acct));
        storage_anchors_colocated.retain(|(acct, _), _| !barriers.contains(acct));
    }

    // 2. Apply account rows and winning-row `StorageAnchorLoc` hints.
    for (&acct, &row_opt) in &delta.accounts {
        accounts.insert(acct, row_opt);
        match row_opt {
            None => {
                account_anchor_locs.remove(&acct);
            }
            Some(_) => {
                if let Some(&loc) = delta.account_anchor_locs.get(&acct) {
                    account_anchor_locs.insert(acct, loc);
                } else {
                    account_anchor_locs.remove(&acct);
                }
            }
        }
    }

    // 3. Apply post-barrier storage slots, storage nodes, and storage anchors.
    for (&k, &v) in &delta.storage_slots {
        storage_slots.insert(k, v);
    }
    for (&k, v) in &delta.storage_nodes {
        storage_nodes.insert(k, v.clone());
    }
    for (&k, v) in &delta.storage_anchors {
        storage_anchors.insert(k, v.clone());
    }
    for (&k, v) in &delta.storage_anchors_colocated {
        storage_anchors_colocated.insert(k, v.clone());
    }

    // 4. Apply state nodes, state anchors, and L3 summaries.
    for (&k, v) in &delta.state_nodes {
        state_nodes.insert(k, v.clone());
    }
    for (&k, v) in &delta.state_anchors {
        state_anchors.insert(k, v.clone());
    }
    for (&k, v) in &delta.state_anchors_colocated {
        state_anchors_colocated.insert(k, v.clone());
    }

    let mut l3_map: HashMap<usize, SubtreeSummary, FastBuildHasher> =
        HashMap::with_capacity_and_hasher(
            prev.state_anchors_l3.len() + delta.state_anchors_l3.len(),
            FastBuildHasher,
        );
    for ov in [prev, delta] {
        if !ov.state_anchors_l3.is_empty() {
            for (b, summary) in &ov.state_anchors_l3 {
                l3_map.insert(*b, summary.clone());
            }
        } else {
            for (&prefix, val_opt) in &ov.state_anchors {
                if prefix.len() == crate::merkle_v2::DEFAULT_STATE_ANCHOR_DEPTH {
                    l3_map.insert(
                        prefix.bucket_index(),
                        val_opt.clone().unwrap_or(SubtreeSummary::Empty),
                    );
                }
            }
        }
    }
    let mut state_anchors_l3: Vec<(usize, SubtreeSummary)> = l3_map.into_iter().collect();
    state_anchors_l3.sort_unstable_by_key(|(b, _)| *b);

    let mut merged = CommitOverlay {
        block: delta.block,
        parent: prev.parent,
        state_nodes,
        accounts,
        wiped_owners,
        storage_nodes,
        storage_slots,
        state_anchors,
        state_anchors_colocated,
        storage_anchors,
        storage_anchors_colocated,
        account_anchor_locs,
        accounts_sorted: Vec::new(),
        accounts_prefix_u64: Vec::new(),
        accounts_d2_offsets: None,
        storage_by_account: HashMap::with_hasher(FastBuildHasher),
        state_anchors_l3,
        state_level1: delta.state_level1.clone(),
        bloom: Box::default(),
        approx_bytes: 0,
        chunk_lease: None,
    };
    merged.build_range_indexes();
    merged.approx_bytes = merged.estimate_bytes();
    merged
}

struct ChunkFoldJob {
    guard: ChunkJobGuard,
    sources: Vec<Arc<CommitOverlay>>,
}

struct ChunkFolderWorker {
    tx: Option<std::sync::mpsc::SyncSender<ChunkFoldJob>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl ChunkFolderWorker {
    fn spawn(
        live_chunk_bytes: Arc<std::sync::atomic::AtomicUsize>,
        chunk_budget_bytes: usize,
    ) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<ChunkFoldJob>(READ_CHUNK_QUEUE_CAP);
        let handle = std::thread::Builder::new()
            .name("ethrexdb-chunk-fold".to_string())
            .spawn(move || {
                while let Ok(mut job) = rx.recv() {
                    // Skip chunks that have already been discarded by rollback/rebase or exceed
                    // the live RAM budget; `ChunkJobGuard::drop` resets `CHUNK_QUEUED -> CHUNK_IDLE`
                    // so still-live spans automatically retry after checkpoint reclamation.
                    if Arc::strong_count(&job.guard.slot) <= 1 {
                        continue;
                    }
                    // Compute a strict upper bound for the folded overlay (including rebuilt
                    // range indexes for Format v1 sources that omit them) plus intermediate fold
                    // working scratch BEFORE allocating, so temporary headroom pressure skips
                    // cheaply and permanently oversized spans transition to `CHUNK_SKIPPED`.
                    let mut sum_approx: usize = 0;
                    let mut rebuilt_index_overhead: usize =
                        std::mem::size_of::<CommitOverlay>() + std::mem::size_of::<[u32; 257]>();
                    for ov in &job.sources {
                        sum_approx = sum_approx.saturating_add(ov.approx_bytes);
                        if ov.accounts_sorted.is_empty() && !ov.accounts.is_empty() {
                            rebuilt_index_overhead = rebuilt_index_overhead
                                .saturating_add(ov.accounts.len().saturating_mul(168));
                        }
                        if ov.storage_by_account.is_empty() && !ov.storage_slots.is_empty() {
                            rebuilt_index_overhead = rebuilt_index_overhead
                                .saturating_add(ov.storage_slots.len().saturating_mul(224));
                        }
                    }
                    let folded_upper = sum_approx.saturating_add(rebuilt_index_overhead);
                    if folded_upper > chunk_budget_bytes {
                        job.guard.slot.mark_skipped();
                        job.guard.published = true;
                        continue;
                    }
                    // Reserve the full `folded_upper` (guaranteed >= `folded.approx_bytes`) so
                    // `publish_folded_with_pre_lease` never needs a post-fold extra charge and
                    // immediately refunds any deduplication savings on publish.
                    if !try_reserve_chunk_budget(
                        &live_chunk_bytes,
                        folded_upper,
                        chunk_budget_bytes,
                    ) {
                        continue;
                    }
                    let pre_lease = ChunkByteLease {
                        tracker: Arc::clone(&live_chunk_bytes),
                        bytes: folded_upper,
                    };
                    let folded = fold_overlays_to_chunk_owned(&job.sources);
                    let published = Arc::strong_count(&job.guard.slot) > 1
                        && job.guard.slot.publish_folded_with_pre_lease(
                            folded,
                            pre_lease,
                            &live_chunk_bytes,
                            chunk_budget_bytes,
                        );
                    // A slot marked skipped is settled too, so the guard must not reset it to idle.
                    if published
                        || job
                            .guard
                            .slot
                            .state
                            .load(std::sync::atomic::Ordering::Acquire)
                            == CHUNK_SKIPPED
                    {
                        job.guard.published = true;
                    }
                }
            })
            .ok();
        let tx = if handle.is_some() { Some(tx) } else { None };
        Self { tx, handle }
    }
}

impl Drop for ChunkFolderWorker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Payload handed to the dedicated `ethrexdb-reclaim` thread after durable checkpoint publication.
/// Never carries `Published` or `DiskVersion` pins so allocator reclamation & file truncation
/// remain completely unaffected.
pub(crate) struct ReclaimBatch {
    pub overlays: Vec<Arc<CommitOverlay>>,
    pub page_batches: Vec<Vec<(crate::page::PageId, crate::page::AlignedPage)>>,
    pub est_bytes: usize,
}

struct ReclaimWorker {
    tx: Option<std::sync::mpsc::SyncSender<ReclaimBatch>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl ReclaimWorker {
    fn spawn(pending_bytes: Arc<std::sync::atomic::AtomicUsize>) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<ReclaimBatch>(RECLAIM_QUEUE_CAP);
        let handle = std::thread::Builder::new()
            .name("ethrexdb-reclaim".to_string())
            .spawn(move || {
                while let Ok(batch) = rx.recv() {
                    let ReclaimBatch {
                        overlays,
                        page_batches,
                        est_bytes,
                    } = batch;
                    // Drop large page batches first (zero reader contention).
                    drop(page_batches);

                    // Deduplicate overlay Arcs (raw overlays that also appeared in `sealed_cover`)
                    // and reclaim uniquely owned overlays immediately on this background thread.
                    let mut seen: HashSet<usize, FastBuildHasher> =
                        HashSet::with_capacity_and_hasher(overlays.len(), FastBuildHasher);
                    let mut deferred: Vec<Arc<CommitOverlay>> = Vec::new();
                    for ov in overlays {
                        let ptr = Arc::as_ptr(&ov) as usize;
                        if !seen.insert(ptr) {
                            drop(ov);
                            continue;
                        }
                        match Arc::try_unwrap(ov) {
                            Ok(owned) => drop(owned),
                            Err(shared) => deferred.push(shared),
                        }
                    }
                    // Brief bounded retry for overlays transiently pinned by an in-flight
                    // `ReadSnapshot` or `L3Overrides` so heavy map drops stay off reader threads.
                    for _ in 0..4 {
                        if deferred.is_empty() {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(2));
                        let mut still_shared = Vec::new();
                        for ov in deferred {
                            match Arc::try_unwrap(ov) {
                                Ok(owned) => drop(owned),
                                Err(shared) => still_shared.push(shared),
                            }
                        }
                        deferred = still_shared;
                    }
                    drop(deferred);
                    if est_bytes > 0 {
                        pending_bytes.fetch_sub(est_bytes, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            })
            .ok();
        let tx = if handle.is_some() { Some(tx) } else { None };
        Self { tx, handle }
    }
}

impl Drop for ReclaimWorker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Apply a single overlay's depth-3 state anchor entries into `positions` using the encoding
/// `position = (layer_idx + 1) * L3_BUCKET_COUNT + offset` (`0` = absent).
#[inline]
pub(crate) fn apply_layer_l3_positions(
    positions: &mut [usize; L3_BUCKET_COUNT],
    layer: &CommitOverlay,
    layer_idx: usize,
) {
    let base = (layer_idx + 1) * L3_BUCKET_COUNT;
    if layer.state_anchors_l3.is_empty() {
        for prefix in layer.state_anchors.keys() {
            if prefix.len() == crate::merkle_v2::DEFAULT_STATE_ANCHOR_DEPTH {
                positions[prefix.bucket_index()] = base;
            }
        }
    } else {
        assert!(layer.state_anchors_l3.len() <= L3_BUCKET_COUNT);
        for (offset, &(bucket, _)) in layer.state_anchors_l3.iter().enumerate() {
            positions[bucket] = base + offset;
        }
    }
}

/// Build the full depth-3 state anchor position index for `overlays[..]` (`None` when empty).
pub(crate) fn build_l3_positions_from_overlays(
    overlays: &[Arc<CommitOverlay>],
) -> Option<Arc<[usize; L3_BUCKET_COUNT]>> {
    if overlays.is_empty() {
        return None;
    }
    let mut positions = Box::new([0usize; L3_BUCKET_COUNT]);
    for (idx, layer) in overlays.iter().enumerate() {
        apply_layer_l3_positions(&mut positions, layer, idx);
    }
    Some(Arc::from(positions))
}

/// Complete lock-free published descriptor read by `begin_read` via `ArcSwap`.
#[derive(Clone, Debug)]
pub struct Published {
    pub disk: Arc<DiskVersion>,
    pub overlays: Arc<[Arc<CommitOverlay>]>,
    /// Number of active overlays (`overlays[..tip]`); `0` means active head == `disk`.
    pub tip: usize,
    /// Number of leading overlays (`overlays[..durable_prefix_len]`) that are already durable on
    /// disk as CRC32C-verified folded delta-run segments (always `<= rollback_floor <= tip`).
    pub durable_prefix_len: usize,
    /// Cached sum of `approx_bytes` across `overlays[..durable_prefix_len]`.
    pub durable_prefix_bytes: usize,
    /// Sealed prefix length (`overlays[..rollback_floor]` cannot be rolled back).
    pub rollback_floor: usize,
    /// Cached sum of `approx_bytes` across `overlays[..tip]`.
    pub active_bytes: usize,
    /// Incrementally maintained depth-3 state anchor positions for `overlays[..tip]`,
    /// eliminating `O(tip * dirty_l3)` scans on canonical tip sessions.
    pub l3_positions: Option<Arc<[usize; L3_BUCKET_COUNT]>>,
    /// Disjoint, sorted `READ_CHUNK_SIZE`-block immutable folded read chunk spans inside
    /// `overlays[..tip]`. Authoritative history always remains in `overlays[..tip]`.
    pub chunks: Arc<[ChunkSpan]>,
    /// L1-resident cumulative Bloom filter covering `overlays[..tip]` (~1.5 ns negative check!).
    pub bloom: Option<Arc<OverlayBloom>>,
    /// Wide cumulative flat-state Bloom covering `overlays[..wide_flat_bloom_len]` (`160 KiB` per
    /// retained publication) preventing saturation across 16–255 overlays.
    pub wide_flat_bloom: Option<Arc<WideFlatOverlayBloom>>,
    /// Overlay prefix covered by `wide_flat_bloom`, or `0` without one. Canonical publications
    /// cover `tip`. Private branches share the Bloom of their canonical prefix, so readers must
    /// resolve `overlays[wide_flat_bloom_len..tip]` before trusting a negative.
    pub wide_flat_bloom_len: usize,
    /// O(1) cumulative overlay tip index covering `overlays[..tip_index_base_len]` (rebuilt
    /// incrementally outside `pub_lock` every [`TIP_INDEX_STRIDE`] blocks and on checkpoint rebase).
    pub tip_index: Option<Arc<OverlayTipIndex>>,
    /// Exact prefix length covered by `tip_index` (`<= tip.min(TIP_INDEX_MAX_OVERLAYS)`).
    pub tip_index_base_len: usize,
    /// Cumulative `OverlayBloom` covering ONLY the small unindexed tail `overlays[tip_index_base_len..tip]`
    /// (`<= 7` overlays in steady state, `< 1%` FPR).
    pub tip_tail_bloom: Option<Arc<OverlayBloom>>,
    /// Optional Milestone 57 1-hop `.lidx` leaf directory + MVCC-consistent retired-leaf bitmap.
    pub lidx: Option<Arc<PublishedLeafDir>>,
    /// Monotonic physical incarnation ID of `disk` (`0` at open/create; inherited from the newest
    /// checkpointed overlay on `rebase_after_checkpoint`).
    pub disk_incarnation: u64,
    /// Monotonic physical incarnation IDs parallel to `overlays` (assigned per `append_overlay`).
    pub overlay_incarnations: Arc<[u64]>,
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

    /// Latest durable block identity: the newest durable delta-run super-chunk if any are active,
    /// otherwise the base `DiskVersion`'s durable block.
    #[inline]
    pub fn durable_block(&self) -> BlockId {
        if self.durable_prefix_len == 0 {
            self.disk.block
        } else {
            self.overlays[self.durable_prefix_len - 1].block
        }
    }

    /// Bytes occupied by un-durable overlays (`overlays[durable_prefix_len..tip]`).
    #[inline]
    pub fn unsealed_overlay_bytes(&self) -> usize {
        self.active_bytes.saturating_sub(self.durable_prefix_bytes)
    }

    /// Monotonic physical incarnation ID at `overlay_end` (`0` = durable disk base, `k > 0` =
    /// `overlays[k - 1]`). Distinct across rollback+replay even when the replayed block has an
    /// identical `BlockId` (number, hash, state_root) but different storage generations, while
    /// remaining invariant across background checkpoint rebasing and compaction.
    #[inline]
    pub fn incarnation_at(&self, overlay_end: usize) -> u64 {
        if overlay_end == 0 {
            self.disk_incarnation
        } else {
            self.overlay_incarnations[overlay_end - 1]
        }
    }

    #[inline]
    pub fn head_incarnation(&self) -> u64 {
        self.incarnation_at(self.tip)
    }

    #[inline]
    pub fn active_overlays(&self) -> &[Arc<CommitOverlay>] {
        &self.overlays[..self.tip]
    }

    #[inline]
    pub fn active_overlay_bytes(&self) -> usize {
        debug_assert_eq!(
            self.active_bytes,
            sum_overlay_bytes(self.active_overlays().iter().map(|o| o.approx_bytes))
        );
        self.active_bytes
    }

    /// Build an exact non-overlapping cover of `overlays[..count]` using ready immutable folded
    /// chunks wherever available and raw overlays elsewhere, returning
    /// `(layers, folded_chunk_count, raw_overlay_count)`.
    pub(crate) fn cover_prefix(&self, count: usize) -> (Vec<Arc<CommitOverlay>>, usize, usize) {
        debug_assert!(count <= self.tip);
        let mut out = Vec::with_capacity(count.min(64));
        let mut folded_cnt = 0usize;
        let mut raw_cnt = 0usize;
        let mut pos = 0usize;
        let mut cidx = 0usize;
        while pos < count {
            while cidx < self.chunks.len() && self.chunks[cidx].end <= pos {
                cidx += 1;
            }
            if cidx < self.chunks.len() {
                let span = &self.chunks[cidx];
                if span.start == pos && span.end <= count {
                    cidx += 1;
                    if let Some(folded) = span.slot.ready.get() {
                        out.push(Arc::clone(folded));
                        folded_cnt += 1;
                        pos = span.end;
                        continue;
                    }
                }
            }
            out.push(Arc::clone(&self.overlays[pos]));
            raw_cnt += 1;
            pos += 1;
        }
        (out, folded_cnt, raw_cnt)
    }

    /// [`Self::unsealed_overlay_bytes`] once an overlay of `added` bytes joins: what commit
    /// admission checks against the budget. The durable prefix has a limit of its own.
    #[inline]
    pub(crate) fn projected_overlay_bytes(&self, added: usize) -> usize {
        self.unsealed_overlay_bytes().saturating_add(added)
    }
}

/// Sum of byte sizes. Saturates, so [`exceeds_budget`] can tell a sum that does not fit from a
/// small one.
#[inline]
pub(crate) fn sum_overlay_bytes(sizes: impl Iterator<Item = usize>) -> usize {
    sizes.fold(0, usize::saturating_add)
}

/// Whether overlays of `projected` bytes together are too many for `budget`, where `0` means
/// unlimited. A saturated sum exceeds every budget, `usize::MAX` included.
#[inline]
pub(crate) fn exceeds_budget(projected: usize, budget: usize) -> bool {
    budget > 0 && (projected > budget || projected == usize::MAX)
}

/// Sealed prefix length once the ring grows to `new_tip`: overlays beyond `max_window` are
/// sealed for checkpointing.
#[inline]
fn floor_after_append(floor: usize, new_tip: usize, max_window: usize) -> usize {
    floor.min(new_tip).max(new_tip.saturating_sub(max_window))
}

/// `(tip, rollback_floor)` once the oldest `sealed` overlays are durable and leave the ring.
#[inline]
fn window_after_checkpoint(tip: usize, floor: usize, sealed: usize) -> (usize, usize) {
    (tip.saturating_sub(sealed), floor.saturating_sub(sealed))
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

/// Sealed checkpoint input: durable base version, exact raw overlays (whose length is the exact
/// block count to rebase), and a semantically equivalent non-overlapping folded/raw cover.
pub(crate) struct SealedPrefix {
    pub base_disk: Arc<DiskVersion>,
    pub durable_prefix_len: usize,
    pub raw_overlays: Vec<Arc<CommitOverlay>>,
    pub read_layers: Vec<Arc<CommitOverlay>>,
    pub cover_folded: usize,
    pub cover_raw: usize,
}

/// Lock-free MVCC publication & `O(1)` rollback ring (ARCHITECTURE.md §5).
///
/// All mutators are crate-private and MUST be called under `Database`'s `pub_lock` so concurrent
/// `rollback` and `rebase_after_checkpoint` are strictly serialized.
pub struct ReorgRing {
    published: ArcSwap<Published>,
    max_window: usize,
    overlay_budget_bytes: usize,
    chunk_budget_bytes: usize,
    checkpoint_batch_blocks: usize,
    checkpoint_max_dirty_bytes: usize,
    checkpoint_max_interval_ns: u64,
    created_at: std::time::Instant,
    /// Elapsed nanoseconds since `created_at` (`+ 1`, `0` = none) when the oldest unsealed block
    /// beyond `max_window` first became eligible for sealing. Accessed only under `pub_lock`.
    batch_started_ns: std::sync::atomic::AtomicU64,
    next_incarnation: std::sync::atomic::AtomicU64,
    live_chunk_bytes: Arc<std::sync::atomic::AtomicUsize>,
    chunk_worker: std::sync::OnceLock<ChunkFolderWorker>,
    reclaim_pending_bytes: Arc<std::sync::atomic::AtomicUsize>,
    reclaim_worker: std::sync::OnceLock<ReclaimWorker>,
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
            durable_prefix_len: 0,
            durable_prefix_bytes: 0,
            rollback_floor: 0,
            active_bytes: 0,
            l3_positions: None,
            chunks: Arc::from([]),
            bloom: None,
            wide_flat_bloom: None,
            wide_flat_bloom_len: 0,
            tip_index: None,
            tip_index_base_len: 0,
            tip_tail_bloom: None,
            lidx: None,
            disk_incarnation: 0,
            overlay_incarnations: Arc::from([]),
        };
        let chunk_budget_bytes = (overlay_budget_bytes / 2).max(READ_CHUNK_BUDGET_BYTES);
        Self {
            published: ArcSwap::from_pointee(initial),
            max_window,
            overlay_budget_bytes,
            chunk_budget_bytes,
            checkpoint_batch_blocks: 1,
            checkpoint_max_dirty_bytes: 0,
            checkpoint_max_interval_ns: 0,
            created_at: std::time::Instant::now(),
            batch_started_ns: std::sync::atomic::AtomicU64::new(0),
            next_incarnation: std::sync::atomic::AtomicU64::new(1),
            live_chunk_bytes: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            chunk_worker: std::sync::OnceLock::new(),
            reclaim_pending_bytes: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            reclaim_worker: std::sync::OnceLock::new(),
        }
    }

    #[inline]
    pub(crate) fn live_chunk_bytes(&self) -> usize {
        self.live_chunk_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn reclaim_pending_bytes(&self) -> usize {
        self.reclaim_pending_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Hand heavy post-checkpoint payloads (`sealed_overlays`, `sealed_cover`, page batches) to
    /// the bounded `ethrexdb-reclaim` thread so neither checkpoint completion nor concurrent
    /// readers pay synchronous `HashMap` deallocation stalls. Falls back to inline drop only if
    /// the reclaim byte cap or queue is full.
    pub(crate) fn defer_reclaim(&self, batch: ReclaimBatch) {
        if batch.overlays.is_empty() && batch.page_batches.is_empty() {
            return;
        }
        let est = batch.est_bytes;
        if est > 0
            && !try_reserve_chunk_budget(
                &self.reclaim_pending_bytes,
                est,
                RECLAIM_MAX_PENDING_BYTES,
            )
        {
            drop(batch);
            return;
        }
        let worker = self
            .reclaim_worker
            .get_or_init(|| ReclaimWorker::spawn(Arc::clone(&self.reclaim_pending_bytes)));
        if let Some(ref tx) = worker.tx {
            match tx.try_send(batch) {
                Ok(()) => return,
                Err(std::sync::mpsc::TrySendError::Full(returned))
                | Err(std::sync::mpsc::TrySendError::Disconnected(returned)) => {
                    if est > 0 {
                        self.reclaim_pending_bytes
                            .fetch_sub(est, std::sync::atomic::Ordering::Relaxed);
                    }
                    drop(returned);
                    return;
                }
            }
        }
        if est > 0 {
            self.reclaim_pending_bytes
                .fetch_sub(est, std::sync::atomic::Ordering::Relaxed);
        }
        drop(batch);
    }

    #[inline]
    fn submit_chunk_job(&self, slot: Arc<ChunkSlot>, sources: Vec<Arc<CommitOverlay>>) {
        if self
            .live_chunk_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
            >= self.chunk_budget_bytes
        {
            return;
        }
        if !slot.try_claim_queued() {
            return;
        }
        let guard = ChunkJobGuard {
            slot,
            published: false,
        };
        let worker = self.chunk_worker.get_or_init(|| {
            ChunkFolderWorker::spawn(Arc::clone(&self.live_chunk_bytes), self.chunk_budget_bytes)
        });
        if let Some(ref tx) = worker.tx {
            // Non-blocking: if saturated, dropping `ChunkJobGuard` resets `CHUNK_QUEUED -> CHUNK_IDLE`
            // so the span automatically retries once queue/budget space opens up.
            let _ = tx.try_send(ChunkFoldJob { guard, sources });
        }
    }

    /// Re-submit surviving `CHUNK_IDLE` spans whose incarnation slices still match `published`
    /// once live chunk RAM is below budget.
    fn retry_idle_chunks(&self, published: &Published, max_submit: usize) {
        if max_submit == 0
            || self
                .live_chunk_bytes
                .load(std::sync::atomic::Ordering::Relaxed)
                >= self.chunk_budget_bytes
        {
            return;
        }
        let mut submitted = 0usize;
        for span in published.chunks.iter() {
            if submitted >= max_submit {
                break;
            }
            if !span.slot.is_idle() || span.end > published.tip {
                continue;
            }
            if published.overlay_incarnations[span.start..span.end] != *span.slot.incarnations {
                continue;
            }
            let sources = published.overlays[span.start..span.end].to_vec();
            self.submit_chunk_job(Arc::clone(&span.slot), sources);
            submitted += 1;
        }
    }

    /// Configure explicit CoW checkpoint batching/pacing triggers (`batch_blocks == 1` with no
    /// byte/time overrides preserves exact L1 single-block sealing with zero extra overhead).
    pub(crate) fn with_checkpoint_pacing(
        mut self,
        batch_blocks: usize,
        max_dirty_bytes: Option<usize>,
        max_interval_ms: Option<u64>,
    ) -> Self {
        self.checkpoint_batch_blocks = batch_blocks.max(1);
        self.checkpoint_max_dirty_bytes = max_dirty_bytes.unwrap_or(0);
        self.checkpoint_max_interval_ns = max_interval_ms
            .map(|ms| ms.saturating_mul(1_000_000))
            .unwrap_or(0);
        self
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
        if cur.rollback_floor <= cur.durable_prefix_len || cur.durable_block().hash == target_hash {
            return None;
        }
        let rel_pos = cur.overlays[cur.durable_prefix_len..cur.rollback_floor]
            .iter()
            .position(|o| o.block.hash == target_hash)?;
        let count = cur.durable_prefix_len + rel_pos + 1;
        let raw_overlays: Vec<Arc<CommitOverlay>> = cur.overlays[..count].to_vec();
        let (read_layers, cover_folded, cover_raw) = cur.cover_prefix(count);
        Some(SealedPrefix {
            base_disk: cur.disk.clone(),
            durable_prefix_len: cur.durable_prefix_len,
            raw_overlays,
            read_layers,
            cover_folded,
            cover_raw,
        })
    }

    /// Snapshot the full durable-run prefix (`overlays[..durable_prefix_len]`) for physical CoW
    /// materialization into `ethrexdb.dat` even when no newer speculative blocks are sealed.
    pub(crate) fn snapshot_durable_prefix(&self) -> Option<SealedPrefix> {
        let cur = self.published.load_full();
        if cur.durable_prefix_len == 0 {
            return None;
        }
        let count = cur.durable_prefix_len;
        let raw_overlays: Vec<Arc<CommitOverlay>> = cur.overlays[..count].to_vec();
        let (read_layers, cover_folded, cover_raw) = cur.cover_prefix(count);
        Some(SealedPrefix {
            base_disk: cur.disk.clone(),
            durable_prefix_len: cur.durable_prefix_len,
            raw_overlays,
            read_layers,
            cover_folded,
            cover_raw,
        })
    }

    /// Lock-free snapshot descriptor load.
    #[inline]
    pub fn load(&self) -> Arc<Published> {
        self.published.load_full()
    }

    /// Publish a new overlay on top of the active tip (caller holds `pub_lock`).
    /// Accepts an optional `(expected_head_inc, precomputed_wide)` pair built outside `pub_lock`:
    /// because `head_incarnation()` is globally unique and monotonic, whenever `cur.head_incarnation()
    /// == expected_head_inc`, `cur`'s active overlays are guaranteed to be a suffix of the snapshot
    /// from which `precomputed_wide` was built (even if a concurrent checkpoint rebased older blocks!),
    /// so `precomputed_wide` is a 100% sound O(1) conservative superset with ZERO per-entry hashing
    /// under `pub_lock`!
    /// Returns `(new_head, sealed_block_hash_if_overflowed)`.
    pub(crate) fn append_overlay(
        &self,
        overlay: Arc<CommitOverlay>,
        precomputed_wide: Option<(u64, Arc<WideFlatOverlayBloom>)>,
    ) -> Result<(BlockId, Option<H256>), RingError> {
        let cur = self.published.load_full();
        let projected_bytes = cur.projected_overlay_bytes(overlay.approx_bytes);
        if exceeds_budget(projected_bytes, self.overlay_budget_bytes) {
            return Err(RingError::OverlayBudgetExceeded {
                used: projected_bytes,
                budget: self.overlay_budget_bytes,
            });
        }

        let mut next_bloom = cur.bloom.as_deref().cloned().unwrap_or_default();
        next_bloom.or_assign(&overlay.bloom);
        let next_wide_bloom = match precomputed_wide {
            Some((exp_head_inc, next_wide)) if cur.head_incarnation() == exp_head_inc => next_wide,
            _ => {
                let mut w = cur.wide_flat_bloom.as_deref().cloned().unwrap_or_default();
                w.add_overlay(&overlay);
                Arc::new(w)
            }
        };

        let mut next_l3 = match cur.l3_positions.as_deref() {
            Some(prev) => Box::new(*prev),
            None => Box::new([0usize; L3_BUCKET_COUNT]),
        };
        apply_layer_l3_positions(&mut next_l3, &overlay, cur.tip);

        let new_tip = cur.tip + 1;
        let (next_tip_index, next_tip_base_len, next_tip_tail_bloom) = if cur.tip_index.is_some() {
            let mut tb = cur
                .tip_tail_bloom
                .as_deref()
                .cloned()
                .unwrap_or_default();
            tb.or_assign(&overlay.bloom);
            (
                cur.tip_index.clone(),
                cur.tip_index_base_len,
                Some(Arc::new(tb)),
            )
        } else {
            (None, 0, None)
        };

        let active_bytes = cur
            .active_overlay_bytes()
            .saturating_add(overlay.approx_bytes);
        let mut next_vec = Vec::with_capacity(new_tip);
        next_vec.extend_from_slice(&cur.overlays[..cur.tip]);
        let head = overlay.block;
        next_vec.push(overlay);

        let mut next_incarnations = Vec::with_capacity(new_tip);
        next_incarnations.extend_from_slice(&cur.overlay_incarnations[..cur.tip]);
        let inc = self
            .next_incarnation
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        next_incarnations.push(inc);

        let mut new_floor = cur.rollback_floor.min(new_tip);
        let mut overflow_seal_hash = None;
        if new_tip > self.max_window {
            let need_seal = floor_after_append(new_floor, new_tip, self.max_window);
            if need_seal > new_floor {
                let unsealed_eligible = need_seal - new_floor;
                let mut should_seal = unsealed_eligible >= self.checkpoint_batch_blocks;
                if !should_seal && self.checkpoint_max_dirty_bytes > 0 {
                    let unsealed_eligible_bytes = sum_overlay_bytes(
                        next_vec[new_floor..need_seal]
                            .iter()
                            .map(|o| o.approx_bytes),
                    );
                    should_seal = unsealed_eligible_bytes >= self.checkpoint_max_dirty_bytes;
                }
                if !should_seal && self.overlay_budget_bytes > 0 {
                    // High-water safety valve: flush before hitting `overlay_budget_bytes` so
                    // async backpressure has sealed blocks to drain instead of rejecting commits.
                    should_seal = projected_bytes >= self.overlay_budget_bytes / 2;
                }
                if !should_seal && self.checkpoint_max_interval_ns > 0 {
                    let now_ns = self
                        .created_at
                        .elapsed()
                        .as_nanos()
                        .min((u64::MAX - 1) as u128) as u64
                        + 1;
                    let started = self
                        .batch_started_ns
                        .load(std::sync::atomic::Ordering::Relaxed);
                    if started == 0 {
                        self.batch_started_ns
                            .store(now_ns, std::sync::atomic::Ordering::Relaxed);
                    } else if now_ns.saturating_sub(started) >= self.checkpoint_max_interval_ns {
                        should_seal = true;
                    }
                }
                if should_seal {
                    new_floor = need_seal;
                    self.batch_started_ns
                        .store(0, std::sync::atomic::Ordering::Relaxed);
                }
            }
            if new_floor > cur.durable_prefix_len {
                overflow_seal_hash = Some(next_vec[new_floor - 1].block.hash);
            }
        }

        // Attach a new empty `ChunkSlot` whenever a complete `READ_CHUNK_SIZE` span finishes
        // strictly above `durable_prefix_len`.
        let mut next_chunk_start = cur
            .chunks
            .last()
            .map_or(cur.durable_prefix_len, |c| c.end)
            .max(cur.durable_prefix_len);
        let mut pending_jobs: Vec<(Arc<ChunkSlot>, Vec<Arc<CommitOverlay>>)> = Vec::new();
        let next_chunks: Arc<[ChunkSpan]> =
            if new_tip.saturating_sub(next_chunk_start) >= READ_CHUNK_SIZE {
                let mut spans = cur.chunks.to_vec();
                while new_tip.saturating_sub(next_chunk_start) >= READ_CHUNK_SIZE {
                    let start = next_chunk_start;
                    let end = start + READ_CHUNK_SIZE;
                    let slot = Arc::new(ChunkSlot::new(
                        next_incarnations[start..end].to_vec().into_boxed_slice(),
                    ));
                    spans.push(ChunkSpan {
                        start,
                        end,
                        slot: Arc::clone(&slot),
                    });
                    pending_jobs.push((slot, next_vec[start..end].to_vec()));
                    next_chunk_start = end;
                }
                Arc::from(spans.into_boxed_slice())
            } else {
                cur.chunks.clone()
            };

        let next = Arc::new(Published {
            disk: cur.disk.clone(),
            overlays: Arc::from(next_vec.into_boxed_slice()),
            tip: new_tip,
            durable_prefix_len: cur.durable_prefix_len,
            durable_prefix_bytes: cur.durable_prefix_bytes,
            rollback_floor: new_floor,
            active_bytes,
            l3_positions: Some(Arc::from(next_l3)),
            chunks: next_chunks,
            bloom: Some(Arc::new(next_bloom)),
            wide_flat_bloom: Some(next_wide_bloom),
            wide_flat_bloom_len: new_tip,
            tip_index: next_tip_index,
            tip_index_base_len: next_tip_base_len,
            tip_tail_bloom: next_tip_tail_bloom,
            lidx: cur.lidx.clone(),
            disk_incarnation: cur.disk_incarnation,
            overlay_incarnations: Arc::from(next_incarnations.into_boxed_slice()),
        });
        self.published.store(Arc::clone(&next));

        for (slot, sources) in pending_jobs {
            self.submit_chunk_job(slot, sources);
        }
        // Periodically retry any surviving idle spans once checkpoint reclamation frees budget.
        if new_tip.is_multiple_of(READ_CHUNK_SIZE) {
            self.retry_idle_chunks(&next, 8);
        }
        Ok((head, overflow_seal_hash))
    }

    /// Atomically install a background-built `OverlayTipIndex` covering `overlays[..target_len]`
    /// (caller holds `pub_lock`). Returns the replaced `Arc<Published>` so the caller drops the
    /// old `OverlayTipIndex` OUTSIDE `pub_lock` on the background worker thread!
    pub(crate) fn install_tip_index(
        &self,
        exp_disk_inc: u64,
        target_len: usize,
        target_inc: u64,
        next_tip: Arc<OverlayTipIndex>,
    ) -> Option<Arc<Published>> {
        let cur = self.published.load_full();
        if cur.disk_incarnation != exp_disk_inc
            || target_len == 0
            || target_len > cur.tip
            || target_len > TIP_INDEX_MAX_OVERLAYS
            || target_len <= cur.tip_index_base_len
            || cur.incarnation_at(target_len) != target_inc
        {
            return None;
        }
        let tail_bloom = OverlayBloom::from_overlays(&cur.overlays[target_len..cur.tip]);
        let next = Published {
            disk: cur.disk.clone(),
            overlays: cur.overlays.clone(),
            tip: cur.tip,
            durable_prefix_len: cur.durable_prefix_len,
            durable_prefix_bytes: cur.durable_prefix_bytes,
            rollback_floor: cur.rollback_floor,
            active_bytes: cur.active_bytes,
            l3_positions: cur.l3_positions.clone(),
            chunks: cur.chunks.clone(),
            bloom: cur.bloom.clone(),
            wide_flat_bloom: cur.wide_flat_bloom.clone(),
            wide_flat_bloom_len: cur.wide_flat_bloom_len,
            tip_index: Some(next_tip),
            tip_index_base_len: target_len,
            tip_tail_bloom: tail_bloom,
            lidx: cur.lidx.clone(),
            disk_incarnation: cur.disk_incarnation,
            overlay_incarnations: cur.overlay_incarnations.clone(),
        };
        self.published.store(Arc::new(next));
        Some(cur)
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
        let next_bytes = sum_overlay_bytes(cur.overlays[..new_tip].iter().map(|o| o.approx_bytes));
        let next_l3 = build_l3_positions_from_overlays(&cur.overlays[..new_tip]);
        let next_chunks: Arc<[ChunkSpan]> = if cur.chunks.iter().all(|c| c.end <= new_tip) {
            cur.chunks.clone()
        } else {
            let kept: Vec<ChunkSpan> = cur
                .chunks
                .iter()
                .filter(|c| c.end <= new_tip)
                .cloned()
                .collect();
            Arc::from(kept.into_boxed_slice())
        };
        // Retain `cur.wide_flat_bloom` as an O(1) conservative superset when overlays remain
        // (zero false negatives, zero per-entry scanning under `pub_lock`; pruned on next rebase).
        let wide_flat_bloom = if new_tip == 0 {
            None
        } else {
            cur.wide_flat_bloom.clone()
        };
        let (tip_index, tip_index_base_len, tip_tail_bloom) =
            if cur.tip_index.is_some() && new_tip >= cur.tip_index_base_len {
                let tb = OverlayBloom::from_overlays(&cur.overlays[cur.tip_index_base_len..new_tip]);
                (cur.tip_index.clone(), cur.tip_index_base_len, tb)
            } else {
                (None, 0, None)
            };
        let next = Published {
            disk: cur.disk.clone(),
            overlays: cur.overlays.clone(),
            tip: new_tip,
            durable_prefix_len: cur.durable_prefix_len,
            durable_prefix_bytes: cur.durable_prefix_bytes,
            rollback_floor: cur.rollback_floor,
            active_bytes: next_bytes,
            l3_positions: next_l3,
            chunks: next_chunks,
            bloom: OverlayBloom::from_overlays(&cur.overlays[..new_tip]),
            wide_flat_bloom_len: wide_flat_bloom.as_ref().map_or(0, |_| new_tip),
            wide_flat_bloom,
            tip_index,
            tip_index_base_len,
            tip_tail_bloom,
            lidx: cur.lidx.clone(),
            disk_incarnation: cur.disk_incarnation,
            overlay_incarnations: cur.overlay_incarnations.clone(),
        };
        let head = next.head_block();
        if new_tip.saturating_sub(self.max_window) <= cur.rollback_floor {
            self.batch_started_ns
                .store(0, std::sync::atomic::Ordering::Relaxed);
        }
        self.published.store(Arc::new(next));
        Ok(head)
    }

    /// Force-seal all unsealed overlays beyond `max_window` (e.g. under `overlay_budget_bytes`
    /// pressure when checkpoint pacing deferred sealing). Caller holds `pub_lock`.
    pub(crate) fn seal_eligible_overflow(&self) -> Option<H256> {
        let cur = self.published.load_full();
        if cur.tip <= self.max_window {
            return None;
        }
        let need_seal = cur.tip - self.max_window;
        if need_seal <= cur.rollback_floor {
            return (cur.rollback_floor > cur.durable_prefix_len)
                .then(|| cur.overlays[cur.rollback_floor - 1].block.hash);
        }
        let target = cur.overlays[need_seal - 1].block.hash;
        let _ = self.seal_only_through(target);
        Some(target)
    }

    /// Advance `rollback_floor` through `block_hash` without cloning the overlay slice.
    /// Returns `Ok(Some(pos))` if `block_hash` is at overlay index `pos` (`0`-based),
    /// or `Ok(None)` if `block_hash` is already `disk.block.hash`.
    pub(crate) fn seal_only_through(&self, block_hash: H256) -> Result<Option<usize>, RingError> {
        let cur = self.published.load_full();
        if cur.durable_block().hash == block_hash || cur.disk.block.hash == block_hash {
            return Ok(None);
        }
        let rel_pos = cur.overlays[cur.durable_prefix_len..cur.tip]
            .iter()
            .position(|o| o.block.hash == block_hash)
            .ok_or(RingError::BlockNotFound(block_hash))?;
        let pos = cur.durable_prefix_len + rel_pos;
        let seal_len = pos + 1;
        let new_floor = cur.rollback_floor.max(seal_len);

        if new_floor != cur.rollback_floor {
            let next = Published {
                disk: cur.disk.clone(),
                overlays: cur.overlays.clone(),
                tip: cur.tip,
                durable_prefix_len: cur.durable_prefix_len,
                durable_prefix_bytes: cur.durable_prefix_bytes,
                rollback_floor: new_floor,
                active_bytes: cur.active_bytes,
                l3_positions: cur.l3_positions.clone(),
                chunks: cur.chunks.clone(),
                bloom: cur.bloom.clone(),
                wide_flat_bloom: cur.wide_flat_bloom.clone(),
                wide_flat_bloom_len: cur.wide_flat_bloom_len,
                tip_index: cur.tip_index.clone(),
                tip_index_base_len: cur.tip_index_base_len,
                tip_tail_bloom: cur.tip_tail_bloom.clone(),
                lidx: cur.lidx.clone(),
                disk_incarnation: cur.disk_incarnation,
                overlay_incarnations: cur.overlay_incarnations.clone(),
            };
            if cur.tip.saturating_sub(self.max_window) <= new_floor {
                self.batch_started_ns
                    .store(0, std::sync::atomic::Ordering::Relaxed);
            }
            self.published.store(Arc::new(next));
        }

        Ok(Some(pos))
    }

    /// Seal overlays through `block_hash`, advancing `rollback_floor` so concurrent rollbacks
    /// cannot discard them while checkpoint I/O runs.
    /// Returns `Some(SealedPrefix)` if there are uncheckpointed blocks to flush,
    /// or `None` if `block_hash` is already durable at `durable_block()`.
    pub(crate) fn seal_through(&self, block_hash: H256) -> Result<Option<SealedPrefix>, RingError> {
        let Some(pos) = self.seal_only_through(block_hash)? else {
            return Ok(None);
        };
        let cur = self.published.load_full();
        let count = pos + 1;
        let raw_overlays: Vec<Arc<CommitOverlay>> = cur.overlays[..count].to_vec();
        let (read_layers, cover_folded, cover_raw) = cur.cover_prefix(count);
        Ok(Some(SealedPrefix {
            base_disk: cur.disk.clone(),
            durable_prefix_len: cur.durable_prefix_len,
            raw_overlays,
            read_layers,
            cover_folded,
            cover_raw,
        }))
    }

    /// Rebase the **current** active suffix onto `new_disk` after checkpoint durability succeeds.
    /// Crucially preserves any concurrent `rollback()` that shortened `tip` during checkpoint I/O!
    /// Installs `precomputed_lidx` in O(1) when `cur.lidx` still matches `expected_prev_lidx`
    /// (so retired-set sorting/copying never blocks commits/rollbacks under `pub_lock`!).
    pub(crate) fn rebase_after_checkpoint(
        &self,
        new_disk: Arc<DiskVersion>,
        sealed_count: usize,
        expected_prev_lidx: Option<&Arc<PublishedLeafDir>>,
        precomputed_lidx: Option<Arc<PublishedLeafDir>>,
        precomputed_wide_bloom: Option<(Vec<u64>, Arc<WideFlatOverlayBloom>)>,
        precomputed_tip_index: Option<(Vec<u64>, usize, Arc<OverlayTipIndex>)>,
    ) -> bool {
        let cur = self.published.load_full();
        debug_assert!(sealed_count <= cur.rollback_floor);
        debug_assert!(sealed_count <= cur.tip);

        let (remaining_tip, remaining_floor) =
            window_after_checkpoint(cur.tip, cur.rollback_floor, sealed_count);
        let remaining_overlays: Vec<Arc<CommitOverlay>> =
            cur.overlays[sealed_count..cur.tip].to_vec();
        let next_disk_incarnation = if sealed_count > 0 {
            cur.overlay_incarnations[sealed_count - 1]
        } else {
            cur.disk_incarnation
        };
        let remaining_incarnations: Vec<u64> =
            cur.overlay_incarnations[sealed_count..cur.tip].to_vec();

        let next_lidx = match (cur.lidx.as_ref(), expected_prev_lidx) {
            (Some(cur_pld), Some(exp_pld)) if Arc::ptr_eq(cur_pld, exp_pld) => precomputed_lidx,
            // If `clear_leaf_directory` or a concurrent swap changed `lidx` while outside
            // `pub_lock`, never install stale state against `new_disk`.
            _ => None,
        };
        let has_lidx = next_lidx.is_some();

        let next_bytes = sum_overlay_bytes(remaining_overlays.iter().map(|o| o.approx_bytes));
        let next_l3 = if remaining_tip == 0 {
            None
        } else if let Some(prev) = cur.l3_positions.as_deref() {
            let shift = sealed_count * L3_BUCKET_COUNT;
            let mut shifted = Box::new(*prev);
            for pos in shifted.iter_mut() {
                if *pos / L3_BUCKET_COUNT <= sealed_count {
                    *pos = 0;
                } else {
                    *pos -= shift;
                }
            }
            Some(Arc::from(shifted))
        } else {
            build_l3_positions_from_overlays(&remaining_overlays)
        };
        // Shift intact surviving chunk spans cleanly; discard fully checkpointed or boundary-crossing
        // spans so every surviving span matches exact remaining `incarnations`.
        let next_chunks: Arc<[ChunkSpan]> = if remaining_tip == 0 || cur.chunks.is_empty() {
            Arc::from([])
        } else {
            let mut shifted = Vec::with_capacity(cur.chunks.len());
            for c in cur.chunks.iter() {
                if c.start >= sealed_count && c.end <= cur.tip {
                    let s = c.start - sealed_count;
                    let e = c.end - sealed_count;
                    debug_assert_eq!(c.slot.incarnations.as_ref(), &remaining_incarnations[s..e]);
                    shifted.push(ChunkSpan {
                        start: s,
                        end: e,
                        slot: Arc::clone(&c.slot),
                    });
                }
            }
            Arc::from(shifted.into_boxed_slice())
        };
        // Strictly O(1) wide-Bloom installation under `pub_lock`: because append incarnations are
        // globally unique and strictly monotonic, matching the tail incarnation proves `remaining`
        // is a prefix of `pre_incs` (exact match or concurrent rollback) in O(1); otherwise retain
        // `cur.wide_flat_bloom` as an O(1) sound conservative superset (pruned on next checkpoint!).
        let wide_flat_bloom = if remaining_tip == 0 {
            None
        } else if let Some((pre_incs, pre_bloom)) = precomputed_wide_bloom {
            if remaining_tip <= pre_incs.len()
                && pre_incs[remaining_tip - 1] == remaining_incarnations[remaining_tip - 1]
            {
                Some(pre_bloom)
            } else {
                cur.wide_flat_bloom.clone()
            }
        } else {
            cur.wide_flat_bloom.clone()
        };

        // Strictly O(1) exact `OverlayTipIndex` installation under `pub_lock`: install only when
        // `remaining_incarnations` still starts with the exact precomputed `pre_base_len` prefix
        // (verified in O(1) via unique monotonic tail incarnation at `pre_base_len - 1`).
        let (tip_index, tip_index_base_len, tip_tail_bloom) = if remaining_tip == 0 {
            (None, 0, None)
        } else if let Some((pre_incs, pre_base_len, pre_tip)) = precomputed_tip_index {
            if pre_base_len > 0
                && pre_base_len <= remaining_tip
                && pre_base_len <= pre_incs.len()
                && remaining_incarnations[pre_base_len - 1] == pre_incs[pre_base_len - 1]
            {
                let tb = OverlayBloom::from_overlays(&remaining_overlays[pre_base_len..]);
                (Some(pre_tip), pre_base_len, tb)
            } else {
                (None, 0, None)
            }
        } else {
            (None, 0, None)
        };

        let next = Arc::new(Published {
            disk: new_disk,
            bloom: OverlayBloom::from_overlays(&remaining_overlays),
            wide_flat_bloom_len: wide_flat_bloom.as_ref().map_or(0, |_| remaining_tip),
            wide_flat_bloom,
            tip_index,
            tip_index_base_len,
            tip_tail_bloom,
            overlays: Arc::from(remaining_overlays.into_boxed_slice()),
            tip: remaining_tip,
            durable_prefix_len: 0,
            durable_prefix_bytes: 0,
            rollback_floor: remaining_floor,
            active_bytes: next_bytes,
            l3_positions: next_l3,
            chunks: next_chunks,
            lidx: next_lidx,
            disk_incarnation: next_disk_incarnation,
            overlay_incarnations: Arc::from(remaining_incarnations.into_boxed_slice()),
        });
        if remaining_tip.saturating_sub(self.max_window) <= remaining_floor {
            self.batch_started_ns
                .store(0, std::sync::atomic::Ordering::Relaxed);
        }
        self.published.store(Arc::clone(&next));
        drop(cur);
        // Re-submit surviving unready chunk spans now that checkpointed spans have been detached.
        self.retry_idle_chunks(&next, 16);
        has_lidx
    }

    /// Atomically replace the newly-durable sealed slice `overlays[start_idx..sealed_end]` with
    /// one already-persisted folded super-chunk `folded` (advancing `durable_prefix_len` to
    /// `start_idx + 1`), freeing the retired raw per-block overlays without touching `disk`.
    /// Caller MUST hold `pub_lock`.
    pub(crate) fn compact_durable_run(
        &self,
        merged_durable: Arc<CommitOverlay>,
        expected_durable_prefix_len: usize,
        sealed_end: usize,
        new_disk: Option<Arc<DiskVersion>>,
    ) -> Vec<Arc<CommitOverlay>> {
        let cur = self.published.load_full();
        debug_assert_eq!(cur.durable_prefix_len, expected_durable_prefix_len);
        debug_assert!(sealed_end > expected_durable_prefix_len);
        debug_assert!(sealed_end <= cur.rollback_floor);
        debug_assert!(sealed_end <= cur.tip);

        // Collapse all of `overlays[0..sealed_end]` into a SINGLE folded durable accumulator slot
        // (`overlays[0]`, `durable_prefix_len == 1`) so read-path scans and RAM footprint stay
        // O(1) in the number of stacked on-disk delta runs.
        let retired: Vec<Arc<CommitOverlay>> = cur.overlays[0..sealed_end].to_vec();
        let removed = sealed_end - 1;
        let new_tip = cur.tip - removed;
        let new_durable_len = 1;
        let new_floor = cur
            .rollback_floor
            .saturating_sub(removed)
            .max(new_durable_len);

        let mut next_overlays = Vec::with_capacity(new_tip);
        let folded_bytes = merged_durable.approx_bytes;
        next_overlays.push(merged_durable);
        next_overlays.extend_from_slice(&cur.overlays[sealed_end..cur.tip]);

        let mut next_incarnations = Vec::with_capacity(new_tip);
        let fresh_inc = self
            .next_incarnation
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        next_incarnations.push(fresh_inc);
        next_incarnations.extend_from_slice(&cur.overlay_incarnations[sealed_end..cur.tip]);

        let next_durable_bytes = folded_bytes;
        let next_bytes = sum_overlay_bytes(next_overlays.iter().map(|o| o.approx_bytes));
        let next_l3 = build_l3_positions_from_overlays(&next_overlays);
        let next_chunks: Arc<[ChunkSpan]> = if cur.chunks.is_empty() {
            Arc::from([])
        } else {
            let mut shifted = Vec::with_capacity(cur.chunks.len());
            for c in cur.chunks.iter() {
                if c.start >= sealed_end && c.end <= cur.tip {
                    let s = c.start - removed;
                    let e = c.end - removed;
                    debug_assert_eq!(c.slot.incarnations.as_ref(), &next_incarnations[s..e]);
                    shifted.push(ChunkSpan {
                        start: s,
                        end: e,
                        slot: Arc::clone(&c.slot),
                    });
                }
            }
            Arc::from(shifted.into_boxed_slice())
        };

        let next_lidx = if let Some(ref nd) = new_disk {
            cur.lidx.as_ref().and_then(|prev| {
                prev.advance_for_checkpoint(nd.generation, nd.physical_root, &[], &[])
            })
        } else {
            cur.lidx.clone()
        };
        let next_disk_incarnation = if new_disk.is_some() {
            self.next_incarnation
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        } else {
            cur.disk_incarnation
        };
        let disk = new_disk.unwrap_or_else(|| cur.disk.clone());
        let next = Arc::new(Published {
            disk,
            bloom: OverlayBloom::from_overlays(&next_overlays),
            wide_flat_bloom: cur.wide_flat_bloom.clone(),
            wide_flat_bloom_len: cur.wide_flat_bloom.as_ref().map_or(0, |_| new_tip),
            tip_index: None,
            tip_index_base_len: 0,
            tip_tail_bloom: None,
            overlays: Arc::from(next_overlays.into_boxed_slice()),
            tip: new_tip,
            durable_prefix_len: new_durable_len,
            durable_prefix_bytes: next_durable_bytes,
            rollback_floor: new_floor,
            active_bytes: next_bytes,
            l3_positions: next_l3,
            chunks: next_chunks,
            lidx: next_lidx,
            disk_incarnation: next_disk_incarnation,
            overlay_incarnations: Arc::from(next_incarnations.into_boxed_slice()),
        });
        self.published.store(Arc::clone(&next));
        drop(cur);
        self.retry_idle_chunks(&next, 8);
        retired
    }

    /// Install an incrementally folded durable accumulator recovered from disk during
    /// `Database::open` into the single leading durable slot (`durable_prefix_len == 1`).
    pub(crate) fn install_recovered_durable_accumulator(&self, merged: Arc<CommitOverlay>) {
        let single = vec![merged];
        let cur = self.published.load_full();
        debug_assert_eq!(cur.tip, 0);
        let total_bytes = single[0].approx_bytes;
        let l3 = build_l3_positions_from_overlays(&single);
        let bloom = OverlayBloom::from_overlays(&single);
        let mut wide = WideFlatOverlayBloom::default();
        wide.add_overlay(&single[0]);
        let inc = self
            .next_incarnation
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let next = Arc::new(Published {
            disk: cur.disk.clone(),
            overlays: Arc::from(single.into_boxed_slice()),
            tip: 1,
            durable_prefix_len: 1,
            durable_prefix_bytes: total_bytes,
            rollback_floor: 1,
            active_bytes: total_bytes,
            l3_positions: l3,
            chunks: Arc::from([]),
            bloom,
            wide_flat_bloom: Some(Arc::new(wide)),
            wide_flat_bloom_len: 1,
            tip_index: None,
            tip_index_base_len: 0,
            tip_tail_bloom: None,
            lidx: cur.lidx.clone(),
            disk_incarnation: cur.disk_incarnation,
            overlay_incarnations: Arc::from([inc].as_slice()),
        });
        self.published.store(next);
    }

    /// Atomically swap the durable `DiskVersion` after an online compaction pass (which is a
    /// logical identity transformation preserving all active overlays and rollback floor).
    /// Cleanly detaches any active `.lidx` since compaction merges/rewrites `physical_root` leaves.
    pub(crate) fn replace_disk_version(&self, new_disk: Arc<DiskVersion>) {
        let cur = self.published.load_full();
        let next = Published {
            disk: new_disk,
            overlays: cur.overlays.clone(),
            tip: cur.tip,
            durable_prefix_len: cur.durable_prefix_len,
            durable_prefix_bytes: cur.durable_prefix_bytes,
            rollback_floor: cur.rollback_floor,
            active_bytes: cur.active_bytes,
            l3_positions: cur.l3_positions.clone(),
            chunks: cur.chunks.clone(),
            bloom: cur.bloom.clone(),
            wide_flat_bloom: cur.wide_flat_bloom.clone(),
            wide_flat_bloom_len: cur.wide_flat_bloom_len,
            tip_index: cur.tip_index.clone(),
            tip_index_base_len: cur.tip_index_base_len,
            tip_tail_bloom: cur.tip_tail_bloom.clone(),
            lidx: None,
            disk_incarnation: cur.disk_incarnation,
            overlay_incarnations: cur.overlay_incarnations.clone(),
        };
        self.published.store(Arc::new(next));
    }

    /// Atomically attach or detach a `.lidx` leaf directory (caller holds `pub_lock`).
    pub(crate) fn set_leaf_dir(&self, lidx: Option<Arc<PublishedLeafDir>>) {
        let cur = self.published.load_full();
        let next = Published {
            disk: cur.disk.clone(),
            overlays: cur.overlays.clone(),
            tip: cur.tip,
            durable_prefix_len: cur.durable_prefix_len,
            durable_prefix_bytes: cur.durable_prefix_bytes,
            rollback_floor: cur.rollback_floor,
            active_bytes: cur.active_bytes,
            l3_positions: cur.l3_positions.clone(),
            chunks: cur.chunks.clone(),
            bloom: cur.bloom.clone(),
            wide_flat_bloom: cur.wide_flat_bloom.clone(),
            wide_flat_bloom_len: cur.wide_flat_bloom_len,
            tip_index: cur.tip_index.clone(),
            tip_index_base_len: cur.tip_index_base_len,
            tip_tail_bloom: cur.tip_tail_bloom.clone(),
            lidx,
            disk_incarnation: cur.disk_incarnation,
            overlay_incarnations: cur.overlay_incarnations.clone(),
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

pub fn lookup_account_in_layers<'a>(
    layers: ReadLayers<'a>,
    account: AccountHash,
) -> OverlayHit<FlatAccountRow> {
    for layer in layers.rev() {
        if !layer.bloom.might_contain_account(account) {
            continue;
        }
        if let Some(val) = layer.accounts.get(&account) {
            return OverlayHit::Resolved(*val);
        }
    }
    OverlayHit::Fallthrough
}

pub fn lookup_account_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    account: AccountHash,
) -> OverlayHit<FlatAccountRow> {
    lookup_account_in_layers(ReadLayers::from_slice(overlays), account)
}

pub fn lookup_state_node_in_layers<'a>(
    layers: ReadLayers<'a>,
    path: &NibblePath,
) -> OverlayHit<NodeValue> {
    for layer in layers.rev() {
        if let Some(val) = layer.state_nodes.get(path) {
            return OverlayHit::Resolved(val.clone());
        }
    }
    OverlayHit::Fallthrough
}

pub fn lookup_state_node_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    path: &NibblePath,
) -> OverlayHit<NodeValue> {
    lookup_state_node_in_layers(ReadLayers::from_slice(overlays), path)
}

/// Resolve a storage slot in layers: checks same-layer post-wipe writes BEFORE that layer's
/// wipe/delete barrier (ARCHITECTURE.md §2).
pub fn lookup_storage_slot_in_layers<'a>(
    layers: ReadLayers<'a>,
    account: AccountHash,
    slot: SlotHash,
) -> OverlayHit<FlatStorageRow> {
    for layer in layers.rev() {
        if layer.bloom.might_contain_slot(account, slot)
            && let Some(val) = layer.storage_slots.get(&(account, slot))
        {
            return OverlayHit::Resolved(*val);
        }
        if layer.bloom.might_contain_wiped(account)
            && (layer.wiped_owners.contains_key(&account)
                || matches!(layer.accounts.get(&account), Some(None)))
        {
            return OverlayHit::Resolved(None);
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
    lookup_storage_slot_in_layers(ReadLayers::from_slice(overlays), account, slot)
}

/// Resolve a storage MPT node in layers: checks same-layer post-wipe writes BEFORE barrier.
pub fn lookup_storage_node_in_layers<'a>(
    layers: ReadLayers<'a>,
    account: AccountHash,
    path: &NibblePath,
) -> OverlayHit<StorageNodeRow> {
    for layer in layers.rev() {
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

/// Resolve a storage MPT node in overlays: checks same-layer post-wipe writes BEFORE barrier.
pub fn lookup_storage_node_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    account: AccountHash,
    path: &NibblePath,
) -> OverlayHit<StorageNodeRow> {
    lookup_storage_node_in_layers(ReadLayers::from_slice(overlays), account, path)
}

/// Resolve a Format v2–v6 state inline-Merkle anchor in overlays (per-layer L1 Bloom gated,
/// zero wire decoding!).
#[inline]
pub fn lookup_state_anchor_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    prefix: CompactAnchorPrefix,
) -> OverlayHit<SubtreeSummary> {
    lookup_state_anchor_in_overlays_with_bloom(overlays, None, prefix)
}

#[inline]
pub fn lookup_state_anchor_in_layers_with_bloom_ref<'a>(
    layers: ReadLayers<'a>,
    cumulative_bloom: Option<&OverlayBloom>,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<&'a SubtreeSummary> {
    if layers.is_empty() {
        return OverlayHit::Fallthrough;
    }
    if let Some(b) = cumulative_bloom
        && !b.might_contain_state_anchor(prefix)
    {
        return OverlayHit::Fallthrough;
    }
    for layer in layers.rev() {
        if layer.bloom.might_contain_state_anchor(prefix)
            && let Some(val) = layer.state_anchors.get(&prefix)
        {
            return OverlayHit::Resolved(val.as_ref());
        }
    }
    OverlayHit::Fallthrough
}

/// Milestone 50 + 51: Zero-decode, infallible cumulative-Bloom + per-layer-Bloom gated borrowed
/// state anchor lookup (`OverlayHit<&SubtreeSummary>`), keyed by 4-byte `CompactAnchorPrefix`!
#[inline]
pub fn lookup_state_anchor_in_overlays_with_bloom_ref<'a>(
    overlays: &'a [Arc<CommitOverlay>],
    cumulative_bloom: Option<&OverlayBloom>,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<&'a SubtreeSummary> {
    lookup_state_anchor_in_layers_with_bloom_ref(
        ReadLayers::from_slice(overlays),
        cumulative_bloom,
        prefix,
    )
}

#[inline]
pub fn lookup_state_anchor_in_layers_with_bloom<'a>(
    layers: ReadLayers<'a>,
    cumulative_bloom: Option<&OverlayBloom>,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<SubtreeSummary> {
    match lookup_state_anchor_in_layers_with_bloom_ref(layers, cumulative_bloom, prefix) {
        OverlayHit::Resolved(opt) => OverlayHit::Resolved(opt.cloned()),
        OverlayHit::Fallthrough => OverlayHit::Fallthrough,
    }
}

/// Milestone 50 + 51: Zero-decode cumulative-Bloom + per-layer-Bloom gated state anchor lookup:
/// returns a ~5 ns `Arc`-backed `SubtreeSummary` directly from `layer.state_anchors` while
/// strictly preserving deletion barriers.
#[inline]
pub fn lookup_state_anchor_in_overlays_with_bloom(
    overlays: &[Arc<CommitOverlay>],
    cumulative_bloom: Option<&OverlayBloom>,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<SubtreeSummary> {
    lookup_state_anchor_in_layers_with_bloom(
        ReadLayers::from_slice(overlays),
        cumulative_bloom,
        prefix,
    )
}

/// Resolve a Format v2–v6 storage inline-Merkle anchor in overlays (respecting wipe barriers,
/// per-layer L1 Bloom gated, zero wire decoding!).
#[inline]
pub fn lookup_storage_anchor_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    account: AccountHash,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<(u64, SubtreeSummary)> {
    lookup_storage_anchor_in_overlays_with_bloom(overlays, None, account, prefix)
}

#[inline]
pub fn lookup_storage_anchor_in_layers_with_bloom_ref<'a>(
    layers: ReadLayers<'a>,
    cumulative_bloom: Option<&OverlayBloom>,
    account: AccountHash,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<(u64, &'a SubtreeSummary)> {
    if layers.is_empty() {
        return OverlayHit::Fallthrough;
    }
    if let Some(b) = cumulative_bloom
        && !b.might_contain_storage_anchor(account, prefix)
        && !b.might_contain_wiped(account)
    {
        return OverlayHit::Fallthrough;
    }
    for layer in layers.rev() {
        if layer.bloom.might_contain_storage_anchor(account, prefix)
            && let Some(val) = layer.storage_anchors.get(&(account, prefix))
        {
            return OverlayHit::Resolved(val.as_ref().map(|(g, s)| (*g, s)));
        }
        if layer.bloom.might_contain_wiped(account)
            && (layer.wiped_owners.contains_key(&account)
                || matches!(layer.accounts.get(&account), Some(None)))
        {
            return OverlayHit::Resolved(None);
        }
    }
    OverlayHit::Fallthrough
}

/// Milestone 50 + 51: Zero-decode, infallible cumulative-Bloom + per-layer-Bloom gated borrowed
/// storage anchor lookup (`OverlayHit<(u64, &SubtreeSummary)>`), preserving wipe/account-delete
/// barriers.
#[inline]
pub fn lookup_storage_anchor_in_overlays_with_bloom_ref<'a>(
    overlays: &'a [Arc<CommitOverlay>],
    cumulative_bloom: Option<&OverlayBloom>,
    account: AccountHash,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<(u64, &'a SubtreeSummary)> {
    lookup_storage_anchor_in_layers_with_bloom_ref(
        ReadLayers::from_slice(overlays),
        cumulative_bloom,
        account,
        prefix,
    )
}

#[inline]
pub fn lookup_storage_anchor_in_layers_with_bloom<'a>(
    layers: ReadLayers<'a>,
    cumulative_bloom: Option<&OverlayBloom>,
    account: AccountHash,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<(u64, SubtreeSummary)> {
    match lookup_storage_anchor_in_layers_with_bloom_ref(layers, cumulative_bloom, account, prefix)
    {
        OverlayHit::Resolved(opt) => OverlayHit::Resolved(opt.map(|(g, s)| (g, s.clone()))),
        OverlayHit::Fallthrough => OverlayHit::Fallthrough,
    }
}

/// Milestone 50 + 51: Zero-decode cumulative-Bloom + per-layer-Bloom gated storage anchor lookup:
/// returns a ~5 ns `Arc`-backed `(u64, SubtreeSummary)` directly from `layer.storage_anchors`
/// while strictly preserving wipe/account-delete barriers!
#[inline]
pub fn lookup_storage_anchor_in_overlays_with_bloom(
    overlays: &[Arc<CommitOverlay>],
    cumulative_bloom: Option<&OverlayBloom>,
    account: AccountHash,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<(u64, SubtreeSummary)> {
    lookup_storage_anchor_in_layers_with_bloom(
        ReadLayers::from_slice(overlays),
        cumulative_bloom,
        account,
        prefix,
    )
}

#[inline]
pub fn lookup_state_anchor_colocated_in_layers_with_bloom<'a>(
    layers: ReadLayers<'a>,
    cumulative_bloom: Option<&OverlayBloom>,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<SubtreeSummary> {
    if layers.is_empty() {
        return OverlayHit::Fallthrough;
    }
    if let Some(b) = cumulative_bloom
        && !b.might_contain_state_anchor(prefix)
    {
        return OverlayHit::Fallthrough;
    }
    for layer in layers.rev() {
        if layer.bloom.might_contain_state_anchor(prefix)
            && let Some(val) = layer.state_anchors_colocated.get(&prefix)
        {
            return OverlayHit::Resolved(val.clone());
        }
    }
    OverlayHit::Fallthrough
}

/// Format v6 zero-decode cumulative-Bloom + per-layer-Bloom gated lookup for co-located leaf-split
/// state anchors (`physical_root`) in overlays.
#[inline]
pub fn lookup_state_anchor_colocated_in_overlays_with_bloom(
    overlays: &[Arc<CommitOverlay>],
    cumulative_bloom: Option<&OverlayBloom>,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<SubtreeSummary> {
    lookup_state_anchor_colocated_in_layers_with_bloom(
        ReadLayers::from_slice(overlays),
        cumulative_bloom,
        prefix,
    )
}

#[inline]
pub fn lookup_storage_anchor_colocated_in_layers_with_bloom<'a>(
    layers: ReadLayers<'a>,
    cumulative_bloom: Option<&OverlayBloom>,
    account: AccountHash,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<(u64, SubtreeSummary)> {
    if layers.is_empty() {
        return OverlayHit::Fallthrough;
    }
    if let Some(b) = cumulative_bloom
        && !b.might_contain_storage_anchor(account, prefix)
        && !b.might_contain_wiped(account)
    {
        return OverlayHit::Fallthrough;
    }
    for layer in layers.rev() {
        if layer.bloom.might_contain_storage_anchor(account, prefix)
            && let Some(val) = layer.storage_anchors_colocated.get(&(account, prefix))
        {
            return OverlayHit::Resolved(val.clone());
        }
        if layer.bloom.might_contain_wiped(account)
            && (layer.wiped_owners.contains_key(&account)
                || matches!(layer.accounts.get(&account), Some(None)))
        {
            return OverlayHit::Resolved(None);
        }
    }
    OverlayHit::Fallthrough
}

/// Format v6 zero-decode cumulative-Bloom + per-layer-Bloom gated lookup for co-located leaf-split
/// storage anchors (`physical_root`) in overlays (respecting wipe/delete barriers).
#[inline]
pub fn lookup_storage_anchor_colocated_in_overlays_with_bloom(
    overlays: &[Arc<CommitOverlay>],
    cumulative_bloom: Option<&OverlayBloom>,
    account: AccountHash,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<(u64, SubtreeSummary)> {
    lookup_storage_anchor_colocated_in_layers_with_bloom(
        ReadLayers::from_slice(overlays),
        cumulative_bloom,
        account,
        prefix,
    )
}

#[inline]
pub fn lookup_account_anchor_loc_in_layers<'a>(
    layers: ReadLayers<'a>,
    cumulative_bloom: Option<&OverlayBloom>,
    account: AccountHash,
) -> OverlayHit<StorageAnchorLoc> {
    if layers.is_empty() {
        return OverlayHit::Fallthrough;
    }
    if let Some(b) = cumulative_bloom
        && !b.might_contain_account(account)
        && !b.might_contain_wiped(account)
    {
        return OverlayHit::Fallthrough;
    }
    for layer in layers.rev() {
        if layer.bloom.might_contain_account(account)
            && let Some(acc_opt) = layer.accounts.get(&account)
        {
            return match acc_opt {
                None => OverlayHit::Resolved(None),
                Some(_) => OverlayHit::Resolved(Some(
                    layer
                        .account_anchor_locs
                        .get(&account)
                        .copied()
                        .unwrap_or(StorageAnchorLoc::Unknown),
                )),
            };
        }
    }
    OverlayHit::Fallthrough
}

/// Format v6 lookup for an account's `StorageAnchorLoc` hint in overlays.
#[inline]
pub fn lookup_account_anchor_loc_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    cumulative_bloom: Option<&OverlayBloom>,
    account: AccountHash,
) -> OverlayHit<StorageAnchorLoc> {
    lookup_account_anchor_loc_in_layers(ReadLayers::from_slice(overlays), cumulative_bloom, account)
}

/// Fold a chronological slice of sealed `CommitOverlay`s into `(wiped_owners, sorted_tree_ops)`
/// for CoW B+ tree checkpoint application.
///
/// Removes all staged storage entries for `owner` (`DbKey::storage_range_bounds(owner)`) from
/// `ops` in `O(log N + k log N)` via `BTreeMap::range` instead of an `O(N)` full-map `retain` scan.
#[inline]
fn remove_staged_storage_range(ops: &mut BTreeMap<DbKey, TreeOp>, owner: AccountHash) {
    let (lo, hi) = DbKey::storage_range_bounds(owner);
    if ops.range(&lo..=&hi).next().is_none() {
        return;
    }
    let to_remove: Vec<DbKey> = ops.range(lo..=hi).map(|(k, _)| *k).collect();
    for k in to_remove {
        ops.remove(&k);
    }
}

/// Milestone 50: Deduplicates all `state_anchors` and `storage_anchors` across the checkpoint
/// window in exact chronological order (respecting wipe/delete barriers) and wire-encodes ONLY the
/// surviving final `SubtreeSummary` per dirty key asynchronously on `CheckpointActor`!
pub fn fold_overlays_for_checkpoint(
    overlays: &[Arc<CommitOverlay>],
    use_v4_encoding: bool,
) -> (Vec<AccountHash>, Vec<(DbKey, TreeOp)>) {
    let mut wiped_set: HashSet<AccountHash, FastBuildHasher> =
        HashSet::with_hasher(FastBuildHasher);
    let mut has_staged_storage: HashSet<AccountHash, FastBuildHasher> =
        HashSet::with_hasher(FastBuildHasher);
    let mut ops: BTreeMap<DbKey, TreeOp> = BTreeMap::new();
    let mut state_anc: HashMap<CompactAnchorPrefix, Option<&SubtreeSummary>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut stor_anc: StorageAnchorsByOwner<&SubtreeSummary> =
        HashMap::with_hasher(FastBuildHasher);

    for layer in overlays {
        debug_assert!(
            layer.state_anchors_colocated.is_empty() && layer.storage_anchors_colocated.is_empty(),
            "colocated anchors must only be folded via fold_overlays_for_checkpoint_v6"
        );
        // 1. Apply wipe/account-delete barriers FIRST: discard any prior staged storage rows
        //    AND staged storage anchors for those owners, and schedule physical range deletion!
        for &owner in layer.wiped_owners.keys() {
            wiped_set.insert(owner);
            if has_staged_storage.remove(&owner) {
                remove_staged_storage_range(&mut ops, owner);
            }
            stor_anc.remove(&owner);
        }
        for (&owner, acc_opt) in &layer.accounts {
            if acc_opt.is_none() {
                wiped_set.insert(owner);
                if has_staged_storage.remove(&owner) {
                    remove_staged_storage_range(&mut ops, owner);
                }
                stor_anc.remove(&owner);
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
            has_staged_storage.insert(*account);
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
            has_staged_storage.insert(*account);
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

        // 6. Stage Format v2–v5 state inline-Merkle anchors (`Tag 4`) without encoding yet.
        for (&prefix, val_opt) in &layer.state_anchors {
            state_anc.insert(prefix, val_opt.as_ref());
        }

        // 7. Stage surviving post-wipe Format v2–v5 storage inline-Merkle anchors (`Tag 5`).
        for (&(account, prefix), val_opt) in &layer.storage_anchors {
            stor_anc
                .entry(account)
                .or_insert_with(|| HashMap::with_hasher(FastBuildHasher))
                .insert(prefix, val_opt.as_ref().map(|(g, s)| (*g, s)));
        }
    }

    // Encode each surviving anchor ONCE per dirty key across the entire checkpoint window!
    for (prefix, val_opt) in state_anc {
        let key =
            DbKey::state_merkle_anchor(prefix.to_nibble_path()).expect("validated v2 state anchor");
        match val_opt {
            Some(summary) => {
                debug_assert!(!summary.has_hashed_single_leaf());
                let bytes = if use_v4_encoding {
                    summary.encode_v4()
                } else {
                    summary.encode()
                };
                ops.insert(key, TreeOp::Put(bytes));
            }
            None => {
                ops.insert(key, TreeOp::Delete);
            }
        }
    }
    for (account, prefixes) in stor_anc {
        for (prefix, val_opt) in prefixes {
            let key = DbKey::storage_merkle_anchor(account, prefix.to_nibble_path())
                .expect("validated v2 storage anchor");
            match val_opt {
                Some((storage_gen, summary)) => {
                    let bytes = if use_v4_encoding {
                        summary.encode_storage_v4(storage_gen)
                    } else {
                        summary.encode_storage(storage_gen)
                    };
                    ops.insert(key, TreeOp::Put(bytes));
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

/// Output of Format v6 dual-tree checkpoint folding: `(wiped_owners, physical_ops, merkle_ops)`.
pub type DualCheckpointFold = (Vec<AccountHash>, Vec<(DbKey, TreeOp)>, Vec<(DbKey, TreeOp)>);

/// Format v6 (`FORMAT_MAJOR_V6 = 6`) dual-tree checkpoint fold: produces strictly separated
/// `(wiped_owners, physical_ops, merkle_ops)` where `physical_ops` receives `FlatAccount`
/// (encoded with 2-bit `StorageAnchorLoc`), `FlatStorage`, AND co-located leaf-split `Tag 4`/`5`
/// anchors, while `merkle_ops` receives strictly upper `Tag 4`/`5` anchors.
/// Single-pass typed Format v6 checkpoint fold uniting `physical_root`/`merkle_root` sorted
/// mutations, `HotRowCache`/`StorageFilter` flat deltas, and `V2StateAnchorCache` anchor updates
/// in one chronological sweep over `sealed_cover` (zero `BTreeMap`s, zero intermediate row
/// encoding, and zero redundant overlay scans).
pub(crate) struct CheckpointDeltaV6 {
    pub wiped_owners: Vec<AccountHash>,
    pub wiped_set: HashSet<AccountHash, FastBuildHasher>,
    pub accounts: HashMap<AccountHash, (Option<FlatAccountRow>, StorageAnchorLoc), FastBuildHasher>,
    pub storage_by_owner: HashMap<
        AccountHash,
        HashMap<SlotHash, Option<FlatStorageRow>, FastBuildHasher>,
        FastBuildHasher,
    >,
    pub l3_updates: Vec<(usize, SubtreeSummary)>,
    pub d4_updates: Vec<(usize, Option<SubtreeSummary>)>,
    pub d5_updates: Vec<(u32, Option<SubtreeSummary>)>,
    pub stor_anc_cache_updates: Vec<crate::merkle_v2::StorageAnchorUpdate>,
    pub coloc_state_updates: Vec<(CompactAnchorPrefix, Option<SubtreeSummary>)>,
    pub coloc_stor_updates: Vec<crate::merkle_v2::StorageAnchorUpdate>,
    pub flat_ops: Vec<(DbKey, TreeOp)>,
    pub merkle_ops: Vec<(DbKey, TreeOp)>,
}

/// Sort checkpoint ops by key.
// `sort_unstable_by_key` would copy the 66-byte `DbKey` out of both ops on every comparison.
#[allow(clippy::unnecessary_sort_by)]
fn sort_db_ops(ops: &mut [(DbKey, TreeOp)]) {
    ops.sort_unstable_by(|a, b| a.0.cmp(&b.0));
}

/// Parallel 17-bucket radix sort by `DbKey` (`path` first nibble `None -> 0`, `0..16 -> 1..=16`,
/// then `DbKey::cmp`) using `std::thread::scope` with zero external pool dependencies.
fn sort_db_ops_parallel(ops: Vec<(DbKey, TreeOp)>) -> Vec<(DbKey, TreeOp)> {
    let total = ops.len();
    if total < 4_096 {
        let mut ops = ops;
        sort_db_ops(&mut ops);
        return ops;
    }
    let mut buckets: [Vec<(DbKey, TreeOp)>; 17] = std::array::from_fn(|i| {
        if i == 0 {
            Vec::new()
        } else {
            Vec::with_capacity(total / 14)
        }
    });
    for entry in ops {
        let b = if entry.0.path.is_empty() {
            0
        } else {
            (entry.0.path.get(0) as usize) + 1
        };
        buckets[b].push(entry);
    }
    let next_bucket = std::sync::atomic::AtomicUsize::new(0);
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .clamp(1, 8);
    let bucket_refs: Vec<std::sync::Mutex<&mut Vec<(DbKey, TreeOp)>>> =
        buckets.iter_mut().map(std::sync::Mutex::new).collect();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let idx = next_bucket.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= bucket_refs.len() {
                        break;
                    }
                    let mut b = bucket_refs[idx].lock().unwrap_or_else(|e| e.into_inner());
                    if b.len() > 1 {
                        sort_db_ops(&mut b);
                    }
                }
            });
        }
    });
    drop(bucket_refs);
    let mut out = Vec::with_capacity(total);
    for b in buckets {
        out.extend(b);
    }
    debug_assert!(out.windows(2).all(|w| w[0].0 < w[1].0));
    out
}

/// Single-pass Format v6 checkpoint fold with scoped parallel radix sort of `flat_ops` and
/// `merkle_ops`.
pub(crate) fn fold_checkpoint_delta_v6(
    overlays: &[Arc<CommitOverlay>],
    track_deep_anchors: bool,
    track_coloc_anchors: bool,
) -> CheckpointDeltaV6 {
    let mut wiped_set: HashSet<AccountHash, FastBuildHasher> =
        HashSet::with_hasher(FastBuildHasher);
    let mut accounts: HashMap<
        AccountHash,
        (Option<FlatAccountRow>, StorageAnchorLoc),
        FastBuildHasher,
    > = HashMap::with_hasher(FastBuildHasher);
    let mut storage_by_owner: HashMap<
        AccountHash,
        HashMap<SlotHash, Option<FlatStorageRow>, FastBuildHasher>,
        FastBuildHasher,
    > = HashMap::with_hasher(FastBuildHasher);
    let mut state_anc: HashMap<CompactAnchorPrefix, Option<&SubtreeSummary>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut state_anc_coloc: HashMap<
        CompactAnchorPrefix,
        Option<&SubtreeSummary>,
        FastBuildHasher,
    > = HashMap::with_hasher(FastBuildHasher);
    let mut stor_anc: StorageAnchorsByOwner<&SubtreeSummary> =
        HashMap::with_hasher(FastBuildHasher);
    let mut stor_anc_coloc: StorageAnchorsByOwner<&SubtreeSummary> =
        HashMap::with_hasher(FastBuildHasher);
    let mut l3_map: HashMap<usize, Option<&SubtreeSummary>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);

    for layer in overlays {
        // 1. Apply wipe/account-delete barriers FIRST to staged storage & storage anchor maps.
        for &owner in layer.wiped_owners.keys() {
            wiped_set.insert(owner);
            storage_by_owner.remove(&owner);
            stor_anc.remove(&owner);
            stor_anc_coloc.remove(&owner);
        }
        for (&owner, acc_opt) in &layer.accounts {
            if acc_opt.is_none() {
                wiped_set.insert(owner);
                storage_by_owner.remove(&owner);
                stor_anc.remove(&owner);
                stor_anc_coloc.remove(&owner);
            }
        }

        // 2. Deduplicate flat accounts with winning-row `StorageAnchorLoc` hint.
        for (&account, &row_opt) in &layer.accounts {
            let loc = if row_opt.is_some() {
                layer
                    .account_anchor_locs
                    .get(&account)
                    .copied()
                    .unwrap_or(StorageAnchorLoc::Unknown)
            } else {
                StorageAnchorLoc::Unknown
            };
            accounts.insert(account, (row_opt, loc));
        }

        // 3. Deduplicate post-barrier flat storage slots grouped by owner.
        for (&(account, slot), &row_opt) in &layer.storage_slots {
            storage_by_owner
                .entry(account)
                .or_insert_with(|| HashMap::with_hasher(FastBuildHasher))
                .insert(slot, row_opt);
        }

        // 4. Deduplicate upper state anchors (`merkle_root`) & pre-decoded L3 deltas.
        if !layer.state_anchors_l3.is_empty() {
            for (b_idx, summary) in &layer.state_anchors_l3 {
                l3_map.insert(*b_idx, Some(summary));
            }
        }
        for (&prefix, val_opt) in &layer.state_anchors {
            if layer.state_anchors_l3.is_empty()
                && prefix.len() == crate::merkle_v2::DEFAULT_STATE_ANCHOR_DEPTH
            {
                l3_map.insert(prefix.bucket_index(), val_opt.as_ref());
            }
            state_anc.insert(prefix, val_opt.as_ref());
        }

        // 5. Deduplicate co-located leaf-split state anchors (`physical_root`).
        for (&prefix, val_opt) in &layer.state_anchors_colocated {
            state_anc_coloc.insert(prefix, val_opt.as_ref());
        }

        // 6. Deduplicate upper storage anchors (`merkle_root`).
        for (&(account, prefix), val_opt) in &layer.storage_anchors {
            stor_anc
                .entry(account)
                .or_insert_with(|| HashMap::with_hasher(FastBuildHasher))
                .insert(prefix, val_opt.as_ref().map(|(g, s)| (*g, s)));
        }

        // 7. Deduplicate co-located leaf-split storage anchors (`physical_root`).
        for (&(account, prefix), val_opt) in &layer.storage_anchors_colocated {
            stor_anc_coloc
                .entry(account)
                .or_insert_with(|| HashMap::with_hasher(FastBuildHasher))
                .insert(prefix, val_opt.as_ref().map(|(g, s)| (*g, s)));
        }
    }

    // Materialize surviving rows ONCE into contiguous `flat_ops` and `merkle_ops` vectors plus
    // cache-ready anchor deltas.
    let total_slots: usize = storage_by_owner.values().map(HashMap::len).sum();
    let total_coloc_stor: usize = stor_anc_coloc.values().map(HashMap::len).sum();
    let total_upper_stor: usize = stor_anc.values().map(HashMap::len).sum();

    let mut flat_ops: Vec<(DbKey, TreeOp)> =
        Vec::with_capacity(accounts.len() + total_slots + state_anc_coloc.len() + total_coloc_stor);
    let mut merkle_ops: Vec<(DbKey, TreeOp)> =
        Vec::with_capacity(state_anc.len() + total_upper_stor);

    for (&account, &(row_opt, loc)) in &accounts {
        let key = DbKey::flat_account(account);
        match row_opt {
            Some(row) => flat_ops.push((key, TreeOp::Put(row.encode_v6(loc)))),
            None => flat_ops.push((key, TreeOp::Delete)),
        }
    }
    for (&account, slots) in &storage_by_owner {
        for (&slot, &row_opt) in slots {
            let key = DbKey::flat_storage(account, slot);
            match row_opt {
                Some(row) => {
                    let encoded = row.encode().expect("non-zero storage value");
                    flat_ops.push((key, TreeOp::Put(encoded)));
                }
                None => flat_ops.push((key, TreeOp::Delete)),
            }
        }
    }

    let mut l3_updates: Vec<(usize, SubtreeSummary)> = Vec::with_capacity(l3_map.len());
    for (&b_idx, &summary_opt) in &l3_map {
        l3_updates.push((b_idx, summary_opt.cloned().unwrap_or(SubtreeSummary::Empty)));
    }
    let mut d4_updates: Vec<(usize, Option<SubtreeSummary>)> = Vec::new();
    let mut d5_updates: Vec<(u32, Option<SubtreeSummary>)> = Vec::new();

    for (prefix, val_opt) in state_anc {
        let d = prefix.len();
        if track_deep_anchors && d == 4 {
            d4_updates.push((prefix.bucket_index(), val_opt.cloned()));
        } else if track_deep_anchors && d == 5 {
            d5_updates.push((prefix.bucket_index() as u32, val_opt.cloned()));
        }
        let key =
            DbKey::state_merkle_anchor(prefix.to_nibble_path()).expect("validated v6 state anchor");
        match val_opt {
            Some(summary) => {
                debug_assert!(!summary.has_hashed_single_leaf());
                merkle_ops.push((key, TreeOp::Put(summary.encode_v4())));
            }
            None => merkle_ops.push((key, TreeOp::Delete)),
        }
    }

    let mut coloc_state_updates: Vec<(CompactAnchorPrefix, Option<SubtreeSummary>)> =
        if track_coloc_anchors {
            Vec::with_capacity(state_anc_coloc.len())
        } else {
            Vec::new()
        };
    for (prefix, val_opt) in state_anc_coloc {
        if track_coloc_anchors {
            coloc_state_updates.push((prefix, val_opt.cloned()));
        }
        let key = DbKey::state_merkle_anchor(prefix.to_nibble_path())
            .expect("validated v6 colocated state anchor");
        match val_opt {
            Some(summary) => flat_ops.push((key, TreeOp::Put(summary.encode_v4_staging()))),
            None => flat_ops.push((key, TreeOp::Delete)),
        }
    }

    let mut stor_anc_cache_updates: Vec<crate::merkle_v2::StorageAnchorUpdate> =
        if track_deep_anchors {
            Vec::with_capacity(total_upper_stor)
        } else {
            Vec::new()
        };
    for (account, prefixes) in stor_anc {
        for (prefix, val_opt) in prefixes {
            if track_deep_anchors && prefix.len() < crate::merkle_v2::MAX_ADAPTIVE_DEPTH {
                stor_anc_cache_updates
                    .push(((account, prefix), val_opt.map(|(g, s)| (g, s.clone()))));
            }
            let key = DbKey::storage_merkle_anchor(account, prefix.to_nibble_path())
                .expect("validated v6 storage anchor");
            match val_opt {
                Some((storage_gen, summary)) => {
                    merkle_ops.push((key, TreeOp::Put(summary.encode_storage_v4(storage_gen))));
                }
                None => merkle_ops.push((key, TreeOp::Delete)),
            }
        }
    }

    let mut coloc_stor_updates: Vec<crate::merkle_v2::StorageAnchorUpdate> =
        if track_deep_anchors && track_coloc_anchors {
            Vec::with_capacity(total_coloc_stor)
        } else {
            Vec::new()
        };
    for (account, prefixes) in stor_anc_coloc {
        for (prefix, val_opt) in prefixes {
            if track_deep_anchors && track_coloc_anchors {
                coloc_stor_updates.push(((account, prefix), val_opt.map(|(g, s)| (g, s.clone()))));
            }
            let key = DbKey::storage_merkle_anchor(account, prefix.to_nibble_path())
                .expect("validated v6 colocated storage anchor");
            match val_opt {
                Some((storage_gen, summary)) => {
                    flat_ops.push((key, TreeOp::Put(summary.encode_storage_v4(storage_gen))));
                }
                None => flat_ops.push((key, TreeOp::Delete)),
            }
        }
    }

    let (flat_ops, merkle_ops) = if flat_ops.len() >= 4_096 || merkle_ops.len() >= 4_096 {
        std::thread::scope(|s| {
            let m_handle = s.spawn(|| sort_db_ops_parallel(merkle_ops));
            let f_sorted = sort_db_ops_parallel(flat_ops);
            let m_sorted = m_handle.join().unwrap();
            (f_sorted, m_sorted)
        })
    } else {
        sort_db_ops(&mut flat_ops);
        sort_db_ops(&mut merkle_ops);
        (flat_ops, merkle_ops)
    };

    let mut wiped_owners: Vec<AccountHash> = wiped_set.iter().copied().collect();
    wiped_owners.sort_unstable();

    CheckpointDeltaV6 {
        wiped_owners,
        wiped_set,
        accounts,
        storage_by_owner,
        l3_updates,
        d4_updates,
        d5_updates,
        stor_anc_cache_updates,
        coloc_state_updates,
        coloc_stor_updates,
        flat_ops,
        merkle_ops,
    }
}

/// Fold overlays into wiped owners plus sorted `physical_root` and `merkle_root` ops for Format v6.
pub fn fold_overlays_for_checkpoint_v6(overlays: &[Arc<CommitOverlay>]) -> DualCheckpointFold {
    let delta = fold_checkpoint_delta_v6(overlays, false, false);
    (delta.wiped_owners, delta.flat_ops, delta.merkle_ops)
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Proves the overlay byte sum is exact until it no longer fits and then stays at the
    /// maximum, and that overlays are only admitted when their exact sum fits the budget, also
    /// for a budget of `usize::MAX`.
    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_overlay_byte_sums_never_wrap() {
        let sizes: [usize; 4] = kani::any();
        let added: usize = kani::any();
        let projected = sum_overlay_bytes(sizes.into_iter()).saturating_add(added);
        let exact = sizes.iter().map(|&s| s as u128).sum::<u128>() + added as u128;
        assert_eq!(projected as u128, exact.min(usize::MAX as u128));

        let budget: usize = kani::any();
        if budget > 0 && !exceeds_budget(projected, budget) {
            assert!(exact <= budget as u128);
        }
        assert!(!exceeds_budget(projected, 0));
    }

    /// Proves the sealed prefix stays inside the ring over any three appends, rollbacks and
    /// checkpoints, with no arithmetic overflow or underflow, and that only a checkpoint
    /// shrinks it.
    #[kani::proof]
    #[kani::unwind(4)]
    fn kani_ring_window_keeps_floor_within_tip() {
        let max_window: usize = kani::any();
        let mut tip: usize = kani::any();
        let mut floor: usize = kani::any();
        kani::assume(tip <= usize::MAX - 3 && floor <= tip);
        for _ in 0..3 {
            let (old_tip, old_floor) = (tip, floor);
            match kani::any::<u8>() % 3 {
                0 => {
                    tip += 1;
                    floor = floor_after_append(floor, tip, max_window);
                    assert!(floor >= old_floor);
                    assert!(tip - floor <= max_window);
                }
                1 => {
                    // The guard of `ReorgRing::rollback`.
                    let depth: usize = kani::any();
                    kani::assume(depth <= tip.saturating_sub(floor));
                    tip -= depth;
                    assert!(floor == old_floor);
                }
                _ => {
                    // Only sealed overlays are checkpointed.
                    let sealed: usize = kani::any();
                    kani::assume(sealed <= floor);
                    (tip, floor) = window_after_checkpoint(tip, floor, sealed);
                    assert!(old_tip - tip == sealed && old_floor - floor == sealed);
                }
            }
            assert!(floor <= tip);
        }
    }
}

#[cfg(test)]
mod prefix_index_tests {
    use super::*;
    use crate::key::{U256, keccak256};

    fn empty_overlay() -> CommitOverlay {
        CommitOverlay {
            block: BlockId::default(),
            parent: BlockId::default(),
            state_nodes: HashMap::with_hasher(FastBuildHasher),
            accounts: HashMap::with_hasher(FastBuildHasher),
            wiped_owners: HashMap::with_hasher(FastBuildHasher),
            storage_nodes: HashMap::with_hasher(FastBuildHasher),
            storage_slots: HashMap::with_hasher(FastBuildHasher),
            state_anchors: HashMap::with_hasher(FastBuildHasher),
            state_anchors_colocated: HashMap::with_hasher(FastBuildHasher),
            storage_anchors: HashMap::with_hasher(FastBuildHasher),
            storage_anchors_colocated: HashMap::with_hasher(FastBuildHasher),
            account_anchor_locs: HashMap::with_hasher(FastBuildHasher),
            accounts_sorted: Vec::new(),
            accounts_prefix_u64: Vec::new(),
            accounts_d2_offsets: None,
            storage_by_account: HashMap::with_hasher(FastBuildHasher),
            state_anchors_l3: Vec::new(),
            state_level1: None,
            bloom: Box::default(),
            approx_bytes: 0,
            chunk_lease: None,
        }
    }

    fn ref_accounts_in_prefix(
        sorted: &[(NibblePath, Option<AccountState>)],
        prefix: &NibblePath,
    ) -> Vec<(NibblePath, Option<AccountState>)> {
        sorted
            .iter()
            .copied()
            .filter(|(p, _)| p.starts_with(prefix))
            .collect()
    }

    fn ref_storage_in_prefix(
        sorted: &[(NibblePath, Option<FlatStorageRow>)],
        prefix: &NibblePath,
    ) -> Vec<(NibblePath, Option<FlatStorageRow>)> {
        sorted
            .iter()
            .copied()
            .filter(|(p, _)| p.starts_with(prefix))
            .collect()
    }

    fn make_hash_with_prefix(prefix_bytes: &[u8], tag: u64) -> H256 {
        let mut h = keccak256(&tag.to_le_bytes()).0;
        let n = prefix_bytes.len().min(32);
        h[..n].copy_from_slice(&prefix_bytes[..n]);
        H256(h)
    }

    fn check_all_depths_for_overlay(ov: &CommitOverlay, owner: AccountHash, probes: &[NibblePath]) {
        const DEPTHS: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7, 15, 16, 17, 32, 63, 64];

        // 1. Exhaustive D=0, D=1 (16), D=2 (256) probes!
        assert_eq!(
            ov.accounts_in_prefix(&NibblePath::empty()),
            ref_accounts_in_prefix(&ov.accounts_sorted, &NibblePath::empty())
        );
        let stor_entries = ov
            .storage_by_account
            .get(&owner)
            .map(|s| s.entries.as_slice())
            .unwrap_or(&[]);
        assert_eq!(
            ov.storage_in_prefix(owner, &NibblePath::empty()),
            ref_storage_in_prefix(stor_entries, &NibblePath::empty())
        );

        for n0 in 0u8..16 {
            let p1 = NibblePath::from_nibbles(&[n0]).unwrap();
            assert_eq!(
                ov.accounts_in_prefix(&p1),
                ref_accounts_in_prefix(&ov.accounts_sorted, &p1),
                "accounts D=1 mismatch for {p1:?}"
            );
            assert_eq!(
                ov.storage_in_prefix(owner, &p1),
                ref_storage_in_prefix(stor_entries, &p1),
                "storage D=1 mismatch for {p1:?}"
            );
            for n1 in 0u8..16 {
                let p2 = NibblePath::from_nibbles(&[n0, n1]).unwrap();
                assert_eq!(
                    ov.accounts_in_prefix(&p2),
                    ref_accounts_in_prefix(&ov.accounts_sorted, &p2),
                    "accounts D=2 mismatch for {p2:?}"
                );
                assert_eq!(
                    ov.storage_in_prefix(owner, &p2),
                    ref_storage_in_prefix(stor_entries, &p2),
                    "storage D=2 mismatch for {p2:?}"
                );
            }
        }

        // 2. Every probe key sliced to all tested depths (plus adjacent neighbor prefixes and
        // overlong 65-nibble queries!).
        for key in probes {
            let mut overlong = *key;
            overlong.push(0).unwrap();
            assert!(ov.accounts_in_prefix(&overlong).is_empty());
            assert!(ov.storage_in_prefix(owner, &overlong).is_empty());
            for &d in DEPTHS {
                let pref = key.slice(0, d);
                assert_eq!(
                    ov.accounts_in_prefix(&pref),
                    ref_accounts_in_prefix(&ov.accounts_sorted, &pref),
                    "accounts D={d} mismatch for {pref:?}"
                );
                assert_eq!(
                    ov.storage_in_prefix(owner, &pref),
                    ref_storage_in_prefix(stor_entries, &pref),
                    "storage D={d} mismatch for {pref:?}"
                );
                // Mutate the last nibble to test near-miss boundaries (before/after matches).
                if d > 0 {
                    let mut nibs = pref.to_nibbles();
                    let orig = nibs[d - 1];
                    for alt in [orig.wrapping_sub(1) & 0x0f, orig.wrapping_add(1) & 0x0f] {
                        nibs[d - 1] = alt;
                        let alt_pref = NibblePath::from_nibbles(&nibs).unwrap();
                        assert_eq!(
                            ov.accounts_in_prefix(&alt_pref),
                            ref_accounts_in_prefix(&ov.accounts_sorted, &alt_pref),
                            "accounts near-miss D={d} mismatch for {alt_pref:?}"
                        );
                        assert_eq!(
                            ov.storage_in_prefix(owner, &alt_pref),
                            ref_storage_in_prefix(stor_entries, &alt_pref),
                            "storage near-miss D={d} mismatch for {alt_pref:?}"
                        );
                    }
                }
            }
        }

        // 3. `estimate_bytes_with_precomputed` matches `estimate_bytes` bit-for-bit!
        let state_b = estimate_state_anchor_map_bytes(&ov.state_anchors)
            + estimate_state_anchor_map_bytes(&ov.state_anchors_colocated);
        let stor_b = estimate_storage_anchor_map_bytes(&ov.storage_anchors)
            + estimate_storage_anchor_map_bytes(&ov.storage_anchors_colocated);
        assert_eq!(
            ov.estimate_bytes_with_precomputed(state_b, stor_b),
            ov.estimate_bytes()
        );
    }

    #[test]
    fn overlay_byte_sums_saturate_instead_of_wrapping_under_the_budget() {
        assert_eq!(sum_overlay_bytes([].into_iter()), 0);
        assert_eq!(
            sum_overlay_bytes([usize::MAX, 1, 7].into_iter()),
            usize::MAX
        );

        let ring = ReorgRing::new(
            Arc::new(DiskVersion {
                generation: 0,
                block: BlockId::default(),
                physical_root: crate::page::PageRef::NULL,
                merkle_root: crate::page::PageRef::NULL,
                free_list_head: crate::page::PageRef::NULL,
                next_id: 2,
            }),
            8,
            1_000,
        );
        let sized = |approx_bytes| {
            Arc::new(CommitOverlay {
                approx_bytes,
                ..empty_overlay()
            })
        };
        ring.append_overlay(sized(600), None).unwrap();
        // 600 + this wraps to 599, which would fit.
        assert_eq!(
            ring.append_overlay(sized(usize::MAX), None).unwrap_err(),
            RingError::OverlayBudgetExceeded {
                used: usize::MAX,
                budget: 1_000,
            }
        );
        assert_eq!(ring.load().active_overlay_bytes(), 600);
        ring.append_overlay(sized(400), None).unwrap();
        assert_eq!(ring.load().active_overlay_bytes(), 1_000);

        // The largest budget still refuses a sum that does not fit, and no budget refuses none.
        assert!(exceeds_budget(usize::MAX, usize::MAX));
        assert!(!exceeds_budget(usize::MAX - 1, usize::MAX));
        assert!(!exceeds_budget(usize::MAX, 0));
        assert!(exceeds_budget(11, 10) && !exceeds_budget(10, 10));
    }

    #[test]
    fn ring_window_keeps_the_sealed_prefix_inside_the_tip() {
        assert_eq!(floor_after_append(0, 1, 3), 0);
        assert_eq!(floor_after_append(0, 4, 3), 1);
        assert_eq!(floor_after_append(2, 4, 3), 2);
        assert_eq!(window_after_checkpoint(5, 3, 2), (3, 1));
        assert_eq!(window_after_checkpoint(5, 3, 5), (0, 0));
    }

    #[test]
    fn prefix_index_empty_single_boundary_and_dense_equivalence() {
        let owner = AccountHash(keccak256(b"test-owner"));
        let absent_owner = AccountHash(keccak256(b"absent-owner"));

        // Case 1: Empty overlay.
        let mut ov_empty = empty_overlay();
        ov_empty.build_range_indexes();
        assert!(ov_empty.accounts_d2_offsets.is_none());
        let empty_probes = vec![
            NibblePath::from_h256(&H256([0x00; 32])),
            NibblePath::from_h256(&H256([0xff; 32])),
            NibblePath::from_h256(&keccak256(b"probe-0")),
        ];
        check_all_depths_for_overlay(&ov_empty, owner, &empty_probes);

        // Case 2: Single account + single storage slot overlay (including min/max 0x00 & 0xff keys).
        for boundary_byte in [0x00u8, 0x5a, 0xff] {
            let mut ov1 = empty_overlay();
            let a = AccountHash(H256([boundary_byte; 32]));
            let s = SlotHash(H256([boundary_byte; 32]));
            ov1.accounts.insert(
                a,
                Some(FlatAccountRow {
                    storage_generation: 1,
                    account: AccountState {
                        nonce: 7,
                        ..AccountState::default()
                    },
                }),
            );
            ov1.storage_slots.insert(
                (owner, s),
                Some(FlatStorageRow {
                    storage_generation: 1,
                    value: U256::from_u64(42),
                }),
            );
            ov1.build_range_indexes();
            assert!(ov1.accounts_d2_offsets.is_none());
            let probes = vec![
                NibblePath::from_account(a),
                NibblePath::from_h256(&H256([0x00; 32])),
                NibblePath::from_h256(&H256([0xff; 32])),
            ];
            check_all_depths_for_overlay(&ov1, owner, &probes);
            assert!(ov1.storage_in_prefix(absent_owner, &probes[0]).is_empty());
        }

        // Case 3: Boundary counts around `ACCOUNTS_D2_OFFSET_THRESHOLD` (12 = no table, 13 = table).
        for count in [12usize, 13usize] {
            let mut ov = empty_overlay();
            let mut probes = Vec::new();
            for i in 0..count {
                let ah = AccountHash(keccak256(&(i as u64 + 1000).to_le_bytes()));
                let sh = SlotHash(keccak256(&(i as u64 + 2000).to_le_bytes()));
                ov.accounts.insert(
                    ah,
                    if i % 3 == 0 {
                        None
                    } else {
                        Some(FlatAccountRow {
                            storage_generation: 1,
                            account: AccountState {
                                nonce: i as u64,
                                ..AccountState::default()
                            },
                        })
                    },
                );
                ov.storage_slots.insert(
                    (owner, sh),
                    if i % 4 == 0 {
                        None
                    } else {
                        Some(FlatStorageRow {
                            storage_generation: 1,
                            value: U256::from_u64(i as u64 + 1),
                        })
                    },
                );
                probes.push(NibblePath::from_account(ah));
                probes.push(NibblePath::from_h256(&sh.0));
            }
            ov.build_range_indexes();
            assert_eq!(
                ov.accounts_d2_offsets.is_some(),
                count > ACCOUNTS_D2_OFFSET_THRESHOLD
            );
            check_all_depths_for_overlay(&ov, owner, &probes);
        }

        // Case 4: Dense overlay (500 uniform + 40 clustered sharing 16+ leading nibbles,
        // exercising >12 entries in a single D=2 bucket AND >16-nibble prefix disambiguation!).
        let mut ov_dense = empty_overlay();
        let mut dense_probes = Vec::new();
        for i in 0u64..500 {
            let ah = AccountHash(keccak256(&(i + 10_000).to_le_bytes()));
            ov_dense.accounts.insert(
                ah,
                Some(FlatAccountRow {
                    storage_generation: 1,
                    account: AccountState {
                        nonce: i,
                        ..AccountState::default()
                    },
                }),
            );
            if i < 40 {
                dense_probes.push(NibblePath::from_account(ah));
            }
        }
        let shared_top16: [u8; 8] = [0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89];
        for i in 0u64..40 {
            let ah = AccountHash(make_hash_with_prefix(&shared_top16, i + 50_000));
            ov_dense.accounts.insert(ah, None);
            dense_probes.push(NibblePath::from_account(ah));
            let sh = SlotHash(make_hash_with_prefix(&shared_top16, i + 60_000));
            ov_dense.storage_slots.insert(
                (owner, sh),
                Some(FlatStorageRow {
                    storage_generation: 2,
                    value: U256::from_u64(i + 1),
                }),
            );
            dense_probes.push(NibblePath::from_h256(&sh.0));
        }
        for i in 0u64..200 {
            let sh = SlotHash(keccak256(&(i + 70_000).to_le_bytes()));
            ov_dense.storage_slots.insert(
                (owner, sh),
                Some(FlatStorageRow {
                    storage_generation: 2,
                    value: U256::from_u64(i + 1),
                }),
            );
            if i < 30 {
                dense_probes.push(NibblePath::from_h256(&sh.0));
            }
        }
        ov_dense.build_range_indexes();
        assert!(ov_dense.accounts_d2_offsets.is_some());
        check_all_depths_for_overlay(&ov_dense, owner, &dense_probes);
    }

    #[test]
    fn read_chunks_match_raw_overlays_across_wipes_cuts_rollbacks_and_rebases() {
        use crate::codec::StorageAnchorLoc;
        use crate::key::{CompactAnchorPrefix, CompactPath, U256, keccak256};
        use crate::merkle_v2::{SmallRlp, SubtreeSummary};

        let disk = Arc::new(DiskVersion {
            generation: 1,
            block: BlockId {
                number: 0,
                hash: H256::ZERO,
                state_root: H256::ZERO,
            },
            physical_root: PageRef::NULL,
            merkle_root: PageRef::NULL,
            free_list_head: PageRef::NULL,
            next_id: 2,
        });
        let ring = ReorgRing::new(Arc::clone(&disk), 256, 0);

        let accts: Vec<AccountHash> = (0u64..8)
            .map(|i| AccountHash(keccak256(&(i + 100).to_le_bytes())))
            .collect();
        let slots: Vec<SlotHash> = (0u64..6)
            .map(|i| SlotHash(keccak256(&(i + 200).to_le_bytes())))
            .collect();
        let sprefixes: Vec<CompactAnchorPrefix> = (0u8..4)
            .map(|n| {
                CompactAnchorPrefix::from_nibble_path(
                    &NibblePath::from_nibbles(&[n, 1, 2]).unwrap(),
                )
                .unwrap()
            })
            .collect();
        let stor_prefixes: Vec<CompactAnchorPrefix> = (0u8..3)
            .map(|n| {
                CompactAnchorPrefix::from_nibble_path(&NibblePath::from_nibbles(&[n]).unwrap())
                    .unwrap()
            })
            .collect();

        let mk_summary = |seed: u64| SubtreeSummary::SingleLeaf {
            key: CompactPath::from_nibble_path(&NibblePath::from_h256(&keccak256(
                &seed.to_le_bytes(),
            )))
            .unwrap(),
            value_rlp: SmallRlp::from_slice(&seed.to_le_bytes()),
        };

        let make_block = |num: u64, parent_hash: H256, salt: u64| -> Arc<CommitOverlay> {
            let mut ov = empty_overlay();
            let h = keccak256(&[num.to_le_bytes(), salt.to_le_bytes()].concat());
            ov.block = BlockId {
                number: num,
                hash: h,
                state_root: h,
            };
            ov.parent = BlockId {
                number: num.saturating_sub(1),
                hash: parent_hash,
                state_root: parent_hash,
            };
            let gen_base = 10 + num;

            // Ordinary account update + cycling StorageAnchorLoc (including absent -> Unknown)
            let a0 = accts[(num as usize) % accts.len()];
            ov.accounts.insert(
                a0,
                Some(FlatAccountRow {
                    storage_generation: gen_base,
                    account: AccountState {
                        nonce: num + salt,
                        ..AccountState::default()
                    },
                }),
            );
            match num % 3 {
                0 => {
                    ov.account_anchor_locs
                        .insert(a0, StorageAnchorLoc::CoLocated);
                }
                1 => {
                    ov.account_anchor_locs
                        .insert(a0, StorageAnchorLoc::MerkleTree);
                }
                _ => {} // intentionally omitted -> Unknown
            }

            // Write slots across accounts
            for s_idx in 0..3 {
                let s = slots[(num as usize + s_idx) % slots.len()];
                let val = if (num + s_idx as u64).is_multiple_of(5) {
                    None
                } else {
                    Some(FlatStorageRow {
                        storage_generation: gen_base,
                        value: U256::from_u64(num * 100 + s_idx as u64 + salt + 1),
                    })
                };
                ov.storage_slots.insert((a0, s), val);
            }

            // Explicit wipe with same-layer post-wipe write on accts[1] every 11 blocks
            if num % 11 == 5 {
                let aw = accts[1];
                let wgen = 1000 + num;
                ov.wiped_owners.insert(aw, wgen);
                ov.accounts.insert(
                    aw,
                    Some(FlatAccountRow {
                        storage_generation: wgen,
                        account: AccountState {
                            nonce: num,
                            ..AccountState::default()
                        },
                    }),
                );
                // Same-block post-wipe write on slot 0 (must survive above barrier),
                // while older writes on slot 1..5 must be hidden by barrier.
                ov.storage_slots.insert(
                    (aw, slots[0]),
                    Some(FlatStorageRow {
                        storage_generation: wgen,
                        value: U256::from_u64(9000 + num),
                    }),
                );
                ov.storage_anchors
                    .insert((aw, stor_prefixes[0]), Some((wgen, mk_summary(5000 + num))));
            }
            // Subsequent block updates accts[1] without wiping (barrier must stay!)
            if num % 11 == 6 {
                let aw = accts[1];
                ov.accounts.insert(
                    aw,
                    Some(FlatAccountRow {
                        storage_generation: 1000 + num - 1,
                        account: AccountState {
                            nonce: num + 1,
                            ..AccountState::default()
                        },
                    }),
                );
                ov.storage_slots.insert(
                    (aw, slots[2]),
                    Some(FlatStorageRow {
                        storage_generation: 1000 + num - 1,
                        value: U256::from_u64(8000 + num),
                    }),
                );
            }

            // Account deletion on accts[2] followed by recreation 2 blocks later
            if num % 13 == 4 {
                let ad = accts[2];
                ov.accounts.insert(ad, None);
            } else if num % 13 == 6 {
                let ad = accts[2];
                let rgen = 2000 + num;
                ov.accounts.insert(
                    ad,
                    Some(FlatAccountRow {
                        storage_generation: rgen,
                        account: AccountState {
                            nonce: 1,
                            ..AccountState::default()
                        },
                    }),
                );
                ov.storage_slots.insert(
                    (ad, slots[1]),
                    Some(FlatStorageRow {
                        storage_generation: rgen,
                        value: U256::from_u64(7000 + num),
                    }),
                );
            }

            // Upper vs co-located anchor migration (delete in one tree, insert in the other)
            let sp = sprefixes[(num as usize) % sprefixes.len()];
            let stp = stor_prefixes[(num as usize) % stor_prefixes.len()];
            if num.is_multiple_of(2) {
                ov.state_anchors.insert(sp, Some(mk_summary(100 + num)));
                ov.state_anchors_colocated.insert(sp, None);
                ov.storage_anchors
                    .insert((a0, stp), Some((gen_base, mk_summary(300 + num))));
                ov.storage_anchors_colocated.insert((a0, stp), None);
                ov.state_anchors_l3
                    .push((sp.bucket_index(), mk_summary(100 + num)));
            } else {
                ov.state_anchors.insert(sp, None);
                ov.state_anchors_colocated
                    .insert(sp, Some(mk_summary(200 + num)));
                ov.storage_anchors.insert((a0, stp), None);
                ov.storage_anchors_colocated
                    .insert((a0, stp), Some((gen_base, mk_summary(400 + num))));
                ov.state_anchors_l3
                    .push((sp.bucket_index(), SubtreeSummary::Empty));
            }

            ov.build_range_indexes();
            ov.approx_bytes = ov.estimate_bytes();
            Arc::new(ov)
        };

        let assert_equiv_at_cut = |published: &Published, cut: usize, label: &str| {
            let raw = &published.overlays[..cut];
            let layers = || ReadLayers::new(&published.overlays, &published.chunks, 0..cut);
            let cum_bloom = (cut == published.tip)
                .then_some(published.bloom.as_deref())
                .flatten();

            for &a in &accts {
                assert_eq!(
                    lookup_account_in_layers(layers(), a),
                    lookup_account_in_overlays(raw, a),
                    "{label} cut={cut} account {a:?}"
                );
                assert_eq!(
                    lookup_account_anchor_loc_in_layers(layers(), cum_bloom, a),
                    lookup_account_anchor_loc_in_overlays(raw, cum_bloom, a),
                    "{label} cut={cut} loc {a:?}"
                );
                for &s in &slots {
                    assert_eq!(
                        lookup_storage_slot_in_layers(layers(), a, s),
                        lookup_storage_slot_in_overlays(raw, a, s),
                        "{label} cut={cut} slot ({a:?}, {s:?})"
                    );
                }
                for &stp in &stor_prefixes {
                    assert_eq!(
                        lookup_storage_anchor_in_layers_with_bloom(layers(), cum_bloom, a, stp),
                        lookup_storage_anchor_in_overlays_with_bloom(raw, cum_bloom, a, stp),
                        "{label} cut={cut} stor_anc ({a:?}, {stp:?})"
                    );
                    assert_eq!(
                        lookup_storage_anchor_colocated_in_layers_with_bloom(
                            layers(),
                            cum_bloom,
                            a,
                            stp
                        ),
                        lookup_storage_anchor_colocated_in_overlays_with_bloom(
                            raw, cum_bloom, a, stp
                        ),
                        "{label} cut={cut} stor_coloc ({a:?}, {stp:?})"
                    );
                }
            }
            for &sp in &sprefixes {
                assert_eq!(
                    lookup_state_anchor_in_layers_with_bloom(layers(), cum_bloom, sp),
                    lookup_state_anchor_in_overlays_with_bloom(raw, cum_bloom, sp),
                    "{label} cut={cut} state_anc {sp:?}"
                );
                assert_eq!(
                    lookup_state_anchor_colocated_in_layers_with_bloom(layers(), cum_bloom, sp),
                    lookup_state_anchor_colocated_in_overlays_with_bloom(raw, cum_bloom, sp),
                    "{label} cut={cut} state_coloc {sp:?}"
                );
            }

            // Verify forward prefix-index merge parity (storage_in_prefix + barrier)
            let empty_pfx = NibblePath::empty();
            for &a in &accts {
                let mut map_chunked: HashMap<NibblePath, Option<FlatStorageRow>, FastBuildHasher> =
                    HashMap::with_hasher(FastBuildHasher);
                for layer in layers() {
                    if !layer.bloom.might_contain_storage_owner(a) {
                        continue;
                    }
                    if layer.bloom.might_contain_wiped(a)
                        && (layer.wiped_owners.contains_key(&a)
                            || matches!(layer.accounts.get(&a), Some(None)))
                    {
                        map_chunked.clear();
                    }
                    for &(sp, r) in layer.storage_in_prefix(a, &empty_pfx) {
                        map_chunked.insert(sp, r);
                    }
                }
                let mut map_raw: HashMap<NibblePath, Option<FlatStorageRow>, FastBuildHasher> =
                    HashMap::with_hasher(FastBuildHasher);
                for layer in raw {
                    if !layer.bloom.might_contain_storage_owner(a) {
                        continue;
                    }
                    if layer.bloom.might_contain_wiped(a)
                        && (layer.wiped_owners.contains_key(&a)
                            || matches!(layer.accounts.get(&a), Some(None)))
                    {
                        map_raw.clear();
                    }
                    for &(sp, r) in layer.storage_in_prefix(a, &empty_pfx) {
                        map_raw.insert(sp, r);
                    }
                }
                assert_eq!(map_chunked, map_raw, "{label} cut={cut} prefix slots {a:?}");
            }

            // Verify checkpoint v6 fold parity using `cover_prefix(cut)` vs raw overlays!
            let (cover, _, _) = published.cover_prefix(cut);
            let fold_chunked = fold_overlays_for_checkpoint_v6(&cover);
            let fold_raw = fold_overlays_for_checkpoint_v6(raw);
            assert_eq!(fold_chunked.0, fold_raw.0, "{label} cut={cut} wiped_owners");
            assert_eq!(fold_chunked.1, fold_raw.1, "{label} cut={cut} flat_ops");
            assert_eq!(fold_chunked.2, fold_raw.2, "{label} cut={cut} merkle_ops");
            // Also verify `fold_checkpoint_delta_v6` flat accounts/slots match raw!
            let delta_chunked = fold_checkpoint_delta_v6(&cover, true, true);
            let delta_raw = fold_checkpoint_delta_v6(raw, true, true);
            assert_eq!(delta_chunked.wiped_owners, delta_raw.wiped_owners);
            assert_eq!(delta_chunked.flat_ops, delta_raw.flat_ops);
            assert_eq!(delta_chunked.merkle_ops, delta_raw.merkle_ops);
            assert_eq!(delta_chunked.accounts, delta_raw.accounts);
            assert_eq!(delta_chunked.storage_by_owner, delta_raw.storage_by_owner);
        };

        let mut parent = H256::ZERO;
        for n in 1..=75 {
            let ov = make_block(n, parent, 0);
            parent = ov.block.hash;
            ring.append_overlay(ov, None).unwrap();
        }

        // Wait up to 2s for both 32-block chunks `[0..32)` and `[32..64)` to finish folding.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let pinned_75 = ring.load();
        assert_eq!(pinned_75.chunks.len(), 2);
        while pinned_75
            .chunks
            .iter()
            .any(|c| c.slot.ready.get().is_none())
        {
            assert!(
                std::time::Instant::now() < deadline,
                "background chunk worker did not complete chunks in time"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(
            ring.live_chunk_bytes
                .load(std::sync::atomic::Ordering::Relaxed)
                > 0
        );
        // Verify cover actually compressed 75 raw overlays into 2 chunks + 11 tail = 13 layers!
        let (cover_75, folded_75, raw_75) = pinned_75.cover_prefix(75);
        assert_eq!(cover_75.len(), 2 + (75 - 64));
        assert_eq!((folded_75, raw_75), (2, 11));

        for cut in [0, 1, 31, 32, 33, 63, 64, 65, 75] {
            assert_equiv_at_cut(&pinned_75, cut, "initial_75");
        }

        // Rollback across chunk boundary (75 -> 50): must keep [0..32) and drop [32..64).
        ring.rollback(25).unwrap();
        let after_rb = ring.load();
        assert_eq!(after_rb.tip, 50);
        assert_eq!(after_rb.chunks.len(), 1);
        assert_eq!((after_rb.chunks[0].start, after_rb.chunks[0].end), (0, 32));
        for cut in [0, 31, 32, 33, 50] {
            assert_equiv_at_cut(&after_rb, cut, "after_rb_50");
        }

        // Re-append 20 divergent blocks (salt = 999) to form a fresh `[32..64)` chunk.
        let mut parent2 = after_rb.head_block().hash;
        for n in 51..=70 {
            let ov = make_block(n, parent2, 999);
            parent2 = ov.block.hash;
            ring.append_overlay(ov, None).unwrap();
        }
        let after_replay = ring.load();
        assert_eq!(after_replay.chunks.len(), 2);
        let replay_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while after_replay
            .chunks
            .iter()
            .any(|c| c.slot.ready.get().is_none())
        {
            assert!(
                std::time::Instant::now() < replay_deadline,
                "post-rollback replay chunk worker did not complete in time: spans={:?}",
                after_replay.chunks
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        for cut in [31, 32, 33, 63, 64, 70] {
            assert_equiv_at_cut(&after_replay, cut, "after_replay_70");
        }
        // Pinned pre-rollback snapshot must STILL match its exact original 75 blocks!
        assert_equiv_at_cut(&pinned_75, 75, "pinned_75_after_replay");

        // Unaligned partial rebase (`sealed_count = 17`): drops `[0..32)` and shifts `[32..64)` -> `[15..47)`.
        let seal_17_hash = after_replay.overlays[16].block.hash;
        ring.seal_only_through(seal_17_hash).unwrap();
        ring.rebase_after_checkpoint(Arc::clone(&disk), 17, None, None, None, None);
        let after_rebase = ring.load();
        assert_eq!(after_rebase.tip, 53);
        assert_eq!(after_rebase.chunks.len(), 1);
        assert_eq!(
            (after_rebase.chunks[0].start, after_rebase.chunks[0].end),
            (15, 47)
        );
        for cut in [0, 14, 15, 16, 46, 47, 48, 53] {
            assert_equiv_at_cut(&after_rebase, cut, "after_unaligned_rebase_17");
        }

        // Rebase all remaining overlays and drop snapshots -> live_chunk_bytes must drop back to 0.
        let seal_all = after_rebase.head_block().hash;
        ring.seal_only_through(seal_all).unwrap();
        ring.rebase_after_checkpoint(Arc::clone(&disk), 53, None, None, None, None);
        drop(cover_75);
        drop(pinned_75);
        drop(after_rb);
        drop(after_replay);
        drop(after_rebase);
        assert_eq!(
            ring.live_chunk_bytes
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
    }

    #[test]
    fn chunk_retry_recovers_after_budget_pressure_and_lease_tracks_payload_lifetime() {
        let base_disk = Arc::new(DiskVersion {
            generation: 1,
            block: BlockId::default(),
            physical_root: crate::page::PageRef::NULL,
            merkle_root: crate::page::PageRef::NULL,
            free_list_head: crate::page::PageRef::NULL,
            next_id: 2,
        });
        let ring = ReorgRing::new(Arc::clone(&base_disk), 256, 256 * 1024 * 1024);

        // Simulate saturated budget during initial append so both chunks skip cleanly and stay IDLE.
        ring.live_chunk_bytes.store(
            ring.chunk_budget_bytes,
            std::sync::atomic::Ordering::Relaxed,
        );
        let mut parent = BlockId::default();
        for n in 1..=64u64 {
            let mut ov = empty_overlay();
            ov.block = BlockId {
                number: n,
                hash: keccak256(&n.to_le_bytes()),
                state_root: keccak256(&(n + 10_000).to_le_bytes()),
            };
            ov.parent = parent;
            parent = ov.block;
            let acct = AccountHash(keccak256(&[n as u8; 8]));
            ov.accounts.insert(
                acct,
                Some(FlatAccountRow {
                    account: AccountState {
                        nonce: n,
                        balance: U256::from_u64(n * 10),
                        storage_root: crate::key::EMPTY_TRIE_HASH,
                        code_hash: crate::key::EMPTY_KECCAK_HASH,
                    },
                    storage_generation: 1,
                }),
            );
            ov.build_range_indexes();
            ov.approx_bytes = ov.estimate_bytes();
            ring.append_overlay(Arc::new(ov), None).unwrap();
        }
        let before = ring.load();
        assert_eq!(before.chunks.len(), 2);
        assert!(before.chunks[0].slot.is_idle());
        assert!(before.chunks[1].slot.is_idle());

        // Free budget and rebase the first 32 blocks: surviving chunk [0..32) MUST retry and fold!
        ring.live_chunk_bytes
            .store(0, std::sync::atomic::Ordering::Relaxed);
        ring.seal_only_through(before.overlays[31].block.hash)
            .unwrap();
        ring.rebase_after_checkpoint(Arc::clone(&base_disk), 32, None, None, None, None);
        drop(before);

        let after_reb = ring.load();
        assert_eq!(after_reb.chunks.len(), 1);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while after_reb.chunks[0].slot.ready.get().is_none() {
            assert!(
                std::time::Instant::now() < deadline,
                "surviving idle chunk must fold automatically after rebase frees budget"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        // Pin folded overlay via cover_prefix, then rebase & drop ChunkSlot: live_chunk_bytes MUST
        // stay > 0 until the pinned folded overlay itself drops!
        let (pinned_cover, f_cnt, r_cnt) = after_reb.cover_prefix(32);
        assert_eq!((f_cnt, r_cnt), (1, 0));
        ring.seal_only_through(after_reb.overlays[31].block.hash)
            .unwrap();
        ring.rebase_after_checkpoint(Arc::clone(&base_disk), 32, None, None, None, None);
        drop(after_reb);
        assert!(
            ring.live_chunk_bytes() > 0,
            "ChunkByteLease must keep live_chunk_bytes > 0 while pinned cover retains folded payload"
        );
        drop(pinned_cover);
        assert_eq!(
            ring.live_chunk_bytes(),
            0,
            "ChunkByteLease must release live_chunk_bytes back to 0 once final payload Arc drops"
        );
    }


    #[test]
    fn wide_flat_overlay_bloom_zero_false_negatives_and_low_fpr_at_128_blocks() {
        let mut wide = WideFlatOverlayBloom::default();
        let mut inserted_accts = Vec::with_capacity(4_000);
        let mut inserted_slots = Vec::with_capacity(20_000);
        for i in 0u64..4_000 {
            let a = AccountHash(keccak256(&[&b"wa"[..], &i.to_le_bytes()].concat()));
            wide.insert_account(a);
            inserted_accts.push(a);
        }
        let owner = inserted_accts[0];
        for i in 0u64..20_000 {
            let s = SlotHash(keccak256(&[&b"ws"[..], &i.to_le_bytes()].concat()));
            wide.insert_slot(owner, s);
            inserted_slots.push(s);
        }
        for &a in &inserted_accts {
            assert!(
                wide.might_contain_account(a),
                "zero false negatives for accounts"
            );
        }
        for &s in &inserted_slots {
            assert!(
                wide.might_contain_slot(owner, s),
                "zero false negatives for slots"
            );
        }
        let mut acct_fp = 0usize;
        let mut slot_fp = 0usize;
        for i in 0u64..10_000 {
            let a = AccountHash(keccak256(&[&b"neg_a"[..], &i.to_le_bytes()].concat()));
            if wide.might_contain_account(a) {
                acct_fp += 1;
            }
            let s = SlotHash(keccak256(&[&b"neg_s"[..], &i.to_le_bytes()].concat()));
            if wide.might_contain_slot(owner, s) {
                slot_fp += 1;
            }
        }
        assert!(acct_fp < 50, "account FPR too high: {acct_fp}/10000");
        assert!(slot_fp < 50, "slot FPR too high: {slot_fp}/10000");
    }

    #[test]
    fn wide_flat_bloom_rebase_races_append_rollback_and_divergent_fork_without_false_negatives() {
        use crate::EMPTY_TRIE_HASH;
        let mk_disk = |num: u64| {
            Arc::new(DiskVersion {
                generation: num + 1,
                block: BlockId {
                    number: num,
                    hash: keccak256(&num.to_le_bytes()),
                    state_root: EMPTY_TRIE_HASH,
                },
                physical_root: PageRef::new(2, num + 1),
                merkle_root: PageRef::NULL,
                free_list_head: PageRef::NULL,
                next_id: 3,
            })
        };
        let mk_overlay = |num: u64, parent: BlockId, tag: u8| {
            let acct = AccountHash(keccak256(&[b'a', num as u8, tag]));
            let slot = SlotHash(keccak256(&[b's', num as u8, tag]));
            let mut ov = empty_overlay();
            ov.block = BlockId {
                number: num,
                hash: keccak256(&[num as u8, tag]),
                state_root: EMPTY_TRIE_HASH,
            };
            ov.parent = parent;
            ov.accounts.insert(
                acct,
                Some(FlatAccountRow {
                    storage_generation: 1,
                    account: AccountState {
                        nonce: num,
                        balance: U256::from_u64(num),
                        ..AccountState::default()
                    },
                }),
            );
            ov.storage_slots.insert(
                (acct, slot),
                Some(FlatStorageRow {
                    storage_generation: 1,
                    value: U256::from_u64(num + 1),
                }),
            );
            ov.bloom.insert_account(acct);
            ov.bloom.insert_slot(acct, slot);
            (Arc::new(ov), acct, slot)
        };

        // 1. Concurrent append after precomputation: rebase retains conservative superset covering new block.
        let disk0 = mk_disk(0);
        let ring = ReorgRing::new(Arc::clone(&disk0), 16, 0);
        let (ov1, _a1, _s1) = mk_overlay(1, disk0.block, 1);
        let (b1, _) = ring.append_overlay(Arc::clone(&ov1), None).unwrap();
        let (ov2, a2, s2) = mk_overlay(2, b1, 1);
        let (b2, _) = ring.append_overlay(Arc::clone(&ov2), None).unwrap();
        ring.seal_only_through(b1.hash).unwrap();
        let pre_pub = ring.load();
        let pre_incs = pre_pub.overlay_incarnations[1..pre_pub.tip].to_vec();
        let pre_wide = WideFlatOverlayBloom::from_overlays(&pre_pub.overlays[1..pre_pub.tip])
            .map(|b| (pre_incs, b));
        // Concurrent append of block 3 before rebase!
        let (ov3, a3, s3) = mk_overlay(3, b2, 1);
        ring.append_overlay(Arc::clone(&ov3), None).unwrap();
        ring.rebase_after_checkpoint(mk_disk(1), 1, None, None, pre_wide, None);
        let p = ring.load();
        let wb = p.wide_flat_bloom.as_deref().expect("wide bloom present");
        assert!(wb.might_contain_account(a2));
        assert!(wb.might_contain_slot(a2, s2));
        assert!(wb.might_contain_account(a3));
        assert!(wb.might_contain_slot(a3, s3));

        // 2. Concurrent rollback + divergent fork after precomputation: rebase still covers fork!
        let disk1 = mk_disk(1);
        let ring2 = ReorgRing::new(Arc::clone(&disk1), 16, 0);
        let (f1, _, _) = mk_overlay(2, disk1.block, 2);
        let (fb1, _) = ring2.append_overlay(Arc::clone(&f1), None).unwrap();
        let (f2, _, _) = mk_overlay(3, fb1, 2);
        ring2.append_overlay(Arc::clone(&f2), None).unwrap();
        ring2.seal_only_through(fb1.hash).unwrap();
        let pre2 = ring2.load();
        let pre2_incs = pre2.overlay_incarnations[1..pre2.tip].to_vec();
        let pre2_wide = WideFlatOverlayBloom::from_overlays(&pre2.overlays[1..pre2.tip])
            .map(|b| (pre2_incs, b));
        // Roll back block 3 and append divergent fork block 3'!
        ring2.rollback(1).unwrap();
        let (f2_alt, a_alt, s_alt) = mk_overlay(3, fb1, 9);
        ring2.append_overlay(Arc::clone(&f2_alt), None).unwrap();
        ring2.rebase_after_checkpoint(mk_disk(2), 1, None, None, pre2_wide, None);
        let p2 = ring2.load();
        let wb2 = p2.wide_flat_bloom.as_deref().expect("wide bloom present");
        assert!(wb2.might_contain_account(a_alt));
        assert!(wb2.might_contain_slot(a_alt, s_alt));
    }

    #[test]
    fn overlay_tip_index_matches_linear_overlay_scans_across_stride_wipes_rollback_and_rebase() {
        use crate::EMPTY_TRIE_HASH;
        use crate::key::{CompactAnchorPrefix, CompactPath, NibblePath};
        use crate::merkle_v2::{MptChildRef, SubtreeSummary};

        let mk_disk = |num: u64| {
            Arc::new(DiskVersion {
                generation: num + 1,
                block: BlockId {
                    number: num,
                    hash: keccak256(&[b'd', num as u8]),
                    state_root: EMPTY_TRIE_HASH,
                },
                physical_root: PageRef::new(2, num + 1),
                merkle_root: PageRef::NULL,
                free_list_head: PageRef::NULL,
                next_id: 3,
            })
        };
        let mk_summary = |tag: u8| SubtreeSummary::BranchAt {
            branch_path: CompactPath::empty(),
            branch_ref: MptChildRef::Hash(keccak256(&[b'm', tag])),
        };

        let acct_a = AccountHash(keccak256(b"tip_acct_a"));
        let acct_b = AccountHash(keccak256(b"tip_acct_b"));
        let slot_1 = SlotHash(keccak256(b"tip_slot_1"));
        let slot_2 = SlotHash(keccak256(b"tip_slot_2"));
        let st_pfx = CompactAnchorPrefix::from_path_prefix(
            &NibblePath::from_h256(&acct_a.0),
            4,
        );
        let stor_pfx = CompactAnchorPrefix::from_path_prefix(
            &NibblePath::from_h256(&slot_1.0),
            2,
        );

        let disk0 = mk_disk(0);
        let ring = ReorgRing::new(Arc::clone(&disk0), 64, 0);
        let mut parent = disk0.block;

        for step in 1u64..=20 {
            let mut ov = empty_overlay();
            ov.block = BlockId {
                number: step,
                hash: keccak256(&[b'b', step as u8]),
                state_root: EMPTY_TRIE_HASH,
            };
            ov.parent = parent;
            let acct = if step % 2 == 0 { acct_a } else { acct_b };
            let slot = if step % 3 == 0 { slot_2 } else { slot_1 };
            ov.accounts.insert(
                acct,
                Some(FlatAccountRow {
                    storage_generation: step,
                    account: AccountState {
                        nonce: step,
                        balance: U256::from_u64(step),
                        ..AccountState::default()
                    },
                }),
            );
            ov.bloom.insert_account(acct);
            if step == 9 {
                // Wipe acct_a and write a fresh anchor in the SAME overlay (post-wipe-before-barrier!).
                ov.wiped_owners.insert(acct_a, step);
                ov.bloom.insert_wiped(acct_a);
                ov.storage_anchors
                    .insert((acct_a, stor_pfx), Some((step, mk_summary(step as u8))));
                ov.bloom.insert_storage_anchor(acct_a, stor_pfx);
            } else if step == 14 {
                // Pure wipe without post-wipe anchor (must barrier older anchors).
                ov.wiped_owners.insert(acct_b, step);
                ov.bloom.insert_wiped(acct_b);
            } else {
                ov.storage_slots.insert(
                    (acct, slot),
                    Some(FlatStorageRow {
                        storage_generation: step,
                        value: U256::from_u64(step * 10),
                    }),
                );
                ov.bloom.insert_slot(acct, slot);
                if step % 4 == 0 {
                    ov.state_anchors.insert(st_pfx, Some(mk_summary(step as u8)));
                    ov.bloom.insert_state_anchor(st_pfx);
                }
                if step % 5 == 0 {
                    ov.storage_anchors_colocated
                        .insert((acct_a, stor_pfx), Some((step, mk_summary(step as u8))));
                    ov.bloom.insert_storage_anchor(acct_a, stor_pfx);
                }
            }
            ov.build_range_indexes();
            let ov = Arc::new(ov);

            let (blk, _) = ring.append_overlay(ov, None).unwrap();
            parent = blk;

            let post_pub = ring.load();
            if post_pub.tip >= TIP_INDEX_STRIDE
                && post_pub.tip.saturating_sub(post_pub.tip_index_base_len) >= TIP_INDEX_STRIDE
            {
                let target_len = post_pub.tip.min(TIP_INDEX_MAX_OVERLAYS);
                let idx = if let Some(ref cur) = post_pub.tip_index
                    && post_pub.tip_index_base_len <= target_len
                {
                    let mut cloned = (**cur).clone();
                    for i in post_pub.tip_index_base_len..target_len {
                        cloned.add_overlay(i, &post_pub.overlays[i]);
                    }
                    cloned
                } else {
                    let mut fresh = OverlayTipIndex::default();
                    for i in 0..target_len {
                        fresh.add_overlay(i, &post_pub.overlays[i]);
                    }
                    fresh
                };
                assert!(
                    ring.install_tip_index(
                        post_pub.disk_incarnation,
                        target_len,
                        post_pub.incarnation_at(target_len),
                        Arc::new(idx),
                    )
                    .is_some()
                );
            }

            // Verify tip_index matches brute-force scan across [0..tip_index_base_len).
            let p = ring.load();
            if let Some(ref idx) = p.tip_index {
                let base = p.tip_index_base_len;
                assert!(base <= p.tip);
                assert!(p.tip - base < TIP_INDEX_STRIDE);
                for acct_chk in [acct_a, acct_b] {
                    let expected_wipe = (0..base)
                        .rev()
                        .find(|&i| {
                            p.overlays[i].wiped_owners.contains_key(&acct_chk)
                                || matches!(p.overlays[i].accounts.get(&acct_chk), Some(None))
                        });
                    assert_eq!(idx.wiped_overlay_idx(acct_chk), expected_wipe);

                    let expected_sa = (0..base)
                        .rev()
                        .find(|&i| p.overlays[i].storage_anchors.contains_key(&(acct_chk, stor_pfx)));
                    assert_eq!(idx.storage_anchor_idx(acct_chk, stor_pfx), expected_sa);

                    let expected_coloc = (0..base)
                        .rev()
                        .find(|&i| {
                            p.overlays[i]
                                .storage_anchors_colocated
                                .contains_key(&(acct_chk, stor_pfx))
                        });
                    assert_eq!(
                        idx.storage_anchor_colocated_idx(acct_chk, stor_pfx),
                        expected_coloc
                    );

                    let expected_owner_mask = (0..base).fold([0u64; 4], |mut m, i| {
                        let o = &p.overlays[i];
                        if o.storage_by_account
                            .get(&acct_chk)
                            .is_some_and(|s| !s.entries.is_empty())
                        {
                            m[i >> 6] |= 1u64 << (i & 63);
                        }
                        m
                    });
                    assert_eq!(
                        idx.storage_owner_mask(acct_chk).unwrap_or([0; 4]),
                        expected_owner_mask
                    );
                }
                let expected_state_a = (0..base)
                    .rev()
                    .find(|&i| p.overlays[i].state_anchors.contains_key(&st_pfx));
                assert_eq!(idx.state_anchor_idx(st_pfx), expected_state_a);
            }
        }

        // At tip == 20, tip_index_base_len should be 16 (rebuilt at 8 and 16).
        let p20 = ring.load();
        assert_eq!(p20.tip, 20);
        assert_eq!(p20.tip_index_base_len, 16);
        assert!(p20.tip_index.is_some());

        // Rollback 2 blocks (tip = 18 >= 16): tip_index retained!
        ring.rollback(2).unwrap();
        let p18 = ring.load();
        assert_eq!(p18.tip, 18);
        assert_eq!(p18.tip_index_base_len, 16);
        assert!(p18.tip_index.is_some());

        // Rollback 4 more blocks (tip = 14 < 16): tip_index safely invalidated to None!
        ring.rollback(4).unwrap();
        let p14 = ring.load();
        assert_eq!(p14.tip, 14);
        assert_eq!(p14.tip_index_base_len, 0);
        assert!(p14.tip_index.is_none());

        // Rebase after checkpoint racing a concurrent append: tail_inc check preserves index!
        let seal_hash = p14.overlays[1].block.hash;
        ring.seal_only_through(seal_hash).unwrap();
        let pre_reb = ring.load();
        let kept = &pre_reb.overlays[2..pre_reb.tip];
        let pre_incs = pre_reb.overlay_incarnations[2..pre_reb.tip].to_vec();
        let (base_len, built_idx) = OverlayTipIndex::from_overlays(kept).unwrap();
        let pre_idx = (pre_incs, base_len, built_idx);
        // Concurrent append of block 15 while checkpoint runs!
        let mut ov15 = empty_overlay();
        ov15.block = BlockId {
            number: 15,
            hash: keccak256(b"race_blk_15"),
            state_root: EMPTY_TRIE_HASH,
        };
        ov15.parent = pre_reb.head_block();
        ov15.accounts.insert(
            acct_a,
            Some(FlatAccountRow {
                storage_generation: 99,
                account: AccountState {
                    nonce: 99,
                    ..AccountState::default()
                },
            }),
        );
        ov15.bloom.insert_account(acct_a);
        ov15.build_range_indexes();
        ring.append_overlay(Arc::new(ov15), None).unwrap();

        // Stale disk_inc or stale target_inc must be rejected by install_tip_index!
        let stale_snap = ring.load();
        let (_, dummy_idx) = OverlayTipIndex::from_overlays(&stale_snap.overlays[..stale_snap.tip]).unwrap();
        assert!(
            ring.install_tip_index(
                stale_snap.disk_incarnation + 999,
                stale_snap.tip,
                stale_snap.head_incarnation(),
                Arc::clone(&dummy_idx),
            )
            .is_none()
        );
        assert!(
            ring.install_tip_index(
                stale_snap.disk_incarnation,
                stale_snap.tip,
                stale_snap.head_incarnation() + 999,
                dummy_idx,
            )
            .is_none()
        );

        ring.rebase_after_checkpoint(mk_disk(2), 2, None, None, None, Some(pre_idx));
        let post = ring.load();
        assert_eq!(post.tip, kept.len() + 1);
        assert_eq!(post.tip_index_base_len, kept.len());
        assert!(post.tip_index.is_some());
        assert!(post.tip_tail_bloom.as_deref().unwrap().might_contain_account(acct_a));

        // Now race rebase with a divergent rollback (tail_inc mismatch) -> safely falls back to None!
        let seal2 = post.overlays[0].block.hash;
        ring.seal_only_through(seal2).unwrap();
        let pre_reb2 = ring.load();
        let kept2 = &pre_reb2.overlays[1..pre_reb2.tip];
        let pre_incs2 = pre_reb2.overlay_incarnations[1..pre_reb2.tip].to_vec();
        let (base_len2, built_idx2) = OverlayTipIndex::from_overlays(kept2).unwrap();
        let stale_pre_idx = (pre_incs2, base_len2, built_idx2);
        ring.rollback(1).unwrap();
        let mut alt = empty_overlay();
        alt.block = BlockId {
            number: 15,
            hash: keccak256(b"alt_blk_15"),
            state_root: EMPTY_TRIE_HASH,
        };
        alt.parent = ring.load().head_block();
        ring.append_overlay(Arc::new(alt), None).unwrap();
        ring.rebase_after_checkpoint(mk_disk(3), 1, None, None, None, Some(stale_pre_idx));
        let post2 = ring.load();
        assert!(post2.tip_index.is_none());
        assert_eq!(post2.tip_index_base_len, 0);
    }

    #[test]
    fn overlay_tip_index_d2_d3_prefix_and_slot_masks_match_linear_scans() {
        let acct = AccountHash(keccak256(b"tip-d2-d3-acct"));
        let mk_slot = |n0: u8, n1: u8, n2: u8, tag: u8| {
            let mut b = keccak256(&[n0, n1, n2, tag]).0;
            b[0] = (n0 << 4) | n1;
            b[1] = (n2 << 4) | (b[1] & 0x0f);
            SlotHash(H256(b))
        };
        let s_a = mk_slot(0x1, 0x2, 0x3, 1);
        let s_b = mk_slot(0x1, 0x2, 0x4, 2);
        let s_c = mk_slot(0x1, 0x5, 0x6, 3);
        let s_miss = mk_slot(0x1, 0x2, 0xf, 9);

        // Mix indexed (`storage_by_account`) AND unindexed (`storage_slots`-only) overlays!
        let mut ov0 = empty_overlay();
        ov0.storage_slots.insert(
            (acct, s_a),
            Some(FlatStorageRow {
                storage_generation: 1,
                value: U256::from_u64(11),
            }),
        );
        ov0.build_range_indexes();

        let mut ov1 = empty_overlay();
        ov1.storage_slots.insert(
            (acct, s_b),
            Some(FlatStorageRow {
                storage_generation: 1,
                value: U256::from_u64(22),
            }),
        );
        // Deliberately do NOT call `build_range_indexes()` on `ov1` to test the `storage_slots` fallback!

        let mut ov2 = empty_overlay();
        ov2.storage_slots.insert(
            (acct, s_c),
            Some(FlatStorageRow {
                storage_generation: 1,
                value: U256::from_u64(33),
            }),
        );
        ov2.storage_slots.insert(
            (acct, s_a),
            Some(FlatStorageRow {
                storage_generation: 1,
                value: U256::from_u64(44),
            }),
        );
        ov2.build_range_indexes();

        let overlays = vec![Arc::new(ov0), Arc::new(ov1), Arc::new(ov2)];
        let (base_len, tip_idx) = OverlayTipIndex::from_overlays(&overlays).unwrap();
        assert_eq!(base_len, 3);

        // D=0 matches all 3 overlays (bits 0,1,2 = 0b111)
        assert_eq!(
            tip_idx.storage_owner_prefix_mask(acct, &NibblePath::empty()),
            Some([0b111, 0, 0, 0])
        );
        // D=1 `0x1` matches all 3 overlays
        assert_eq!(
            tip_idx.storage_owner_prefix_mask(acct, &NibblePath::from_nibbles(&[0x1]).unwrap()),
            Some([0b111, 0, 0, 0])
        );
        // D=2 `0x12` matches all 3 overlays (ov0: 0x123, ov1: 0x124, ov2: 0x123)
        assert_eq!(
            tip_idx.storage_owner_prefix_mask(acct, &NibblePath::from_nibbles(&[0x1, 0x2]).unwrap()),
            Some([0b111, 0, 0, 0])
        );
        // D=2 `0x15` matches ONLY overlay 2 (bit 2 = 0b100)
        assert_eq!(
            tip_idx.storage_owner_prefix_mask(acct, &NibblePath::from_nibbles(&[0x1, 0x5]).unwrap()),
            Some([0b100, 0, 0, 0])
        );
        // D=3 `0x123` matches ONLY overlays 0 and 2 (0b101) — excludes overlay 1!
        assert_eq!(
            tip_idx.storage_owner_prefix_mask(
                acct,
                &NibblePath::from_nibbles(&[0x1, 0x2, 0x3]).unwrap()
            ),
            Some([0b101, 0, 0, 0])
        );
        // D=4 `0x124a` uses D=3 `0x124` -> matches ONLY overlay 1 (0b010)!
        assert_eq!(
            tip_idx.storage_owner_prefix_mask(
                acct,
                &NibblePath::from_nibbles(&[0x1, 0x2, 0x4, 0xa]).unwrap()
            ),
            Some([0b010, 0, 0, 0])
        );
        // Slot lookups use D=3: s_a -> 0b101, s_b -> 0b010, s_c -> 0b100, s_miss -> None!
        assert_eq!(tip_idx.storage_owner_slot_mask(acct, s_a), Some([0b101, 0, 0, 0]));
        assert_eq!(tip_idx.storage_owner_slot_mask(acct, s_b), Some([0b010, 0, 0, 0]));
        assert_eq!(tip_idx.storage_owner_slot_mask(acct, s_c), Some([0b100, 0, 0, 0]));
        assert_eq!(tip_idx.storage_owner_slot_mask(acct, s_miss), None);

        // Verify exact 256-bit word boundaries (positions 0, 63, 64, 127, 128, 191, 192, 255)
        // for D=2 and D=3 masks + tombstones!
        let boundary_positions: &[usize] = &[0, 63, 64, 127, 128, 191, 192, 255];
        let mut full_256: Vec<Arc<CommitOverlay>> = Vec::with_capacity(256);
        let mut expected_b2 = [0u64; 4];
        let mut expected_b3 = [0u64; 4];
        for i in 0..256usize {
            let mut ov = empty_overlay();
            if boundary_positions.contains(&i) {
                // Alternate live value & deletion tombstone (`None`) so both are indexed!
                let val = (i % 2 == 0).then_some(FlatStorageRow {
                    storage_generation: 1,
                    value: U256::from_u64(i as u64 + 1),
                });
                ov.storage_slots.insert((acct, s_a), val);
                if i % 3 != 0 {
                    ov.build_range_indexes();
                }
                expected_b2[i >> 6] |= 1u64 << (i & 63);
                expected_b3[i >> 6] |= 1u64 << (i & 63);
            }
            full_256.push(Arc::new(ov));
        }
        let (bl256, idx256) = OverlayTipIndex::from_overlays(&full_256).unwrap();
        assert_eq!(bl256, 256);
        assert_eq!(
            idx256.storage_owner_prefix_mask(acct, &NibblePath::from_nibbles(&[0x1, 0x2]).unwrap()),
            Some(expected_b2)
        );
        assert_eq!(
            idx256.storage_owner_prefix_mask(
                acct,
                &NibblePath::from_nibbles(&[0x1, 0x2, 0x3]).unwrap()
            ),
            Some(expected_b3)
        );
        assert_eq!(idx256.storage_owner_slot_mask(acct, s_a), Some(expected_b3));
        assert_eq!(idx256.storage_owner_slot_mask(acct, s_b), None);
    }

    #[test]
    fn checkpoint_pacing_batches_by_blocks_dirty_bytes_and_interval() {
        use crate::EMPTY_TRIE_HASH;
        let disk0 = Arc::new(DiskVersion {
            generation: 1,
            block: BlockId {
                number: 0,
                hash: H256::ZERO,
                state_root: EMPTY_TRIE_HASH,
            },
            physical_root: PageRef::new(2, 1),
            merkle_root: PageRef::NULL,
            free_list_head: PageRef::NULL,
            next_id: 3,
        });

        let make_ov = |n: u64, approx_bytes: usize| -> Arc<CommitOverlay> {
            let mut h = [0u8; 32];
            h[0..8].copy_from_slice(&n.to_le_bytes());
            let mut p = [0u8; 32];
            p[0..8].copy_from_slice(&n.saturating_sub(1).to_le_bytes());
            let mut ov = empty_overlay();
            ov.block = BlockId {
                number: n,
                hash: H256::from_bytes(h),
                state_root: H256::from_bytes(h),
            };
            ov.parent = if n == 1 {
                disk0.block
            } else {
                BlockId {
                    number: n - 1,
                    hash: H256::from_bytes(p),
                    state_root: H256::from_bytes(p),
                }
            };
            ov.approx_bytes = approx_bytes;
            Arc::new(ov)
        };

        // 1. Block-count batching (`max_window = 2`, `batch_blocks = 4`):
        //    blocks 1..=5 stay unsealed (`rollback_floor == 0`), block 6 reaches 4 eligible blocks
        //    and seals overlays[..4] in one batch while preserving `max_window = 2` unsealed!
        let ring = ReorgRing::new(Arc::clone(&disk0), 2, 0).with_checkpoint_pacing(4, None, None);
        for n in 1..=5u64 {
            let (_, seal) = ring.append_overlay(make_ov(n, 1024), None).unwrap();
            assert!(seal.is_none(), "block {n} must stay unsealed before batch=4");
            assert_eq!(ring.load().rollback_floor, 0);
        }
        let (_, seal6) = ring.append_overlay(make_ov(6, 1024), None).unwrap();
        assert!(seal6.is_some(), "block 6 must seal batch of 4");
        assert_eq!(ring.load().rollback_floor, 4);
        assert_eq!(ring.load().tip - ring.load().rollback_floor, 2);

        // 2. Dirty-byte threshold triggers early seal before `batch_blocks` is reached:
        let ring_bytes =
            ReorgRing::new(Arc::clone(&disk0), 2, 0).with_checkpoint_pacing(32, Some(4096), None);
        for n in 1..=3u64 {
            let (_, seal) = ring_bytes.append_overlay(make_ov(n, 2048), None).unwrap();
            assert!(seal.is_none(), "block {n} below 4096 dirty eligible bytes");
        }
        // Block 4 makes eligible prefix = overlays[0..2] = 4096 bytes -> triggers early seal!
        let (_, seal4) = ring_bytes.append_overlay(make_ov(4, 2048), None).unwrap();
        assert!(seal4.is_some());
        assert_eq!(ring_bytes.load().rollback_floor, 2);

        // 3. Max-interval threshold triggers early seal once wall-clock interval elapses:
        let ring_time =
            ReorgRing::new(Arc::clone(&disk0), 2, 0).with_checkpoint_pacing(32, None, Some(15));
        for n in 1..=3u64 {
            let (_, seal) = ring_time.append_overlay(make_ov(n, 128), None).unwrap();
            assert!(seal.is_none());
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
        let (_, seal4) = ring_time.append_overlay(make_ov(4, 128), None).unwrap();
        assert!(seal4.is_some());
        assert_eq!(ring_time.load().rollback_floor, 2);

        // 4. L1 default (`batch = 1`) seals on every single block past `max_window`:
        let ring_l1 = ReorgRing::new(Arc::clone(&disk0), 2, 0);
        assert!(ring_l1.append_overlay(make_ov(1, 128), None).unwrap().1.is_none());
        assert!(ring_l1.append_overlay(make_ov(2, 128), None).unwrap().1.is_none());
        assert!(ring_l1.append_overlay(make_ov(3, 128), None).unwrap().1.is_some());
        assert_eq!(ring_l1.load().rollback_floor, 1);
    }
}
