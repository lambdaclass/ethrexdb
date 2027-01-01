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
    /// L1-resident zero-hash Bloom filter covering this overlay's modified accounts, storage
    /// slots, wiped/deleted owners, and `Tag 4`/`Tag 5` Merkle anchors (built once outside
    /// `pub_lock`).
    pub bloom: Box<OverlayBloom>,
    pub approx_bytes: usize,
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
/// (`nibble0_mask`) and cache-dense 8-byte-stride `prefix_u64` prefix slicing.
#[derive(Clone, Debug, Default)]
pub struct AccountStorageSorted {
    pub nibble0_mask: u16,
    pub prefix_u64: Vec<u64>,
    pub entries: Vec<(NibblePath, Option<FlatStorageRow>)>,
}

impl AccountStorageSorted {
    /// Construct from already-sorted 64-nibble storage entries.
    #[inline]
    pub fn from_sorted(entries: Vec<(NibblePath, Option<FlatStorageRow>)>) -> Self {
        let mut nibble0_mask = 0u16;
        let mut prefix_u64 = Vec::with_capacity(entries.len());
        for (p, _) in &entries {
            debug_assert_eq!(p.len(), 64);
            let top = nibble_path_top16_u64(p);
            nibble0_mask |= 1u16 << ((top >> 60) as usize);
            prefix_u64.push(top);
        }
        Self {
            nibble0_mask,
            prefix_u64,
            entries,
        }
    }

    /// Sort `entries` ascending by 64-nibble path and rebuild `nibble0_mask` + `prefix_u64` in place.
    #[inline]
    pub fn sort_and_index_in_place(&mut self) {
        self.entries.sort_unstable_by_key(|(p, _)| *p);
        self.entries.shrink_to_fit();
        self.nibble0_mask = 0;
        self.prefix_u64.clear();
        self.prefix_u64.reserve_exact(self.entries.len());
        for (p, _) in &self.entries {
            debug_assert_eq!(p.len(), 64);
            let top = nibble_path_top16_u64(p);
            self.nibble0_mask |= 1u16 << ((top >> 60) as usize);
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
        if (self.nibble0_mask & (1u16 << (prefix.get(0) as usize))) == 0 {
            return &[];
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
        sum_overlay_bytes(
            tables
                .into_iter()
                .map(|(entries, bytes)| entries.saturating_mul(bytes))
                .chain(state_nodes)
                .chain(storage_nodes)
                .chain([estimate_state_l3_extra_bytes(&self.state_anchors_l3)]),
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

    /// Whether no read of a key of `overlay` is turned away.
    pub(crate) fn covers(&self, overlay: &CommitOverlay) -> bool {
        overlay.accounts.keys().all(|&a| self.might_contain_account(a))
            && overlay.storage_slots.keys().all(|&(a, s)| self.might_contain_slot(a, s))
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
    pub fn might_contain_storage_anchor(&self, a: AccountHash, prefix: CompactAnchorPrefix) -> bool {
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
            for (dst, &src) in self
                .state_anchor_bits
                .iter_mut()
                .zip(other.bits.iter())
            {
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
            for (dst, &src) in self
                .stor_anchor_bits
                .iter_mut()
                .zip(other.bits.iter())
            {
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

/// Net flat-state snapshot folded off the critical path in `finalize_checkpoint` for `HotRowCache`
/// write-through at `new_gen`.
pub(crate) struct NetFlatOverlay {
    pub(crate) accounts: HashMap<AccountHash, Option<FlatAccountRow>, FastBuildHasher>,
    pub(crate) account_anchor_locs: HashMap<AccountHash, StorageAnchorLoc, FastBuildHasher>,
    pub(crate) storage_slots:
        HashMap<(AccountHash, SlotHash), Option<FlatStorageRow>, FastBuildHasher>,
}

impl NetFlatOverlay {
    pub(crate) fn from_overlays(overlays: &[Arc<CommitOverlay>]) -> Option<Self> {
        if overlays.is_empty() {
            return None;
        }
        let mut accounts = HashMap::with_hasher(FastBuildHasher);
        let mut account_anchor_locs = HashMap::with_hasher(FastBuildHasher);
        let mut storage_slots = HashMap::with_hasher(FastBuildHasher);
        for layer in overlays {
            let mut any_wipe_or_del = !layer.wiped_owners.is_empty();
            if !any_wipe_or_del {
                any_wipe_or_del = layer.accounts.values().any(Option::is_none);
            }
            if any_wipe_or_del && !storage_slots.is_empty() {
                storage_slots.retain(|(acct, _), _| {
                    !layer.wiped_owners.contains_key(acct)
                        && !matches!(layer.accounts.get(acct), Some(None))
                });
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
            for (&k, &row_opt) in &layer.storage_slots {
                storage_slots.insert(k, row_opt);
            }
        }
        Some(Self {
            accounts,
            account_anchor_locs,
            storage_slots,
        })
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
        sum_overlay_bytes(self.active_overlays().iter().map(|o| o.approx_bytes))
    }

    /// [`Self::active_overlay_bytes`] once an overlay of `added` bytes joins: what commit
    /// admission checks against the budget.
    #[inline]
    pub(crate) fn projected_overlay_bytes(&self, added: usize) -> usize {
        self.active_overlay_bytes().saturating_add(added)
    }
}

/// Sum of byte sizes. Saturates, so [`exceeds_budget`] can tell a sum that does not fit from a
/// small one.
#[inline]
fn sum_overlay_bytes(sizes: impl Iterator<Item = usize>) -> usize {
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
    checkpoint_batch_blocks: usize,
    checkpoint_max_dirty_bytes: usize,
    checkpoint_max_interval_ns: u64,
    created_at: std::time::Instant,
    /// Elapsed nanoseconds since `created_at` (`+ 1`, `0` = none) when the oldest unsealed block
    /// beyond `max_window` first became eligible for sealing. Accessed only under `pub_lock`.
    batch_started_ns: std::sync::atomic::AtomicU64,
    next_incarnation: std::sync::atomic::AtomicU64,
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
        Self {
            published: ArcSwap::from_pointee(initial),
            max_window,
            overlay_budget_bytes,
            checkpoint_batch_blocks: 1,
            checkpoint_max_dirty_bytes: 0,
            checkpoint_max_interval_ns: 0,
            created_at: std::time::Instant::now(),
            batch_started_ns: std::sync::atomic::AtomicU64::new(0),
            next_incarnation: std::sync::atomic::AtomicU64::new(1),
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
            if new_floor > 0 {
                overflow_seal_hash = Some(next_vec[new_floor - 1].block.hash);
            }
        }

        let next = Published {
            disk: cur.disk.clone(),
            overlays: Arc::from(next_vec.into_boxed_slice()),
            tip: new_tip,
            rollback_floor: new_floor,
            bloom: Some(Arc::new(next_bloom)),
            wide_flat_bloom: Some(next_wide_bloom),
            wide_flat_bloom_len: new_tip,
            tip_index: next_tip_index,
            tip_index_base_len: next_tip_base_len,
            tip_tail_bloom: next_tip_tail_bloom,
            lidx: cur.lidx.clone(),
            disk_incarnation: cur.disk_incarnation,
            overlay_incarnations: Arc::from(next_incarnations.into_boxed_slice()),
        };
        self.published.store(Arc::new(next));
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
            rollback_floor: cur.rollback_floor,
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
            rollback_floor: cur.rollback_floor,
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
            return (cur.rollback_floor > 0)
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

        let next = Published {
            disk: new_disk,
            bloom: OverlayBloom::from_overlays(&remaining_overlays),
            wide_flat_bloom_len: wide_flat_bloom.as_ref().map_or(0, |_| remaining_tip),
            wide_flat_bloom,
            tip_index,
            tip_index_base_len,
            tip_tail_bloom,
            overlays: Arc::from(remaining_overlays.into_boxed_slice()),
            tip: remaining_tip,
            rollback_floor: remaining_floor,
            lidx: next_lidx,
            disk_incarnation: next_disk_incarnation,
            overlay_incarnations: Arc::from(remaining_incarnations.into_boxed_slice()),
        };
        if remaining_tip.saturating_sub(self.max_window) <= remaining_floor {
            self.batch_started_ns
                .store(0, std::sync::atomic::Ordering::Relaxed);
        }
        self.published.store(Arc::new(next));
        has_lidx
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
            rollback_floor: cur.rollback_floor,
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
            rollback_floor: cur.rollback_floor,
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

pub fn lookup_account_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    account: AccountHash,
) -> OverlayHit<FlatAccountRow> {
    for layer in overlays.iter().rev() {
        if !layer.bloom.might_contain_account(account) {
            continue;
        }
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

/// Resolve a Format v2–v6 state inline-Merkle anchor in overlays (per-layer L1 Bloom gated,
/// zero wire decoding!).
#[inline]
pub fn lookup_state_anchor_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    prefix: CompactAnchorPrefix,
) -> OverlayHit<SubtreeSummary> {
    lookup_state_anchor_in_overlays_with_bloom(overlays, None, prefix)
}

/// Milestone 50 + 51: Zero-decode, infallible cumulative-Bloom + per-layer-Bloom gated borrowed
/// state anchor lookup (`OverlayHit<&SubtreeSummary>`), keyed by 4-byte `CompactAnchorPrefix`!
#[inline]
pub fn lookup_state_anchor_in_overlays_with_bloom_ref<'a>(
    overlays: &'a [Arc<CommitOverlay>],
    cumulative_bloom: Option<&OverlayBloom>,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<&'a SubtreeSummary> {
    if overlays.is_empty() {
        return OverlayHit::Fallthrough;
    }
    if let Some(b) = cumulative_bloom
        && !b.might_contain_state_anchor(prefix)
    {
        return OverlayHit::Fallthrough;
    }
    for layer in overlays.iter().rev() {
        if layer.bloom.might_contain_state_anchor(prefix)
            && let Some(val) = layer.state_anchors.get(&prefix)
        {
            return OverlayHit::Resolved(val.as_ref());
        }
    }
    OverlayHit::Fallthrough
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
    match lookup_state_anchor_in_overlays_with_bloom_ref(overlays, cumulative_bloom, prefix) {
        OverlayHit::Resolved(opt) => OverlayHit::Resolved(opt.cloned()),
        OverlayHit::Fallthrough => OverlayHit::Fallthrough,
    }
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
    if overlays.is_empty() {
        return OverlayHit::Fallthrough;
    }
    if let Some(b) = cumulative_bloom
        && !b.might_contain_storage_anchor(account, prefix)
        && !b.might_contain_wiped(account)
    {
        return OverlayHit::Fallthrough;
    }
    for layer in overlays.iter().rev() {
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
    match lookup_storage_anchor_in_overlays_with_bloom_ref(
        overlays,
        cumulative_bloom,
        account,
        prefix,
    ) {
        OverlayHit::Resolved(opt) => OverlayHit::Resolved(opt.map(|(g, s)| (g, s.clone()))),
        OverlayHit::Fallthrough => OverlayHit::Fallthrough,
    }
}

/// Format v6 zero-decode cumulative-Bloom + per-layer-Bloom gated lookup for co-located leaf-split
/// state anchors (`physical_root`) in overlays.
#[inline]
pub fn lookup_state_anchor_colocated_in_overlays_with_bloom(
    overlays: &[Arc<CommitOverlay>],
    cumulative_bloom: Option<&OverlayBloom>,
    prefix: CompactAnchorPrefix,
) -> OverlayHit<SubtreeSummary> {
    if overlays.is_empty() {
        return OverlayHit::Fallthrough;
    }
    if let Some(b) = cumulative_bloom
        && !b.might_contain_state_anchor(prefix)
    {
        return OverlayHit::Fallthrough;
    }
    for layer in overlays.iter().rev() {
        if layer.bloom.might_contain_state_anchor(prefix)
            && let Some(val) = layer.state_anchors_colocated.get(&prefix)
        {
            return OverlayHit::Resolved(val.clone());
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
    if overlays.is_empty() {
        return OverlayHit::Fallthrough;
    }
    if let Some(b) = cumulative_bloom
        && !b.might_contain_storage_anchor(account, prefix)
        && !b.might_contain_wiped(account)
    {
        return OverlayHit::Fallthrough;
    }
    for layer in overlays.iter().rev() {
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

/// Format v6 lookup for an account's `StorageAnchorLoc` hint in overlays.
#[inline]
pub fn lookup_account_anchor_loc_in_overlays(
    overlays: &[Arc<CommitOverlay>],
    cumulative_bloom: Option<&OverlayBloom>,
    account: AccountHash,
) -> OverlayHit<StorageAnchorLoc> {
    if overlays.is_empty() {
        return OverlayHit::Fallthrough;
    }
    if let Some(b) = cumulative_bloom
        && !b.might_contain_account(account)
        && !b.might_contain_wiped(account)
    {
        return OverlayHit::Fallthrough;
    }
    for layer in overlays.iter().rev() {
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

/// Fold a chronological slice of sealed `CommitOverlay`s into `(wiped_owners, sorted_tree_ops)`
/// for CoW B+ tree checkpoint application.
///
/// Milestone 50: Deduplicates all `state_anchors` and `storage_anchors` across the checkpoint
/// window in exact chronological order (respecting wipe/delete barriers) and wire-encodes ONLY the
/// surviving final `SubtreeSummary` per dirty key asynchronously on `CheckpointActor`!
pub fn fold_overlays_for_checkpoint(
    overlays: &[Arc<CommitOverlay>],
    use_v4_encoding: bool,
) -> (Vec<AccountHash>, Vec<(DbKey, TreeOp)>) {
    let mut wiped_set: HashSet<AccountHash> = HashSet::new();
    let mut ops: BTreeMap<DbKey, TreeOp> = BTreeMap::new();
    let mut state_anc: HashMap<CompactAnchorPrefix, Option<&SubtreeSummary>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut stor_anc: HashMap<
        (AccountHash, CompactAnchorPrefix),
        Option<(u64, &SubtreeSummary)>,
        FastBuildHasher,
    > = HashMap::with_hasher(FastBuildHasher);

    for layer in overlays {
        debug_assert!(
            layer.state_anchors_colocated.is_empty() && layer.storage_anchors_colocated.is_empty(),
            "colocated anchors must only be folded via fold_overlays_for_checkpoint_v6"
        );
        // 1. Apply wipe/account-delete barriers FIRST: discard any prior staged storage rows
        //    AND staged storage anchors for those owners, and schedule physical range deletion!
        for &owner in layer.wiped_owners.keys() {
            wiped_set.insert(owner);
            let (lo, hi) = DbKey::storage_range_bounds(owner);
            ops.retain(|k, _| *k < lo || *k > hi);
            stor_anc.retain(|(a, _), _| *a != owner);
        }
        for (&owner, acc_opt) in &layer.accounts {
            if acc_opt.is_none() {
                wiped_set.insert(owner);
                let (lo, hi) = DbKey::storage_range_bounds(owner);
                ops.retain(|k, _| *k < lo || *k > hi);
                stor_anc.retain(|(a, _), _| *a != owner);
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

        // 6. Stage Format v2–v5 state inline-Merkle anchors (`Tag 4`) without encoding yet.
        for (&prefix, val_opt) in &layer.state_anchors {
            state_anc.insert(prefix, val_opt.as_ref());
        }

        // 7. Stage surviving post-wipe Format v2–v5 storage inline-Merkle anchors (`Tag 5`).
        for (&(account, prefix), val_opt) in &layer.storage_anchors {
            stor_anc.insert(
                (account, prefix),
                val_opt.as_ref().map(|(g, s)| (*g, s)),
            );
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
    for ((account, prefix), val_opt) in stor_anc {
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
///
/// Milestone 50: Deduplicates all 4 anchor maps across the checkpoint window (respecting wipe /
/// account-delete barriers in exact chronological order) and encodes ONLY surviving final
/// `SubtreeSummary` values ONCE per dirty key asynchronously on `CheckpointActor`!
pub fn fold_overlays_for_checkpoint_v6(overlays: &[Arc<CommitOverlay>]) -> DualCheckpointFold {
    let mut wiped_set: HashSet<AccountHash> = HashSet::new();
    let mut phys_ops: BTreeMap<DbKey, TreeOp> = BTreeMap::new();
    let mut merkle_ops: BTreeMap<DbKey, TreeOp> = BTreeMap::new();
    let mut state_anc: HashMap<CompactAnchorPrefix, Option<&SubtreeSummary>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut state_anc_coloc: HashMap<CompactAnchorPrefix, Option<&SubtreeSummary>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut stor_anc: HashMap<
        (AccountHash, CompactAnchorPrefix),
        Option<(u64, &SubtreeSummary)>,
        FastBuildHasher,
    > = HashMap::with_hasher(FastBuildHasher);
    let mut stor_anc_coloc: HashMap<
        (AccountHash, CompactAnchorPrefix),
        Option<(u64, &SubtreeSummary)>,
        FastBuildHasher,
    > = HashMap::with_hasher(FastBuildHasher);

    for layer in overlays {
        // 1. Apply wipe/account-delete barriers FIRST to BOTH trees & staged storage anchor maps.
        for &owner in layer.wiped_owners.keys() {
            wiped_set.insert(owner);
            let (lo, hi) = DbKey::storage_range_bounds(owner);
            phys_ops.retain(|k, _| *k < lo || *k > hi);
            merkle_ops.retain(|k, _| *k < lo || *k > hi);
            stor_anc.retain(|(a, _), _| *a != owner);
            stor_anc_coloc.retain(|(a, _), _| *a != owner);
        }
        for (&owner, acc_opt) in &layer.accounts {
            if acc_opt.is_none() {
                wiped_set.insert(owner);
                let (lo, hi) = DbKey::storage_range_bounds(owner);
                phys_ops.retain(|k, _| *k < lo || *k > hi);
                merkle_ops.retain(|k, _| *k < lo || *k > hi);
                stor_anc.retain(|(a, _), _| *a != owner);
                stor_anc_coloc.retain(|(a, _), _| *a != owner);
            }
        }

        // 2. Flat accounts (`physical_root`, with Format v6 2-bit `StorageAnchorLoc` hint).
        for (&account, row_opt) in &layer.accounts {
            let key = DbKey::flat_account(account);
            match row_opt {
                Some(row) => {
                    let loc = layer
                        .account_anchor_locs
                        .get(&account)
                        .copied()
                        .unwrap_or(StorageAnchorLoc::Unknown);
                    phys_ops.insert(key, TreeOp::Put(row.encode_v6(loc)));
                }
                None => {
                    phys_ops.insert(key, TreeOp::Delete);
                }
            }
        }

        // 3. Flat storage slots (`physical_root`).
        for ((account, slot), row_opt) in &layer.storage_slots {
            let key = DbKey::flat_storage(*account, *slot);
            match row_opt {
                Some(row) => {
                    let encoded = row.encode().expect("non-zero storage value");
                    phys_ops.insert(key, TreeOp::Put(encoded));
                }
                None => {
                    phys_ops.insert(key, TreeOp::Delete);
                }
            }
        }

        // 4. Stage upper state anchors (`merkle_root`).
        for (&prefix, val_opt) in &layer.state_anchors {
            state_anc.insert(prefix, val_opt.as_ref());
        }

        // 5. Stage co-located leaf-split state anchors (`physical_root`).
        for (&prefix, val_opt) in &layer.state_anchors_colocated {
            state_anc_coloc.insert(prefix, val_opt.as_ref());
        }

        // 6. Stage upper storage anchors (`merkle_root`).
        for (&(account, prefix), val_opt) in &layer.storage_anchors {
            stor_anc.insert(
                (account, prefix),
                val_opt.as_ref().map(|(g, s)| (*g, s)),
            );
        }

        // 7. Stage co-located leaf-split storage anchors (`physical_root`).
        for (&(account, prefix), val_opt) in &layer.storage_anchors_colocated {
            stor_anc_coloc.insert(
                (account, prefix),
                val_opt.as_ref().map(|(g, s)| (*g, s)),
            );
        }
    }

    // Encode each surviving anchor ONCE per dirty key across all overlays!
    for (prefix, val_opt) in state_anc {
        let key =
            DbKey::state_merkle_anchor(prefix.to_nibble_path()).expect("validated v6 state anchor");
        match val_opt {
            Some(summary) => {
                debug_assert!(!summary.has_hashed_single_leaf());
                merkle_ops.insert(key, TreeOp::Put(summary.encode_v4()));
            }
            None => {
                merkle_ops.insert(key, TreeOp::Delete);
            }
        }
    }
    for (prefix, val_opt) in state_anc_coloc {
        let key = DbKey::state_merkle_anchor(prefix.to_nibble_path())
            .expect("validated v6 colocated state anchor");
        match val_opt {
            Some(summary) => {
                phys_ops.insert(key, TreeOp::Put(summary.encode_v4_staging()));
            }
            None => {
                phys_ops.insert(key, TreeOp::Delete);
            }
        }
    }
    for ((account, prefix), val_opt) in stor_anc {
        let key = DbKey::storage_merkle_anchor(account, prefix.to_nibble_path())
            .expect("validated v6 storage anchor");
        match val_opt {
            Some((storage_gen, summary)) => {
                merkle_ops.insert(key, TreeOp::Put(summary.encode_storage_v4(storage_gen)));
            }
            None => {
                merkle_ops.insert(key, TreeOp::Delete);
            }
        }
    }
    for ((account, prefix), val_opt) in stor_anc_coloc {
        let key = DbKey::storage_merkle_anchor(account, prefix.to_nibble_path())
            .expect("validated v6 colocated storage anchor");
        match val_opt {
            Some((storage_gen, summary)) => {
                phys_ops.insert(key, TreeOp::Put(summary.encode_storage_v4(storage_gen)));
            }
            None => {
                phys_ops.insert(key, TreeOp::Delete);
            }
        }
    }

    let mut wiped_owners: Vec<AccountHash> = wiped_set.into_iter().collect();
    wiped_owners.sort();
    (
        wiped_owners,
        phys_ops.into_iter().collect(),
        merkle_ops.into_iter().collect(),
    )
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
            bloom: Box::default(),
            approx_bytes: 0,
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
