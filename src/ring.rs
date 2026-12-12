#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use arc_swap::ArcSwap;
use thiserror::Error;

use crate::cache::FastBuildHasher;
use crate::codec::{
    AccountState, FlatAccountRow, FlatStorageRow, NodeValue, StorageAnchorLoc, StorageNodeRow,
};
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
    /// Milestone 50: Stored directly as `Option<SubtreeSummary>` (zero wire `encode_v4` / `Vec<u8>`
    /// allocs on the critical `finish()` path; encoded ONCE per dirty key asynchronously inside
    /// `fold_overlays_for_checkpoint[_v6]`!).
    pub state_anchors: HashMap<NibblePath, Option<SubtreeSummary>, FastBuildHasher>,
    /// Format v6 co-located leaf-split state anchors (`Tag 4` stored inside `physical_root`).
    pub state_anchors_colocated: HashMap<NibblePath, Option<SubtreeSummary>, FastBuildHasher>,
    /// Format v2–v6 compact storage inline-Merkle anchors (`Tag 5` in `merkle_root` for v4–v6,
    /// `physical_root` for v2–v3), storing `(storage_generation, SubtreeSummary)` directly.
    pub storage_anchors:
        HashMap<(AccountHash, NibblePath), Option<(u64, SubtreeSummary)>, FastBuildHasher>,
    /// Format v6 co-located leaf-split storage anchors (`Tag 5` stored inside `physical_root`).
    pub storage_anchors_colocated:
        HashMap<(AccountHash, NibblePath), Option<(u64, SubtreeSummary)>, FastBuildHasher>,
    /// Format v6 2-bit `StorageAnchorLoc` hints for modified accounts in this block (`0 B` on disk).
    pub account_anchor_locs: HashMap<AccountHash, StorageAnchorLoc, FastBuildHasher>,
    /// Pre-sorted flat-account index (`(64-nibble path, Option<AccountState>)`) for O(log N)
    /// prefix range queries across arbitrary overlay depths (eliminates O(L * A) full scans!).
    pub accounts_sorted: Vec<(NibblePath, Option<AccountState>)>,
    /// Pre-grouped per-account sorted storage slot index (`acct -> sorted (slot_path, Option<row>)`)
    /// for O(1 + log K) per-contract overlay range lookups.
    pub storage_by_account:
        HashMap<AccountHash, Vec<(NibblePath, Option<FlatStorageRow>)>, FastBuildHasher>,
    /// Pre-decoded `D = 3` state anchor deltas (`(bucket_idx, SubtreeSummary)`) so multi-overlay
    /// Format v2–v6 commits apply `l3_overrides` in O(dirty) without scanning `D >= 4` anchors.
    pub state_anchors_l3: Vec<(usize, SubtreeSummary)>,
    /// L1-resident zero-hash Bloom filter covering this overlay's modified accounts, storage
    /// slots, wiped/deleted owners, and `Tag 4`/`Tag 5` Merkle anchors (built once outside
    /// `pub_lock`).
    pub bloom: Box<OverlayBloom>,
    pub approx_bytes: usize,
}

/// Milestone 50: Exact RAM weight for a `state_anchors` / `state_anchors_colocated` map storing
/// `Option<SubtreeSummary>` directly (charging per-entry table overhead + `SubtreeSummary::heap_bytes()`
/// including `SmallRlp::Heap` account RLPs, shared between `CommitOverlay::estimate_bytes` and
/// off-Core-0 `build_state_anchor_maps_into` so accounting can never drift).
#[inline]
pub fn estimate_state_anchor_map_bytes(
    map: &HashMap<NibblePath, Option<SubtreeSummary>, FastBuildHasher>,
) -> usize {
    let mut total = map.len() * 152;
    for s in map.values().flatten() {
        total += s.heap_bytes();
    }
    total
}

/// Milestone 50: Exact RAM weight for a `storage_anchors` / `storage_anchors_colocated` map
/// storing `Option<(u64, SubtreeSummary)>` directly (charging per-entry table overhead +
/// `SubtreeSummary::heap_bytes()`, shared between `CommitOverlay::estimate_bytes` and off-Core-0
/// `build_stor_anchor_maps_into` so accounting can never drift).
#[inline]
pub fn estimate_storage_anchor_map_bytes(
    map: &HashMap<(AccountHash, NibblePath), Option<(u64, SubtreeSummary)>, FastBuildHasher>,
) -> usize {
    let mut total = map.len() * 192;
    for (_, s) in map.values().flatten() {
        total += s.heap_bytes();
    }
    total
}

#[inline]
fn estimate_state_l3_extra_bytes(l3: &[(usize, SubtreeSummary)]) -> usize {
    // `SplitBranch16` entries share their `Arc<[SubtreeSummary; 16]>` with `state_anchors`;
    // top-level `SingleLeaf` clones own an independent `SmallRlp::Heap` box.
    let mut total = l3.len() * 88;
    for (_, s) in l3 {
        if let SubtreeSummary::SingleLeaf { value_rlp, .. } = s {
            total += value_rlp.heap_bytes();
        }
    }
    total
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
    /// Populate `accounts_sorted`, `storage_by_account`, and `bloom` from `accounts` and
    /// `storage_slots` once when publishing the immutable overlay.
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
        for prefix in self.state_anchors.keys() {
            b.insert_state_anchor(prefix);
        }
        for prefix in self.state_anchors_colocated.keys() {
            b.insert_state_anchor(prefix);
        }
        for &(acct, prefix) in self.storage_anchors.keys() {
            b.insert_storage_anchor(acct, &prefix);
        }
        for &(acct, prefix) in self.storage_anchors_colocated.keys() {
            b.insert_storage_anchor(acct, &prefix);
        }
        *self.bloom = b;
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
        total += estimate_state_anchor_map_bytes(&self.state_anchors);
        total += estimate_state_anchor_map_bytes(&self.state_anchors_colocated);
        total += estimate_storage_anchor_map_bytes(&self.storage_anchors);
        total += estimate_storage_anchor_map_bytes(&self.storage_anchors_colocated);
        total += estimate_state_l3_extra_bytes(&self.state_anchors_l3);
        total += self.account_anchor_locs.len() * 40;
        total
    }

    /// Milestone 49 + 50: Identical to [`Self::estimate_bytes`], reusing exact state/storage anchor
    /// byte totals computed off Core 0 inside parallel anchor-map builders (verified bit-exact
    /// via `debug_assert_eq!` against `self.estimate_bytes()`).
    pub fn estimate_bytes_with_precomputed(
        &self,
        state_anchor_bytes: usize,
        storage_anchor_bytes: usize,
    ) -> usize {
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
        total += state_anchor_bytes + storage_anchor_bytes;
        total += estimate_state_l3_extra_bytes(&self.state_anchors_l3);
        total += self.account_anchor_locs.len() * 40;
        debug_assert_eq!(total, self.estimate_bytes());
        total
    }
}

const ACCT_BLOOM_WORDS: usize = 128; // 8,192 bits = 1 KiB
const ACCT_BLOOM_MASK: usize = (ACCT_BLOOM_WORDS * 64) - 1;
const SLOT_BLOOM_WORDS: usize = 512; // 32,768 bits = 4 KiB
const SLOT_BLOOM_MASK: usize = (SLOT_BLOOM_WORDS * 64) - 1;
const WIPED_BLOOM_WORDS: usize = 16; // 1,024 bits = 128 B
const WIPED_BLOOM_MASK: usize = (WIPED_BLOOM_WORDS * 64) - 1;
const STATE_ANCHOR_BLOOM_WORDS: usize = 256; // 16,384 bits = 2 KiB
const STATE_ANCHOR_BLOOM_MASK: usize = (STATE_ANCHOR_BLOOM_WORDS * 64) - 1;
const STOR_ANCHOR_BLOOM_WORDS: usize = 512; // 32,768 bits = 4 KiB
const STOR_ANCHOR_BLOOM_MASK: usize = (STOR_ANCHOR_BLOOM_WORDS * 64) - 1;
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
    fn acct_positions(a: AccountHash) -> (usize, usize) {
        let b = a.0.as_bytes();
        let h1 = (u16::from_le_bytes([b[0], b[1]]) as usize) & ACCT_BLOOM_MASK;
        let h2 = (u16::from_le_bytes([b[2], b[3]]) as usize) & ACCT_BLOOM_MASK;
        (h1, h2)
    }

    #[inline]
    fn slot_positions(a: AccountHash, s: SlotHash) -> (usize, usize) {
        let ab = a.0.as_bytes();
        let sb = s.0.as_bytes();
        let h1 = ((u16::from_le_bytes([ab[0], ab[1]]) ^ u16::from_le_bytes([sb[0], sb[1]]))
            as usize)
            & SLOT_BLOOM_MASK;
        let h2 = ((u16::from_le_bytes([ab[2], ab[3]]) ^ u16::from_le_bytes([sb[2], sb[3]]))
            as usize)
            & SLOT_BLOOM_MASK;
        (h1, h2)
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
    fn state_anchor_positions(prefix: &NibblePath) -> (usize, usize) {
        let pb = prefix.packed_bytes();
        let b0 = *pb.first().unwrap_or(&0) as u64;
        let b1 = *pb.get(1).unwrap_or(&0) as u64;
        let b2 = *pb.get(2).unwrap_or(&0) as u64;
        let b3 = *pb.get(3).unwrap_or(&0) as u64;
        let v = (prefix.len() as u64) | (b0 << 8) | (b1 << 16) | (b2 << 24) | (b3 << 32);
        let h = v.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let h1 = ((h >> 32) as usize) & STATE_ANCHOR_BLOOM_MASK;
        let h2 = ((h >> 48) as usize) & STATE_ANCHOR_BLOOM_MASK;
        (h1, h2)
    }

    #[inline]
    fn storage_anchor_positions(a: AccountHash, prefix: &NibblePath) -> (usize, usize) {
        let ab = a.0.as_bytes();
        let pb = prefix.packed_bytes();
        let a0 = u64::from_le_bytes(ab[0..8].try_into().unwrap());
        let b0 = *pb.first().unwrap_or(&0) as u64;
        let b1 = *pb.get(1).unwrap_or(&0) as u64;
        let b2 = *pb.get(2).unwrap_or(&0) as u64;
        let pv = (prefix.len() as u64) | (b0 << 8) | (b1 << 16) | (b2 << 24);
        let h = (a0 ^ pv.wrapping_mul(0xbf58_476d_1ce4_e5b9)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let h1 = ((h >> 32) as usize) & STOR_ANCHOR_BLOOM_MASK;
        let h2 = ((h >> 48) as usize) & STOR_ANCHOR_BLOOM_MASK;
        (h1, h2)
    }

    #[inline]
    pub fn insert_state_anchor(&mut self, prefix: &NibblePath) {
        self.has_state_anchors = true;
        let (h1, h2) = Self::state_anchor_positions(prefix);
        self.state_anchor_bits[h1 >> 6] |= 1u64 << (h1 & 63);
        self.state_anchor_bits[h2 >> 6] |= 1u64 << (h2 & 63);
    }

    #[inline]
    pub fn insert_storage_anchor(&mut self, a: AccountHash, prefix: &NibblePath) {
        self.has_stor_anchors = true;
        let (h1, h2) = Self::storage_anchor_positions(a, prefix);
        self.stor_anchor_bits[h1 >> 6] |= 1u64 << (h1 & 63);
        self.stor_anchor_bits[h2 >> 6] |= 1u64 << (h2 & 63);
    }

    #[inline]
    pub fn might_contain_state_anchor(&self, prefix: &NibblePath) -> bool {
        if !self.has_state_anchors {
            return false;
        }
        let (h1, h2) = Self::state_anchor_positions(prefix);
        ((self.state_anchor_bits[h1 >> 6] >> (h1 & 63)) & 1) != 0
            && ((self.state_anchor_bits[h2 >> 6] >> (h2 & 63)) & 1) != 0
    }

    #[inline]
    pub fn might_contain_storage_anchor(&self, a: AccountHash, prefix: &NibblePath) -> bool {
        if !self.has_stor_anchors {
            return false;
        }
        let (h1, h2) = Self::storage_anchor_positions(a, prefix);
        ((self.stor_anchor_bits[h1 >> 6] >> (h1 & 63)) & 1) != 0
            && ((self.stor_anchor_bits[h2 >> 6] >> (h2 & 63)) & 1) != 0
    }

    #[inline]
    pub fn insert_account(&mut self, a: AccountHash) {
        let (h1, h2) = Self::acct_positions(a);
        self.acct_bits[h1 >> 6] |= 1u64 << (h1 & 63);
        self.acct_bits[h2 >> 6] |= 1u64 << (h2 & 63);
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
        let (h1, h2) = Self::slot_positions(a, s);
        self.slot_bits[h1 >> 6] |= 1u64 << (h1 & 63);
        self.slot_bits[h2 >> 6] |= 1u64 << (h2 & 63);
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
        let (h1, h2) = Self::acct_positions(a);
        ((self.acct_bits[h1 >> 6] >> (h1 & 63)) & 1) != 0
            && ((self.acct_bits[h2 >> 6] >> (h2 & 63)) & 1) != 0
    }

    #[inline]
    pub fn might_contain_slot(&self, a: AccountHash, s: SlotHash) -> bool {
        let (h1, h2) = Self::slot_positions(a, s);
        ((self.slot_bits[h1 >> 6] >> (h1 & 63)) & 1) != 0
            && ((self.slot_bits[h2 >> 6] >> (h2 & 63)) & 1) != 0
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
            bloom: None,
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

        let mut next_bloom = cur.bloom.as_deref().cloned().unwrap_or_default();
        next_bloom.or_assign(&overlay.bloom);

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
            bloom: Some(Arc::new(next_bloom)),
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
            bloom: OverlayBloom::from_overlays(&cur.overlays[..new_tip]),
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
                bloom: cur.bloom.clone(),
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
            bloom: OverlayBloom::from_overlays(&remaining_overlays),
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
            bloom: cur.bloom.clone(),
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
    prefix: &NibblePath,
) -> OverlayHit<SubtreeSummary> {
    lookup_state_anchor_in_overlays_with_bloom(overlays, None, prefix)
}

/// Milestone 50: Zero-decode, infallible cumulative-Bloom + per-layer-Bloom gated borrowed state
/// anchor lookup (`OverlayHit<&SubtreeSummary>`), skipping all `N_overlays` layers in ~1.5 ns on
/// negative bloom check.
#[inline]
pub fn lookup_state_anchor_in_overlays_with_bloom_ref<'a>(
    overlays: &'a [Arc<CommitOverlay>],
    cumulative_bloom: Option<&OverlayBloom>,
    prefix: &NibblePath,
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
            && let Some(val) = layer.state_anchors.get(prefix)
        {
            return OverlayHit::Resolved(val.as_ref());
        }
    }
    OverlayHit::Fallthrough
}

/// Milestone 50: Zero-decode cumulative-Bloom + per-layer-Bloom gated state anchor lookup:
/// returns a ~5 ns `Arc`-backed `SubtreeSummary` directly from `layer.state_anchors` while
/// strictly preserving deletion barriers.
#[inline]
pub fn lookup_state_anchor_in_overlays_with_bloom(
    overlays: &[Arc<CommitOverlay>],
    cumulative_bloom: Option<&OverlayBloom>,
    prefix: &NibblePath,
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
    prefix: &NibblePath,
) -> OverlayHit<(u64, SubtreeSummary)> {
    lookup_storage_anchor_in_overlays_with_bloom(overlays, None, account, prefix)
}

/// Milestone 50: Zero-decode, infallible cumulative-Bloom + per-layer-Bloom gated borrowed storage
/// anchor lookup (`OverlayHit<(u64, &SubtreeSummary)>`), preserving wipe/account-delete barriers.
#[inline]
pub fn lookup_storage_anchor_in_overlays_with_bloom_ref<'a>(
    overlays: &'a [Arc<CommitOverlay>],
    cumulative_bloom: Option<&OverlayBloom>,
    account: AccountHash,
    prefix: &NibblePath,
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
            && let Some(val) = layer.storage_anchors.get(&(account, *prefix))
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

/// Milestone 50: Zero-decode cumulative-Bloom + per-layer-Bloom gated storage anchor lookup:
/// returns a ~5 ns `Arc`-backed `(u64, SubtreeSummary)` directly from `layer.storage_anchors`
/// while strictly preserving wipe/account-delete barriers!
#[inline]
pub fn lookup_storage_anchor_in_overlays_with_bloom(
    overlays: &[Arc<CommitOverlay>],
    cumulative_bloom: Option<&OverlayBloom>,
    account: AccountHash,
    prefix: &NibblePath,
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
    prefix: &NibblePath,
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
            && let Some(val) = layer.state_anchors_colocated.get(prefix)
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
    prefix: &NibblePath,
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
            && let Some(val) = layer.storage_anchors_colocated.get(&(account, *prefix))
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
    let mut state_anc: HashMap<NibblePath, Option<&SubtreeSummary>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut stor_anc: HashMap<(AccountHash, NibblePath), Option<(u64, &SubtreeSummary)>, FastBuildHasher> =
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
        let key = DbKey::state_merkle_anchor(prefix).expect("validated v2 state anchor");
        match val_opt {
            Some(summary) => {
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
        let key =
            DbKey::storage_merkle_anchor(account, prefix).expect("validated v2 storage anchor");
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
    let mut state_anc: HashMap<NibblePath, Option<&SubtreeSummary>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut state_anc_coloc: HashMap<NibblePath, Option<&SubtreeSummary>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut stor_anc: HashMap<(AccountHash, NibblePath), Option<(u64, &SubtreeSummary)>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut stor_anc_coloc: HashMap<
        (AccountHash, NibblePath),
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
        let key = DbKey::state_merkle_anchor(prefix).expect("validated v6 state anchor");
        match val_opt {
            Some(summary) => {
                merkle_ops.insert(key, TreeOp::Put(summary.encode_v4()));
            }
            None => {
                merkle_ops.insert(key, TreeOp::Delete);
            }
        }
    }
    for (prefix, val_opt) in state_anc_coloc {
        let key = DbKey::state_merkle_anchor(prefix).expect("validated v6 colocated state anchor");
        match val_opt {
            Some(summary) => {
                phys_ops.insert(key, TreeOp::Put(summary.encode_v4()));
            }
            None => {
                phys_ops.insert(key, TreeOp::Delete);
            }
        }
    }
    for ((account, prefix), val_opt) in stor_anc {
        let key =
            DbKey::storage_merkle_anchor(account, prefix).expect("validated v6 storage anchor");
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
        let key = DbKey::storage_merkle_anchor(account, prefix)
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
