#![forbid(unsafe_code)]

//! Format v2 Unified Inline-Merkle Ethereum MPT engine (Yellow Paper Appendix C & D).
//!
//! Eliminates separate `StateTrieNodes` and `StorageTrieNodes` RLP tables completely by:
//! 1. Computing exact Ethereum MPT subtree hashes directly in-memory from co-located, sorted
//!    `FlatAccount` (`Tag 1`) and `FlatStorage` (`Tag 3`) entries inside 4 KiB CoW `DataPage`s
//!    using stack-only RLP buffers (zero heap `BranchNode`/`ExtensionNode` churn).
//! 2. Persisting only ultra-compact (~38 B) monoidal [`SubtreeSummary`] anchors at a fixed upper
//!    prefix depth (`Tag 4` for state trie, `Tag 5` for large multi-page storage tries), cutting
//!    stored trie metadata by >99% and total DB size by ~40–55% while preserving 100% bit-identical
//!    Ethereum `state_root` and per-account `storage_root` values across inserts, updates,
//!    deletions (branch collapse), and `SELFDESTRUCT` storage wipes.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use thiserror::Error;

use crate::cache::{FastBuildHasher, StripedCounter};
use crate::codec::{
    AccountState, CodecError, parse_rlp_list_payload, rlp_decode_bytes, rlp_encode_u256_stack,
    rlp_split_item,
};
use crate::keccak_simd::keccak256_batch;
use crate::key::{
    AccountHash, CompactAnchorPrefix, CompactPath, EMPTY_TRIE_HASH, H256, NibblePath, SlotHash,
    U256, keccak256,
};
use crate::page::PageRef;

/// Default upper anchor depth for the Format v2 state trie (`D = 3` -> `4,096` prefix buckets,
/// at most `~155 KiB` total anchor metadata — <0.5% of DB size while keeping every dirty bucket
/// to ~1–2 co-located 4 KiB `DataPage`s even on multi-million-account state!).
pub const DEFAULT_STATE_ANCHOR_DEPTH: usize = 3;

/// Anchor depth for huge storage tries (`D = 1` -> `16` buckets, ~600 B total metadata).
pub const LARGE_STORAGE_ANCHOR_DEPTH: usize = 1;

/// Threshold (number of slots in an account) above which Format v2 maintains adaptive per-account
/// `Tag 5` storage anchors instead of hashing the single co-located page directly.
pub const STORAGE_ANCHOR_THRESHOLD: usize = 20;

/// Adaptive split threshold for Format v2 `Tag 4` state buckets: buckets exceeding this count
/// automatically split into 16 inline child summaries (`SplitBranch16`) at `depth + 1` (up to
/// `MAX_ADAPTIVE_DEPTH`), keeping dirty bucket scans to ~5–18 accounts instead of ~88–128!
pub const ADAPTIVE_STATE_SPLIT_THRESHOLD: usize = 20;

/// Adaptive split threshold for Format v2 `Tag 5` storage buckets on contracts (USDT/WETH/ERC20).
pub const ADAPTIVE_STORAGE_SPLIT_THRESHOLD: usize = 20;

/// Maximum adaptive anchor depth (`16^6 = 16.7M` buckets => ~18 entries / 1 page even at 300M rows).
pub const MAX_ADAPTIVE_DEPTH: usize = 6;

/// Format v6 (`FORMAT_MAJOR_V6 = 6`) adaptive state trie max depth (`D = 6` leaf-split -> `D = 7`
/// micro-buckets of `~1.6` accounts on 435M-account Mainnet, co-located in `physical_root`!).
pub const V6_STATE_MAX_ADAPTIVE_DEPTH: usize = 7;

/// Format v6 adaptive storage trie max depth (`D = 6` leaf-split -> `D = 7` micro-buckets even for
/// `100M+`-slot Glamsterdam mega-contracts, co-located in `physical_root`!).
pub const V6_STORAGE_MAX_ADAPTIVE_DEPTH: usize = 7;

/// Format v6 state leaf-split threshold (buckets with `> 6` accounts get a `SplitBranch16` anchor;
/// bottom leaf-splits co-locate right inside `physical_root` `DataV5` leaf pages!).
pub const V6_STATE_SPLIT_THRESHOLD: usize = 16;

/// Format v6 storage leaf-split threshold (contracts/prefixes with `> 8` slots get a
/// `SplitBranch16` anchor; bottom leaf-splits co-locate right inside `physical_root` `DataV5`!).
pub const V6_STORAGE_SPLIT_THRESHOLD: usize = 20;

/// Format v6 `DataV5` page-local 35-byte singleton reference child tag inside `wire tag 5`
/// (`SplitBranch16`): `[ctag = 5u8 (1 B)][target_slot_idx: u16 LE (2 B)][leaf_hash: [u8; 32] (32 B)]`.
/// Only valid on `DataV5` `StateMerkleAnchor` cells carrying `DATA_V5_FLAG_ANCHOR_LOCAL_REFS`.
pub(crate) const SPLIT16_CTAG_LOCAL_SINGLETON: u8 = 5;

/// Internal-only in-memory `phys_ops` staging child tag for [`SubtreeSummary::HashedSingleLeaf`]:
/// `[ctag = 6u8 (1 B)][key: [u8; 32] (32 B)][leaf_hash: [u8; 32] (32 B)]` (65 B).
/// Converted into 35-byte [`SPLIT16_CTAG_LOCAL_SINGLETON`] when `FlatAccount(key)` is on the same
/// `DataV5` page, or materialized to canonical `ctag = 3` (`SingleLeaf`) before page encoding on
/// page splits. NEVER written to disk; strictly rejected by `KvPageView::decode` and `decode_for_format`!
pub(crate) const SPLIT16_CTAG_STAGING_SINGLETON: u8 = 6;

/// Exact Ethereum Yellow Paper MPT child reference (Eq. 194):
/// - `Empty`: empty slot (`0x80` in Branch RLP)
/// - `Inline`: raw node RLP when `rlp.len() < 32` (embedded verbatim without hashing)
/// - `Hash`: `keccak256(rlp)` when `rlp.len() >= 32` (encoded as `0xa0 || hash`)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MptChildRef {
    #[default]
    Empty,
    Inline {
        len: u8,
        bytes: [u8; 31],
    },
    Hash(H256),
}

impl MptChildRef {
    /// Construct an `MptChildRef` from canonical MPT node RLP following Yellow Paper Eq. 194.
    #[inline]
    pub fn from_node_rlp(rlp: &[u8]) -> Self {
        if rlp.len() < 32 {
            let mut bytes = [0u8; 31];
            bytes[..rlp.len()].copy_from_slice(rlp);
            Self::Inline {
                len: rlp.len() as u8,
                bytes,
            }
        } else {
            Self::Hash(keccak256(rlp))
        }
    }

    /// Convert a root-level `MptChildRef` into its 32-byte Ethereum root hash.
    /// Per Yellow Paper, the root node is ALWAYS Keccak-256 hashed even if its RLP is `< 32` bytes.
    #[inline]
    pub fn to_root_hash(self) -> H256 {
        match self {
            Self::Empty => EMPTY_TRIE_HASH,
            Self::Inline { len, bytes } => keccak256(&bytes[..len as usize]),
            Self::Hash(h) => h,
        }
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        matches!(self, Self::Empty)
    }

    /// Append this child reference as a single RLP item into `dst` starting at `pos`, returning
    /// the new cursor position.
    #[inline]
    fn write_rlp_item(self, dst: &mut [u8], pos: usize) -> usize {
        match self {
            Self::Empty => {
                dst[pos] = 0x80;
                pos + 1
            }
            Self::Inline { len, bytes } => {
                let n = len as usize;
                dst[pos..pos + n].copy_from_slice(&bytes[..n]);
                pos + n
            }
            Self::Hash(h) => {
                dst[pos] = 0xa0;
                dst[pos + 1..pos + 33].copy_from_slice(h.as_bytes());
                pos + 33
            }
        }
    }
}

/// 16-child radix branch node helper computing canonical Ethereum Branch RLP on the stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct InlineBranchNode {
    pub children: [MptChildRef; 16],
}

impl InlineBranchNode {
    /// Encode `[c0, c1, ..., c15, 0x80]` into a stack buffer `[u8; 560]` with zero heap
    /// allocations and return its exact Yellow Paper `MptChildRef`.
    #[inline]
    pub fn compute_mpt_ref(&self) -> MptChildRef {
        // Max payload = 16 * 33 + 1 = 529 bytes; reserve 3 bytes at front for list header.
        let mut buf = [0u8; 544];
        let mut pos = 3usize;
        for &child in &self.children {
            pos = child.write_rlp_item(&mut buf, pos);
        }
        // Empty 17th item (branch value slot = 0x80, since all Ethereum keys are fixed 64 nibbles).
        buf[pos] = 0x80;
        pos += 1;

        let payload_len = pos - 3;
        let start = write_rlp_list_header_prefix(&mut buf, 3, payload_len);
        MptChildRef::from_node_rlp(&buf[start..pos])
    }
}

/// Inline-first immutable RLP byte buffer for [`SubtreeSummary::SingleLeaf`].
///
/// Stores up to `38` bytes inline with ZERO heap allocation (covering **100%** of all Ethereum
/// storage slot RLP payloads, which are `<= 33` bytes!) and falls back to shared `Arc<[u8]>` for
/// longer account RLPs (`70..=110` bytes), making sibling `SubtreeSummary::clone()` O(1) with
/// zero heap allocation or `memcpy`. Fits completely inside [`SubtreeSummary`]'s compact
/// `80`-byte enum footprint (`sizeof(SubtreeSummary)` stays `<= 80` bytes!).
#[derive(Clone, Debug)]
pub struct SmallRlp(SmallRlpRepr);

#[derive(Clone, Debug)]
enum SmallRlpRepr {
    Inline { len: u8, bytes: [u8; 38] },
    Heap(Arc<[u8]>),
}

impl SmallRlp {
    /// Maximum byte length stored inline without heap allocation (`38 >= 33` max U256 RLP).
    pub const INLINE_CAP: usize = 38;

    #[inline]
    pub fn from_slice(src: &[u8]) -> Self {
        if src.len() <= Self::INLINE_CAP {
            let mut bytes = [0u8; Self::INLINE_CAP];
            bytes[..src.len()].copy_from_slice(src);
            Self(SmallRlpRepr::Inline {
                len: src.len() as u8,
                bytes,
            })
        } else {
            Self(SmallRlpRepr::Heap(Arc::from(src)))
        }
    }

    #[inline]
    pub fn from_vec(v: Vec<u8>) -> Self {
        if v.len() <= Self::INLINE_CAP {
            Self::from_slice(&v)
        } else {
            Self(SmallRlpRepr::Heap(Arc::from(v)))
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match &self.0 {
            SmallRlpRepr::Inline { len, bytes } => &bytes[..*len as usize],
            SmallRlpRepr::Heap(b) => b,
        }
    }

    #[inline]
    pub fn is_inline(&self) -> bool {
        matches!(self.0, SmallRlpRepr::Inline { .. })
    }

    #[inline]
    pub fn heap_bytes(&self) -> usize {
        match &self.0 {
            SmallRlpRepr::Inline { .. } => 0,
            SmallRlpRepr::Heap(b) => b.len(),
        }
    }
}

impl std::ops::Deref for SmallRlp {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for SmallRlp {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl PartialEq for SmallRlp {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for SmallRlp {}

impl From<Vec<u8>> for SmallRlp {
    #[inline]
    fn from(v: Vec<u8>) -> Self {
        Self::from_vec(v)
    }
}

impl From<&[u8]> for SmallRlp {
    #[inline]
    fn from(s: &[u8]) -> Self {
        Self::from_slice(s)
    }
}

/// 100% `Copy` compact child summary stored inline inside [`SplitChildren16`] (zero `Drop` glue!).
///
/// Eliminates both `core::array::try_from_fn::<NeverShortCircuit<SubtreeSummary>, 16>` on
/// `Arc::make_mut` AND the 16-element `Arc<[SubtreeSummary; 16]>::drop_slow` loop on the main
/// execution thread: cloning `[InlineChild; 16]` lowers to a single contiguous `1,168 B` `memcpy`,
/// and dropping a `SplitChildren16` with `heap_rlps == None` (100% of storage anchors and >95% of
/// Format v6 state anchors) is a single null-pointer check!
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum InlineChild {
    #[default]
    Empty,
    SingleLeafInline {
        key: CompactPath,
        len: u8,
        bytes: [u8; SmallRlp::INLINE_CAP],
    },
    /// Key stored inline; RLP bytes (`> 38 B`) live in `SplitChildren16::heap_rlps[nib]`.
    SingleLeafHeap {
        key: CompactPath,
    },
    HashedSingleLeaf {
        key: CompactPath,
        leaf_hash: H256,
        child_depth: u8,
    },
    BranchAt {
        branch_path: CompactPath,
        branch_ref: MptChildRef,
    },
    SplitBranchAt {
        branch_path: CompactPath,
        branch_ref: MptChildRef,
    },
    CoLocatedSplitBranchAt {
        branch_path: CompactPath,
        branch_ref: MptChildRef,
    },
}

impl InlineChild {
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline(always)]
    pub fn is_single_leaf(&self) -> bool {
        matches!(
            self,
            Self::SingleLeafInline { .. } | Self::SingleLeafHeap { .. }
        )
    }

    #[inline(always)]
    pub fn is_empty_or_single_leaf(&self) -> bool {
        matches!(
            self,
            Self::Empty | Self::SingleLeafInline { .. } | Self::SingleLeafHeap { .. }
        )
    }

    #[inline(always)]
    pub fn is_hashed_single_leaf(&self) -> bool {
        matches!(self, Self::HashedSingleLeaf { .. })
    }

    #[inline(always)]
    pub fn hashed_single_leaf_key(&self) -> Option<CompactPath> {
        match self {
            Self::HashedSingleLeaf { key, .. } => Some(*key),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn is_split(&self) -> bool {
        matches!(
            self,
            Self::SplitBranchAt { .. } | Self::CoLocatedSplitBranchAt { .. }
        )
    }

    #[inline(always)]
    pub fn is_colocated_split(&self) -> bool {
        matches!(self, Self::CoLocatedSplitBranchAt { .. })
    }
}

type HeapRlpSlots = [Option<Arc<[u8]>>; 16];

/// Compact `Copy`-backed 16-child container for [`SubtreeSummary::SplitBranch16`].
///
/// Keeps all 16 inline child descriptors in a `Copy` `[InlineChild; 16]` array (`1,168 B`, zero
/// `Drop` glue) and lazily allocates `heap_rlps` ONLY when at least one child is a `SingleLeaf`
/// whose RLP exceeds `SmallRlp::INLINE_CAP` (`38 B`) — so `heap_rlps` is `None` for 100% of
/// storage anchors and >95% of Format v6 state anchors!
#[derive(Debug)]
pub struct SplitChildren16 {
    slots: [InlineChild; 16],
    heap_rlps: Option<Box<HeapRlpSlots>>,
    heap_count: u8,
}

const _: () = {
    assert!(!std::mem::needs_drop::<[InlineChild; 16]>());
    assert!(std::mem::size_of::<InlineChild>() <= 74);
    assert!(std::mem::size_of::<SplitChildren16>() <= 1200);
};

impl Default for SplitChildren16 {
    #[inline]
    fn default() -> Self {
        Self {
            slots: [InlineChild::Empty; 16],
            heap_rlps: None,
            heap_count: 0,
        }
    }
}

impl Clone for SplitChildren16 {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            slots: self.slots,
            heap_rlps: self.heap_rlps.clone(),
            heap_count: self.heap_count,
        }
    }
}

impl PartialEq for SplitChildren16 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.slots != other.slots || self.heap_count != other.heap_count {
            return false;
        }
        if self.heap_count == 0 {
            return true;
        }
        match (&self.heap_rlps, &other.heap_rlps) {
            (Some(a), Some(b)) => {
                for i in 0..16 {
                    if matches!(self.slots[i], InlineChild::SingleLeafHeap { .. })
                        && a[i].as_deref() != b[i].as_deref()
                    {
                        return false;
                    }
                }
                true
            }
            (None, None) => true,
            _ => false,
        }
    }
}

impl Eq for SplitChildren16 {}

impl std::ops::Index<usize> for SplitChildren16 {
    type Output = InlineChild;

    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        &self.slots[index]
    }
}

impl From<[SubtreeSummary; 16]> for SplitChildren16 {
    #[inline]
    fn from(arr: [SubtreeSummary; 16]) -> Self {
        Self::from_array(arr)
    }
}

impl SplitChildren16 {
    #[inline]
    pub fn empty() -> Self {
        Self::default()
    }

    #[inline]
    pub fn from_array(arr: [SubtreeSummary; 16]) -> Self {
        let mut out = Self::default();
        for (i, child) in arr.into_iter().enumerate() {
            out.set_slot(i, child.into_compact_child());
        }
        out
    }

    #[inline]
    pub fn from_array_v6(arr: [SubtreeSummary; 16]) -> Self {
        let mut out = Self::default();
        for (i, child) in arr.into_iter().enumerate() {
            out.set_slot(i, child.into_compact_child_v6());
        }
        out
    }

    #[inline]
    pub fn from_slice_ref(arr: &[SubtreeSummary; 16], is_v6: bool) -> Self {
        let mut out = Self::default();
        for (i, child) in arr.iter().enumerate() {
            let compacted = if is_v6 {
                child.compact_child_v6()
            } else {
                child.compact_child()
            };
            out.set_slot(i, compacted);
        }
        out
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, InlineChild> {
        self.slots.iter()
    }

    #[inline]
    pub fn is_leaf_split(&self) -> bool {
        self.slots.iter().all(|c| !c.is_split())
    }

    #[inline]
    pub fn has_hashed_single_leaf(&self) -> bool {
        self.slots.iter().any(InlineChild::is_hashed_single_leaf)
    }

    const HEAP_RLPS_BOX_BYTES: usize = std::mem::size_of::<HeapRlpSlots>();

    #[inline]
    pub fn heap_bytes_sum(&self) -> usize {
        if self.heap_count == 0 {
            return 0;
        }
        let Some(ref rlps) = self.heap_rlps else {
            return 0;
        };
        let mut sum = Self::HEAP_RLPS_BOX_BYTES;
        for arc in rlps.iter().flatten() {
            sum += arc.len();
        }
        sum
    }

    #[inline]
    pub fn heap_bytes_u16(&self) -> u16 {
        self.heap_bytes_sum().min(u16::MAX as usize) as u16
    }

    #[inline]
    pub fn rlp_slice_at(&self, nib: usize) -> Option<&[u8]> {
        match &self.slots[nib] {
            InlineChild::SingleLeafInline { len, bytes, .. } => Some(&bytes[..*len as usize]),
            InlineChild::SingleLeafHeap { .. } => self
                .heap_rlps
                .as_deref()
                .and_then(|arr| arr[nib].as_deref()),
            _ => None,
        }
    }

    #[inline]
    pub fn get_summary(&self, nib: usize) -> SubtreeSummary {
        match self.slots[nib] {
            InlineChild::Empty => SubtreeSummary::Empty,
            InlineChild::SingleLeafInline { key, len, bytes } => SubtreeSummary::SingleLeaf {
                key,
                value_rlp: SmallRlp(SmallRlpRepr::Inline { len, bytes }),
            },
            InlineChild::SingleLeafHeap { key } => {
                let arc = self
                    .heap_rlps
                    .as_deref()
                    .and_then(|arr| arr[nib].as_ref())
                    .expect("SingleLeafHeap invariant: heap_rlps[nib] is Some");
                SubtreeSummary::SingleLeaf {
                    key,
                    value_rlp: SmallRlp(SmallRlpRepr::Heap(Arc::clone(arc))),
                }
            }
            InlineChild::HashedSingleLeaf {
                key,
                leaf_hash,
                child_depth,
            } => SubtreeSummary::HashedSingleLeaf {
                key,
                leaf_hash,
                child_depth,
            },
            InlineChild::BranchAt {
                branch_path,
                branch_ref,
            } => SubtreeSummary::BranchAt {
                branch_path,
                branch_ref,
            },
            InlineChild::SplitBranchAt {
                branch_path,
                branch_ref,
            } => SubtreeSummary::SplitBranchAt {
                branch_path,
                branch_ref,
            },
            InlineChild::CoLocatedSplitBranchAt {
                branch_path,
                branch_ref,
            } => SubtreeSummary::CoLocatedSplitBranchAt {
                branch_path,
                branch_ref,
            },
        }
    }

    #[inline]
    pub fn to_summary_array(&self) -> [SubtreeSummary; 16] {
        std::array::from_fn(|i| self.get_summary(i))
    }

    /// Install an already-compacted child at `nib`, returning `(old_heap_bytes, new_heap_bytes)`.
    #[inline]
    pub fn set_slot(&mut self, nib: usize, child: SubtreeSummary) -> (usize, usize) {
        let had_box = self.heap_rlps.is_some();
        let mut old_b = if matches!(self.slots[nib], InlineChild::SingleLeafHeap { .. }) {
            let b = self
                .heap_rlps
                .as_mut()
                .and_then(|arr| arr[nib].take())
                .map_or(0, |a| a.len());
            self.heap_count = self.heap_count.saturating_sub(1);
            b
        } else {
            0
        };

        let mut new_b = 0usize;
        self.slots[nib] = match child {
            SubtreeSummary::Empty => InlineChild::Empty,
            SubtreeSummary::SingleLeaf { key, value_rlp } => match value_rlp.0 {
                SmallRlpRepr::Inline { len, bytes } => {
                    InlineChild::SingleLeafInline { key, len, bytes }
                }
                SmallRlpRepr::Heap(arc) => {
                    new_b = arc.len();
                    let arr = self
                        .heap_rlps
                        .get_or_insert_with(|| Box::new(std::array::from_fn(|_| None)));
                    arr[nib] = Some(arc);
                    self.heap_count += 1;
                    InlineChild::SingleLeafHeap { key }
                }
            },
            SubtreeSummary::HashedSingleLeaf {
                key,
                leaf_hash,
                child_depth,
            } => InlineChild::HashedSingleLeaf {
                key,
                leaf_hash,
                child_depth,
            },
            SubtreeSummary::BranchAt {
                branch_path,
                branch_ref,
            } => InlineChild::BranchAt {
                branch_path,
                branch_ref,
            },
            SubtreeSummary::SplitBranchAt {
                branch_path,
                branch_ref,
            } => InlineChild::SplitBranchAt {
                branch_path,
                branch_ref,
            },
            SubtreeSummary::CoLocatedSplitBranchAt {
                branch_path,
                branch_ref,
            } => InlineChild::CoLocatedSplitBranchAt {
                branch_path,
                branch_ref,
            },
            SubtreeSummary::SplitBranch16 {
                branch_path,
                branch_ref,
                ..
            } => InlineChild::SplitBranchAt {
                branch_path,
                branch_ref,
            },
        };

        if self.heap_count == 0 && self.heap_rlps.is_some() {
            self.heap_rlps = None;
        }
        let has_box = self.heap_rlps.is_some();
        if had_box && !has_box {
            old_b += Self::HEAP_RLPS_BOX_BYTES;
        } else if !had_box && has_box {
            new_b += Self::HEAP_RLPS_BOX_BYTES;
        }
        (old_b, new_b)
    }

    /// Compact `child` (using Format v6 co-located compaction when `is_v6`) and install at `nib`.
    #[inline]
    pub fn set_compact_slot(&mut self, nib: usize, child: SubtreeSummary, is_v6: bool) {
        let compacted = if is_v6 {
            child.into_compact_child_v6()
        } else {
            child.into_compact_child()
        };
        let _ = self.set_slot(nib, compacted);
    }

    /// Fast O(1) slot copy from another [`SplitChildren16`] (used by speculative reuse).
    #[inline]
    pub fn copy_slot_from(&mut self, nib: usize, src: &Self) {
        if matches!(self.slots[nib], InlineChild::SingleLeafHeap { .. }) {
            if let Some(ref mut arr) = self.heap_rlps {
                arr[nib] = None;
            }
            self.heap_count = self.heap_count.saturating_sub(1);
        }
        let s = src.slots[nib];
        self.slots[nib] = s;
        if matches!(s, InlineChild::SingleLeafHeap { .. }) {
            let arc = src
                .heap_rlps
                .as_deref()
                .and_then(|arr| arr[nib].as_ref())
                .expect("SingleLeafHeap invariant");
            let arr = self
                .heap_rlps
                .get_or_insert_with(|| Box::new(std::array::from_fn(|_| None)));
            arr[nib] = Some(Arc::clone(arc));
            self.heap_count += 1;
        } else if self.heap_count == 0 && self.heap_rlps.is_some() {
            self.heap_rlps = None;
        }
    }

    #[inline]
    fn set_inline_slot(&mut self, nib: usize, slot: InlineChild) {
        debug_assert!(!matches!(slot, InlineChild::SingleLeafHeap { .. }));
        if matches!(self.slots[nib], InlineChild::SingleLeafHeap { .. }) {
            if let Some(ref mut arr) = self.heap_rlps {
                arr[nib] = None;
            }
            self.heap_count = self.heap_count.saturating_sub(1);
            if self.heap_count == 0 {
                self.heap_rlps = None;
            }
        }
        self.slots[nib] = slot;
    }

    #[inline]
    pub(crate) fn convert_single_leaf_to_hashed(
        &mut self,
        nib: usize,
        leaf_hash: H256,
        child_depth: u8,
        child_heap_bytes: Option<&mut u16>,
    ) {
        let key = match self.slots[nib] {
            InlineChild::SingleLeafInline { key, .. } | InlineChild::SingleLeafHeap { key } => key,
            _ => return,
        };
        let had_box = self.heap_rlps.is_some();
        let mut old_b = if matches!(self.slots[nib], InlineChild::SingleLeafHeap { .. }) {
            let b = self
                .heap_rlps
                .as_mut()
                .and_then(|arr| arr[nib].take())
                .map_or(0, |a| a.len());
            self.heap_count = self.heap_count.saturating_sub(1);
            if self.heap_count == 0 {
                self.heap_rlps = None;
            }
            b
        } else {
            0
        };
        if had_box && self.heap_rlps.is_none() {
            old_b += Self::HEAP_RLPS_BOX_BYTES;
        }
        if let Some(hb) = child_heap_bytes
            && *hb != u16::MAX
            && old_b > 0
        {
            *hb = (*hb as usize).saturating_sub(old_b) as u16;
        }
        self.slots[nib] = InlineChild::HashedSingleLeaf {
            key,
            leaf_hash,
            child_depth,
        };
    }
}

/// Exact, closed-form monoidal Merkle summary for ALL flat keys sharing a prefix `p`.
///
/// Combining 16 child `SubtreeSummary` values at prefix `p` produces the exact parent
/// `SubtreeSummary` without ever emitting illegal 1-child Branch nodes and automatically
/// collapsing branches back into Leaves or Extensions on deletions!
#[derive(Clone, Debug, Eq, Default)]
pub enum SubtreeSummary {
    /// 0 live keys under this prefix.
    #[default]
    Empty,
    /// Exactly 1 live key `(full_64_nibble_key, canonical_value_rlp)` under this prefix.
    SingleLeaf {
        key: CompactPath,
        value_rlp: SmallRlp,
    },
    /// Format v6 zero-heap-allocation pre-hashed singleton leaf reference (`<= 66 B` inline inside
    /// `SubtreeSummary`'s `80 B` footprint — eliminates `Box<[u8]>` heap allocs AND repeated
    /// Keccak-256 hashing for clean singleton siblings inside co-located `SplitBranch16` anchors!).
    ///
    /// Holds the exact 64-nibble `key`, the exact precomputed
    /// `leaf_hash = keccak256(leaf_rlp(key[child_depth..64], value_rlp))`, and `child_depth`.
    #[doc(hidden)]
    HashedSingleLeaf {
        key: CompactPath,
        leaf_hash: H256,
        child_depth: u8,
    },
    /// At least 2 live keys under this prefix whose topmost Ethereum MPT Branch sits at
    /// `branch_path` (`branch_path.len() >= prefix.len()`) with exact Branch reference `branch_ref`.
    BranchAt {
        branch_path: CompactPath,
        branch_ref: MptChildRef,
    },
    /// Adaptive split marker: identical MPT semantics to `BranchAt`, AND signals that this
    /// prefix exceeded the adaptive split threshold so its 16 child prefixes (`prefix || 0..15`)
    /// maintain independent `Tag 4` / `Tag 5` `SubtreeSummary` anchors in `merkle_root` (v4/v5/v6)
    /// or `physical_root` (v2/v3) for O(1) incremental updates.
    SplitBranchAt {
        branch_path: CompactPath,
        branch_ref: MptChildRef,
    },
    /// Format v6 (`FORMAT_MAJOR_V6 = 6`) co-located leaf-split marker (`wire tag 6`, `ctag = 4`
    /// inside `wire tag 5`): identical MPT semantics to `SplitBranchAt`, AND signals that this
    /// leaf-level `SplitBranch16` anchor lives **CO-LOCATED inside `physical_root`** right next
    /// to its `FlatAccount` / `FlatStorage` rows on the same `DataV5` leaf page!
    CoLocatedSplitBranchAt {
        branch_path: CompactPath,
        branch_ref: MptChildRef,
    },
    /// Inline-16 adaptive split anchor (wire tag `4`): identical MPT semantics to `BranchAt` /
    /// `SplitBranchAt`, AND embeds all 16 direct child summaries (`prefix || 0..15`, each stored in
    /// compact non-nested form `Empty | SingleLeaf | BranchAt | SplitBranchAt`, ~600 B typical /
    /// `<= 2.4 KiB` worst case) directly inside the parent anchor.
    ///
    /// Eliminates ALL 15 sibling anchor B+ tree lookups on every incremental dirty update!
    SplitBranch16 {
        branch_path: CompactPath,
        branch_ref: MptChildRef,
        children: Arc<SplitChildren16>,
        /// Milestone 51: Precomputed sum of child `SmallRlp::Heap` bytes (packed into existing
        /// alignment padding so `size_of::<SubtreeSummary>()` stays `<= 80 B`!) enabling O(1)
        /// zero-deref `SubtreeSummary::heap_bytes()` without chasing 16 children per anchor!
        child_heap_bytes: u16,
    },
}

const _: () = assert!(std::mem::size_of::<SubtreeSummary>() <= 80);

impl PartialEq for SubtreeSummary {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Empty, Self::Empty) => true,
            (
                Self::SingleLeaf {
                    key: k1,
                    value_rlp: v1,
                },
                Self::SingleLeaf {
                    key: k2,
                    value_rlp: v2,
                },
            ) => k1 == k2 && v1 == v2,
            (
                Self::HashedSingleLeaf {
                    key: k1,
                    leaf_hash: h1,
                    child_depth: d1,
                },
                Self::HashedSingleLeaf {
                    key: k2,
                    leaf_hash: h2,
                    child_depth: d2,
                },
            ) => k1 == k2 && h1 == h2 && d1 == d2,
            (
                Self::BranchAt {
                    branch_path: p1,
                    branch_ref: r1,
                },
                Self::BranchAt {
                    branch_path: p2,
                    branch_ref: r2,
                },
            )
            | (
                Self::SplitBranchAt {
                    branch_path: p1,
                    branch_ref: r1,
                },
                Self::SplitBranchAt {
                    branch_path: p2,
                    branch_ref: r2,
                },
            )
            | (
                Self::CoLocatedSplitBranchAt {
                    branch_path: p1,
                    branch_ref: r1,
                },
                Self::CoLocatedSplitBranchAt {
                    branch_path: p2,
                    branch_ref: r2,
                },
            ) => p1 == p2 && r1 == r2,
            (
                Self::SplitBranch16 {
                    branch_path: p1,
                    branch_ref: r1,
                    children: c1,
                    ..
                },
                Self::SplitBranch16 {
                    branch_path: p2,
                    branch_ref: r2,
                    children: c2,
                    ..
                },
            ) => p1 == p2 && r1 == r2 && c1 == c2,
            _ => false,
        }
    }
}

impl SubtreeSummary {
    #[inline]
    pub fn is_split(&self) -> bool {
        matches!(
            self,
            Self::SplitBranchAt { .. }
                | Self::CoLocatedSplitBranchAt { .. }
                | Self::SplitBranch16 { .. }
        )
    }

    /// Returns `true` if this child marker points to a Format v6 co-located leaf-split anchor
    /// stored inside `physical_root` (rather than `merkle_root`).
    #[inline]
    pub fn is_colocated_split(&self) -> bool {
        matches!(self, Self::CoLocatedSplitBranchAt { .. })
    }

    /// Returns `true` if this `SplitBranch16` is a leaf-level split (none of its 16 children are
    /// themselves split), meaning Format v6 co-locates it inside `physical_root` right next to its
    /// flat rows (except `State D = 3`, which always stays in `merkle_root` for `V2StateAnchorCache`).
    #[inline]
    pub fn is_leaf_split(&self) -> bool {
        match self {
            Self::SplitBranch16 { children, .. } => children.is_leaf_split(),
            _ => false,
        }
    }

    #[inline]
    pub fn inline_children(&self) -> Option<&SplitChildren16> {
        match self {
            Self::SplitBranch16 { children, .. } => Some(children),
            _ => None,
        }
    }

    #[inline]
    pub fn inline_children_arc(&self) -> Option<Arc<SplitChildren16>> {
        match self {
            Self::SplitBranch16 { children, .. } => Some(Arc::clone(children)),
            _ => None,
        }
    }

    /// Borrow the `Arc<SplitChildren16>` and its precomputed `child_heap_bytes` without cloning.
    #[inline]
    pub fn inline_children_with_heap(&self) -> Option<(&Arc<SplitChildren16>, u16)> {
        match self {
            Self::SplitBranch16 {
                children,
                child_heap_bytes,
                ..
            } => Some((children, *child_heap_bytes)),
            _ => None,
        }
    }

    /// Extract `(Arc<SplitChildren16>, child_heap_bytes)` by value for in-place `Arc::make_mut`
    /// mutation with ZERO `try_from_fn` and ZERO `free`+`malloc` when uniquely owned.
    #[inline]
    pub fn into_inline_children_arc(self) -> Option<(Arc<SplitChildren16>, u16)> {
        match self {
            Self::SplitBranch16 {
                children,
                child_heap_bytes,
                ..
            } => Some((children, child_heap_bytes)),
            _ => None,
        }
    }

    /// Compact `new_child` and install it at `children[nib]`, updating `child_heap_bytes`
    /// incrementally in O(1) without rescanning all 16 children.
    #[inline]
    pub fn set_split16_child(
        children: &mut SplitChildren16,
        child_heap_bytes: &mut u16,
        nib: usize,
        new_child: SubtreeSummary,
        is_v6: bool,
    ) {
        let compacted = if is_v6 {
            new_child.into_compact_child_v6()
        } else {
            new_child.into_compact_child()
        };
        let (old_b, new_b) = children.set_slot(nib, compacted);
        if *child_heap_bytes != u16::MAX {
            let updated = (*child_heap_bytes as usize)
                .saturating_sub(old_b)
                .saturating_add(new_b);
            *child_heap_bytes = updated.min(u16::MAX as usize) as u16;
        }
    }

    /// Extract all 16 inline children as an owned `[SubtreeSummary; 16]`.
    #[inline]
    pub fn into_inline_children_owned(self) -> Option<[SubtreeSummary; 16]> {
        match self {
            Self::SplitBranch16 { children, .. } => Some(children.to_summary_array()),
            _ => None,
        }
    }

    /// Return a strictly non-nested compact summary (`<= 147 B`, never `SplitBranch16`) suitable
    /// for embedding inside a parent `SplitBranch16::children` slot or upper cache levels.
    #[inline]
    pub fn compact_child(&self) -> Self {
        match self {
            Self::SplitBranch16 {
                branch_path,
                branch_ref,
                ..
            } => Self::SplitBranchAt {
                branch_path: *branch_path,
                branch_ref: *branch_ref,
            },
            other => other.clone(),
        }
    }

    /// Format v6 variant of [`compact_child`]: collapses a leaf-split `SplitBranch16` (no split
    /// children) into [`Self::CoLocatedSplitBranchAt`] so its parent routes directly to
    /// `physical_root`, and an interior `SplitBranch16` into [`Self::SplitBranchAt`] (`merkle_root`).
    #[inline]
    pub fn compact_child_v6(&self) -> Self {
        match self {
            Self::SplitBranch16 {
                branch_path,
                branch_ref,
                children,
                ..
            } => {
                if children.iter().all(|c| !c.is_split()) {
                    Self::CoLocatedSplitBranchAt {
                        branch_path: *branch_path,
                        branch_ref: *branch_ref,
                    }
                } else {
                    Self::SplitBranchAt {
                        branch_path: *branch_path,
                        branch_ref: *branch_ref,
                    }
                }
            }
            other => other.clone(),
        }
    }

    /// Zero-clone owned variant of [`compact_child`], moving `SingleLeaf.value_rlp` in-place.
    #[inline]
    pub fn into_compact_child(self) -> Self {
        match self {
            Self::SplitBranch16 {
                branch_path,
                branch_ref,
                ..
            } => Self::SplitBranchAt {
                branch_path,
                branch_ref,
            },
            other => other,
        }
    }

    /// Zero-clone owned variant of [`compact_child_v6`], moving `SingleLeaf.value_rlp` in-place.
    #[inline]
    pub fn into_compact_child_v6(self) -> Self {
        match self {
            Self::SplitBranch16 {
                branch_path,
                branch_ref,
                children,
                ..
            } => {
                if children.iter().all(|c| !c.is_split()) {
                    Self::CoLocatedSplitBranchAt {
                        branch_path,
                        branch_ref,
                    }
                } else {
                    Self::SplitBranchAt {
                        branch_path,
                        branch_ref,
                    }
                }
            }
            other => other,
        }
    }

    #[inline]
    pub fn into_split(self) -> Self {
        match self {
            Self::BranchAt {
                branch_path,
                branch_ref,
            } => Self::SplitBranchAt {
                branch_path,
                branch_ref,
            },
            other => other,
        }
    }

    /// Wrap a combined `BranchAt`/`SplitBranchAt`/`CoLocatedSplitBranchAt`/`SplitBranch16` with
    /// its 16 compact direct child summaries into a `SplitBranch16`.
    pub fn into_split16(self, children: &[SubtreeSummary; 16]) -> Self {
        let compact = Arc::new(SplitChildren16::from_slice_ref(children, false));
        self.into_split16_with_arc(compact)
    }

    /// Zero-clone owned variant of [`into_split16`], moving all 16 children without cloning
    /// `SingleLeaf.value_rlp` heap buffers.
    pub fn into_split16_owned(self, children: [SubtreeSummary; 16]) -> Self {
        let compact = Arc::new(SplitChildren16::from_array(children));
        self.into_split16_with_arc(compact)
    }

    /// Format v6 variant of [`into_split16`]: records leaf-split children as
    /// [`Self::CoLocatedSplitBranchAt`] (`physical_root`) and interior-split children as
    /// [`Self::SplitBranchAt`] (`merkle_root`).
    pub fn into_split16_v6(self, children: &[SubtreeSummary; 16]) -> Self {
        let compact = Arc::new(SplitChildren16::from_slice_ref(children, true));
        self.into_split16_with_arc(compact)
    }

    /// Precompute the total `SmallRlp::Heap` byte weight of 16 inline children.
    #[inline]
    pub fn compute_children_heap_bytes(children: &SplitChildren16) -> u16 {
        children.heap_bytes_u16()
    }

    /// Milestone 50 + 51: O(1) zero-deref exact owned heap bytes held by this `SubtreeSummary`
    /// (`SmallRlp` boxed account RLPs + `Arc<SplitChildren16>` child array + precomputed
    /// `child_heap_bytes`, with ZERO `Arc` pointer chase inside `pub_maps`/`stor_maps`!
    /// Uses `u16::MAX` as an overflow sentinel falling back to exact child scan for synthetic
    /// >64 KiB payloads).
    #[inline]
    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::SingleLeaf { value_rlp, .. } => value_rlp.heap_bytes(),
            Self::SplitBranch16 {
                child_heap_bytes,
                children,
                ..
            } => {
                let extra = if *child_heap_bytes == u16::MAX {
                    children.heap_bytes_sum()
                } else {
                    *child_heap_bytes as usize
                };
                // 16-byte ArcInner header + `size_of::<SplitChildren16>()`
                16 + std::mem::size_of::<SplitChildren16>() + extra
            }
            Self::Empty
            | Self::HashedSingleLeaf { .. }
            | Self::BranchAt { .. }
            | Self::SplitBranchAt { .. }
            | Self::CoLocatedSplitBranchAt { .. } => 0,
        }
    }

    /// Zero-clone owned Format v6 variant of [`into_split16_v6`], moving all 16 children in-place.
    pub fn into_split16_v6_owned(self, children: [SubtreeSummary; 16]) -> Self {
        let compact = Arc::new(SplitChildren16::from_array_v6(children));
        self.into_split16_with_arc(compact)
    }

    /// Wrap a combined `BranchAt`/`SplitBranchAt`/`CoLocatedSplitBranchAt`/`SplitBranch16` with
    /// an already-compacted `Arc<SplitChildren16>` and incrementally maintained `child_heap_bytes`.
    #[inline]
    pub fn into_split16_arc_with_heap(
        self,
        compact: Arc<SplitChildren16>,
        child_heap_bytes: u16,
    ) -> Self {
        debug_assert!(
            child_heap_bytes == u16::MAX
                || child_heap_bytes == Self::compute_children_heap_bytes(&compact),
            "incremental child_heap_bytes mismatch"
        );
        match self {
            Self::BranchAt {
                branch_path,
                branch_ref,
            }
            | Self::SplitBranchAt {
                branch_path,
                branch_ref,
            }
            | Self::CoLocatedSplitBranchAt {
                branch_path,
                branch_ref,
            }
            | Self::SplitBranch16 {
                branch_path,
                branch_ref,
                ..
            } => Self::SplitBranch16 {
                branch_path,
                branch_ref,
                children: compact,
                child_heap_bytes,
            },
            other => other,
        }
    }

    fn into_split16_with_arc(self, compact: Arc<SplitChildren16>) -> Self {
        match self {
            Self::BranchAt {
                branch_path,
                branch_ref,
            }
            | Self::SplitBranchAt {
                branch_path,
                branch_ref,
            }
            | Self::CoLocatedSplitBranchAt {
                branch_path,
                branch_ref,
            }
            | Self::SplitBranch16 {
                branch_path,
                branch_ref,
                ..
            } => {
                let child_heap_bytes = Self::compute_children_heap_bytes(&compact);
                Self::SplitBranch16 {
                    branch_path,
                    branch_ref,
                    children: compact,
                    child_heap_bytes,
                }
            }
            other => other,
        }
    }

    /// Compact binary wire encoding for Format v2 `Tag 4` / `Tag 5` anchor records.
    /// Typical size: `35–42 B` (`BranchAt`) or `~600 B` (`SplitBranch16` with 16 inline children).
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Self::Empty => vec![0u8],
            Self::SingleLeaf { key, value_rlp } => {
                debug_assert_eq!(key.len(), 64);
                let mut out = Vec::with_capacity(1 + 32 + 2 + value_rlp.len());
                out.push(1u8);
                out.extend_from_slice(key.packed_bytes());
                out.extend_from_slice(&(value_rlp.len() as u16).to_le_bytes());
                out.extend_from_slice(value_rlp);
                out
            }
            Self::HashedSingleLeaf { .. } => {
                unreachable!(
                    "HashedSingleLeaf cannot be encoded with standalone SubtreeSummary::encode(); use encode_v4_staging() or materialize first"
                );
            }
            Self::BranchAt {
                branch_path,
                branch_ref,
            }
            | Self::SplitBranchAt {
                branch_path,
                branch_ref,
            }
            | Self::CoLocatedSplitBranchAt {
                branch_path,
                branch_ref,
            } => {
                let tag_byte = match self {
                    Self::SplitBranchAt { .. } => 3u8,
                    Self::CoLocatedSplitBranchAt { .. } => 6u8,
                    _ => 2u8,
                };
                let p_bytes = branch_path.packed_bytes();
                let mut out = Vec::with_capacity(2 + p_bytes.len() + 33);
                out.push(tag_byte);
                out.push(branch_path.len() as u8);
                out.extend_from_slice(p_bytes);
                match *branch_ref {
                    MptChildRef::Hash(h) => {
                        out.push(0u8);
                        out.extend_from_slice(h.as_bytes());
                    }
                    MptChildRef::Inline { len, bytes } => {
                        out.push(len);
                        out.extend_from_slice(&bytes[..len as usize]);
                    }
                    MptChildRef::Empty => {
                        out.push(0xffu8);
                    }
                }
                out
            }
            Self::SplitBranch16 {
                branch_path,
                branch_ref,
                children,
                ..
            } => {
                let p_bytes = branch_path.packed_bytes();
                let mut out = Vec::with_capacity(2 + p_bytes.len() + 33 + 16 * 40);
                out.push(4u8);
                out.push(branch_path.len() as u8);
                out.extend_from_slice(p_bytes);
                match *branch_ref {
                    MptChildRef::Hash(h) => {
                        out.push(0u8);
                        out.extend_from_slice(h.as_bytes());
                    }
                    MptChildRef::Inline { len, bytes } => {
                        out.push(len);
                        out.extend_from_slice(&bytes[..len as usize]);
                    }
                    MptChildRef::Empty => {
                        out.push(0xffu8);
                    }
                }
                for i in 0..16 {
                    let enc = children.get_summary(i).encode();
                    out.extend_from_slice(&(enc.len() as u16).to_le_bytes());
                    out.extend_from_slice(&enc);
                }
                out
            }
        }
    }

    /// Format v4 zero-child-alloc compact wire encoding (`wire tag 5` for `SplitBranch16`):
    /// omits redundant child prefix bytes (`branch_path || nibble`) and uses 1-byte child tags
    /// (`0` = Empty, `1` = BranchAt@exact `32B`, `2` = SplitBranchAt@exact `32B`, `3` = general),
    /// shrinking typical 16-child anchors by ~15–20% with zero per-child heap allocations.
    pub fn encode_v4(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(match self {
            Self::Empty => 1,
            Self::SingleLeaf { value_rlp, .. } => 35 + value_rlp.len(),
            Self::HashedSingleLeaf { .. } => 65,
            Self::BranchAt { .. }
            | Self::SplitBranchAt { .. }
            | Self::CoLocatedSplitBranchAt { .. } => 42,
            Self::SplitBranch16 { .. } => 580,
        });
        self.encode_v4_into(&mut out);
        out
    }

    /// Fallible canonical Format v4 encoder: returns `Err` instead of panicking if this summary
    /// (or any inline child) is an unmaterialized internal [`Self::HashedSingleLeaf`].
    pub fn try_encode_v4(&self) -> Result<Vec<u8>, CodecError> {
        if self.has_hashed_single_leaf() {
            return Err(CodecError::MalformedRlp(
                "HashedSingleLeaf requires materialization before canonical encoding",
            ));
        }
        Ok(self.encode_v4())
    }

    /// Returns `true` if this summary or any of its inline `SplitBranch16` children is a
    /// [`Self::HashedSingleLeaf`].
    #[inline]
    pub(crate) fn has_hashed_single_leaf(&self) -> bool {
        match self {
            Self::HashedSingleLeaf { .. } => true,
            Self::SplitBranch16 { children, .. } => children.has_hashed_single_leaf(),
            _ => false,
        }
    }

    /// Internal Format v6 `phys_ops` staging encoder for co-located `StateMerkleAnchor`s:
    /// encodes any [`Self::HashedSingleLeaf`] child using internal staging tag `ctag = 6`
    /// (`[6u8][key: 32 B][leaf_hash: 32 B]` = 65 B) so `CowTx` / `encode_data_v5_page` can emit
    /// 35-byte page-local `ctag = 5` refs with ZERO Keccak-256 (or materialize off-page splits to
    /// canonical `ctag = 3`). NEVER written to disk!
    pub(crate) fn encode_v4_staging(&self) -> Vec<u8> {
        if !self.has_hashed_single_leaf() {
            return self.encode_v4();
        }
        let mut out = Vec::with_capacity(640);
        self.encode_v4_into_inner(&mut out, true);
        out
    }

    pub fn encode_v4_into(&self, out: &mut Vec<u8>) {
        self.encode_v4_into_inner(out, false);
    }

    fn encode_v4_into_inner(&self, out: &mut Vec<u8>, allow_staging_refs: bool) {
        match self {
            Self::SplitBranch16 {
                branch_path,
                branch_ref,
                children,
                ..
            } if branch_path.len() < 64 => {
                let p_bytes = branch_path.packed_bytes();
                let child_depth = branch_path.len() + 1;
                out.push(5u8);
                out.push(branch_path.len() as u8);
                out.extend_from_slice(p_bytes);
                match *branch_ref {
                    MptChildRef::Hash(h) => {
                        out.push(0u8);
                        out.extend_from_slice(h.as_bytes());
                    }
                    MptChildRef::Inline { len, bytes } => {
                        out.push(len);
                        out.extend_from_slice(&bytes[..len as usize]);
                    }
                    MptChildRef::Empty => {
                        out.push(0xffu8);
                    }
                }
                for (i, ch) in children.iter().enumerate() {
                    let mut expected_path = *branch_path;
                    expected_path.push(i as u8).expect("depth < 64");
                    match ch {
                        InlineChild::Empty => out.push(0u8),
                        InlineChild::BranchAt {
                            branch_path: cp,
                            branch_ref: MptChildRef::Hash(h),
                        } if cp.len() == child_depth && *cp == expected_path => {
                            out.push(1u8);
                            out.extend_from_slice(h.as_bytes());
                        }
                        InlineChild::SplitBranchAt {
                            branch_path: cp,
                            branch_ref: MptChildRef::Hash(h),
                        } if cp.len() == child_depth && *cp == expected_path => {
                            out.push(2u8);
                            out.extend_from_slice(h.as_bytes());
                        }
                        InlineChild::CoLocatedSplitBranchAt {
                            branch_path: cp,
                            branch_ref: MptChildRef::Hash(h),
                        } if cp.len() == child_depth && *cp == expected_path => {
                            out.push(4u8);
                            out.extend_from_slice(h.as_bytes());
                        }
                        InlineChild::HashedSingleLeaf {
                            key,
                            leaf_hash,
                            child_depth: d,
                        } if allow_staging_refs
                            && *d as usize == child_depth
                            && key.len() == 64 =>
                        {
                            out.push(SPLIT16_CTAG_STAGING_SINGLETON);
                            out.extend_from_slice(key.packed_bytes());
                            out.extend_from_slice(leaf_hash.as_bytes());
                        }
                        _ => {
                            out.push(3u8);
                            let enc = children.get_summary(i).encode();
                            out.extend_from_slice(&(enc.len() as u16).to_le_bytes());
                            out.extend_from_slice(&enc);
                        }
                    }
                }
            }
            Self::HashedSingleLeaf {
                key,
                leaf_hash,
                child_depth,
            } if allow_staging_refs && key.len() == 64 => {
                out.push(7u8);
                out.push(*child_depth);
                out.extend_from_slice(key.packed_bytes());
                out.extend_from_slice(leaf_hash.as_bytes());
            }
            _ => {
                out.extend_from_slice(&self.encode());
            }
        }
    }

    /// Encode with a leading `storage_generation: u64` using Format v4 zero-child-alloc compact
    /// `SplitBranch16` wire tag `5`.
    pub fn encode_storage_v4(&self, storage_generation: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(match self {
            Self::SplitBranch16 { .. } => 8 + 580,
            _ => 8 + 64,
        });
        out.extend_from_slice(&storage_generation.to_le_bytes());
        self.encode_v4_into(&mut out);
        out
    }

    /// Decode a Format v2..=v6 `Tag 4` anchor record (wire tags `0..=6`).
    pub fn decode(input: &[u8]) -> Result<Self, CodecError> {
        Self::decode_for_format(input, true)
    }

    /// Format-aware decode: strictly rejects Format v6 placement markers (`wire tag 6`
    /// `CoLocatedSplitBranchAt` and compact child `ctag = 4`) when `allow_v6 == false`, and
    /// always rejects internal staging tags (`wire tag 7` and `ctag = 6`).
    pub fn decode_for_format(input: &[u8], allow_v6: bool) -> Result<Self, CodecError> {
        Self::decode_for_format_inner(input, allow_v6, false)
    }

    /// Decode a Format v6 staging summary encoded by [`Self::encode_v4_staging`], accepting
    /// validated `HashedSingleLeaf` staging tags (`ctag = 6` and top-level `wire tag 7`).
    pub(crate) fn decode_v6_staging(input: &[u8]) -> Result<Self, CodecError> {
        Self::decode_for_format_inner(input, true, true)
    }

    fn decode_for_format_inner(
        input: &[u8],
        allow_v6: bool,
        allow_staging_refs: bool,
    ) -> Result<Self, CodecError> {
        if input.is_empty() {
            return Err(CodecError::Truncated {
                expected: 1,
                actual: 0,
            });
        }
        match input[0] {
            0 => {
                if input.len() != 1 {
                    return Err(CodecError::TrailingBytes(input.len() - 1));
                }
                Ok(Self::Empty)
            }
            7 if allow_staging_refs => {
                if input.len() < 66 {
                    return Err(CodecError::Truncated {
                        expected: 66,
                        actual: input.len(),
                    });
                }
                if input.len() > 66 {
                    return Err(CodecError::TrailingBytes(input.len() - 66));
                }
                let child_depth = input[1];
                if child_depth > 64 {
                    return Err(CodecError::MalformedRlp(
                        "HashedSingleLeaf staging child_depth > 64",
                    ));
                }
                let key = CompactPath::from_packed_checked(&input[2..34], 64)
                    .map_err(|_| CodecError::MalformedRlp("invalid HashedSingleLeaf key"))?;
                let mut leaf_hash = [0u8; 32];
                leaf_hash.copy_from_slice(&input[34..66]);
                Ok(Self::HashedSingleLeaf {
                    key,
                    leaf_hash: H256(leaf_hash),
                    child_depth,
                })
            }
            1 => {
                if input.len() < 35 {
                    return Err(CodecError::Truncated {
                        expected: 35,
                        actual: input.len(),
                    });
                }
                let key = CompactPath::from_packed_checked(&input[1..33], 64)
                    .map_err(|_| CodecError::MalformedRlp("invalid SingleLeaf key"))?;
                let rlp_len = u16::from_le_bytes([input[33], input[34]]) as usize;
                let expected = 35 + rlp_len;
                if input.len() < expected {
                    return Err(CodecError::Truncated {
                        expected,
                        actual: input.len(),
                    });
                }
                if input.len() > expected {
                    return Err(CodecError::TrailingBytes(input.len() - expected));
                }
                Ok(Self::SingleLeaf {
                    key,
                    value_rlp: SmallRlp::from_slice(&input[35..expected]),
                })
            }
            2..=6 => {
                let kind_tag = input[0];
                if kind_tag == 6 && !allow_v6 {
                    return Err(CodecError::MalformedRlp(
                        "Format v6 CoLocatedSplitBranchAt marker not allowed on legacy format",
                    ));
                }
                if input.len() < 3 {
                    return Err(CodecError::Truncated {
                        expected: 3,
                        actual: input.len(),
                    });
                }
                let plen = input[1] as usize;
                let pbytes = plen.div_ceil(2);
                let ref_off = 2 + pbytes;
                if input.len() < ref_off + 1 {
                    return Err(CodecError::Truncated {
                        expected: ref_off + 1,
                        actual: input.len(),
                    });
                }
                let branch_path = CompactPath::from_packed_checked(&input[2..ref_off], plen)
                    .map_err(|_| CodecError::MalformedRlp("invalid BranchAt path"))?;
                let tag = input[ref_off];
                let (branch_ref, mut pos) = if tag == 0 {
                    let end = ref_off + 33;
                    if input.len() < end {
                        return Err(CodecError::Truncated {
                            expected: end,
                            actual: input.len(),
                        });
                    }
                    let mut h = [0u8; 32];
                    h.copy_from_slice(&input[ref_off + 1..end]);
                    (MptChildRef::Hash(H256(h)), end)
                } else if tag <= 31 {
                    let n = tag as usize;
                    let end = ref_off + 1 + n;
                    if input.len() < end {
                        return Err(CodecError::Truncated {
                            expected: end,
                            actual: input.len(),
                        });
                    }
                    let mut bytes = [0u8; 31];
                    bytes[..n].copy_from_slice(&input[ref_off + 1..end]);
                    (MptChildRef::Inline { len: tag, bytes }, end)
                } else {
                    return Err(CodecError::MalformedRlp("invalid BranchAt MptChildRef tag"));
                };
                if kind_tag == 5 {
                    if branch_path.len() >= 64 {
                        return Err(CodecError::MalformedRlp("SplitBranch16 v4 depth >= 64"));
                    }
                    let mut children = SplitChildren16::empty();
                    for idx in 0..16usize {
                        let i = idx as u8;
                        if pos >= input.len() {
                            return Err(CodecError::Truncated {
                                expected: pos + 1,
                                actual: input.len(),
                            });
                        }
                        let ctag = input[pos];
                        pos += 1;
                        match ctag {
                            0 => {}
                            1 | 2 | 4 => {
                                if ctag == 4 && !allow_v6 {
                                    return Err(CodecError::MalformedRlp(
                                        "Format v6 compact CoLocatedSplitBranchAt child tag not allowed on legacy format",
                                    ));
                                }
                                if pos + 32 > input.len() {
                                    return Err(CodecError::Truncated {
                                        expected: pos + 32,
                                        actual: input.len(),
                                    });
                                }
                                let mut h = [0u8; 32];
                                h.copy_from_slice(&input[pos..pos + 32]);
                                pos += 32;
                                let mut cpath = branch_path;
                                cpath
                                    .push(i)
                                    .map_err(|_| CodecError::MalformedRlp("v4 child path overflow"))?;
                                let slot_val = if ctag == 1 {
                                    InlineChild::BranchAt {
                                        branch_path: cpath,
                                        branch_ref: MptChildRef::Hash(H256(h)),
                                    }
                                } else if ctag == 2 {
                                    InlineChild::SplitBranchAt {
                                        branch_path: cpath,
                                        branch_ref: MptChildRef::Hash(H256(h)),
                                    }
                                } else {
                                    InlineChild::CoLocatedSplitBranchAt {
                                        branch_path: cpath,
                                        branch_ref: MptChildRef::Hash(H256(h)),
                                    }
                                };
                                children.set_inline_slot(idx, slot_val);
                            }
                            3 => {
                                if pos + 2 > input.len() {
                                    return Err(CodecError::Truncated {
                                        expected: pos + 2,
                                        actual: input.len(),
                                    });
                                }
                                let clen =
                                    u16::from_le_bytes([input[pos], input[pos + 1]]) as usize;
                                pos += 2;
                                if pos + clen > input.len() {
                                    return Err(CodecError::Truncated {
                                        expected: pos + clen,
                                        actual: input.len(),
                                    });
                                }
                                let child_slice = &input[pos..pos + clen];
                                if matches!(child_slice.first(), Some(4 | 5)) {
                                    return Err(CodecError::MalformedRlp(
                                        "nested SplitBranch16 child forbidden",
                                    ));
                                }
                                let decoded = Self::decode_for_format_inner(
                                    child_slice,
                                    allow_v6,
                                    false,
                                )?;
                                children.set_slot(idx, decoded);
                                pos += clen;
                            }
                            SPLIT16_CTAG_STAGING_SINGLETON if allow_staging_refs => {
                                if pos + 64 > input.len() {
                                    return Err(CodecError::Truncated {
                                        expected: pos + 64,
                                        actual: input.len(),
                                    });
                                }
                                let key = CompactPath::from_packed_checked(
                                    &input[pos..pos + 32],
                                    64,
                                )
                                .map_err(|_| {
                                    CodecError::MalformedRlp(
                                        "invalid SplitBranch16 staging singleton key",
                                    )
                                })?;
                                let mut cpath = branch_path;
                                cpath.push(i).map_err(|_| {
                                    CodecError::MalformedRlp("staging child path overflow")
                                })?;
                                let child_depth = cpath.len();
                                if key.common_prefix_len(&cpath) < child_depth {
                                    return Err(CodecError::MalformedRlp(
                                        "SplitBranch16 staging singleton key outside child bucket",
                                    ));
                                }
                                let mut leaf_hash = [0u8; 32];
                                leaf_hash.copy_from_slice(&input[pos + 32..pos + 64]);
                                pos += 64;
                                children.set_slot(
                                    idx,
                                    Self::HashedSingleLeaf {
                                        key,
                                        leaf_hash: H256(leaf_hash),
                                        child_depth: child_depth as u8,
                                    },
                                );
                            }
                            _ => {
                                return Err(CodecError::MalformedRlp(
                                    "unknown SplitBranch16 v4 child tag",
                                ));
                            }
                        }
                    }
                    if input.len() > pos {
                        return Err(CodecError::TrailingBytes(input.len() - pos));
                    }
                    let child_heap_bytes = children.heap_bytes_u16();
                    Ok(Self::SplitBranch16 {
                        branch_path,
                        branch_ref,
                        children: Arc::new(children),
                        child_heap_bytes,
                    })
                } else if kind_tag == 4 {
                    if branch_path.len() >= 64 {
                        return Err(CodecError::MalformedRlp("SplitBranch16 depth >= 64"));
                    }
                    let mut children = SplitChildren16::empty();
                    for idx in 0..16usize {
                        if pos + 2 > input.len() {
                            return Err(CodecError::Truncated {
                                expected: pos + 2,
                                actual: input.len(),
                            });
                        }
                        let clen = u16::from_le_bytes([input[pos], input[pos + 1]]) as usize;
                        pos += 2;
                        if pos + clen > input.len() {
                            return Err(CodecError::Truncated {
                                expected: pos + clen,
                                actual: input.len(),
                            });
                        }
                        let child_slice = &input[pos..pos + clen];
                        if matches!(child_slice.first(), Some(4 | 5)) {
                            return Err(CodecError::MalformedRlp(
                                "nested SplitBranch16 child forbidden",
                            ));
                        }
                        let decoded = Self::decode_for_format(child_slice, allow_v6)?;
                        children.set_slot(idx, decoded);
                        pos += clen;
                    }
                    if input.len() > pos {
                        return Err(CodecError::TrailingBytes(input.len() - pos));
                    }
                    let child_heap_bytes = children.heap_bytes_u16();
                    Ok(Self::SplitBranch16 {
                        branch_path,
                        branch_ref,
                        children: Arc::new(children),
                        child_heap_bytes,
                    })
                } else {
                    if input.len() > pos {
                        return Err(CodecError::TrailingBytes(input.len() - pos));
                    }
                    if kind_tag == 3 {
                        Ok(Self::SplitBranchAt {
                            branch_path,
                            branch_ref,
                        })
                    } else if kind_tag == 6 {
                        Ok(Self::CoLocatedSplitBranchAt {
                            branch_path,
                            branch_ref,
                        })
                    } else {
                        Ok(Self::BranchAt {
                            branch_path,
                            branch_ref,
                        })
                    }
                }
            }
            _ => Err(CodecError::MalformedRlp("unknown SubtreeSummary tag")),
        }
    }

    /// Check that every path in a summary persisted under `anchor` extends it, and that the
    /// children of a `SplitBranch16` form the branch it describes.
    ///
    /// Recombination and proofs slice these paths at the anchor's depth, which panics on a
    /// shorter one, so a decoded anchor has to pass this before it is used.
    pub(crate) fn validate_for_anchor(&self, anchor: &NibblePath) -> Result<(), CodecError> {
        let anchor = CompactPath::from_nibble_path(anchor)
            .map_err(|_| CodecError::MalformedRlp("anchor path longer than 64 nibbles"))?;
        let path = match self {
            Self::Empty => return Ok(()),
            Self::SplitBranch16 {
                branch_path,
                branch_ref,
                children,
                ..
            } => {
                self.validate_split16_for_anchor(&anchor)?;
                let mut live = children.iter().filter(|c| !matches!(c, InlineChild::Empty));
                let forms_branch = match (live.next(), live.next()) {
                    (Some(_), Some(_)) => branch_path.len() == anchor.len(),
                    // A lone child is the branch itself, further down.
                    (
                        Some(
                            InlineChild::BranchAt {
                                branch_path: path,
                                branch_ref: node,
                            }
                            | InlineChild::SplitBranchAt {
                                branch_path: path,
                                branch_ref: node,
                            }
                            | InlineChild::CoLocatedSplitBranchAt {
                                branch_path: path,
                                branch_ref: node,
                            },
                        ),
                        None,
                    ) => path == branch_path && node == branch_ref,
                    _ => false,
                };
                if !forms_branch {
                    return Err(CodecError::MalformedRlp(
                        "SplitBranch16 children do not form its branch",
                    ));
                }
                return Ok(());
            }
            Self::SingleLeaf { key, .. } | Self::HashedSingleLeaf { key, .. } => {
                if key.len() != 64 {
                    return Err(CodecError::MalformedRlp("anchor leaf key len != 64"));
                }
                key
            }
            Self::BranchAt { branch_path, .. }
            | Self::SplitBranchAt { branch_path, .. }
            | Self::CoLocatedSplitBranchAt { branch_path, .. } => branch_path,
        };
        if path.common_prefix_len(&anchor) < anchor.len() {
            return Err(CodecError::MalformedRlp(
                "anchor summary path does not extend its anchor",
            ));
        }
        Ok(())
    }

    /// Validate all 16 decoded `SplitBranch16` children against `anchor_path` (called when
    /// loading a persisted `StateMerkleAnchor` for Merkle recombination, guaranteeing zero
    /// out-of-bounds `CompactPath::slice` panics even on corrupted legacy/unflagged pages!).
    pub(crate) fn validate_split16_for_anchor(
        &self,
        anchor_path: &CompactPath,
    ) -> Result<(), CodecError> {
        let Self::SplitBranch16 {
            branch_path,
            children,
            ..
        } = self
        else {
            return Ok(());
        };
        let alen = anchor_path.len();
        if branch_path.len() < alen {
            return Err(CodecError::MalformedRlp(
                "SplitBranch16 branch_path shorter than anchor_path",
            ));
        }
        let full = alen / 2;
        let ap = anchor_path.packed_bytes();
        let bp = branch_path.packed_bytes();
        if bp[..full] != ap[..full] || ((alen & 1) == 1 && (bp[full] & 0xf0) != (ap[full] & 0xf0)) {
            return Err(CodecError::MalformedRlp(
                "SplitBranch16 branch_path does not extend anchor_path",
            ));
        }
        for (idx, child) in children.iter().enumerate() {
            Self::validate_inline_child_prefix(anchor_path, idx as u8, child)?;
        }
        Ok(())
    }

    fn validate_inline_child_prefix(
        branch_path: &CompactPath,
        nib: u8,
        child: &InlineChild,
    ) -> Result<(), CodecError> {
        let plen = branch_path.len();
        let child_depth = plen + 1;
        let check_path = |cp: &CompactPath, exact_64: bool| -> Result<(), CodecError> {
            if exact_64 {
                if cp.len() != 64 {
                    return Err(CodecError::MalformedRlp("SplitBranch16 leaf key len != 64"));
                }
            } else if cp.len() < child_depth || cp.len() > 64 {
                return Err(CodecError::MalformedRlp("SplitBranch16 child path len invalid"));
            }
            let full = plen / 2;
            let bp = branch_path.packed_bytes();
            let cpb = cp.packed_bytes();
            if cpb[..full] != bp[..full]
                || ((plen & 1) == 1 && (cpb[full] & 0xf0) != (bp[full] & 0xf0))
            {
                return Err(CodecError::MalformedRlp("SplitBranch16 child prefix mismatch"));
            }
            if cp.get(plen) != nib {
                return Err(CodecError::MalformedRlp("SplitBranch16 child nibble mismatch"));
            }
            Ok(())
        };
        match child {
            InlineChild::Empty => Ok(()),
            InlineChild::SingleLeafInline { key, .. } | InlineChild::SingleLeafHeap { key } => {
                check_path(key, true)
            }
            InlineChild::HashedSingleLeaf {
                key,
                child_depth: d,
                ..
            } => {
                if *d as usize != child_depth {
                    return Err(CodecError::MalformedRlp(
                        "SplitBranch16 HashedSingleLeaf depth mismatch",
                    ));
                }
                check_path(key, true)
            }
            InlineChild::BranchAt { branch_path: cp, .. }
            | InlineChild::SplitBranchAt { branch_path: cp, .. }
            | InlineChild::CoLocatedSplitBranchAt { branch_path: cp, .. } => check_path(cp, false),
        }
    }

    /// Validate that a decoded `SplitBranch16` child at nibble `nib` extends `branch_path || nib`
    /// with valid depth (`>= branch_path.len() + 1` and `<= 64`), preventing panics in
    /// `CompactPath::slice` during Merkle recombination on malformed inputs.
    fn validate_split16_child_prefix(
        branch_path: &CompactPath,
        nib: u8,
        child: &Self,
    ) -> Result<(), CodecError> {
        let plen = branch_path.len();
        let child_depth = plen + 1;
        let matches_prefix = |p: &CompactPath| -> bool {
            if p.len() < child_depth || p.len() > 64 {
                return false;
            }
            let full_bytes = plen / 2;
            let bp = branch_path.packed_bytes();
            let pp = p.packed_bytes();
            if pp[..full_bytes] != bp[..full_bytes] {
                return false;
            }
            if (plen & 1) == 1 {
                pp[full_bytes] == ((bp[full_bytes] & 0xf0) | (nib & 0x0f))
            } else {
                (pp[full_bytes] >> 4) == nib
            }
        };
        match child {
            Self::Empty => Ok(()),
            Self::SingleLeaf { key, .. } => {
                if key.len() == 64 && matches_prefix(key) {
                    Ok(())
                } else {
                    Err(CodecError::MalformedRlp(
                        "SplitBranch16 SingleLeaf key does not match child prefix",
                    ))
                }
            }
            Self::HashedSingleLeaf {
                key,
                child_depth: d,
                ..
            } => {
                if *d as usize == child_depth && key.len() == 64 && matches_prefix(key) {
                    Ok(())
                } else {
                    Err(CodecError::MalformedRlp(
                        "SplitBranch16 HashedSingleLeaf key/depth does not match child prefix",
                    ))
                }
            }
            Self::BranchAt {
                branch_path: cp, ..
            }
            | Self::SplitBranchAt {
                branch_path: cp, ..
            }
            | Self::CoLocatedSplitBranchAt {
                branch_path: cp, ..
            } => {
                if matches_prefix(cp) {
                    Ok(())
                } else {
                    Err(CodecError::MalformedRlp(
                        "SplitBranch16 child branch_path does not extend child prefix",
                    ))
                }
            }
            Self::SplitBranch16 { .. } => Err(CodecError::MalformedRlp(
                "nested SplitBranch16 child forbidden",
            )),
        }
    }

    /// Decode a Format v6 `DataV5` `wire tag 5` co-located `StateMerkleAnchor` that contains
    /// page-local 35-byte singleton references (`ctag = 5`: `[5u8][slot_idx: u16][leaf_hash: 32B]`).
    ///
    /// Returns `(SplitBranch16, local_slots)` where every `ctag = 5` child is decoded directly into
    /// [`Self::HashedSingleLeaf`] with ZERO `Box<[u8]>` heap allocations, ZERO `FlatAccountRow`
    /// decodes, and ZERO Keccak-256 hashing!
    pub(crate) fn decode_split16_with_local_refs<F>(
        input: &[u8],
        mut resolve_slot_key: F,
    ) -> Result<(Self, [Option<u16>; 16]), CodecError>
    where
        F: FnMut(u16) -> Result<CompactPath, CodecError>,
    {
        if input.len() < 4 || input[0] != 5 {
            return Err(CodecError::MalformedRlp(
                "page-local singleton anchor must be wire tag 5 SplitBranch16",
            ));
        }
        let plen = input[1] as usize;
        if plen >= 64 {
            return Err(CodecError::MalformedRlp("SplitBranch16 v4 depth >= 64"));
        }
        let pbytes = plen.div_ceil(2);
        let ref_off = 2 + pbytes;
        if input.len() < ref_off + 1 {
            return Err(CodecError::Truncated {
                expected: ref_off + 1,
                actual: input.len(),
            });
        }
        let branch_path = CompactPath::from_packed_checked(&input[2..ref_off], plen)
            .map_err(|_| CodecError::MalformedRlp("invalid BranchAt path"))?;
        let tag = input[ref_off];
        let (branch_ref, mut pos) = if tag == 0 {
            let end = ref_off + 33;
            if input.len() < end {
                return Err(CodecError::Truncated {
                    expected: end,
                    actual: input.len(),
                });
            }
            let mut h = [0u8; 32];
            h.copy_from_slice(&input[ref_off + 1..end]);
            (MptChildRef::Hash(H256(h)), end)
        } else if tag <= 31 {
            let n = tag as usize;
            let end = ref_off + 1 + n;
            if input.len() < end {
                return Err(CodecError::Truncated {
                    expected: end,
                    actual: input.len(),
                });
            }
            let mut bytes = [0u8; 31];
            bytes[..n].copy_from_slice(&input[ref_off + 1..end]);
            (MptChildRef::Inline { len: tag, bytes }, end)
        } else {
            return Err(CodecError::MalformedRlp("invalid BranchAt MptChildRef tag"));
        };

        let child_depth = (plen + 1) as u8;
        let mut children = SplitChildren16::empty();
        let mut local_slots = [None; 16];
        let mut any_local = false;
        for (idx, local_slot) in local_slots.iter_mut().enumerate() {
            let i = idx as u8;
            if pos >= input.len() {
                return Err(CodecError::Truncated {
                    expected: pos + 1,
                    actual: input.len(),
                });
            }
            let ctag = input[pos];
            pos += 1;
            match ctag {
                0 => {}
                1 | 2 | 4 => {
                    if pos + 32 > input.len() {
                        return Err(CodecError::Truncated {
                            expected: pos + 32,
                            actual: input.len(),
                        });
                    }
                    let mut h = [0u8; 32];
                    h.copy_from_slice(&input[pos..pos + 32]);
                    pos += 32;
                    let mut cpath = branch_path;
                    cpath
                        .push(i)
                        .map_err(|_| CodecError::MalformedRlp("v4 child path overflow"))?;
                    let slot_val = if ctag == 1 {
                        InlineChild::BranchAt {
                            branch_path: cpath,
                            branch_ref: MptChildRef::Hash(H256(h)),
                        }
                    } else if ctag == 2 {
                        InlineChild::SplitBranchAt {
                            branch_path: cpath,
                            branch_ref: MptChildRef::Hash(H256(h)),
                        }
                    } else {
                        InlineChild::CoLocatedSplitBranchAt {
                            branch_path: cpath,
                            branch_ref: MptChildRef::Hash(H256(h)),
                        }
                    };
                    children.set_inline_slot(idx, slot_val);
                }
                3 => {
                    if pos + 2 > input.len() {
                        return Err(CodecError::Truncated {
                            expected: pos + 2,
                            actual: input.len(),
                        });
                    }
                    let clen = u16::from_le_bytes([input[pos], input[pos + 1]]) as usize;
                    pos += 2;
                    if pos + clen > input.len() {
                        return Err(CodecError::Truncated {
                            expected: pos + clen,
                            actual: input.len(),
                        });
                    }
                    let child_slice = &input[pos..pos + clen];
                    if matches!(child_slice.first(), Some(4 | 5)) {
                        return Err(CodecError::MalformedRlp(
                            "nested SplitBranch16 child forbidden",
                        ));
                    }
                    let decoded_child = Self::decode_for_format(child_slice, true)?;
                    Self::validate_split16_child_prefix(&branch_path, i, &decoded_child)?;
                    children.set_slot(idx, decoded_child);
                    pos += clen;
                }
                SPLIT16_CTAG_LOCAL_SINGLETON => {
                    if pos + 34 > input.len() {
                        return Err(CodecError::Truncated {
                            expected: pos + 34,
                            actual: input.len(),
                        });
                    }
                    let slot_idx = u16::from_le_bytes([input[pos], input[pos + 1]]);
                    let mut h = [0u8; 32];
                    h.copy_from_slice(&input[pos + 2..pos + 34]);
                    pos += 34;
                    let key = resolve_slot_key(slot_idx)?;
                    let leaf = InlineChild::HashedSingleLeaf {
                        key,
                        leaf_hash: H256(h),
                        child_depth,
                    };
                    Self::validate_inline_child_prefix(&branch_path, i, &leaf)?;
                    children.set_inline_slot(idx, leaf);
                    *local_slot = Some(slot_idx);
                    any_local = true;
                }
                _ => {
                    return Err(CodecError::MalformedRlp(
                        "unknown SplitBranch16 v6 local child tag",
                    ));
                }
            }
        }
        if input.len() > pos {
            return Err(CodecError::TrailingBytes(input.len() - pos));
        }
        if !any_local {
            return Err(CodecError::MalformedRlp(
                "page-local singleton flag set without any ctag=5 child",
            ));
        }
        let child_heap_bytes = children.heap_bytes_u16();
        Ok((
            Self::SplitBranch16 {
                branch_path,
                branch_ref,
                children: Arc::new(children),
                child_heap_bytes,
            },
            local_slots,
        ))
    }

    /// Encode with a leading `storage_generation: u64` for wipe-safe `Tag 5` storage anchors.
    pub fn encode_storage(&self, storage_generation: u64) -> Vec<u8> {
        let inner = self.encode();
        let mut out = Vec::with_capacity(8 + inner.len());
        out.extend_from_slice(&storage_generation.to_le_bytes());
        out.extend_from_slice(&inner);
        out
    }

    /// Decode only the leading `storage_generation: u64` of a `Tag 5` storage anchor record
    /// without allocating or parsing the inner `SubtreeSummary` payload.
    ///
    /// Rejects truncated payloads lacking the 8-byte generation header or the leading summary tag.
    #[inline]
    pub fn decode_storage_generation(input: &[u8]) -> Result<u64, CodecError> {
        if input.len() < 9 {
            return Err(CodecError::Truncated {
                expected: 9,
                actual: input.len(),
            });
        }
        Ok(u64::from_le_bytes(input[0..8].try_into().unwrap()))
    }

    /// Decode a wipe-safe `Tag 5` storage anchor record `(storage_generation, SubtreeSummary)`.
    pub fn decode_storage(input: &[u8]) -> Result<(u64, Self), CodecError> {
        Self::decode_storage_for_format(input, true)
    }

    /// Format-aware decode of a `Tag 5` storage anchor record (rejects v6 placement markers when
    /// `allow_v6 == false`).
    pub fn decode_storage_for_format(
        input: &[u8],
        allow_v6: bool,
    ) -> Result<(u64, Self), CodecError> {
        if input.len() < 8 {
            return Err(CodecError::Truncated {
                expected: 8,
                actual: input.len(),
            });
        }
        let storage_generation = u64::from_le_bytes(input[0..8].try_into().unwrap());
        let summary = Self::decode_for_format(&input[8..], allow_v6)?;
        Ok((storage_generation, summary))
    }

    /// Convert this summary into the exact `MptChildRef` as seen by a parent Branch at `parent_depth`
    /// (i.e., the child sits immediately below nibble `c`, so the edge begins at depth `child_depth = parent_depth + 1`).
    #[inline]
    pub fn to_child_ref(&self, child_depth: usize) -> MptChildRef {
        match self {
            Self::Empty => MptChildRef::Empty,
            Self::SingleLeaf { key, value_rlp } => {
                encode_leaf_compact_mpt_ref(&key.slice(child_depth, 64), value_rlp)
            }
            Self::HashedSingleLeaf {
                leaf_hash,
                child_depth: d,
                ..
            } => {
                debug_assert_eq!(
                    *d as usize, child_depth,
                    "HashedSingleLeaf depth mismatch: expected {child_depth}, got {d}"
                );
                MptChildRef::Hash(*leaf_hash)
            }
            Self::BranchAt {
                branch_path,
                branch_ref,
            }
            | Self::SplitBranchAt {
                branch_path,
                branch_ref,
            }
            | Self::CoLocatedSplitBranchAt {
                branch_path,
                branch_ref,
            }
            | Self::SplitBranch16 {
                branch_path,
                branch_ref,
                ..
            } => {
                debug_assert!(branch_path.len() >= child_depth);
                if branch_path.len() == child_depth {
                    *branch_ref
                } else {
                    let ext_nibbles = branch_path.slice(child_depth, branch_path.len());
                    encode_extension_compact_mpt_ref(&ext_nibbles, *branch_ref)
                }
            }
        }
    }

    /// Convert a root-level (`depth = 0`) summary into the canonical 32-byte Ethereum MPT root hash.
    #[inline]
    pub fn to_root_hash(&self) -> H256 {
        self.to_child_ref(0).to_root_hash()
    }
}

/// Encode `leaf` RLP `[hp(remaining_path, true), value_rlp]` into `dst[0..]` (must be at least
/// `value_rlp.len() + 44` bytes), returning `(start, end)` slice bounds inside `dst`.
#[inline]
fn encode_leaf_rlp_into(
    remaining_path: &NibblePath,
    value_rlp: &[u8],
    dst: &mut [u8],
) -> (usize, usize) {
    let mut hp_buf = [0u8; 33];
    let hp = encode_hp_stack(remaining_path, true, &mut hp_buf);
    let mut pos = 3usize;
    pos = write_rlp_bytes(hp, dst, pos);
    pos = write_rlp_bytes(value_rlp, dst, pos);
    let start = write_rlp_list_header_prefix(dst, 3, pos - 3);
    (start, pos)
}

/// Encode `extension` RLP `[hp(shared_path, false), child]` into `dst[0..96]`, returning `(start, end)`.
#[inline]
fn encode_extension_rlp_into(
    shared_path: &NibblePath,
    child: MptChildRef,
    dst: &mut [u8; 96],
) -> (usize, usize) {
    let mut hp_buf = [0u8; 33];
    let hp = encode_hp_stack(shared_path, false, &mut hp_buf);
    let mut pos = 3usize;
    pos = write_rlp_bytes(hp, dst, pos);
    pos = child.write_rlp_item(dst, pos);
    let start = write_rlp_list_header_prefix(dst, 3, pos - 3);
    (start, pos)
}

/// Encode `[c0..c15, 0x80]` into `dst[0..544]`, returning `(start, end)`.
#[inline]
fn encode_branch_rlp_into(children: &[MptChildRef; 16], dst: &mut [u8; 544]) -> (usize, usize) {
    let mut pos = 3usize;
    for &child in children {
        pos = child.write_rlp_item(dst, pos);
    }
    dst[pos] = 0x80;
    pos += 1;
    let start = write_rlp_list_header_prefix(dst, 3, pos - 3);
    (start, pos)
}

/// Populate `branch.children` from 16 `SubtreeSummary` child refs using SIMD-batched Keccak-256
/// whenever `>= 3` children require leaf or extension hashing.
#[inline]
fn resolve_16_children_simd(
    children: &[&SubtreeSummary; 16],
    child_depth: usize,
) -> InlineBranchNode {
    let mut branch = InlineBranchNode::default();
    let mut slabs = [[0u8; 256]; 16];
    let mut pending_meta: [(usize, usize, usize); 16] = [(0, 0, 0); 16];
    let mut pending_len = 0usize;

    for (i, ch) in children.iter().enumerate() {
        match ch {
            SubtreeSummary::Empty => {
                branch.children[i] = MptChildRef::Empty;
            }
            SubtreeSummary::SingleLeaf { key, value_rlp } => {
                if value_rlp.len() <= 200 {
                    let rem = key.slice(child_depth, 64);
                    let (start, end) =
                        encode_leaf_rlp_compact_into(&rem, value_rlp, &mut slabs[pending_len]);
                    let len = end - start;
                    if len < 32 {
                        let mut bytes = [0u8; 31];
                        bytes[..len].copy_from_slice(&slabs[pending_len][start..end]);
                        branch.children[i] = MptChildRef::Inline {
                            len: len as u8,
                            bytes,
                        };
                    } else {
                        pending_meta[pending_len] = (i, start, end);
                        pending_len += 1;
                    }
                } else {
                    branch.children[i] =
                        encode_leaf_compact_mpt_ref(&key.slice(child_depth, 64), value_rlp);
                }
            }
            SubtreeSummary::HashedSingleLeaf {
                leaf_hash,
                child_depth: d,
                ..
            } => {
                debug_assert_eq!(
                    *d as usize, child_depth,
                    "HashedSingleLeaf depth mismatch in resolve_16_children_simd"
                );
                branch.children[i] = MptChildRef::Hash(*leaf_hash);
            }
            SubtreeSummary::BranchAt {
                branch_path,
                branch_ref,
            }
            | SubtreeSummary::SplitBranchAt {
                branch_path,
                branch_ref,
            }
            | SubtreeSummary::CoLocatedSplitBranchAt {
                branch_path,
                branch_ref,
            }
            | SubtreeSummary::SplitBranch16 {
                branch_path,
                branch_ref,
                ..
            } => {
                debug_assert!(branch_path.len() >= child_depth);
                if branch_path.len() == child_depth {
                    branch.children[i] = *branch_ref;
                } else {
                    let ext_nibbles = branch_path.slice(child_depth, branch_path.len());
                    let mut tmp = [0u8; 96];
                    let (start, end) =
                        encode_extension_rlp_compact_into(&ext_nibbles, *branch_ref, &mut tmp);
                    let len = end - start;
                    if len < 32 {
                        let mut bytes = [0u8; 31];
                        bytes[..len].copy_from_slice(&tmp[start..end]);
                        branch.children[i] = MptChildRef::Inline {
                            len: len as u8,
                            bytes,
                        };
                    } else {
                        slabs[pending_len][..len].copy_from_slice(&tmp[start..end]);
                        pending_meta[pending_len] = (i, 0, len);
                        pending_len += 1;
                    }
                }
            }
        }
    }

    if pending_len > 0 {
        let mut refs: [&[u8]; 16] = [&[]; 16];
        let mut hashes = [H256::ZERO; 16];
        for idx in 0..pending_len {
            let (_, start, end) = pending_meta[idx];
            refs[idx] = &slabs[idx][start..end];
        }
        keccak256_batch(&refs[..pending_len], &mut hashes[..pending_len]);
        for idx in 0..pending_len {
            let (nib, _, _) = pending_meta[idx];
            branch.children[nib] = MptChildRef::Hash(hashes[idx]);
        }
    }

    branch
}

/// Batch-combine multiple `(prefix, 16 child summaries)` groups simultaneously via AVX-512/AVX2
/// multi-lane Keccak-256:
/// 1. Pass 1 resolves all groups' children and batches ALL pending child leaf/extension RLPs
///    across ALL groups together in 8-way AVX-512 `keccak256_batch` waves (eliminating per-group
///    `pending_len == 1` `hash_single_v4` stalls!).
/// 2. Pass 2 encodes and hashes 8 × 532-byte MPT branch nodes in parallel!
pub(crate) fn combine_child_refs_batch(
    groups: &[(NibblePath, [&SubtreeSummary; 16])],
    out: &mut Vec<SubtreeSummary>,
) {
    out.clear();
    out.resize(groups.len(), SubtreeSummary::Empty);
    if groups.is_empty() {
        return;
    }

    let mut active_branches: Vec<(usize, InlineBranchNode)> = Vec::with_capacity(groups.len());
    let mut child_arena: Vec<u8> = Vec::new();
    let mut child_pending: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut leaf_tmp = [0u8; 256];
    let mut ext_tmp = [0u8; 96];

    for (g_idx, (prefix, children)) in groups.iter().enumerate() {
        let mut non_empty_count = 0usize;
        let mut only_idx = 0usize;
        for (i, ch) in children.iter().enumerate() {
            if !matches!(ch, SubtreeSummary::Empty) {
                non_empty_count += 1;
                only_idx = i;
            }
        }
        match non_empty_count {
            0 => {}
            1 => {
                out[g_idx] = children[only_idx].compact_child();
            }
            _ => {
                let child_depth = prefix.len() + 1;
                let b_idx = active_branches.len();
                let mut branch = InlineBranchNode::default();
                for (i, ch) in children.iter().enumerate() {
                    match ch {
                        SubtreeSummary::Empty => {}
                        SubtreeSummary::SingleLeaf { key, value_rlp } => {
                            if value_rlp.len() <= 200 {
                                let rem = key.slice(child_depth, 64);
                                let (start, end) =
                                    encode_leaf_rlp_compact_into(&rem, value_rlp, &mut leaf_tmp);
                                let len = end - start;
                                if len < 32 {
                                    let mut bytes = [0u8; 31];
                                    bytes[..len].copy_from_slice(&leaf_tmp[start..end]);
                                    branch.children[i] = MptChildRef::Inline {
                                        len: len as u8,
                                        bytes,
                                    };
                                } else {
                                    let a_start = child_arena.len();
                                    child_arena.extend_from_slice(&leaf_tmp[start..end]);
                                    child_pending.push((b_idx, i, a_start, child_arena.len()));
                                }
                            } else {
                                branch.children[i] = encode_leaf_compact_mpt_ref(
                                    &key.slice(child_depth, 64),
                                    value_rlp,
                                );
                            }
                        }
                        SubtreeSummary::HashedSingleLeaf {
                            leaf_hash,
                            child_depth: d,
                            ..
                        } => {
                            debug_assert_eq!(
                                *d as usize, child_depth,
                                "HashedSingleLeaf depth mismatch in combine_child_refs_batch"
                            );
                            branch.children[i] = MptChildRef::Hash(*leaf_hash);
                        }
                        SubtreeSummary::BranchAt {
                            branch_path,
                            branch_ref,
                        }
                        | SubtreeSummary::SplitBranchAt {
                            branch_path,
                            branch_ref,
                        }
                        | SubtreeSummary::CoLocatedSplitBranchAt {
                            branch_path,
                            branch_ref,
                        }
                        | SubtreeSummary::SplitBranch16 {
                            branch_path,
                            branch_ref,
                            ..
                        } => {
                            debug_assert!(branch_path.len() >= child_depth);
                            if branch_path.len() == child_depth {
                                branch.children[i] = *branch_ref;
                            } else {
                                let ext_nibbles = branch_path.slice(child_depth, branch_path.len());
                                let (start, end) = encode_extension_rlp_compact_into(
                                    &ext_nibbles,
                                    *branch_ref,
                                    &mut ext_tmp,
                                );
                                let len = end - start;
                                if len < 32 {
                                    let mut bytes = [0u8; 31];
                                    bytes[..len].copy_from_slice(&ext_tmp[start..end]);
                                    branch.children[i] = MptChildRef::Inline {
                                        len: len as u8,
                                        bytes,
                                    };
                                } else {
                                    let a_start = child_arena.len();
                                    child_arena.extend_from_slice(&ext_tmp[start..end]);
                                    child_pending.push((b_idx, i, a_start, child_arena.len()));
                                }
                            }
                        }
                    }
                }
                active_branches.push((g_idx, branch));
            }
        }
    }

    if !child_pending.is_empty() {
        let mut refs: Vec<&[u8]> = Vec::with_capacity(child_pending.len());
        for &(_, _, s, e) in &child_pending {
            refs.push(&child_arena[s..e]);
        }
        let mut hashes = vec![H256::ZERO; child_pending.len()];
        keccak256_batch(&refs, &mut hashes);
        for (&(b_idx, nib, _, _), hash) in child_pending.iter().zip(hashes) {
            active_branches[b_idx].1.children[nib] = MptChildRef::Hash(hash);
        }
    }

    // Pass 2: Encode and hash 8 × 532-byte MPT branch nodes in parallel!
    let mut arena = [[0u8; 544]; 8];
    let mut pending = [(0usize, 0usize, 0usize); 8];
    let mut count = 0usize;
    let flush =
        |arena: &[[u8; 544]; 8], pending: &[(usize, usize, usize)], out: &mut [SubtreeSummary]| {
            let mut refs: [&[u8]; 8] = [&[]; 8];
            for (lane, &(_, start, end)) in pending.iter().enumerate() {
                refs[lane] = &arena[lane][start..end];
            }
            let mut hashes = [H256::ZERO; 8];
            keccak256_batch(&refs[..pending.len()], &mut hashes[..pending.len()]);
            for (&(idx, _, _), hash) in pending.iter().zip(hashes) {
                out[idx] = SubtreeSummary::BranchAt {
                    branch_path: CompactPath::from_mpt_path(groups[idx].0),
                    branch_ref: MptChildRef::Hash(hash),
                };
            }
        };

    for (g_idx, branch) in &active_branches {
        let buf = &mut arena[count];
        let (start, end) = encode_branch_rlp_into(&branch.children, buf);
        let len = end - start;
        if len < 32 {
            let mut bytes = [0u8; 31];
            bytes[..len].copy_from_slice(&buf[start..end]);
            out[*g_idx] = SubtreeSummary::BranchAt {
                branch_path: CompactPath::from_mpt_path(groups[*g_idx].0),
                branch_ref: MptChildRef::Inline {
                    len: len as u8,
                    bytes,
                },
            };
        } else {
            pending[count] = (*g_idx, start, end);
            count += 1;
            if count == pending.len() {
                flush(&arena, &pending, out);
                count = 0;
            }
        }
    }
    if count != 0 {
        flush(&arena, &pending[..count], out);
    }
}

#[inline]
fn resolve_split_children16_simd(
    children: &SplitChildren16,
    child_depth: usize,
) -> InlineBranchNode {
    let mut branch = InlineBranchNode::default();
    let mut slabs = [[0u8; 256]; 16];
    let mut pending_meta: [(usize, usize, usize); 16] = [(0, 0, 0); 16];
    let mut pending_len = 0usize;

    for (i, ch) in children.iter().enumerate() {
        match ch {
            InlineChild::Empty => {
                branch.children[i] = MptChildRef::Empty;
            }
            InlineChild::SingleLeafInline { key, len, bytes } => {
                let value_rlp = &bytes[..*len as usize];
                let rem = key.slice(child_depth, 64);
                let (start, end) =
                    encode_leaf_rlp_compact_into(&rem, value_rlp, &mut slabs[pending_len]);
                let enc_len = end - start;
                if enc_len < 32 {
                    let mut out_b = [0u8; 31];
                    out_b[..enc_len].copy_from_slice(&slabs[pending_len][start..end]);
                    branch.children[i] = MptChildRef::Inline {
                        len: enc_len as u8,
                        bytes: out_b,
                    };
                } else {
                    pending_meta[pending_len] = (i, start, end);
                    pending_len += 1;
                }
            }
            InlineChild::SingleLeafHeap { key } => {
                let value_rlp = children
                    .rlp_slice_at(i)
                    .expect("SingleLeafHeap invariant");
                if value_rlp.len() <= 200 {
                    let rem = key.slice(child_depth, 64);
                    let (start, end) =
                        encode_leaf_rlp_compact_into(&rem, value_rlp, &mut slabs[pending_len]);
                    let enc_len = end - start;
                    if enc_len < 32 {
                        let mut out_b = [0u8; 31];
                        out_b[..enc_len].copy_from_slice(&slabs[pending_len][start..end]);
                        branch.children[i] = MptChildRef::Inline {
                            len: enc_len as u8,
                            bytes: out_b,
                        };
                    } else {
                        pending_meta[pending_len] = (i, start, end);
                        pending_len += 1;
                    }
                } else {
                    branch.children[i] =
                        encode_leaf_compact_mpt_ref(&key.slice(child_depth, 64), value_rlp);
                }
            }
            InlineChild::HashedSingleLeaf {
                leaf_hash,
                child_depth: d,
                ..
            } => {
                debug_assert_eq!(
                    *d as usize, child_depth,
                    "HashedSingleLeaf depth mismatch in resolve_split_children16_simd"
                );
                branch.children[i] = MptChildRef::Hash(*leaf_hash);
            }
            InlineChild::BranchAt {
                branch_path,
                branch_ref,
            }
            | InlineChild::SplitBranchAt {
                branch_path,
                branch_ref,
            }
            | InlineChild::CoLocatedSplitBranchAt {
                branch_path,
                branch_ref,
            } => {
                debug_assert!(branch_path.len() >= child_depth);
                if branch_path.len() == child_depth {
                    branch.children[i] = *branch_ref;
                } else {
                    let ext_nibbles = branch_path.slice(child_depth, branch_path.len());
                    let mut tmp = [0u8; 96];
                    let (start, end) =
                        encode_extension_rlp_compact_into(&ext_nibbles, *branch_ref, &mut tmp);
                    let len = end - start;
                    if len < 32 {
                        let mut bytes = [0u8; 31];
                        bytes[..len].copy_from_slice(&tmp[start..end]);
                        branch.children[i] = MptChildRef::Inline {
                            len: len as u8,
                            bytes,
                        };
                    } else {
                        slabs[pending_len][..len].copy_from_slice(&tmp[start..end]);
                        pending_meta[pending_len] = (i, 0, len);
                        pending_len += 1;
                    }
                }
            }
        }
    }

    if pending_len > 0 {
        let mut refs: [&[u8]; 16] = [&[]; 16];
        let mut hashes = [H256::ZERO; 16];
        for idx in 0..pending_len {
            let (_, start, end) = pending_meta[idx];
            refs[idx] = &slabs[idx][start..end];
        }
        keccak256_batch(&refs[..pending_len], &mut hashes[..pending_len]);
        for idx in 0..pending_len {
            let (nib, _, _) = pending_meta[idx];
            branch.children[nib] = MptChildRef::Hash(hashes[idx]);
        }
    }

    branch
}

/// Zero-conversion [`combine_children`] operating directly on [`SplitChildren16`].
pub(crate) fn combine_split_children16(
    prefix: NibblePath,
    children: &SplitChildren16,
) -> SubtreeSummary {
    let mut non_empty_count = 0usize;
    let mut only_idx = 0usize;
    for (i, ch) in children.iter().enumerate() {
        if !ch.is_empty() {
            non_empty_count += 1;
            only_idx = i;
        }
    }
    match non_empty_count {
        0 => SubtreeSummary::Empty,
        1 => children.get_summary(only_idx),
        _ => {
            let branch = resolve_split_children16_simd(children, prefix.len() + 1);
            SubtreeSummary::BranchAt {
                branch_path: CompactPath::from_mpt_path(prefix),
                branch_ref: branch.compute_mpt_ref(),
            }
        }
    }
}

/// Zero-conversion Format v6 co-located leaf-split variant of [`combine_split_children16`],
/// converting freshly modified `SingleLeaf` children in `convert_mask` in-place into zero-heap
/// `HashedSingleLeaf` while maintaining `child_heap_bytes` incrementally!
pub(crate) fn combine_split_children16_v6_colocated(
    prefix: NibblePath,
    children: &mut SplitChildren16,
    child_heap_bytes: &mut u16,
    convert_mask: u16,
) -> SubtreeSummary {
    let mut non_empty_count = 0usize;
    let mut only_idx = 0usize;
    let mut any_split = false;
    for (i, ch) in children.iter().enumerate() {
        if !ch.is_empty() {
            non_empty_count += 1;
            only_idx = i;
            if ch.is_split() {
                any_split = true;
            }
        }
    }
    match non_empty_count {
        0 => SubtreeSummary::Empty,
        1 => children.get_summary(only_idx),
        _ => {
            let child_depth = prefix.len() + 1;
            let branch = resolve_split_children16_simd(children, child_depth);
            let branch_ref = branch.compute_mpt_ref();
            if !any_split && child_depth <= 64 && convert_mask != 0 {
                for i in 0..16 {
                    if (convert_mask & (1u16 << i)) != 0
                        && children[i].is_single_leaf()
                        && let MptChildRef::Hash(h) = branch.children[i]
                    {
                        children.convert_single_leaf_to_hashed(
                            i,
                            h,
                            child_depth as u8,
                            Some(child_heap_bytes),
                        );
                    }
                }
            }
            SubtreeSummary::BranchAt {
                branch_path: CompactPath::from_mpt_path(prefix),
                branch_ref,
            }
        }
    }
}

/// Zero-conversion 2-pass SIMD batch variant of [`combine_split_children16_v6_colocated`].
///
/// Combines multiple Format v6 co-located / interior `SplitChildren16` anchors simultaneously via
/// 8-way AVX-512 / 4-way AVX2 `keccak256_batch` across BOTH Pass 1 (child leaf/extension RLPs)
/// AND Pass 2 (532-byte MPT Branch RLPs), while converting freshly modified `SingleLeaf` children
/// in `convert_mask` in-place into zero-heap `HashedSingleLeaf` (bit-identical to
/// [`combine_split_children16_v6_colocated`]).
pub(crate) fn combine_split_children16_v6_colocated_batch(
    groups: &mut [(NibblePath, &mut SplitChildren16, &mut u16, u16)],
    out: &mut Vec<SubtreeSummary>,
) {
    out.clear();
    out.resize(groups.len(), SubtreeSummary::Empty);
    if groups.is_empty() {
        return;
    }

    let mut active_branches: Vec<(usize, bool, InlineBranchNode)> = Vec::with_capacity(groups.len());
    let mut child_arena: Vec<u8> = Vec::new();
    let mut child_pending: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut leaf_tmp = [0u8; 256];
    let mut ext_tmp = [0u8; 96];

    for (g_idx, (prefix, children, _, _)) in groups.iter().enumerate() {
        let mut non_empty_count = 0usize;
        let mut only_idx = 0usize;
        let mut any_split = false;
        for (i, ch) in children.iter().enumerate() {
            if !ch.is_empty() {
                non_empty_count += 1;
                only_idx = i;
                if ch.is_split() {
                    any_split = true;
                }
            }
        }
        match non_empty_count {
            0 => {}
            1 => {
                out[g_idx] = children.get_summary(only_idx);
            }
            _ => {
                let child_depth = prefix.len() + 1;
                let b_idx = active_branches.len();
                let mut branch = InlineBranchNode::default();
                for (i, ch) in children.iter().enumerate() {
                    match ch {
                        InlineChild::Empty => {}
                        InlineChild::SingleLeafInline { key, len, bytes } => {
                            let value_rlp = &bytes[..*len as usize];
                            let rem = key.slice(child_depth, 64);
                            let (start, end) =
                                encode_leaf_rlp_compact_into(&rem, value_rlp, &mut leaf_tmp);
                            let rlp_len = end - start;
                            if rlp_len < 32 {
                                let mut ib = [0u8; 31];
                                ib[..rlp_len].copy_from_slice(&leaf_tmp[start..end]);
                                branch.children[i] = MptChildRef::Inline {
                                    len: rlp_len as u8,
                                    bytes: ib,
                                };
                            } else {
                                let a_start = child_arena.len();
                                child_arena.extend_from_slice(&leaf_tmp[start..end]);
                                child_pending.push((b_idx, i, a_start, child_arena.len()));
                            }
                        }
                        InlineChild::SingleLeafHeap { key } => {
                            let value_rlp = children
                                .rlp_slice_at(i)
                                .expect("SingleLeafHeap invariant");
                            if value_rlp.len() <= 200 {
                                let rem = key.slice(child_depth, 64);
                                let (start, end) =
                                    encode_leaf_rlp_compact_into(&rem, value_rlp, &mut leaf_tmp);
                                let rlp_len = end - start;
                                if rlp_len < 32 {
                                    let mut ib = [0u8; 31];
                                    ib[..rlp_len].copy_from_slice(&leaf_tmp[start..end]);
                                    branch.children[i] = MptChildRef::Inline {
                                        len: rlp_len as u8,
                                        bytes: ib,
                                    };
                                } else {
                                    let a_start = child_arena.len();
                                    child_arena.extend_from_slice(&leaf_tmp[start..end]);
                                    child_pending.push((b_idx, i, a_start, child_arena.len()));
                                }
                            } else {
                                branch.children[i] = encode_leaf_compact_mpt_ref(
                                    &key.slice(child_depth, 64),
                                    value_rlp,
                                );
                            }
                        }
                        InlineChild::HashedSingleLeaf {
                            leaf_hash,
                            child_depth: d,
                            ..
                        } => {
                            debug_assert_eq!(
                                *d as usize, child_depth,
                                "HashedSingleLeaf depth mismatch in combine_split_children16_v6_colocated_batch"
                            );
                            branch.children[i] = MptChildRef::Hash(*leaf_hash);
                        }
                        InlineChild::BranchAt {
                            branch_path,
                            branch_ref,
                        }
                        | InlineChild::SplitBranchAt {
                            branch_path,
                            branch_ref,
                        }
                        | InlineChild::CoLocatedSplitBranchAt {
                            branch_path,
                            branch_ref,
                        } => {
                            debug_assert!(branch_path.len() >= child_depth);
                            if branch_path.len() == child_depth {
                                branch.children[i] = *branch_ref;
                            } else {
                                let ext_nibbles = branch_path.slice(child_depth, branch_path.len());
                                let (start, end) = encode_extension_rlp_compact_into(
                                    &ext_nibbles,
                                    *branch_ref,
                                    &mut ext_tmp,
                                );
                                let rlp_len = end - start;
                                if rlp_len < 32 {
                                    let mut ib = [0u8; 31];
                                    ib[..rlp_len].copy_from_slice(&ext_tmp[start..end]);
                                    branch.children[i] = MptChildRef::Inline {
                                        len: rlp_len as u8,
                                        bytes: ib,
                                    };
                                } else {
                                    let a_start = child_arena.len();
                                    child_arena.extend_from_slice(&ext_tmp[start..end]);
                                    child_pending.push((b_idx, i, a_start, child_arena.len()));
                                }
                            }
                        }
                    }
                }
                active_branches.push((g_idx, any_split, branch));
            }
        }
    }

    if !child_pending.is_empty() {
        let mut refs: Vec<&[u8]> = Vec::with_capacity(child_pending.len());
        for &(_, _, s, e) in &child_pending {
            refs.push(&child_arena[s..e]);
        }
        let mut hashes = vec![H256::ZERO; child_pending.len()];
        keccak256_batch(&refs, &mut hashes);
        for (&(b_idx, nib, _, _), hash) in child_pending.iter().zip(hashes) {
            active_branches[b_idx].2.children[nib] = MptChildRef::Hash(hash);
        }
    }

    for &(g_idx, any_split, ref branch) in &active_branches {
        let (prefix, ref mut children, ref mut child_heap_bytes, convert_mask) = groups[g_idx];
        let child_depth = prefix.len() + 1;
        if !any_split && child_depth <= 64 && convert_mask != 0 {
            for i in 0..16 {
                if (convert_mask & (1u16 << i)) != 0
                    && children[i].is_single_leaf()
                    && let MptChildRef::Hash(h) = branch.children[i]
                {
                    children.convert_single_leaf_to_hashed(
                        i,
                        h,
                        child_depth as u8,
                        Some(child_heap_bytes),
                    );
                }
            }
        }
    }

    let mut bufs = [[0u8; 560]; 8];
    let mut spans = [(0usize, 0usize); 8];
    let mut hash_slots = [0usize; 8];
    let mut idx = 0usize;
    while idx < active_branches.len() {
        let chunk_end = (idx + 8).min(active_branches.len());
        let mut hash_cnt = 0usize;
        for (slot, (g_idx, _, branch)) in active_branches[idx..chunk_end].iter().enumerate() {
            let buf = &mut bufs[slot];
            let mut pos = 3usize;
            for child in &branch.children {
                pos = child.write_rlp_item(buf, pos);
            }
            buf[pos] = 0x80;
            pos += 1;
            let payload_len = pos - 3;
            let start = write_rlp_list_header_prefix(buf, 3, payload_len);
            let len = pos - start;
            if len < 32 {
                let mut inline = [0u8; 31];
                inline[..len].copy_from_slice(&buf[start..pos]);
                out[*g_idx] = SubtreeSummary::BranchAt {
                    branch_path: CompactPath::from_mpt_path(groups[*g_idx].0),
                    branch_ref: MptChildRef::Inline {
                        len: len as u8,
                        bytes: inline,
                    },
                };
            } else {
                spans[hash_cnt] = (start, pos);
                hash_slots[hash_cnt] = slot;
                hash_cnt += 1;
            }
        }
        if hash_cnt > 0 {
            let mut slice_refs: [&[u8]; 8] = [&[]; 8];
            for k in 0..hash_cnt {
                let (s, e) = spans[k];
                slice_refs[k] = &bufs[hash_slots[k]][s..e];
            }
            let mut hashes = [H256::ZERO; 8];
            keccak256_batch(&slice_refs[..hash_cnt], &mut hashes[..hash_cnt]);
            for k in 0..hash_cnt {
                let g_idx = active_branches[idx + hash_slots[k]].0;
                out[g_idx] = SubtreeSummary::BranchAt {
                    branch_path: CompactPath::from_mpt_path(groups[g_idx].0),
                    branch_ref: MptChildRef::Hash(hashes[k]),
                };
            }
        }
        idx = chunk_end;
    }
}

/// Zero-conversion 2-pass SIMD batch variant of [`combine_split_children16`].
pub(crate) fn combine_split_children16_batch(
    groups: &[(NibblePath, &SplitChildren16)],
    out: &mut Vec<SubtreeSummary>,
) {
    out.clear();
    out.resize(groups.len(), SubtreeSummary::Empty);
    if groups.is_empty() {
        return;
    }

    let mut active_branches: Vec<(usize, InlineBranchNode)> = Vec::with_capacity(groups.len());
    let mut child_arena: Vec<u8> = Vec::new();
    let mut child_pending: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut leaf_tmp = [0u8; 256];
    let mut ext_tmp = [0u8; 96];

    for (g_idx, (prefix, children)) in groups.iter().enumerate() {
        let mut non_empty_count = 0usize;
        let mut only_idx = 0usize;
        for (i, ch) in children.iter().enumerate() {
            if !ch.is_empty() {
                non_empty_count += 1;
                only_idx = i;
            }
        }
        match non_empty_count {
            0 => {}
            1 => {
                out[g_idx] = children.get_summary(only_idx);
            }
            _ => {
                let child_depth = prefix.len() + 1;
                let b_idx = active_branches.len();
                let mut branch = InlineBranchNode::default();
                for (i, ch) in children.iter().enumerate() {
                    match ch {
                        InlineChild::Empty => {}
                        InlineChild::SingleLeafInline { key, len, bytes } => {
                            let value_rlp = &bytes[..*len as usize];
                            let rem = key.slice(child_depth, 64);
                            let (start, end) =
                                encode_leaf_rlp_compact_into(&rem, value_rlp, &mut leaf_tmp);
                            let rlp_len = end - start;
                            if rlp_len < 32 {
                                let mut ib = [0u8; 31];
                                ib[..rlp_len].copy_from_slice(&leaf_tmp[start..end]);
                                branch.children[i] = MptChildRef::Inline {
                                    len: rlp_len as u8,
                                    bytes: ib,
                                };
                            } else {
                                let a_start = child_arena.len();
                                child_arena.extend_from_slice(&leaf_tmp[start..end]);
                                child_pending.push((b_idx, i, a_start, child_arena.len()));
                            }
                        }
                        InlineChild::SingleLeafHeap { key } => {
                            let value_rlp = children
                                .rlp_slice_at(i)
                                .expect("SingleLeafHeap invariant");
                            if value_rlp.len() <= 200 {
                                let rem = key.slice(child_depth, 64);
                                let (start, end) =
                                    encode_leaf_rlp_compact_into(&rem, value_rlp, &mut leaf_tmp);
                                let rlp_len = end - start;
                                if rlp_len < 32 {
                                    let mut ib = [0u8; 31];
                                    ib[..rlp_len].copy_from_slice(&leaf_tmp[start..end]);
                                    branch.children[i] = MptChildRef::Inline {
                                        len: rlp_len as u8,
                                        bytes: ib,
                                    };
                                } else {
                                    let a_start = child_arena.len();
                                    child_arena.extend_from_slice(&leaf_tmp[start..end]);
                                    child_pending.push((b_idx, i, a_start, child_arena.len()));
                                }
                            } else {
                                branch.children[i] = encode_leaf_compact_mpt_ref(
                                    &key.slice(child_depth, 64),
                                    value_rlp,
                                );
                            }
                        }
                        InlineChild::HashedSingleLeaf {
                            leaf_hash,
                            child_depth: d,
                            ..
                        } => {
                            debug_assert_eq!(
                                *d as usize, child_depth,
                                "HashedSingleLeaf depth mismatch in combine_split_children16_batch"
                            );
                            branch.children[i] = MptChildRef::Hash(*leaf_hash);
                        }
                        InlineChild::BranchAt {
                            branch_path,
                            branch_ref,
                        }
                        | InlineChild::SplitBranchAt {
                            branch_path,
                            branch_ref,
                        }
                        | InlineChild::CoLocatedSplitBranchAt {
                            branch_path,
                            branch_ref,
                        } => {
                            debug_assert!(branch_path.len() >= child_depth);
                            if branch_path.len() == child_depth {
                                branch.children[i] = *branch_ref;
                            } else {
                                let ext_nibbles = branch_path.slice(child_depth, branch_path.len());
                                let (start, end) = encode_extension_rlp_compact_into(
                                    &ext_nibbles,
                                    *branch_ref,
                                    &mut ext_tmp,
                                );
                                let rlp_len = end - start;
                                if rlp_len < 32 {
                                    let mut ib = [0u8; 31];
                                    ib[..rlp_len].copy_from_slice(&ext_tmp[start..end]);
                                    branch.children[i] = MptChildRef::Inline {
                                        len: rlp_len as u8,
                                        bytes: ib,
                                    };
                                } else {
                                    let a_start = child_arena.len();
                                    child_arena.extend_from_slice(&ext_tmp[start..end]);
                                    child_pending.push((b_idx, i, a_start, child_arena.len()));
                                }
                            }
                        }
                    }
                }
                active_branches.push((g_idx, branch));
            }
        }
    }

    if !child_pending.is_empty() {
        let mut refs: Vec<&[u8]> = Vec::with_capacity(child_pending.len());
        for &(_, _, s, e) in &child_pending {
            refs.push(&child_arena[s..e]);
        }
        let mut hashes = vec![H256::ZERO; child_pending.len()];
        keccak256_batch(&refs, &mut hashes);
        for (&(b_idx, nib, _, _), hash) in child_pending.iter().zip(hashes) {
            active_branches[b_idx].1.children[nib] = MptChildRef::Hash(hash);
        }
    }

    let mut bufs = [[0u8; 560]; 8];
    let mut spans = [(0usize, 0usize); 8];
    let mut hash_slots = [0usize; 8];
    let mut idx = 0usize;
    while idx < active_branches.len() {
        let chunk_end = (idx + 8).min(active_branches.len());
        let mut hash_cnt = 0usize;
        for (slot, (g_idx, branch)) in active_branches[idx..chunk_end].iter().enumerate() {
            let buf = &mut bufs[slot];
            let mut pos = 3usize;
            for child in &branch.children {
                pos = child.write_rlp_item(buf, pos);
            }
            buf[pos] = 0x80;
            pos += 1;
            let payload_len = pos - 3;
            let start = write_rlp_list_header_prefix(buf, 3, payload_len);
            let len = pos - start;
            if len < 32 {
                let mut inline = [0u8; 31];
                inline[..len].copy_from_slice(&buf[start..pos]);
                out[*g_idx] = SubtreeSummary::BranchAt {
                    branch_path: CompactPath::from_mpt_path(groups[*g_idx].0),
                    branch_ref: MptChildRef::Inline {
                        len: len as u8,
                        bytes: inline,
                    },
                };
            } else {
                spans[hash_cnt] = (start, pos);
                hash_slots[hash_cnt] = slot;
                hash_cnt += 1;
            }
        }
        if hash_cnt > 0 {
            let mut slice_refs: [&[u8]; 8] = [&[]; 8];
            for k in 0..hash_cnt {
                let (s, e) = spans[k];
                slice_refs[k] = &bufs[hash_slots[k]][s..e];
            }
            let mut hashes = [H256::ZERO; 8];
            keccak256_batch(&slice_refs[..hash_cnt], &mut hashes[..hash_cnt]);
            for k in 0..hash_cnt {
                let g_idx = active_branches[idx + hash_slots[k]].0;
                out[g_idx] = SubtreeSummary::BranchAt {
                    branch_path: CompactPath::from_mpt_path(groups[g_idx].0),
                    branch_ref: MptChildRef::Hash(hashes[k]),
                };
            }
        }
        idx = chunk_end;
    }
}

/// A child as the branch above it references it.
pub(crate) enum ChildView<'a> {
    Empty,
    Leaf {
        key: &'a CompactPath,
        value_rlp: &'a [u8],
    },
    /// A leaf whose hash is only valid at `child_depth`.
    HashedLeaf { leaf_hash: H256, child_depth: u8 },
    Branch {
        branch_path: &'a CompactPath,
        branch_ref: MptChildRef,
    },
}

impl SubtreeSummary {
    pub(crate) fn view(&self) -> ChildView<'_> {
        match self {
            Self::Empty => ChildView::Empty,
            Self::SingleLeaf { key, value_rlp } => ChildView::Leaf { key, value_rlp },
            &Self::HashedSingleLeaf {
                leaf_hash,
                child_depth,
                ..
            } => ChildView::HashedLeaf {
                leaf_hash,
                child_depth,
            },
            Self::BranchAt {
                branch_path,
                branch_ref,
            }
            | Self::SplitBranchAt {
                branch_path,
                branch_ref,
            }
            | Self::CoLocatedSplitBranchAt {
                branch_path,
                branch_ref,
            }
            | Self::SplitBranch16 {
                branch_path,
                branch_ref,
                ..
            } => ChildView::Branch {
                branch_path,
                branch_ref: *branch_ref,
            },
        }
    }
}

impl SplitChildren16 {
    pub(crate) fn view(&self, nib: usize) -> ChildView<'_> {
        match &self.slots[nib] {
            InlineChild::Empty => ChildView::Empty,
            InlineChild::SingleLeafInline { key, .. } | InlineChild::SingleLeafHeap { key } => {
                let value_rlp = self.rlp_slice_at(nib).expect("SingleLeafHeap invariant");
                ChildView::Leaf { key, value_rlp }
            }
            &InlineChild::HashedSingleLeaf {
                leaf_hash,
                child_depth,
                ..
            } => ChildView::HashedLeaf {
                leaf_hash,
                child_depth,
            },
            InlineChild::BranchAt {
                branch_path,
                branch_ref,
            }
            | InlineChild::SplitBranchAt {
                branch_path,
                branch_ref,
            }
            | InlineChild::CoLocatedSplitBranchAt {
                branch_path,
                branch_ref,
            } => ChildView::Branch {
                branch_path,
                branch_ref: *branch_ref,
            },
        }
    }
}

/// References to the 16 children of a node, kept between updates so that [`refresh_branches`] only
/// encodes and hashes the children that changed.
#[derive(Clone, Debug)]
pub(crate) struct BranchRefs {
    /// `None` until the node is first hashed as a branch.
    refs: Option<Box<InlineBranchNode>>,
    /// Children that changed since `refs` was computed. Only a refresh clears it. A node that is
    /// left with less than two children is not refreshed, so its changes stay marked until it is a
    /// branch again.
    stale: u16,
}

impl Default for BranchRefs {
    fn default() -> Self {
        Self {
            refs: None,
            stale: u16::MAX,
        }
    }
}

impl BranchRefs {
    pub(crate) const HEAP_BYTES: usize = std::mem::size_of::<InlineBranchNode>();

    /// Record that the child at `nib` changed.
    pub(crate) fn mark(&mut self, nib: usize) {
        self.stale |= 1 << nib;
    }

    /// Bit set of the children that are not empty. Asks `is_empty` only about stale ones.
    pub(crate) fn live(&self, is_empty: impl Fn(usize) -> bool) -> u16 {
        (0..16).fold(0, |live, nib| {
            let empty = match &self.refs {
                Some(node) if self.stale >> nib & 1 == 0 => node.children[nib].is_empty(),
                _ => is_empty(nib),
            };
            live | u16::from(!empty) << nib
        })
    }

    /// The reference to the child at `nib`, or `None` if it is stale.
    #[cfg(test)]
    pub(crate) fn fresh(&self, nib: usize) -> Option<MptChildRef> {
        let node = self.refs.as_ref()?;
        (self.stale >> nib & 1 == 0).then(|| node.children[nib])
    }
}

/// Encoded nodes to be hashed together, each for one slot.
struct NodeBatch<T> {
    rlp: Vec<u8>,
    nodes: Vec<(T, std::ops::Range<usize>)>,
}

impl<T> NodeBatch<T> {
    fn new() -> Self {
        Self {
            rlp: Vec::new(),
            nodes: Vec::new(),
        }
    }

    /// Returns the reference to `node` if it is embedded in its parent. Otherwise queues it.
    fn push(&mut self, slot: T, node: &[u8]) -> Option<MptChildRef> {
        if node.len() < 32 {
            return Some(MptChildRef::from_node_rlp(node));
        }
        let start = self.rlp.len();
        self.rlp.extend_from_slice(node);
        self.nodes.push((slot, start..self.rlp.len()));
        None
    }

    fn hash(self) -> impl Iterator<Item = (T, MptChildRef)> {
        let inputs: Vec<&[u8]> = self.nodes.iter().map(|n| &self.rlp[n.1.clone()]).collect();
        let mut hashes = vec![H256::ZERO; inputs.len()];
        keccak256_batch(&inputs, &mut hashes);
        let slots = self.nodes.into_iter().map(|n| n.0);
        slots.zip(hashes.into_iter().map(MptChildRef::Hash))
    }
}

/// Bring the references of every branch up to date and return the reference to each branch itself.
///
/// Every item is a node with at least two children: the depth of these children, the references
/// kept for them, and a view of the child at a nibble, which is only called for stale ones. The
/// result is the `branch_ref` that [`combine_split_children16`] computes from all 16 children. The
/// stale children of all branches are hashed in one batch, and the branches in another.
pub(crate) fn refresh_branches<'a, 'c, C: Fn(usize) -> ChildView<'c>>(
    branches: impl Iterator<Item = (usize, &'a mut BranchRefs, C)>,
) -> Vec<MptChildRef> {
    let mut nodes: Vec<&mut InlineBranchNode> = Vec::new();
    let mut batch = NodeBatch::new();
    let mut leaf_buf = [0u8; 256];
    let mut extension_buf = [0u8; 96];
    for (child_depth, BranchRefs { refs, stale }, child) in branches {
        let node = refs.get_or_insert_default();
        let mut left = std::mem::take(stale);
        while left != 0 {
            let nib = left.trailing_zeros() as usize;
            left &= left - 1;
            let mut push = |rlp: &[u8]| batch.push((nodes.len(), nib), rlp);
            let child_ref = match child(nib) {
                ChildView::Empty => Some(MptChildRef::Empty),
                ChildView::HashedLeaf {
                    leaf_hash,
                    child_depth: hashed_at,
                } => {
                    debug_assert_eq!(usize::from(hashed_at), child_depth);
                    Some(MptChildRef::Hash(leaf_hash))
                }
                ChildView::Leaf { key, value_rlp } => {
                    let path = key.slice(child_depth, 64);
                    // As in the other combine functions, 200 bytes always fit in the buffer.
                    if value_rlp.len() <= 200 {
                        let (start, end) =
                            encode_leaf_rlp_compact_into(&path, value_rlp, &mut leaf_buf);
                        push(&leaf_buf[start..end])
                    } else {
                        Some(encode_leaf_compact_mpt_ref(&path, value_rlp))
                    }
                }
                ChildView::Branch {
                    branch_path,
                    branch_ref,
                } => {
                    let path = branch_path.slice(child_depth, branch_path.len());
                    if path.is_empty() {
                        Some(branch_ref)
                    } else {
                        let (start, end) =
                            encode_extension_rlp_compact_into(&path, branch_ref, &mut extension_buf);
                        push(&extension_buf[start..end])
                    }
                }
            };
            // A queued child gets its reference below.
            node.children[nib] = child_ref.unwrap_or_default();
        }
        nodes.push(node);
    }
    for ((branch, nib), child_ref) in batch.hash() {
        nodes[branch].children[nib] = child_ref;
    }

    let mut batch = NodeBatch::new();
    let mut branch_buf = [0u8; 544];
    let mut out: Vec<MptChildRef> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let (start, end) = encode_branch_rlp_into(&node.children, &mut branch_buf);
        let embedded = batch.push(out.len(), &branch_buf[start..end]);
        out.push(embedded.unwrap_or_default());
    }
    for (branch, branch_ref) in batch.hash() {
        out[branch] = branch_ref;
    }
    out
}

/// Combine 16 child [`SubtreeSummary`] values located at nibbles `0..16` immediately below
/// `prefix` into the exact [`SubtreeSummary`] for `prefix`.
pub fn combine_children(prefix: NibblePath, children: &[SubtreeSummary; 16]) -> SubtreeSummary {
    let refs: [&SubtreeSummary; 16] = std::array::from_fn(|i| &children[i]);
    combine_child_refs(prefix, &refs)
}

/// Format v6 co-located leaf-split variant of [`combine_children`]: computes the exact parent
/// `SubtreeSummary` AND, when this anchor remains a co-located leaf-split (`non_empty >= 2` and no
/// split children), converts `SingleLeaf` children whose nibble is set in `convert_mask` and whose
/// computed MPT child ref is `MptChildRef::Hash(h)` IN-PLACE into zero-heap-alloc
/// [`SubtreeSummary::HashedSingleLeaf`].
///
/// Passing `convert_mask = dirty_mask` on incremental updates preserves known off-page `SingleLeaf`
/// siblings as embedded `SingleLeaf` (`ctag = 3`) so they never incur repeated checkpoint point
/// lookups, while converting freshly updated/inserted singletons (and all singletons on freshly
/// split anchors with `convert_mask = u16::MAX`) with zero extra Keccak-256!
pub(crate) fn combine_children_v6_colocated(
    prefix: NibblePath,
    children: &mut [SubtreeSummary; 16],
    convert_mask: u16,
) -> SubtreeSummary {
    let mut non_empty_count = 0usize;
    let mut only_idx = 0usize;
    let mut any_split = false;
    for (i, ch) in children.iter().enumerate() {
        if !matches!(ch, SubtreeSummary::Empty) {
            non_empty_count += 1;
            only_idx = i;
            if ch.is_split() {
                any_split = true;
            }
        }
    }
    match non_empty_count {
        0 => SubtreeSummary::Empty,
        1 => children[only_idx].compact_child(),
        _ => {
            let child_depth = prefix.len() + 1;
            let refs: [&SubtreeSummary; 16] = std::array::from_fn(|i| &children[i]);
            let branch = resolve_16_children_simd(&refs, child_depth);
            let branch_ref = branch.compute_mpt_ref();
            if !any_split && child_depth <= 64 && convert_mask != 0 {
                for (i, ch) in children.iter_mut().enumerate() {
                    if (convert_mask & (1u16 << i)) != 0
                        && let SubtreeSummary::SingleLeaf { key, .. } = ch
                        && let MptChildRef::Hash(h) = branch.children[i]
                    {
                        let k = *key;
                        *ch = SubtreeSummary::HashedSingleLeaf {
                            key: k,
                            leaf_hash: h,
                            child_depth: child_depth as u8,
                        };
                    }
                }
            }
            SubtreeSummary::BranchAt {
                branch_path: CompactPath::from_mpt_path(prefix),
                branch_ref,
            }
        }
    }
}

/// Exact encoded byte length of an Ethereum MPT Leaf RLP `[hp(rem, true), value_rlp]` where
/// `rem_nibbles = 64 - child_depth`, computed in O(1) without encoding.
#[inline]
pub(crate) fn leaf_rlp_encoded_len(child_depth: usize, value_rlp_len: usize) -> usize {
    let rem_nibbles = 64usize.saturating_sub(child_depth);
    let hp_len = (rem_nibbles / 2) + 1; // 1..=33 bytes
    let rlp_item_len = |len: usize| -> usize {
        if len == 0 {
            1
        } else if len == 1 {
            // Conservative lower bound (1 or 2 B); for hp_len >= 1 and value_rlp_len >= 32 this is exact.
            1
        } else if len <= 55 {
            1 + len
        } else if len <= 255 {
            2 + len
        } else {
            3 + len
        }
    };
    let payload = rlp_item_len(hp_len) + rlp_item_len(value_rlp_len);
    if payload <= 55 {
        1 + payload
    } else if payload <= 255 {
        2 + payload
    } else {
        3 + payload
    }
}

/// Encode Ethereum MPT Leaf RLP `[hp(key[child_depth..64], true), value_rlp]` directly from a
/// packed 32-byte 64-nibble key into `dst` (must be at least `value_rlp.len() + 44` bytes),
/// returning `(start, end)` bounds inside `dst`.
#[inline]
pub(crate) fn encode_leaf_rlp_from_packed_key(
    packed_key: &[u8; 32],
    child_depth: usize,
    value_rlp: &[u8],
    dst: &mut [u8],
) -> (usize, usize) {
    let key = CompactPath::from_packed_checked(packed_key, 64).expect("64-nibble packed key");
    let rem = key.slice(child_depth, 64);
    encode_leaf_rlp_compact_into(&rem, value_rlp, dst)
}

/// Compute the exact Ethereum MPT [`SubtreeSummary`] over a strictly sorted slice of
/// `(full_64_nibble_key, canonical_value_rlp)` pairs sharing a common prefix of length `>= min_depth`.
///
/// Uses stack-only RLP buffers and AVX-512/AVX2 multi-lane SIMD Keccak-256 across all leaves in
/// the slice (zero heap `Node` structs).
pub fn compute_summary_from_sorted_flat(entries: &[(NibblePath, Vec<u8>)]) -> SubtreeSummary {
    match entries.len() {
        0 => SubtreeSummary::Empty,
        1 => SubtreeSummary::SingleLeaf {
            key: CompactPath::from_mpt_path(entries[0].0),
            value_rlp: SmallRlp::from_slice(&entries[0].1),
        },
        n => {
            let lcp = entries[0].0.common_prefix_len(&entries[n - 1].0);
            let branch_path = CompactPath::from_mpt_path(entries[0].0.slice(0, lcp));
            let leaf_refs = precompute_flat_leaf_refs_simd(entries);
            let branch_ref = compute_branch_ref_prehashed(
                entries.len(),
                |i| &entries[i].0,
                &leaf_refs,
                0,
                n,
                lcp,
            );
            SubtreeSummary::BranchAt {
                branch_path,
                branch_ref,
            }
        }
    }
}

/// Milestone 18 #2: Thread-local reusable scratch arena for `merkle_v2` multi-lane SIMD leaf
/// hashing (`> 64` accounts or slots), eliminating per-bucket heap allocation & allocator lock
/// contention across all 16 `V2WorkerPool` threads!
#[derive(Default)]
struct MerkleSimdScratch {
    acct_slabs: Vec<[u8; 160]>,
    slot_slabs: Vec<[u8; 80]>,
    pending_meta: Vec<(usize, usize, usize)>,
    hashes: Vec<H256>,
    leaf_refs: Vec<MptChildRef>,
}

const MAX_RETAINED_MERKLE_SCRATCH: usize = 8_192;

impl MerkleSimdScratch {
    #[inline]
    fn maybe_shrink(&mut self) {
        if self.acct_slabs.capacity() > MAX_RETAINED_MERKLE_SCRATCH {
            self.acct_slabs.shrink_to(MAX_RETAINED_MERKLE_SCRATCH);
        }
        if self.slot_slabs.capacity() > MAX_RETAINED_MERKLE_SCRATCH {
            self.slot_slabs.shrink_to(MAX_RETAINED_MERKLE_SCRATCH);
        }
        if self.pending_meta.capacity() > MAX_RETAINED_MERKLE_SCRATCH {
            self.pending_meta.shrink_to(MAX_RETAINED_MERKLE_SCRATCH);
        }
        if self.hashes.capacity() > MAX_RETAINED_MERKLE_SCRATCH {
            self.hashes.shrink_to(MAX_RETAINED_MERKLE_SCRATCH);
        }
        if self.leaf_refs.capacity() > MAX_RETAINED_MERKLE_SCRATCH {
            self.leaf_refs.shrink_to(MAX_RETAINED_MERKLE_SCRATCH);
        }
    }
}

thread_local! {
    static MERKLE_SIMD_SCRATCH: RefCell<MerkleSimdScratch> =
        RefCell::new(MerkleSimdScratch::default());
}

fn compute_summary_from_sorted_accounts_large(
    entries: &[(NibblePath, AccountState)],
    lcp: usize,
) -> SubtreeSummary {
    let branch_path = entries[0].0.slice(0, lcp);
    let n = entries.len();
    let run_with_scratch = |sc: &mut MerkleSimdScratch| -> SubtreeSummary {
        sc.leaf_refs.clear();
        sc.leaf_refs.resize(n, MptChildRef::Empty);
        sc.acct_slabs.clear();
        sc.pending_meta.clear();
        let key_at = |i: usize| &entries[i].0;
        for (i, (path, acct)) in entries.iter().enumerate() {
            let d = leaf_parent_branch_depth(i, n, &key_at);
            let rem = path.slice(d + 1, 64);
            let mut rlp_buf = [0u8; 112];
            let val_rlp = acct.encode_rlp_stack(&mut rlp_buf);
            let mut buf = [0u8; 160];
            let (start, end) = encode_leaf_rlp_into(&rem, val_rlp, &mut buf);
            let len = end - start;
            if len < 32 {
                let mut bytes = [0u8; 31];
                bytes[..len].copy_from_slice(&buf[start..end]);
                sc.leaf_refs[i] = MptChildRef::Inline {
                    len: len as u8,
                    bytes,
                };
            } else {
                sc.acct_slabs.push(buf);
                sc.pending_meta.push((i, start, end));
            }
        }
        if !sc.pending_meta.is_empty() {
            let refs: Vec<&[u8]> = sc
                .acct_slabs
                .iter()
                .zip(sc.pending_meta.iter())
                .map(|(buf, &(_, start, end))| &buf[start..end])
                .collect();
            sc.hashes.clear();
            sc.hashes.resize(refs.len(), H256::ZERO);
            keccak256_batch(&refs, &mut sc.hashes);
            for (&(entry_idx, _, _), &h) in sc.pending_meta.iter().zip(sc.hashes.iter()) {
                sc.leaf_refs[entry_idx] = MptChildRef::Hash(h);
            }
        }
        let branch_ref =
            compute_branch_ref_prehashed(n, |i| &entries[i].0, &sc.leaf_refs, 0, n, lcp);
        sc.maybe_shrink();
        SubtreeSummary::BranchAt {
            branch_path: CompactPath::from_mpt_path(branch_path),
            branch_ref,
        }
    };
    MERKLE_SIMD_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            run_with_scratch(&mut guard)
        } else {
            let mut local = MerkleSimdScratch::default();
            run_with_scratch(&mut local)
        }
    })
}

fn compute_summary_from_sorted_slots_large(
    entries: &[(NibblePath, U256)],
    lcp: usize,
) -> SubtreeSummary {
    let branch_path = CompactPath::from_mpt_path(entries[0].0.slice(0, lcp));
    let n = entries.len();
    let run_with_scratch = |sc: &mut MerkleSimdScratch| -> SubtreeSummary {
        sc.leaf_refs.clear();
        sc.leaf_refs.resize(n, MptChildRef::Empty);
        sc.slot_slabs.clear();
        sc.pending_meta.clear();
        let key_at = |i: usize| &entries[i].0;
        for (i, (path, val)) in entries.iter().enumerate() {
            let d = leaf_parent_branch_depth(i, n, &key_at);
            let rem = path.slice(d + 1, 64);
            let mut rlp_buf = [0u8; 33];
            let val_rlp = rlp_encode_u256_stack(val, &mut rlp_buf);
            let mut buf = [0u8; 80];
            let (start, end) = encode_leaf_rlp_into(&rem, val_rlp, &mut buf);
            let len = end - start;
            if len < 32 {
                let mut bytes = [0u8; 31];
                bytes[..len].copy_from_slice(&buf[start..end]);
                sc.leaf_refs[i] = MptChildRef::Inline {
                    len: len as u8,
                    bytes,
                };
            } else {
                sc.slot_slabs.push(buf);
                sc.pending_meta.push((i, start, end));
            }
        }
        if !sc.pending_meta.is_empty() {
            let refs: Vec<&[u8]> = sc
                .slot_slabs
                .iter()
                .zip(sc.pending_meta.iter())
                .map(|(buf, &(_, start, end))| &buf[start..end])
                .collect();
            sc.hashes.clear();
            sc.hashes.resize(refs.len(), H256::ZERO);
            keccak256_batch(&refs, &mut sc.hashes);
            for (&(entry_idx, _, _), &h) in sc.pending_meta.iter().zip(sc.hashes.iter()) {
                sc.leaf_refs[entry_idx] = MptChildRef::Hash(h);
            }
        }
        let branch_ref =
            compute_branch_ref_prehashed(n, |i| &entries[i].0, &sc.leaf_refs, 0, n, lcp);
        sc.maybe_shrink();
        SubtreeSummary::BranchAt {
            branch_path,
            branch_ref,
        }
    };
    MERKLE_SIMD_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            run_with_scratch(&mut guard)
        } else {
            let mut local = MerkleSimdScratch::default();
            run_with_scratch(&mut local)
        }
    })
}

/// Compute the exact Ethereum MPT [`SubtreeSummary`] directly from sorted flat `(NibblePath, AccountState)`
/// rows without allocating per-account RLP `Vec<u8>`s on multi-account buckets, batch-hashing all
/// leaves upfront via AVX-512/AVX2 multi-lane SIMD Keccak-256 (with thread-local reusable scratch
/// arena for `> 64` buckets)!
pub fn compute_summary_from_sorted_accounts(
    entries: &[(NibblePath, AccountState)],
) -> SubtreeSummary {
    match entries.len() {
        0 => SubtreeSummary::Empty,
        1 => SubtreeSummary::SingleLeaf {
            key: CompactPath::from_mpt_path(entries[0].0),
            value_rlp: SmallRlp::from_vec(entries[0].1.encode_rlp()),
        },
        2 => {
            let lcp = entries[0].0.common_prefix_len(&entries[1].0);
            let branch_path = CompactPath::from_mpt_path(entries[0].0.slice(0, lcp));
            let mut leaf_refs = [MptChildRef::Empty; 2];
            precompute_account_leaf_refs_simd_stack_cap::<2>(entries, &mut leaf_refs);
            let mut branch = InlineBranchNode::default();
            branch.children[entries[0].0.get(lcp) as usize] = leaf_refs[0];
            branch.children[entries[1].0.get(lcp) as usize] = leaf_refs[1];
            SubtreeSummary::BranchAt {
                branch_path,
                branch_ref: branch.compute_mpt_ref(),
            }
        }
        n if n <= 64 => {
            let lcp = entries[0].0.common_prefix_len(&entries[n - 1].0);
            let branch_path = CompactPath::from_mpt_path(entries[0].0.slice(0, lcp));
            let mut leaf_refs = [MptChildRef::Empty; 64];
            precompute_account_leaf_refs_simd_stack(entries, &mut leaf_refs[..n]);
            let branch_ref =
                compute_branch_ref_prehashed(n, |i| &entries[i].0, &leaf_refs[..n], 0, n, lcp);
            SubtreeSummary::BranchAt {
                branch_path,
                branch_ref,
            }
        }
        n => {
            let lcp = entries[0].0.common_prefix_len(&entries[n - 1].0);
            compute_summary_from_sorted_accounts_large(entries, lcp)
        }
    }
}

/// Batch-compute exact Ethereum MPT [`SubtreeSummary`] values for multiple sorted account
/// mini-buckets simultaneously via 8-way AVX-512 / 4-way AVX2 `keccak256_batch`:
/// 1. Pass 1 encodes ALL base account leaves across ALL multi-entry buckets into ONE contiguous
///    arena and hashes them together in 8-way SIMD waves (eliminating `n == 2` / small-bucket
///    remainder stalls!).
/// 2. Pass 2 builds each bucket's root [`InlineBranchNode`] and hashes up to 8 × 532-byte root
///    branch nodes simultaneously in ONE 8-way `keccak256_batch` call!
pub(crate) fn compute_summaries_from_sorted_accounts_batch(
    buckets: &[&[(NibblePath, AccountState)]],
    out: &mut Vec<SubtreeSummary>,
) {
    out.clear();
    out.resize(buckets.len(), SubtreeSummary::Empty);
    if buckets.is_empty() {
        return;
    }

    let mut total_leaves = 0usize;
    let mut multi_buckets = 0usize;
    for entries in buckets {
        let n = entries.len();
        if (2..=64).contains(&n) {
            total_leaves += n;
            multi_buckets += 1;
        }
    }
    if multi_buckets <= 1 {
        for (i, entries) in buckets.iter().enumerate() {
            out[i] = compute_summary_from_sorted_accounts(entries);
        }
        return;
    }

    // Pass 1: Encode ALL leaves across ALL `2..=64` buckets into one contiguous arena and
    // batch-hash them in 8-way AVX-512 waves!
    let mut all_leaf_refs: Vec<MptChildRef> = vec![MptChildRef::Empty; total_leaves];
    let mut leaf_arena: Vec<u8> = Vec::with_capacity(total_leaves * 128);
    let mut leaf_pending: Vec<(usize, usize, usize)> = Vec::with_capacity(total_leaves);
    let mut bucket_spans: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(multi_buckets);
    let mut leaf_cursor = 0usize;
    let mut rlp_buf = [0u8; 112];
    let mut enc_buf = [0u8; 160];

    for (b_idx, entries) in buckets.iter().enumerate() {
        match entries.len() {
            0 => {}
            1 => {
                out[b_idx] = SubtreeSummary::SingleLeaf {
                    key: CompactPath::from_mpt_path(entries[0].0),
                    value_rlp: SmallRlp::from_vec(entries[0].1.encode_rlp()),
                };
            }
            n if n <= 64 => {
                let lcp = entries[0].0.common_prefix_len(&entries[n - 1].0);
                let lo = leaf_cursor;
                let key_at = |i: usize| &entries[i].0;
                for (i, (path, acct)) in entries.iter().enumerate() {
                    let d = leaf_parent_branch_depth(i, n, &key_at);
                    let rem = path.slice(d + 1, 64);
                    let val_rlp = acct.encode_rlp_stack(&mut rlp_buf);
                    let (start, end) = encode_leaf_rlp_into(&rem, val_rlp, &mut enc_buf);
                    let len = end - start;
                    let ref_slot = lo + i;
                    if len < 32 {
                        let mut bytes = [0u8; 31];
                        bytes[..len].copy_from_slice(&enc_buf[start..end]);
                        all_leaf_refs[ref_slot] = MptChildRef::Inline {
                            len: len as u8,
                            bytes,
                        };
                    } else {
                        let a_start = leaf_arena.len();
                        leaf_arena.extend_from_slice(&enc_buf[start..end]);
                        leaf_pending.push((ref_slot, a_start, leaf_arena.len()));
                    }
                }
                leaf_cursor += n;
                bucket_spans.push((b_idx, lo, n, lcp));
            }
            n => {
                let lcp = entries[0].0.common_prefix_len(&entries[n - 1].0);
                out[b_idx] = compute_summary_from_sorted_accounts_large(entries, lcp);
            }
        }
    }

    if !leaf_pending.is_empty() {
        let mut refs: Vec<&[u8]> = Vec::with_capacity(leaf_pending.len());
        for &(_, s, e) in &leaf_pending {
            refs.push(&leaf_arena[s..e]);
        }
        let mut hashes = vec![H256::ZERO; leaf_pending.len()];
        keccak256_batch(&refs, &mut hashes);
        for (&(ref_slot, _, _), hash) in leaf_pending.iter().zip(hashes) {
            all_leaf_refs[ref_slot] = MptChildRef::Hash(hash);
        }
    }

    // Pass 2: Build each bucket's root `InlineBranchNode` and batch-hash up to 8 root branches
    // simultaneously via 8-way AVX-512 `keccak256_batch`!
    let mut root_branches: Vec<(usize, CompactPath, InlineBranchNode)> =
        Vec::with_capacity(bucket_spans.len());
    for &(b_idx, lo, n, lcp) in &bucket_spans {
        let entries = buckets[b_idx];
        let leaf_refs = &all_leaf_refs[lo..lo + n];
        let branch_path = CompactPath::from_mpt_path(entries[0].0.slice(0, lcp));
        let branch = if n == 2 {
            let mut b = InlineBranchNode::default();
            b.children[entries[0].0.get(lcp) as usize] = leaf_refs[0];
            b.children[entries[1].0.get(lcp) as usize] = leaf_refs[1];
            b
        } else {
            let key_at = |i: usize| &entries[i].0;
            compute_branch_node_prehashed_inner(&key_at, leaf_refs, 0, n, lcp, None)
        };
        root_branches.push((b_idx, branch_path, branch));
    }

    let mut bufs = [[0u8; 560]; 8];
    let mut spans = [(0usize, 0usize); 8];
    let mut hash_slots = [0usize; 8];
    let mut idx = 0usize;
    while idx < root_branches.len() {
        let chunk_end = (idx + 8).min(root_branches.len());
        let mut hash_cnt = 0usize;
        for (slot, (b_idx, branch_path, branch)) in root_branches[idx..chunk_end].iter().enumerate()
        {
            let buf = &mut bufs[slot];
            let mut pos = 3usize;
            for child in &branch.children {
                pos = child.write_rlp_item(buf, pos);
            }
            buf[pos] = 0x80;
            pos += 1;
            let payload_len = pos - 3;
            let start = write_rlp_list_header_prefix(buf, 3, payload_len);
            let len = pos - start;
            if len < 32 {
                let mut inline = [0u8; 31];
                inline[..len].copy_from_slice(&buf[start..pos]);
                out[*b_idx] = SubtreeSummary::BranchAt {
                    branch_path: *branch_path,
                    branch_ref: MptChildRef::Inline {
                        len: len as u8,
                        bytes: inline,
                    },
                };
            } else {
                spans[hash_cnt] = (start, pos);
                hash_slots[hash_cnt] = slot;
                hash_cnt += 1;
            }
        }
        if hash_cnt > 0 {
            let mut slice_refs: [&[u8]; 8] = [&[]; 8];
            for k in 0..hash_cnt {
                let (s, e) = spans[k];
                slice_refs[k] = &bufs[hash_slots[k]][s..e];
            }
            let mut hashes = [H256::ZERO; 8];
            keccak256_batch(&slice_refs[..hash_cnt], &mut hashes[..hash_cnt]);
            for k in 0..hash_cnt {
                let (b_idx, branch_path, _) = &root_branches[idx + hash_slots[k]];
                out[*b_idx] = SubtreeSummary::BranchAt {
                    branch_path: *branch_path,
                    branch_ref: MptChildRef::Hash(hashes[k]),
                };
            }
        }
        idx = chunk_end;
    }
}

/// Compute the exact Ethereum MPT [`SubtreeSummary`] directly from sorted flat `(NibblePath, U256)`
/// storage slots without allocating per-slot RLP `Vec<u8>`s on multi-slot buckets, batch-hashing
/// all leaves upfront via AVX-512/AVX2 multi-lane SIMD Keccak-256 (with thread-local reusable
/// scratch arena for `> 64` buckets)!
pub fn compute_summary_from_sorted_slots(entries: &[(NibblePath, U256)]) -> SubtreeSummary {
    match entries.len() {
        0 => SubtreeSummary::Empty,
        1 => {
            let mut buf = [0u8; 33];
            let rlp = rlp_encode_u256_stack(&entries[0].1, &mut buf);
            SubtreeSummary::SingleLeaf {
                key: CompactPath::from_mpt_path(entries[0].0),
                value_rlp: SmallRlp::from_slice(rlp),
            }
        }
        2 => {
            let lcp = entries[0].0.common_prefix_len(&entries[1].0);
            let branch_path = CompactPath::from_mpt_path(entries[0].0.slice(0, lcp));
            let mut leaf_refs = [MptChildRef::Empty; 2];
            precompute_slot_leaf_refs_simd_stack_cap::<2>(entries, &mut leaf_refs);
            let mut branch = InlineBranchNode::default();
            branch.children[entries[0].0.get(lcp) as usize] = leaf_refs[0];
            branch.children[entries[1].0.get(lcp) as usize] = leaf_refs[1];
            SubtreeSummary::BranchAt {
                branch_path,
                branch_ref: branch.compute_mpt_ref(),
            }
        }
        n if n <= 64 => {
            let lcp = entries[0].0.common_prefix_len(&entries[n - 1].0);
            let branch_path = CompactPath::from_mpt_path(entries[0].0.slice(0, lcp));
            let mut leaf_refs = [MptChildRef::Empty; 64];
            precompute_slot_leaf_refs_simd_stack(entries, &mut leaf_refs[..n]);
            let branch_ref =
                compute_branch_ref_prehashed(n, |i| &entries[i].0, &leaf_refs[..n], 0, n, lcp);
            SubtreeSummary::BranchAt {
                branch_path,
                branch_ref,
            }
        }
        n => {
            let lcp = entries[0].0.common_prefix_len(&entries[n - 1].0);
            compute_summary_from_sorted_slots_large(entries, lcp)
        }
    }
}

/// Exact parent-branch depth of sorted key `i` in `0..n` (`n >= 2`):
/// `max(lcp(k[i-1], k[i]), lcp(k[i], k[i+1]))`.
#[inline]
fn leaf_parent_branch_depth<'a, F: Fn(usize) -> &'a NibblePath>(
    i: usize,
    n: usize,
    key_at: &F,
) -> usize {
    let k = key_at(i);
    let left = if i > 0 {
        k.common_prefix_len(key_at(i - 1))
    } else {
        0
    };
    let right = if i + 1 < n {
        k.common_prefix_len(key_at(i + 1))
    } else {
        0
    };
    left.max(right)
}

/// Stack-only SIMD batch leaf hasher with right-sized `const CAP` stack slabs (`<= 8` / `<= 24` /
/// `<= 64`) to avoid zero-initializing 10 KiB on small Format v6 buckets (`<= 16` accounts).
fn precompute_account_leaf_refs_simd_stack_cap<const CAP: usize>(
    entries: &[(NibblePath, AccountState)],
    out: &mut [MptChildRef],
) {
    let n = entries.len();
    debug_assert!(n <= CAP);
    // Max account leaf RLP = 3 (list) + 34 (HP) + 3 (val hdr) + 112 (account RLP) = 152 B <= 160 B!
    let mut slabs = [[0u8; 160]; CAP];
    let mut pending_meta: [(usize, usize, usize); CAP] = [(0, 0, 0); CAP];
    let mut pending_len = 0usize;
    let key_at = |i: usize| &entries[i].0;

    for i in 0..n {
        let d = leaf_parent_branch_depth(i, n, &key_at);
        let rem = entries[i].0.slice(d + 1, 64);
        let mut rlp_buf = [0u8; 112];
        let val_rlp = entries[i].1.encode_rlp_stack(&mut rlp_buf);
        let (start, end) = encode_leaf_rlp_into(&rem, val_rlp, &mut slabs[pending_len]);
        let len = end - start;
        if len < 32 {
            let mut bytes = [0u8; 31];
            bytes[..len].copy_from_slice(&slabs[pending_len][start..end]);
            out[i] = MptChildRef::Inline {
                len: len as u8,
                bytes,
            };
        } else {
            pending_meta[pending_len] = (i, start, end);
            pending_len += 1;
        }
    }

    if pending_len > 0 {
        let mut refs: [&[u8]; CAP] = [&[]; CAP];
        let mut hashes = [H256::ZERO; CAP];
        for idx in 0..pending_len {
            let (_, start, end) = pending_meta[idx];
            refs[idx] = &slabs[idx][start..end];
        }
        keccak256_batch(&refs[..pending_len], &mut hashes[..pending_len]);
        for idx in 0..pending_len {
            let (entry_idx, _, _) = pending_meta[idx];
            out[entry_idx] = MptChildRef::Hash(hashes[idx]);
        }
    }
}

#[inline]
fn precompute_account_leaf_refs_simd_stack(
    entries: &[(NibblePath, AccountState)],
    out: &mut [MptChildRef],
) {
    match entries.len() {
        0..=8 => precompute_account_leaf_refs_simd_stack_cap::<8>(entries, out),
        9..=24 => precompute_account_leaf_refs_simd_stack_cap::<24>(entries, out),
        _ => precompute_account_leaf_refs_simd_stack_cap::<64>(entries, out),
    }
}

/// Stack-only SIMD batch leaf hasher with right-sized `const CAP` stack slabs (`<= 8` / `<= 24` /
/// `<= 64`) to avoid zero-initializing 5 KiB on small Format v6 buckets (`<= 20` slots).
fn precompute_slot_leaf_refs_simd_stack_cap<const CAP: usize>(
    entries: &[(NibblePath, U256)],
    out: &mut [MptChildRef],
) {
    let n = entries.len();
    debug_assert!(n <= CAP);
    // Max storage slot leaf RLP = 3 (list) + 34 (HP) + 1 (val hdr) + 33 (U256 RLP) = 71 B <= 80 B!
    let mut slabs = [[0u8; 80]; CAP];
    let mut pending_meta: [(usize, usize, usize); CAP] = [(0, 0, 0); CAP];
    let mut pending_len = 0usize;
    let key_at = |i: usize| &entries[i].0;

    for i in 0..n {
        let d = leaf_parent_branch_depth(i, n, &key_at);
        let rem = entries[i].0.slice(d + 1, 64);
        let mut rlp_buf = [0u8; 33];
        let val_rlp = rlp_encode_u256_stack(&entries[i].1, &mut rlp_buf);
        let (start, end) = encode_leaf_rlp_into(&rem, val_rlp, &mut slabs[pending_len]);
        let len = end - start;
        if len < 32 {
            let mut bytes = [0u8; 31];
            bytes[..len].copy_from_slice(&slabs[pending_len][start..end]);
            out[i] = MptChildRef::Inline {
                len: len as u8,
                bytes,
            };
        } else {
            pending_meta[pending_len] = (i, start, end);
            pending_len += 1;
        }
    }

    if pending_len > 0 {
        let mut refs: [&[u8]; CAP] = [&[]; CAP];
        let mut hashes = [H256::ZERO; CAP];
        for idx in 0..pending_len {
            let (_, start, end) = pending_meta[idx];
            refs[idx] = &slabs[idx][start..end];
        }
        keccak256_batch(&refs[..pending_len], &mut hashes[..pending_len]);
        for idx in 0..pending_len {
            let (entry_idx, _, _) = pending_meta[idx];
            out[entry_idx] = MptChildRef::Hash(hashes[idx]);
        }
    }
}

#[inline]
fn precompute_slot_leaf_refs_simd_stack(entries: &[(NibblePath, U256)], out: &mut [MptChildRef]) {
    match entries.len() {
        0..=8 => precompute_slot_leaf_refs_simd_stack_cap::<8>(entries, out),
        9..=24 => precompute_slot_leaf_refs_simd_stack_cap::<24>(entries, out),
        _ => precompute_slot_leaf_refs_simd_stack_cap::<64>(entries, out),
    }
}

/// SIMD batch leaf hasher for generic `(NibblePath, value_rlp)` slices.
fn precompute_flat_leaf_refs_simd<V: AsRef<[u8]>>(entries: &[(NibblePath, V)]) -> Vec<MptChildRef> {
    let n = entries.len();
    let mut out = vec![MptChildRef::Empty; n];
    let mut slabs: Vec<[u8; 256]> = Vec::with_capacity(n);
    let mut pending_meta: Vec<(usize, usize, usize)> = Vec::with_capacity(n);
    let key_at = |i: usize| &entries[i].0;

    for i in 0..n {
        let d = leaf_parent_branch_depth(i, n, &key_at);
        let rem = entries[i].0.slice(d + 1, 64);
        let value_rlp = entries[i].1.as_ref();
        if value_rlp.len() <= 200 {
            let mut buf = [0u8; 256];
            let (start, end) = encode_leaf_rlp_into(&rem, value_rlp, &mut buf);
            let len = end - start;
            if len < 32 {
                let mut bytes = [0u8; 31];
                bytes[..len].copy_from_slice(&buf[start..end]);
                out[i] = MptChildRef::Inline {
                    len: len as u8,
                    bytes,
                };
            } else {
                slabs.push(buf);
                pending_meta.push((i, start, end));
            }
        } else {
            out[i] = encode_leaf_mpt_ref(&rem, value_rlp);
        }
    }

    if !pending_meta.is_empty() {
        let refs: Vec<&[u8]> = slabs
            .iter()
            .zip(pending_meta.iter())
            .map(|(buf, &(_, start, end))| &buf[start..end])
            .collect();
        let mut hashes = vec![H256::ZERO; refs.len()];
        keccak256_batch(&refs, &mut hashes);
        for (&(entry_idx, _, _), h) in pending_meta.iter().zip(hashes) {
            out[entry_idx] = MptChildRef::Hash(h);
        }
    }
    out
}

/// Build an exact MPT Branch node over `entries[lo..hi]` using pre-hashed SIMD `leaf_refs`,
/// also batching any sibling extension hashes (`sub_lcp > branch_depth + 1`) on the stack!
fn compute_branch_ref_prehashed<'a, F: Fn(usize) -> &'a NibblePath>(
    _total: usize,
    key_at: F,
    leaf_refs: &[MptChildRef],
    lo: usize,
    hi: usize,
    branch_depth: usize,
) -> MptChildRef {
    compute_branch_ref_prehashed_inner(&key_at, leaf_refs, lo, hi, branch_depth)
}

/// Encode and hash a combined batch of pure-leaf child branches AND already-built deeper child
/// `InlineBranchNode`s simultaneously via multi-lane AVX-512/AVX2 `keccak256_batch` with
/// right-sized `const CAP` stack slabs (`<= 4` -> 2.1 KiB vs 8.7 KiB!), eliminating single-lane
/// `hash_single_v4` calls on recursive child branches!
#[inline(never)]
fn hash_child_branches_simd_cap<'a, const CAP: usize, F: Fn(usize) -> &'a NibblePath>(
    key_at: &F,
    leaf_refs: &[MptChildRef],
    pure_children: &[(usize, usize, usize, usize)],
    deep_children: &[(usize, usize, usize, InlineBranchNode)],
    out_refs: &mut [MptChildRef; 16],
) {
    let total = pure_children.len() + deep_children.len();
    debug_assert!(total <= CAP);
    let mut slabs = [[0u8; 544]; CAP];
    let mut pending_meta: [(usize, usize, usize); CAP] = [(0, 0, 0); CAP];
    let mut pending_len = 0usize;

    for (slot_idx, &(_nib, start, end, sub_lcp)) in pure_children.iter().enumerate() {
        let mut child_branch = InlineBranchNode::default();
        for (j, &leaf_ref) in leaf_refs.iter().enumerate().take(end).skip(start) {
            let cnib = key_at(j).get(sub_lcp) as usize;
            child_branch.children[cnib] = leaf_ref;
        }
        let (s, e) = encode_branch_rlp_into(&child_branch.children, &mut slabs[pending_len]);
        let len = e - s;
        if len < 32 {
            let mut bytes = [0u8; 31];
            bytes[..len].copy_from_slice(&slabs[pending_len][s..e]);
            out_refs[slot_idx] = MptChildRef::Inline {
                len: len as u8,
                bytes,
            };
        } else {
            pending_meta[pending_len] = (slot_idx, s, e);
            pending_len += 1;
        }
    }

    let base_slot = pure_children.len();
    for (idx, (_, _, _, child_branch)) in deep_children.iter().enumerate() {
        let slot_idx = base_slot + idx;
        let (s, e) = encode_branch_rlp_into(&child_branch.children, &mut slabs[pending_len]);
        let len = e - s;
        if len < 32 {
            let mut bytes = [0u8; 31];
            bytes[..len].copy_from_slice(&slabs[pending_len][s..e]);
            out_refs[slot_idx] = MptChildRef::Inline {
                len: len as u8,
                bytes,
            };
        } else {
            pending_meta[pending_len] = (slot_idx, s, e);
            pending_len += 1;
        }
    }

    if pending_len > 0 {
        let mut refs: [&[u8]; CAP] = [&[]; CAP];
        let mut hashes = [H256::ZERO; CAP];
        for idx in 0..pending_len {
            let (_, s, e) = pending_meta[idx];
            refs[idx] = &slabs[idx][s..e];
        }
        keccak256_batch(&refs[..pending_len], &mut hashes[..pending_len]);
        for idx in 0..pending_len {
            let (slot_idx, _, _) = pending_meta[idx];
            out_refs[slot_idx] = MptChildRef::Hash(hashes[idx]);
        }
    }
}

#[inline]
fn hash_child_branches_simd<'a, F: Fn(usize) -> &'a NibblePath>(
    key_at: &F,
    leaf_refs: &[MptChildRef],
    pure_children: &[(usize, usize, usize, usize)],
    deep_children: &[(usize, usize, usize, InlineBranchNode)],
    out_refs: &mut [MptChildRef; 16],
) {
    if pure_children.len() + deep_children.len() <= 4 {
        hash_child_branches_simd_cap::<4, _>(
            key_at,
            leaf_refs,
            pure_children,
            deep_children,
            out_refs,
        );
    } else {
        hash_child_branches_simd_cap::<16, _>(
            key_at,
            leaf_refs,
            pure_children,
            deep_children,
            out_refs,
        );
    }
}

fn compute_branch_ref_prehashed_inner<'a, F: Fn(usize) -> &'a NibblePath>(
    key_at: &F,
    leaf_refs: &[MptChildRef],
    lo: usize,
    hi: usize,
    branch_depth: usize,
) -> MptChildRef {
    compute_branch_node_prehashed_inner(key_at, leaf_refs, lo, hi, branch_depth, None)
        .compute_mpt_ref()
}

/// The branch at `branch_depth` over the sorted keys `lo..hi`. `known` is the nibble and reference
/// of a child the caller already resolved, which is not computed again.
fn compute_branch_node_prehashed_inner<'a, F: Fn(usize) -> &'a NibblePath>(
    key_at: &F,
    leaf_refs: &[MptChildRef],
    lo: usize,
    hi: usize,
    branch_depth: usize,
    known: Option<(usize, MptChildRef)>,
) -> InlineBranchNode {
    let mut branch = InlineBranchNode::default();
    let mut ext_slabs = [[0u8; 96]; 16];
    let mut ext_meta: [(usize, usize, usize); 16] = [(0, 0, 0); 16];
    let mut ext_len = 0usize;

    // Collect BOTH pure-leaf child branches AND deeper recursive child `InlineBranchNode`s so we
    // batch-hash ALL of them together in ONE AVX-512/AVX2 `keccak256_batch` call AFTER all deeper
    // recursion unwinds (zero stack amplification, zero `hash_single_v4` on sibling branches!).
    let mut pure_children: [(usize, usize, usize, usize); 16] = [(0, 0, 0, 0); 16];
    let mut pure_len = 0usize;
    let mut deep_children: Vec<(usize, usize, usize, InlineBranchNode)> = Vec::new();

    let mut i = lo;
    while i < hi {
        let nib = key_at(i).get(branch_depth) as usize;
        let start = i;
        i += 1;
        while i < hi && key_at(i).get(branch_depth) as usize == nib {
            i += 1;
        }
        let count = i - start;
        if let Some((known_nib, known_ref)) = known
            && known_nib == nib
        {
            branch.children[nib] = known_ref;
        } else if count == 1 {
            branch.children[nib] = leaf_refs[start];
        } else {
            let sub_lcp = key_at(start).common_prefix_len(key_at(i - 1));
            let is_pure_leaf_branch = if count <= 16 {
                let mut distinct = true;
                let mut prev_n = key_at(start).get(sub_lcp);
                for j in (start + 1)..i {
                    let cur_n = key_at(j).get(sub_lcp);
                    if cur_n == prev_n {
                        distinct = false;
                        break;
                    }
                    prev_n = cur_n;
                }
                distinct
            } else {
                false
            };

            if is_pure_leaf_branch {
                pure_children[pure_len] = (nib, start, i, sub_lcp);
                pure_len += 1;
            } else {
                let sub_node =
                    compute_branch_node_prehashed_inner(key_at, leaf_refs, start, i, sub_lcp, None);
                deep_children.push((nib, start, sub_lcp, sub_node));
            }
        }
    }

    if pure_len > 0 || !deep_children.is_empty() {
        let mut child_refs = [MptChildRef::Empty; 16];
        hash_child_branches_simd(
            key_at,
            leaf_refs,
            &pure_children[..pure_len],
            &deep_children,
            &mut child_refs,
        );
        let mut attach = |nib: usize, start: usize, sub_lcp: usize, sub_branch: MptChildRef| {
            if sub_lcp > branch_depth + 1 {
                let shared = key_at(start).slice(branch_depth + 1, sub_lcp);
                let (s, e) =
                    encode_extension_rlp_into(&shared, sub_branch, &mut ext_slabs[ext_len]);
                let len = e - s;
                if len < 32 {
                    let mut bytes = [0u8; 31];
                    bytes[..len].copy_from_slice(&ext_slabs[ext_len][s..e]);
                    branch.children[nib] = MptChildRef::Inline {
                        len: len as u8,
                        bytes,
                    };
                } else {
                    ext_meta[ext_len] = (nib, s, e);
                    ext_len += 1;
                }
            } else {
                branch.children[nib] = sub_branch;
            }
        };
        for (slot_idx, &(nib, start, _end, sub_lcp)) in pure_children[..pure_len].iter().enumerate()
        {
            attach(nib, start, sub_lcp, child_refs[slot_idx]);
        }
        for (idx, &(nib, start, sub_lcp, _)) in deep_children.iter().enumerate() {
            attach(nib, start, sub_lcp, child_refs[pure_len + idx]);
        }
    }

    if ext_len > 0 {
        let mut refs: [&[u8]; 16] = [&[]; 16];
        let mut hashes = [H256::ZERO; 16];
        for idx in 0..ext_len {
            let (_, s, e) = ext_meta[idx];
            refs[idx] = &ext_slabs[idx][s..e];
        }
        keccak256_batch(&refs[..ext_len], &mut hashes[..ext_len]);
        for idx in 0..ext_len {
            let (nib, _, _) = ext_meta[idx];
            branch.children[nib] = MptChildRef::Hash(hashes[idx]);
        }
    }

    branch
}

/// Milestone 53: Precomputed per-nibble authenticated MPT child references at `depth = prefix.len()`
/// for an unsplit durable storage mini-bucket (`2..=64` sorted base slots).
///
/// Stores strictly the 16 canonical [`MptChildRef`]s at `child_depth = depth + 1` (`528 B`,
/// `Copy`, ZERO heap `SmallRlp`) plus exact nibble slice boundaries `child_offsets[0..17]`
/// partitioning `slots` and `non_empty_mask`, enabling O(dirty) incremental root recomputation
/// with ZERO RLP encoding or Keccak-256 hashing of clean nibbles!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageBucketAuth {
    pub child_refs: [MptChildRef; 16],
    pub child_offsets: [u8; 17],
    pub non_empty_mask: u16,
}

/// Compute [`StorageBucketAuth`] strictly from sorted durable base `(NibblePath, U256)` slots
/// sharing a `depth`-nibble prefix (`2..=64` slots, `depth < 64`).
///
/// Uses ONE SIMD `keccak256_batch` across all base leaves and batched child branches/extensions.
pub fn compute_storage_bucket_auth(
    depth: usize,
    entries: &[(NibblePath, U256)],
) -> StorageBucketAuth {
    let n = entries.len();
    assert!(
        (2..=64).contains(&n),
        "compute_storage_bucket_auth requires 2..=64 sorted slots, got {n}"
    );
    assert!(
        depth < 64,
        "compute_storage_bucket_auth requires depth < 64, got {depth}"
    );
    #[cfg(debug_assertions)]
    {
        let pfx = entries[0].0.slice(0, depth);
        for i in 0..n {
            debug_assert_eq!(entries[i].0.len(), 64);
            debug_assert_eq!(entries[i].0.slice(0, depth), pfx);
            if i > 0 {
                debug_assert!(entries[i - 1].0 < entries[i].0);
            }
        }
    }

    let mut child_offsets = [0u8; 17];
    let mut non_empty_mask = 0u16;
    let mut cursor = 0usize;
    for (nib, slot) in child_offsets.iter_mut().enumerate().take(16) {
        *slot = cursor as u8;
        let start = cursor;
        while cursor < n && entries[cursor].0.get(depth) as usize == nib {
            cursor += 1;
        }
        if cursor > start {
            non_empty_mask |= 1u16 << nib;
        }
    }
    child_offsets[16] = n as u8;
    debug_assert_eq!(cursor, n);

    let mut leaf_refs = [MptChildRef::Empty; 64];
    precompute_slot_leaf_refs_simd_stack(entries, &mut leaf_refs[..n]);
    let key_at = |i: usize| &entries[i].0;
    let branch = compute_branch_node_prehashed_inner(&key_at, &leaf_refs[..n], 0, n, depth, None);

    StorageBucketAuth {
        child_refs: branch.children,
        child_offsets,
        non_empty_mask,
    }
}

/// Milestone 53: Combine precomputed [`StorageBucketAuth`] with ONLY the newly computed
/// [`SubtreeSummary`] values of dirty nibbles (`dirty_updates`), producing a [`SubtreeSummary`]
/// 100% bit-identical to `compute_summary_from_sorted_slots(&all_merged)` across 0-slot collapse
/// (`Empty`), 1-slot/single-nibble collapse (`SingleLeaf` / deep `BranchAt`), and multi-nibble
/// branches — with ZERO RLP encoding or Keccak-256 hashing for all clean nibbles!
pub fn combine_auth_with_dirty_children(
    prefix: NibblePath,
    auth: &StorageBucketAuth,
    base_slots: &[(CompactPath, U256)],
    dirty_updates: &[(usize, SubtreeSummary)],
) -> SubtreeSummary {
    debug_assert!(prefix.len() < 64);
    debug_assert_eq!(auth.child_offsets[16] as usize, base_slots.len());
    debug_assert!(dirty_updates.len() <= 16);

    let mut live_mask = auth.non_empty_mask;
    let mut dirty_mask = 0u16;
    for (nib, summary) in dirty_updates {
        debug_assert!(*nib < 16);
        let bit = 1u16 << *nib;
        debug_assert_eq!(dirty_mask & bit, 0, "duplicate nibble in dirty_updates");
        dirty_mask |= bit;
        if matches!(summary, SubtreeSummary::Empty) {
            live_mask &= !bit;
        } else {
            live_mask |= bit;
        }
    }

    match live_mask.count_ones() {
        0 => SubtreeSummary::Empty,
        1 => {
            let only_nib = live_mask.trailing_zeros() as usize;
            if (dirty_mask & (1u16 << only_nib)) != 0 {
                for (nib, summary) in dirty_updates {
                    if *nib == only_nib {
                        return summary.compact_child();
                    }
                }
                unreachable!("dirty_mask bit set without matching dirty_updates entry");
            }
            let start = auth.child_offsets[only_nib] as usize;
            let end = auth.child_offsets[only_nib + 1] as usize;
            let cnt = end - start;
            debug_assert!(cnt > 0 && cnt <= 64);
            let mut stack = [(NibblePath::empty(), U256::ZERO); 64];
            for (dst, &(cpath, val)) in stack[..cnt].iter_mut().zip(&base_slots[start..end]) {
                *dst = (cpath.to_nibble_path(), val);
            }
            compute_summary_from_sorted_slots(&stack[..cnt])
        }
        _ => {
            let mut branch = InlineBranchNode {
                children: auth.child_refs,
            };
            let child_depth = prefix.len() + 1;
            // Max storage leaf RLP <= 71 B, max extension RLP <= 72 B -> 96 B slab fits both.
            let mut slabs = [[0u8; 96]; 16];
            let mut pending_meta: [(usize, usize, usize); 16] = [(0, 0, 0); 16];
            let mut pending_len = 0usize;

            for (nib, ch) in dirty_updates {
                let i = *nib;
                match ch {
                    SubtreeSummary::Empty => {
                        branch.children[i] = MptChildRef::Empty;
                    }
                    SubtreeSummary::SingleLeaf { key, value_rlp } => {
                        if value_rlp.len() <= 50 {
                            let rem = key.slice(child_depth, 64);
                            let (start, end) = encode_leaf_rlp_compact_into(
                                &rem,
                                value_rlp,
                                &mut slabs[pending_len],
                            );
                            let len = end - start;
                            if len < 32 {
                                let mut bytes = [0u8; 31];
                                bytes[..len].copy_from_slice(&slabs[pending_len][start..end]);
                                branch.children[i] = MptChildRef::Inline {
                                    len: len as u8,
                                    bytes,
                                };
                            } else {
                                pending_meta[pending_len] = (i, start, end);
                                pending_len += 1;
                            }
                        } else {
                            branch.children[i] =
                                encode_leaf_compact_mpt_ref(&key.slice(child_depth, 64), value_rlp);
                        }
                    }
                    SubtreeSummary::HashedSingleLeaf {
                        leaf_hash,
                        child_depth: d,
                        ..
                    } => {
                        debug_assert_eq!(*d as usize, child_depth);
                        branch.children[i] = MptChildRef::Hash(*leaf_hash);
                    }
                    SubtreeSummary::BranchAt {
                        branch_path,
                        branch_ref,
                    }
                    | SubtreeSummary::SplitBranchAt {
                        branch_path,
                        branch_ref,
                    }
                    | SubtreeSummary::CoLocatedSplitBranchAt {
                        branch_path,
                        branch_ref,
                    }
                    | SubtreeSummary::SplitBranch16 {
                        branch_path,
                        branch_ref,
                        ..
                    } => {
                        debug_assert!(branch_path.len() >= child_depth);
                        if branch_path.len() == child_depth {
                            branch.children[i] = *branch_ref;
                        } else {
                            let ext_nibbles = branch_path.slice(child_depth, branch_path.len());
                            let (start, end) = encode_extension_rlp_compact_into(
                                &ext_nibbles,
                                *branch_ref,
                                &mut slabs[pending_len],
                            );
                            let len = end - start;
                            if len < 32 {
                                let mut bytes = [0u8; 31];
                                bytes[..len].copy_from_slice(&slabs[pending_len][start..end]);
                                branch.children[i] = MptChildRef::Inline {
                                    len: len as u8,
                                    bytes,
                                };
                            } else {
                                pending_meta[pending_len] = (i, start, end);
                                pending_len += 1;
                            }
                        }
                    }
                }
            }

            if pending_len > 0 {
                let mut refs: [&[u8]; 16] = [&[]; 16];
                let mut hashes = [H256::ZERO; 16];
                for idx in 0..pending_len {
                    let (_, start, end) = pending_meta[idx];
                    refs[idx] = &slabs[idx][start..end];
                }
                keccak256_batch(&refs[..pending_len], &mut hashes[..pending_len]);
                for idx in 0..pending_len {
                    let (nib, _, _) = pending_meta[idx];
                    branch.children[nib] = MptChildRef::Hash(hashes[idx]);
                }
            }

            SubtreeSummary::BranchAt {
                branch_path: CompactPath::from_mpt_path(prefix),
                branch_ref: branch.compute_mpt_ref(),
            }
        }
    }
}

/// Milestone 56: Compute [`StorageBucketAuth`] strictly from sorted durable base
/// `(NibblePath, AccountState)` accounts sharing a `depth`-nibble prefix (`2..=64` accounts,
/// `depth < 64`).
///
/// Uses ONE SIMD `keccak256_batch` across all base account leaves and batched child
/// branches/extensions — reusing the exact 548 B `Copy` [`StorageBucketAuth`] layout!
pub fn compute_state_bucket_auth(
    depth: usize,
    entries: &[(NibblePath, AccountState)],
) -> StorageBucketAuth {
    let n = entries.len();
    assert!(
        (2..=64).contains(&n),
        "compute_state_bucket_auth requires 2..=64 sorted accounts, got {n}"
    );
    assert!(
        depth < 64,
        "compute_state_bucket_auth requires depth < 64, got {depth}"
    );
    #[cfg(debug_assertions)]
    {
        let pfx = entries[0].0.slice(0, depth);
        for i in 0..n {
            debug_assert_eq!(entries[i].0.len(), 64);
            debug_assert_eq!(entries[i].0.slice(0, depth), pfx);
            if i > 0 {
                debug_assert!(entries[i - 1].0 < entries[i].0);
            }
        }
    }

    let mut child_offsets = [0u8; 17];
    let mut non_empty_mask = 0u16;
    let mut cursor = 0usize;
    for (nib, slot) in child_offsets.iter_mut().enumerate().take(16) {
        *slot = cursor as u8;
        let start = cursor;
        while cursor < n && entries[cursor].0.get(depth) as usize == nib {
            cursor += 1;
        }
        if cursor > start {
            non_empty_mask |= 1u16 << nib;
        }
    }
    child_offsets[16] = n as u8;
    debug_assert_eq!(cursor, n);

    let mut leaf_refs = [MptChildRef::Empty; 64];
    precompute_account_leaf_refs_simd_stack(entries, &mut leaf_refs[..n]);
    let key_at = |i: usize| &entries[i].0;
    let branch = compute_branch_node_prehashed_inner(&key_at, &leaf_refs[..n], 0, n, depth, None);

    StorageBucketAuth {
        child_refs: branch.children,
        child_offsets,
        non_empty_mask,
    }
}

/// Milestone 56: Combine precomputed state [`StorageBucketAuth`] with ONLY the newly computed
/// [`SubtreeSummary`] values of dirty nibbles (`dirty_updates`), producing a [`SubtreeSummary`]
/// 100% bit-identical to `compute_summary_from_sorted_accounts(&all_merged)` across 0-account
/// collapse (`Empty`), 1-account/single-nibble collapse (`SingleLeaf` / deep `BranchAt`), and
/// multi-nibble branches — with ZERO RLP encoding or Keccak-256 hashing for all clean nibbles!
pub fn combine_state_auth_with_dirty_children(
    prefix: NibblePath,
    auth: &StorageBucketAuth,
    base_accounts: &[(CompactPath, AccountState)],
    dirty_updates: &[(usize, SubtreeSummary)],
) -> SubtreeSummary {
    debug_assert!(prefix.len() < 64);
    debug_assert_eq!(auth.child_offsets[16] as usize, base_accounts.len());
    debug_assert!(dirty_updates.len() <= 16);

    let mut live_mask = auth.non_empty_mask;
    let mut dirty_mask = 0u16;
    for (nib, summary) in dirty_updates {
        debug_assert!(*nib < 16);
        let bit = 1u16 << *nib;
        debug_assert_eq!(dirty_mask & bit, 0, "duplicate nibble in dirty_updates");
        dirty_mask |= bit;
        if matches!(summary, SubtreeSummary::Empty) {
            live_mask &= !bit;
        } else {
            live_mask |= bit;
        }
    }

    match live_mask.count_ones() {
        0 => SubtreeSummary::Empty,
        1 => {
            let only_nib = live_mask.trailing_zeros() as usize;
            if (dirty_mask & (1u16 << only_nib)) != 0 {
                for (nib, summary) in dirty_updates {
                    if *nib == only_nib {
                        return summary.compact_child();
                    }
                }
                unreachable!("dirty_mask bit set without matching dirty_updates entry");
            }
            let start = auth.child_offsets[only_nib] as usize;
            let end = auth.child_offsets[only_nib + 1] as usize;
            let cnt = end - start;
            debug_assert!(cnt > 0 && cnt <= 64);
            let mut stack = [(NibblePath::empty(), AccountState::default()); 64];
            for (dst, &(cpath, acct)) in stack[..cnt].iter_mut().zip(&base_accounts[start..end]) {
                *dst = (cpath.to_nibble_path(), acct);
            }
            compute_summary_from_sorted_accounts(&stack[..cnt])
        }
        _ => {
            let mut branch = InlineBranchNode {
                children: auth.child_refs,
            };
            let child_depth = prefix.len() + 1;
            // Max account leaf RLP <= 152 B, max extension RLP <= 72 B -> 160 B slab fits both.
            let mut slabs = [[0u8; 160]; 16];
            let mut pending_meta: [(usize, usize, usize); 16] = [(0, 0, 0); 16];
            let mut pending_len = 0usize;

            for (nib, ch) in dirty_updates {
                let i = *nib;
                match ch {
                    SubtreeSummary::Empty => {
                        branch.children[i] = MptChildRef::Empty;
                    }
                    SubtreeSummary::SingleLeaf { key, value_rlp } => {
                        if value_rlp.len() <= 112 {
                            let rem = key.slice(child_depth, 64);
                            let (start, end) = encode_leaf_rlp_compact_into(
                                &rem,
                                value_rlp,
                                &mut slabs[pending_len],
                            );
                            let len = end - start;
                            if len < 32 {
                                let mut bytes = [0u8; 31];
                                bytes[..len].copy_from_slice(&slabs[pending_len][start..end]);
                                branch.children[i] = MptChildRef::Inline {
                                    len: len as u8,
                                    bytes,
                                };
                            } else {
                                pending_meta[pending_len] = (i, start, end);
                                pending_len += 1;
                            }
                        } else {
                            branch.children[i] =
                                encode_leaf_compact_mpt_ref(&key.slice(child_depth, 64), value_rlp);
                        }
                    }
                    SubtreeSummary::HashedSingleLeaf {
                        leaf_hash,
                        child_depth: d,
                        ..
                    } => {
                        debug_assert_eq!(*d as usize, child_depth);
                        branch.children[i] = MptChildRef::Hash(*leaf_hash);
                    }
                    SubtreeSummary::BranchAt {
                        branch_path,
                        branch_ref,
                    }
                    | SubtreeSummary::SplitBranchAt {
                        branch_path,
                        branch_ref,
                    }
                    | SubtreeSummary::CoLocatedSplitBranchAt {
                        branch_path,
                        branch_ref,
                    }
                    | SubtreeSummary::SplitBranch16 {
                        branch_path,
                        branch_ref,
                        ..
                    } => {
                        debug_assert!(branch_path.len() >= child_depth);
                        if branch_path.len() == child_depth {
                            branch.children[i] = *branch_ref;
                        } else {
                            let ext_nibbles = branch_path.slice(child_depth, branch_path.len());
                            let ext_dst: &mut [u8; 96] =
                                (&mut slabs[pending_len][..96]).try_into().unwrap();
                            let (start, end) = encode_extension_rlp_compact_into(
                                &ext_nibbles,
                                *branch_ref,
                                ext_dst,
                            );
                            let len = end - start;
                            if len < 32 {
                                let mut bytes = [0u8; 31];
                                bytes[..len].copy_from_slice(&slabs[pending_len][start..end]);
                                branch.children[i] = MptChildRef::Inline {
                                    len: len as u8,
                                    bytes,
                                };
                            } else {
                                pending_meta[pending_len] = (i, start, end);
                                pending_len += 1;
                            }
                        }
                    }
                }
            }

            if pending_len > 0 {
                let mut refs: [&[u8]; 16] = [&[]; 16];
                let mut hashes = [H256::ZERO; 16];
                for idx in 0..pending_len {
                    let (_, start, end) = pending_meta[idx];
                    refs[idx] = &slabs[idx][start..end];
                }
                keccak256_batch(&refs[..pending_len], &mut hashes[..pending_len]);
                for idx in 0..pending_len {
                    let (nib, _, _) = pending_meta[idx];
                    branch.children[nib] = MptChildRef::Hash(hashes[idx]);
                }
            }

            SubtreeSummary::BranchAt {
                branch_path: CompactPath::from_mpt_path(prefix),
                branch_ref: branch.compute_mpt_ref(),
            }
        }
    }
}

/// Compute the exact Ethereum MPT root hash directly from a sorted slice of `(key, rlp)` entries.
pub fn compute_root_from_sorted_flat(entries: &[(NibblePath, Vec<u8>)]) -> H256 {
    compute_summary_from_sorted_flat(entries).to_root_hash()
}

/// Compute the exact Ethereum state root directly from sorted `(AccountHash_nibbles, AccountState)`.
pub fn compute_root_from_sorted_accounts(entries: &[(NibblePath, AccountState)]) -> H256 {
    compute_summary_from_sorted_accounts(entries).to_root_hash()
}

/// Compute the exact Ethereum storage root directly from sorted `(SlotHash_nibbles, U256)`.
pub fn compute_root_from_sorted_slots(entries: &[(NibblePath, U256)]) -> H256 {
    compute_summary_from_sorted_slots(entries).to_root_hash()
}

/// Zero-clone borrowed variant of [`combine_children`] for fast upper-tree bubbling.
fn combine_child_refs(prefix: NibblePath, children: &[&SubtreeSummary; 16]) -> SubtreeSummary {
    let mut non_empty_count = 0usize;
    let mut only_idx = 0usize;
    for (i, ch) in children.iter().enumerate() {
        if !matches!(ch, SubtreeSummary::Empty) {
            non_empty_count += 1;
            only_idx = i;
        }
    }
    match non_empty_count {
        0 => SubtreeSummary::Empty,
        1 => children[only_idx].compact_child(),
        _ => {
            let child_depth = prefix.len() + 1;
            let branch = resolve_16_children_simd(children, child_depth);
            SubtreeSummary::BranchAt {
                branch_path: CompactPath::from_mpt_path(prefix),
                branch_ref: branch.compute_mpt_ref(),
            }
        }
    }
}

/// Combine a full flat slice of `16^depth` bucket summaries (`depth >= 1`) bottom-up into the
/// canonical 32-byte Ethereum MPT root hash (SIMD-batched across all sibling branches at each level!).
pub fn combine_bucket_summaries_to_root(depth: usize, buckets: &[SubtreeSummary]) -> H256 {
    if depth == 0 {
        return buckets
            .first()
            .map_or(EMPTY_TRIE_HASH, SubtreeSummary::to_root_hash);
    }
    debug_assert_eq!(buckets.len(), 1usize << (depth * 4));
    let mut cur: Vec<SubtreeSummary> = buckets.to_vec();
    for d in (0..depth).rev() {
        let parent_count = 1usize << (d * 4);
        let groups: Vec<(NibblePath, [&SubtreeSummary; 16])> = (0..parent_count)
            .map(|p_idx| {
                let prefix = prefix_from_bucket_index(p_idx, d);
                let base = p_idx * 16;
                let children: [&SubtreeSummary; 16] = std::array::from_fn(|c| &cur[base + c]);
                (prefix, children)
            })
            .collect();
        let mut next = Vec::with_capacity(parent_count);
        combine_child_refs_batch(&groups, &mut next);
        cur = next;
    }
    cur[0].to_root_hash()
}

/// Convert a bucket index `0..(16^depth)` into its exact `depth`-nibble [`NibblePath`].
#[inline]
pub fn prefix_from_bucket_index(idx: usize, depth: usize) -> NibblePath {
    let mut nibs = [0u8; 8];
    for (i, slot) in nibs.iter_mut().enumerate().take(depth) {
        let shift = (depth - 1 - i) * 4;
        *slot = ((idx >> shift) & 0x0f) as u8;
    }
    NibblePath::from_nibbles(&nibs[..depth]).expect("valid bucket prefix")
}

/// Extract the bucket index `0..(16^depth)` from the first `depth` nibbles of `path`.
#[inline]
pub fn bucket_index_from_path(path: &NibblePath, depth: usize) -> usize {
    let mut idx = 0usize;
    for i in 0..depth {
        idx = (idx << 4) | (path.get(i) as usize);
    }
    idx
}

// =====================================================================
// Stack-only Yellow Paper Appendix C Hex-Prefix & RLP Node Encoders
// =====================================================================

/// Encode `path` using Ethereum Yellow Paper Appendix C Hex-Prefix (HP) compact encoding
/// into a 33-byte stack buffer (zero heap allocations).
#[inline]
fn encode_hp_compact_stack<'a>(
    path: &CompactPath,
    is_leaf: bool,
    buf: &'a mut [u8; 33],
) -> &'a [u8] {
    let n = path.len();
    let flag: u8 = if is_leaf { 2 } else { 0 };
    if (n & 1) == 1 {
        buf[0] = ((flag | 1) << 4) | path.get(0);
        let pairs = n / 2;
        for i in 0..pairs {
            buf[1 + i] = (path.get(1 + i * 2) << 4) | path.get(2 + i * 2);
        }
        &buf[..1 + pairs]
    } else {
        buf[0] = flag << 4;
        let pairs = n / 2;
        for i in 0..pairs {
            buf[1 + i] = (path.get(i * 2) << 4) | path.get(i * 2 + 1);
        }
        &buf[..1 + pairs]
    }
}

#[inline]
fn encode_leaf_rlp_compact_into(
    remaining_path: &CompactPath,
    value_rlp: &[u8],
    dst: &mut [u8],
) -> (usize, usize) {
    let mut hp_buf = [0u8; 33];
    let hp = encode_hp_compact_stack(remaining_path, true, &mut hp_buf);
    let mut pos = 3usize;
    pos = write_rlp_bytes(hp, dst, pos);
    pos = write_rlp_bytes(value_rlp, dst, pos);
    let start = write_rlp_list_header_prefix(dst, 3, pos - 3);
    (start, pos)
}

#[inline]
fn encode_extension_rlp_compact_into(
    shared_path: &CompactPath,
    child: MptChildRef,
    dst: &mut [u8; 96],
) -> (usize, usize) {
    let mut hp_buf = [0u8; 33];
    let hp = encode_hp_compact_stack(shared_path, false, &mut hp_buf);
    let mut pos = 3usize;
    pos = write_rlp_bytes(hp, dst, pos);
    pos = child.write_rlp_item(dst, pos);
    let start = write_rlp_list_header_prefix(dst, 3, pos - 3);
    (start, pos)
}

#[inline]
fn encode_leaf_compact_mpt_ref(remaining_path: &CompactPath, value_rlp: &[u8]) -> MptChildRef {
    let mut hp_buf = [0u8; 33];
    let hp = encode_hp_compact_stack(remaining_path, true, &mut hp_buf);
    if value_rlp.len() <= 200 {
        let mut buf = [0u8; 256];
        let mut pos = 3usize;
        pos = write_rlp_bytes(hp, &mut buf, pos);
        pos = write_rlp_bytes(value_rlp, &mut buf, pos);
        let start = write_rlp_list_header_prefix(&mut buf, 3, pos - 3);
        MptChildRef::from_node_rlp(&buf[start..pos])
    } else {
        let mut buf = vec![0u8; value_rlp.len() + 64];
        let mut pos = 3usize;
        pos = write_rlp_bytes(hp, &mut buf, pos);
        pos = write_rlp_bytes(value_rlp, &mut buf, pos);
        let start = write_rlp_list_header_prefix(&mut buf, 3, pos - 3);
        MptChildRef::from_node_rlp(&buf[start..pos])
    }
}

#[inline]
fn encode_extension_compact_mpt_ref(shared_path: &CompactPath, child: MptChildRef) -> MptChildRef {
    let mut buf = [0u8; 96];
    let (start, end) = encode_extension_rlp_compact_into(shared_path, child, &mut buf);
    MptChildRef::from_node_rlp(&buf[start..end])
}

fn encode_hp_stack<'a>(path: &NibblePath, is_leaf: bool, buf: &'a mut [u8; 33]) -> &'a [u8] {
    let n = path.len();
    let flag: u8 = if is_leaf { 2 } else { 0 };
    if (n & 1) == 1 {
        buf[0] = ((flag | 1) << 4) | path.get(0);
        let pairs = n / 2;
        for i in 0..pairs {
            buf[1 + i] = (path.get(1 + i * 2) << 4) | path.get(2 + i * 2);
        }
        &buf[..1 + pairs]
    } else {
        buf[0] = flag << 4;
        let pairs = n / 2;
        for i in 0..pairs {
            buf[1 + i] = (path.get(i * 2) << 4) | path.get(i * 2 + 1);
        }
        &buf[..1 + pairs]
    }
}

/// Write an RLP byte-string item into `dst` starting at `pos`, returning the new cursor.
#[inline]
fn write_rlp_bytes(data: &[u8], dst: &mut [u8], pos: usize) -> usize {
    let n = data.len();
    if n == 1 && data[0] < 0x80 {
        dst[pos] = data[0];
        pos + 1
    } else if n <= 55 {
        dst[pos] = 0x80 + n as u8;
        dst[pos + 1..pos + 1 + n].copy_from_slice(data);
        pos + 1 + n
    } else if n <= 255 {
        dst[pos] = 0xb8;
        dst[pos + 1] = n as u8;
        dst[pos + 2..pos + 2 + n].copy_from_slice(data);
        pos + 2 + n
    } else {
        dst[pos] = 0xb9;
        dst[pos + 1] = (n >> 8) as u8;
        dst[pos + 2] = (n & 0xff) as u8;
        dst[pos + 3..pos + 3 + n].copy_from_slice(data);
        pos + 3 + n
    }
}

/// Write an RLP list header immediately BEFORE `payload_start` (`>= 3`), returning the slice start.
#[inline]
fn write_rlp_list_header_prefix(buf: &mut [u8], payload_start: usize, payload_len: usize) -> usize {
    if payload_len <= 55 {
        let start = payload_start - 1;
        buf[start] = 0xc0 + payload_len as u8;
        start
    } else if payload_len <= 255 {
        let start = payload_start - 2;
        buf[start] = 0xf8;
        buf[start + 1] = payload_len as u8;
        start
    } else {
        let start = payload_start - 3;
        buf[start] = 0xf9;
        buf[start + 1] = (payload_len >> 8) as u8;
        buf[start + 2] = (payload_len & 0xff) as u8;
        start
    }
}

/// Encode a canonical Ethereum MPT Leaf node `[hp(remaining_path, true), value_rlp]` on the stack.
#[inline]
pub fn encode_leaf_mpt_ref(remaining_path: &NibblePath, value_rlp: &[u8]) -> MptChildRef {
    let mut hp_buf = [0u8; 33];
    let hp = encode_hp_stack(remaining_path, true, &mut hp_buf);
    // Max size: 3 (list hdr) + 34 (hp) + 3 (val hdr) + 112 (max account RLP) = 152 bytes.
    if value_rlp.len() <= 200 {
        let mut buf = [0u8; 256];
        let mut pos = 3usize;
        pos = write_rlp_bytes(hp, &mut buf, pos);
        pos = write_rlp_bytes(value_rlp, &mut buf, pos);
        let start = write_rlp_list_header_prefix(&mut buf, 3, pos - 3);
        MptChildRef::from_node_rlp(&buf[start..pos])
    } else {
        let mut buf = vec![0u8; 64 + value_rlp.len()];
        let mut pos = 3usize;
        pos = write_rlp_bytes(hp, &mut buf, pos);
        pos = write_rlp_bytes(value_rlp, &mut buf, pos);
        let start = write_rlp_list_header_prefix(&mut buf, 3, pos - 3);
        MptChildRef::from_node_rlp(&buf[start..pos])
    }
}

/// Encode a canonical Ethereum MPT Extension node `[hp(shared_path, false), child]` on the stack.
#[inline]
pub fn encode_extension_mpt_ref(shared_path: &NibblePath, child: MptChildRef) -> MptChildRef {
    let mut hp_buf = [0u8; 33];
    let hp = encode_hp_stack(shared_path, false, &mut hp_buf);
    // Max size: 3 (list hdr) + 34 (hp) + 33 (hash child) = 70 bytes.
    let mut buf = [0u8; 96];
    let mut pos = 3usize;
    pos = write_rlp_bytes(hp, &mut buf, pos);
    pos = child.write_rlp_item(&mut buf, pos);
    let start = write_rlp_list_header_prefix(&mut buf, 3, pos - 3);
    MptChildRef::from_node_rlp(&buf[start..pos])
}

/// Encode canonical MPT Branch RLP bytes `[c0..c15, 0x80]` into a `Vec<u8>` (for proof nodes).
pub fn encode_branch_rlp_vec(children: &[MptChildRef; 16]) -> Vec<u8> {
    let mut buf = [0u8; 544];
    let mut pos = 3usize;
    for &child in children {
        pos = child.write_rlp_item(&mut buf, pos);
    }
    buf[pos] = 0x80;
    pos += 1;
    let start = write_rlp_list_header_prefix(&mut buf, 3, pos - 3);
    buf[start..pos].to_vec()
}

/// Encode canonical MPT Leaf RLP bytes `[hp(remaining, true), value_rlp]` into a `Vec<u8>`.
pub fn encode_leaf_rlp_vec(remaining_path: &NibblePath, value_rlp: &[u8]) -> Vec<u8> {
    let mut hp_buf = [0u8; 33];
    let hp = encode_hp_stack(remaining_path, true, &mut hp_buf);
    let mut buf = vec![0u8; 64 + value_rlp.len()];
    let mut pos = 3usize;
    pos = write_rlp_bytes(hp, &mut buf, pos);
    pos = write_rlp_bytes(value_rlp, &mut buf, pos);
    let start = write_rlp_list_header_prefix(&mut buf, 3, pos - 3);
    buf[start..pos].to_vec()
}

/// Encode canonical MPT Extension RLP bytes `[hp(shared, false), child]` into a `Vec<u8>`.
pub fn encode_extension_rlp_vec(shared_path: &NibblePath, child: MptChildRef) -> Vec<u8> {
    let mut hp_buf = [0u8; 33];
    let hp = encode_hp_stack(shared_path, false, &mut hp_buf);
    let mut buf = [0u8; 96];
    let mut pos = 3usize;
    pos = write_rlp_bytes(hp, &mut buf, pos);
    pos = child.write_rlp_item(&mut buf, pos);
    let start = write_rlp_list_header_prefix(&mut buf, 3, pos - 3);
    buf[start..pos].to_vec()
}

// =====================================================================
// In-RAM Cached Upper State-Anchor Tree (`D = 3`, ~200 KiB, Dirty-Only Bubbling)
// =====================================================================

/// Telemetry snapshot for [`V2DeepAnchorCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct V2DeepAnchorStats {
    pub d4_hits: u64,
    pub d4_misses: u64,
    pub d4_entries: usize,
    pub d4_capacity: usize,
    pub d5_hits: u64,
    pub d5_misses: u64,
    pub d5_entries: usize,
    pub d5_capacity: usize,
    pub storage_hits: u64,
    pub storage_misses: u64,
    pub storage_entries: usize,
    pub storage_capacity: usize,
    /// Milestone 18 #3 / 24: Hits served from the scan-immune pinned hot mega-contract tier!
    pub pinned_contract_hits: u64,
    /// Number of currently pinned hot mega-contracts.
    pub pinned_contracts: usize,
    /// Configured cap on deep (`D = 0..=3`) pinned hot contracts (up to 64 on `>= 1.5 GiB`).
    pub max_deep_pinned_contracts: usize,
    /// Number of `D = 0..=3` `Tag 5` anchors resident in the scan-immune pinned tier.
    pub pinned_entries: usize,
    /// Configured hard entry cap on the pinned tier (`<= 65,536` on multi-GiB caches; overflow
    /// routes cleanly to SIEVE preserving single-tier ownership).
    pub max_pinned_entries: usize,
}

const SIEVE_NONE: u32 = u32::MAX;

#[derive(Debug)]
struct SieveAnchorEntry<K, V> {
    key: K,
    val: V,
    prev: u32,
    next: u32,
    occupied: bool,
}

/// NSDI '24 **SIEVE** anchor cache shard: single `AtomicBool` visited bit (zero dirty cache-line
/// writes on repeated hot hits!), intrusive slab FIFO queue, and tail-to-head sifting eviction.
#[derive(Debug)]
struct SieveAnchorShard<K, V> {
    cap: usize,
    entries: Vec<SieveAnchorEntry<K, V>>,
    visited: Vec<AtomicBool>,
    index: HashMap<K, usize, FastBuildHasher>,
    free_slots: Vec<usize>,
    head: u32,
    tail: u32,
    hand: u32,
}

impl<K: Copy + Eq + Hash, V: Clone> SieveAnchorShard<K, V> {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            entries: Vec::new(),
            visited: Vec::new(),
            index: HashMap::with_hasher(FastBuildHasher),
            free_slots: Vec::new(),
            head: SIEVE_NONE,
            tail: SIEVE_NONE,
            hand: SIEVE_NONE,
        }
    }

    #[inline]
    fn get(&self, key: &K) -> Option<V> {
        let &slot = self.index.get(key)?;
        if !self.visited[slot].load(Ordering::Relaxed) {
            self.visited[slot].store(true, Ordering::Relaxed);
        }
        Some(self.entries[slot].val.clone())
    }

    #[inline]
    fn contains(&self, key: &K) -> bool {
        self.index.contains_key(key)
    }

    #[inline]
    fn push_head(&mut self, slot: usize) {
        let s = slot as u32;
        let old_head = self.head;
        self.entries[slot].prev = SIEVE_NONE;
        self.entries[slot].next = old_head;
        if old_head != SIEVE_NONE {
            self.entries[old_head as usize].prev = s;
        } else {
            self.tail = s;
        }
        self.head = s;
    }

    #[inline]
    fn unlink(&mut self, slot: usize) {
        let s = slot as u32;
        let prev = self.entries[slot].prev;
        let next = self.entries[slot].next;
        if self.hand == s {
            self.hand = prev;
        }
        if prev != SIEVE_NONE {
            self.entries[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != SIEVE_NONE {
            self.entries[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        self.entries[slot].prev = SIEVE_NONE;
        self.entries[slot].next = SIEVE_NONE;
        self.entries[slot].occupied = false;
    }

    fn insert(&mut self, key: K, val: V) {
        if self.cap == 0 {
            return;
        }
        if let Some(&slot) = self.index.get(&key) {
            self.entries[slot].val = val;
            if !self.visited[slot].load(Ordering::Relaxed) {
                self.visited[slot].store(true, Ordering::Relaxed);
            }
            return;
        }
        let slot = if let Some(s) = self.free_slots.pop() {
            self.entries[s] = SieveAnchorEntry {
                key,
                val,
                prev: SIEVE_NONE,
                next: SIEVE_NONE,
                occupied: true,
            };
            self.visited[s].store(false, Ordering::Relaxed);
            s
        } else if self.entries.len() < self.cap {
            let s = self.entries.len();
            self.entries.push(SieveAnchorEntry {
                key,
                val,
                prev: SIEVE_NONE,
                next: SIEVE_NONE,
                occupied: true,
            });
            self.visited.push(AtomicBool::new(false));
            s
        } else {
            let mut o = if self.hand != SIEVE_NONE {
                self.hand
            } else {
                self.tail
            };
            while self.visited[o as usize].load(Ordering::Relaxed) {
                self.visited[o as usize].store(false, Ordering::Relaxed);
                let p = self.entries[o as usize].prev;
                o = if p != SIEVE_NONE { p } else { self.tail };
            }
            let victim = o as usize;
            self.hand = self.entries[victim].prev;
            let old_key = self.entries[victim].key;
            self.index.remove(&old_key);
            self.unlink(victim);

            self.entries[victim] = SieveAnchorEntry {
                key,
                val,
                prev: SIEVE_NONE,
                next: SIEVE_NONE,
                occupied: true,
            };
            self.visited[victim].store(false, Ordering::Relaxed);
            victim
        };
        self.push_head(slot);
        self.index.insert(key, slot);
    }

    fn remove(&mut self, key: &K) {
        if let Some(slot) = self.index.remove(key) {
            self.unlink(slot);
            self.visited[slot].store(false, Ordering::Relaxed);
            self.free_slots.push(slot);
        }
    }

    fn remove_matching<F: Fn(&K) -> bool>(&mut self, pred: F) {
        let doomed: Vec<(K, usize)> = self
            .index
            .iter()
            .filter_map(|(&k, &slot)| pred(&k).then_some((k, slot)))
            .collect();
        for (k, slot) in doomed {
            self.index.remove(&k);
            self.unlink(slot);
            self.visited[slot].store(false, Ordering::Relaxed);
            self.free_slots.push(slot);
        }
    }
}

const D4_DIRECT_SHARDS: usize = 64;
const D4_SLOTS_PER_SHARD: usize = 1024;
const DEEP_CLOCK_SHARDS: usize = 16;

#[derive(Debug)]
struct D4DirectShard {
    /// Lazily allocated 1,024-slot direct-indexed array storing ONLY live `D = 4` anchors
    /// (`None` = uncached/absent; NEVER stores `None` tombstones!). Zero RAM until touched!
    slots: Vec<Option<SubtreeSummary>>,
    populated: usize,
}

impl D4DirectShard {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            populated: 0,
        }
    }

    #[inline]
    fn get(&self, local: usize) -> Option<SubtreeSummary> {
        self.slots.get(local).and_then(Clone::clone)
    }

    #[inline]
    fn contains(&self, local: usize) -> bool {
        self.slots.get(local).is_some_and(Option::is_some)
    }

    fn insert(&mut self, local: usize, val: SubtreeSummary) {
        if self.slots.is_empty() {
            self.slots = vec![None; D4_SLOTS_PER_SHARD];
        }
        if self.slots[local].is_none() {
            self.populated += 1;
        }
        self.slots[local] = Some(val);
    }

    fn remove(&mut self, local: usize) {
        if let Some(slot) = self.slots.get_mut(local)
            && slot.take().is_some()
        {
            self.populated = self.populated.saturating_sub(1);
        }
    }
}

#[derive(Debug)]
enum D4AnchorStore {
    /// Full 65,536-bucket direct-indexed lazy store (zero hashing, 1 array load!) for mainnet
    /// caches (`cache_bytes >= 256 MiB`).
    Direct(Vec<RwLock<D4DirectShard>>),
    /// Bounded 16-shard Clock cache for smaller RAM budgets (`< 256 MiB`).
    Bounded {
        shards: Vec<RwLock<SieveAnchorShard<u16, SubtreeSummary>>>,
        capacity: usize,
    },
}

/// Milestone 9/10: Lazy-populated, tombstone-free, checkpoint-coherent in-RAM cache for durable
/// `D = 4` `Tag 4` state anchors (`65,536` buckets), hot `D = 5` `Tag 4` state anchors (up to
/// `65,536`), and hot `D = 0..5` `Tag 5` mega-contract storage anchors (up to `65,536`).
///
/// Each instance belongs strictly to ONE immutable CoW `DiskVersion` (`physical_root`):
/// - Reorgs / rollbacks only touch overlays, so durable cached entries remain 100% valid.
/// - NEVER stores `None` tombstones (prevents nonexistent-key eviction thrashing!).
/// - Storage entries store `(disk_gen, SubtreeSummary)`, making them immune to `SELFDESTRUCT` /
///   recreate stale reads, and checkpoint flips purge wiped owners & remove deleted anchors.
/// - On checkpoint flip (`old_root -> new_root`), `clone_with_checkpoint_updates` creates a
///   fresh independent instance with all newly committed durable anchors written through in RAM.
pub type StorageAnchorKey = (AccountHash, CompactAnchorPrefix);
pub type StorageAnchorVal = Option<(u64, SubtreeSummary)>;
pub type StorageAnchorUpdate = (StorageAnchorKey, StorageAnchorVal);
type D5ShardVec = Vec<RwLock<SieveAnchorShard<u32, SubtreeSummary>>>;
type StorageShardVec = Vec<RwLock<SieveAnchorShard<StorageAnchorKey, (u64, SubtreeSummary)>>>;
type PinnedAnchorMap = HashMap<StorageAnchorKey, (u64, SubtreeSummary), FastBuildHasher>;

const HOT_PINNED_SHARDS: usize = 64;
const HOT_PINNED_MAX_DEPTH: usize = 2;
/// Milestone 19 #2: Top-32 hottest mega-contracts pin `Tag 5` anchors through `D = 3` (covering
/// `v4_st_k` `D = 2..3` hot anchors directly in RAM with zero NVMe I/O!).
const HOT_PINNED_DEEP_DEPTH: usize = 3;
const HOT_PINNED_PROMOTE_TOUCHES: u32 = 4;
const HOT_PINNED_DEEP_PROMOTE_TOUCHES: u32 = 8;
const HOT_TOUCH_TRACKER_CAP: usize = 4_096;

/// Result of recording a `Tag 5` touch on [`HotContractPinTable`].
struct PinTouchOutcome {
    /// Allowed pinned depth for `acct` after this touch (`None` => not pinned).
    allowed_depth: Option<usize>,
    /// Contract evicted completely from `pinned` (drop all its `pinned_shards` entries).
    evicted_pinned: Option<AccountHash>,
    /// Contract demoted from `deep_pinned` (`D = 3`) back to `D = 0..=2` (drop `depth > 2`).
    demoted_deep: Option<AccountHash>,
}

/// Milestone 18 #3 + Milestone 19 #1/#2: Dynamic scan-immune heavy-hitter table tracking up to
/// `max_pinned` (`256` on mainnet `>= 256 MiB` caches) hottest mega-contracts (`D = 0..=2`), plus
/// the top `max_deep_pinned` (`32` on mainnet) mega-contracts extended to `D = 0..=3`!
#[derive(Clone, Debug)]
struct HotContractPinTable {
    max_pinned: usize,
    max_deep_pinned: usize,
    pinned: HashSet<AccountHash, FastBuildHasher>,
    deep_pinned: HashSet<AccountHash, FastBuildHasher>,
    touches: HashMap<AccountHash, u32, FastBuildHasher>,
    /// Milestone 35: Monotonic lower-bound cache of minimum touch counts in `pinned` and
    /// `deep_pinned`, turning hot-path `record_touch` eviction checks from O(512)/O(64)
    /// HashMap scans into a single O(1) integer comparison!
    min_pinned_touches: u32,
    min_deep_pinned_touches: u32,
    /// Set whenever a contract is evicted from `pinned` or demoted from `deep_pinned` so the
    /// next checkpoint's `epoch_gate.write()` barrier runs a single exact `pinned_shards` prune
    /// pass (eliminating any late-inserter race) while steady checkpoints with zero evictions
    /// skip the O(all pinned) scan completely!
    needs_prune: bool,
}

impl HotContractPinTable {
    fn new(max_pinned: usize, max_deep_pinned: usize) -> Self {
        Self {
            max_pinned,
            max_deep_pinned: max_deep_pinned.min(max_pinned),
            pinned: HashSet::with_hasher(FastBuildHasher),
            deep_pinned: HashSet::with_hasher(FastBuildHasher),
            touches: HashMap::with_hasher(FastBuildHasher),
            min_pinned_touches: 0,
            min_deep_pinned_touches: 0,
            needs_prune: false,
        }
    }

    /// Maximum `Tag 5` prefix depth currently pinned for `acct` (`None`, `Some(2)`, or `Some(3)`).
    #[inline]
    fn max_pinned_depth(&self, acct: &AccountHash) -> Option<usize> {
        if self.deep_pinned.contains(acct) {
            Some(HOT_PINNED_DEEP_DEPTH)
        } else if self.pinned.contains(acct) {
            Some(HOT_PINNED_MAX_DEPTH)
        } else {
            None
        }
    }

    /// Sync relaxed full-tier flags after mutating `pinned` / `deep_pinned` under the write lock
    /// so `get_storage()` can skip `epoch_gate.read()` + `pinned_table.write()` lock contention
    /// across 16 parallel workers in ~0.5 ns (Shared MESI cache line) once tiers are populated.
    #[inline]
    fn sync_tier_full_flags(&self, pinned_full: &AtomicBool, deep_full: &AtomicBool) {
        pinned_full.store(self.pinned.len() >= self.max_pinned, Ordering::Relaxed);
        deep_full.store(
            self.deep_pinned.len() >= self.max_deep_pinned,
            Ordering::Relaxed,
        );
    }

    /// Record a `Tag 5` (`D = 0..=3`) touch for `acct`, updating both `pinned` (`D = 0..=2`) and
    /// `deep_pinned` (`D = 0..=3`) tiers with hysteresis against boundary thrashing.
    fn record_touch(&mut self, acct: AccountHash) -> PinTouchOutcome {
        if self.max_pinned == 0 {
            return PinTouchOutcome {
                allowed_depth: None,
                evicted_pinned: None,
                demoted_deep: None,
            };
        }
        let count = {
            if !self.touches.contains_key(&acct) && self.touches.len() >= HOT_TOUCH_TRACKER_CAP {
                self.touches.retain(|k, v| {
                    *v >>= 1;
                    *v > 0 || self.pinned.contains(k)
                });
                self.min_pinned_touches >>= 1;
                self.min_deep_pinned_touches >>= 1;
            }
            let e = self.touches.entry(acct).or_insert(0);
            *e = e.saturating_add(1);
            *e
        };

        let mut evicted_pinned = None;
        let mut demoted_deep = None;

        // Tier 1: Promote into `pinned` (`D = 0..=2`, up to `max_pinned = 256..512`).
        if !self.pinned.contains(&acct) && count >= HOT_PINNED_PROMOTE_TOUCHES {
            if self.pinned.len() < self.max_pinned {
                self.pinned.insert(acct);
                self.min_pinned_touches = if self.pinned.len() == 1 {
                    count
                } else {
                    self.min_pinned_touches.min(count)
                };
            } else if count
                >= self
                    .min_pinned_touches
                    .saturating_mul(2)
                    .max(HOT_PINNED_PROMOTE_TOUCHES)
            {
                let mut coldest: Option<(AccountHash, u32)> = None;
                for &p in &self.pinned {
                    let pt = self.touches.get(&p).copied().unwrap_or(0);
                    if coldest.is_none_or(|(_, ct)| pt < ct) {
                        coldest = Some((p, pt));
                    }
                }
                if let Some((victim, victim_touches)) = coldest {
                    if count
                        >= victim_touches
                            .saturating_mul(2)
                            .max(HOT_PINNED_PROMOTE_TOUCHES)
                    {
                        self.pinned.remove(&victim);
                        if self.deep_pinned.remove(&victim) {
                            self.min_deep_pinned_touches = 0;
                        }
                        self.pinned.insert(acct);
                        self.min_pinned_touches = 0;
                        evicted_pinned = Some(victim);
                    } else {
                        self.min_pinned_touches = victim_touches;
                    }
                }
            }
        }

        // Tier 2 (Milestone 19 #2): Promote top-32..64 hottest contracts into `deep_pinned` (`D = 0..=3`).
        if self.max_deep_pinned > 0
            && self.pinned.contains(&acct)
            && !self.deep_pinned.contains(&acct)
            && count >= HOT_PINNED_DEEP_PROMOTE_TOUCHES
        {
            if self.deep_pinned.len() < self.max_deep_pinned {
                self.deep_pinned.insert(acct);
                self.min_deep_pinned_touches = if self.deep_pinned.len() == 1 {
                    count
                } else {
                    self.min_deep_pinned_touches.min(count)
                };
            } else if count
                >= self
                    .min_deep_pinned_touches
                    .saturating_mul(2)
                    .max(HOT_PINNED_DEEP_PROMOTE_TOUCHES)
            {
                let mut coldest: Option<(AccountHash, u32)> = None;
                for &p in &self.deep_pinned {
                    let pt = self.touches.get(&p).copied().unwrap_or(0);
                    if coldest.is_none_or(|(_, ct)| pt < ct) {
                        coldest = Some((p, pt));
                    }
                }
                if let Some((victim, victim_touches)) = coldest {
                    if count
                        >= victim_touches
                            .saturating_mul(2)
                            .max(HOT_PINNED_DEEP_PROMOTE_TOUCHES)
                    {
                        self.deep_pinned.remove(&victim);
                        self.deep_pinned.insert(acct);
                        self.min_deep_pinned_touches = 0;
                        demoted_deep = Some(victim);
                    } else {
                        self.min_deep_pinned_touches = victim_touches;
                    }
                }
            }
        }

        if evicted_pinned.is_some() || demoted_deep.is_some() {
            self.needs_prune = true;
        }

        PinTouchOutcome {
            allowed_depth: self.max_pinned_depth(&acct),
            evicted_pinned,
            demoted_deep,
        }
    }
}

/// Milestone 19 #4: Shared epoch-versioned seqlock storage for [`V2DeepAnchorCache`], eliminating
/// the `O(131k)` deep clone on every checkpoint flip while preserving 100% MVCC snapshot isolation!
///
/// ## Concurrency & MVCC Invariant
/// - `epoch_seq` is **even** (`2 * epoch`) while quiescent and **odd** (`2 * epoch + 1`) while
///   `advance_with_checkpoint_updates` applies `O(dirty_updates)` deltas in place.
/// - Readers (`get_*` / `contains_*`) are 100% lock-free against `epoch_gate`: they check
///   `epoch_seq == 2 * self.epoch` with `Acquire` BOTH before and after reading a shard. Any
///   reader pinned to an older `DiskVersion` (`self.epoch < active_epoch`) or racing with a
///   checkpoint flip observes a sequence mismatch and safely returns `None` (falling back to its
///   immutable CoW `DiskVersion` pages in `S3FifoPageCache`).
/// - Lazy inserters (`insert_*` / promotion) hold `epoch_gate.read()` and verify
///   `epoch_seq == 2 * self.epoch` inside the gate. Checkpoints set `epoch_seq = 2 * E + 1`
///   (`Release`), acquire `epoch_gate.write()` to drain all in-flight `E` inserters, apply ONLY
///   the dirty checkpoint deltas in place, and store `epoch_seq = 2 * (E + 1)` (`Release`).
///
/// Milestone 20b: Compact dirty-key set recorded during the most recent `E -> E + 1` in-place
/// checkpoint advance (`~0.2–0.5%` of cached anchors), allowing an in-flight `epoch == E` session
/// handle to keep serving **`~99.5%+` hits** directly from live shards across a mid-block async
/// checkpoint flip while returning `None` for the `~0.5%` of keys mutated or wiped by that
/// checkpoint (100% MVCC-isolated, zero `SubtreeSummary` cloning, zero mid-block `0%` cliffs!).
/// Milestone 58-W3: Minimum cache budget (`2 GiB`) to enable Format v6 co-located
/// `SplitBranch16` anchor caching inside `V2DeepAnchorCache`.
pub const COLOC_DEEP_CACHE_MIN_BYTES: usize = 2 * 1024 * 1024 * 1024;
type ColocStateShardVec = Vec<RwLock<SieveAnchorShard<CompactAnchorPrefix, SubtreeSummary>>>;

#[derive(Debug, Default)]
struct PrevEpochDirtySet {
    valid_for_epoch: u64,
    d4_dirty: HashSet<usize, FastBuildHasher>,
    d5_dirty: HashSet<u32, FastBuildHasher>,
    wiped_owners: HashSet<AccountHash, FastBuildHasher>,
    storage_dirty: HashSet<StorageAnchorKey, FastBuildHasher>,
    coloc_state_dirty: HashSet<CompactAnchorPrefix, FastBuildHasher>,
    coloc_storage_dirty: HashSet<StorageAnchorKey, FastBuildHasher>,
    /// Set to `true` if a legacy checkpoint call advanced without explicit co-located updates,
    /// forcing 1-epoch-behind readers to bypass `coloc_*_shards` (fail closed!).
    coloc_bypass: bool,
}

#[derive(Debug)]
struct V2DeepAnchorCore {
    epoch_seq: AtomicU64,
    epoch_gate: RwLock<()>,
    prev_epoch_dirty: RwLock<PrevEpochDirtySet>,
    d4: D4AnchorStore,
    d5_shards: D5ShardVec,
    d5_capacity: usize,
    storage_shards: StorageShardVec,
    storage_capacity: usize,
    /// Milestone 58-W3: Separate Format v6 co-located `SplitBranch16` caches (`>= 2 GiB` caches),
    /// strictly isolated from `merkle_root` `d4`/`d5`/`storage` namespaces and epoch-invalidated
    /// on checkpoints & `SELFDESTRUCT` wipes.
    coloc_state_shards: ColocStateShardVec,
    coloc_state_capacity: usize,
    coloc_storage_shards: StorageShardVec,
    coloc_storage_capacity: usize,
    max_pinned_contracts: usize,
    max_deep_pinned_contracts: usize,
    max_pinned_entries: usize,
    pinned_entry_count: AtomicUsize,
    pinned_tier_full: AtomicBool,
    deep_pinned_tier_full: AtomicBool,
    pinned_table: RwLock<HotContractPinTable>,
    pinned_shards: [RwLock<PinnedAnchorMap>; HOT_PINNED_SHARDS],
    d4_hits: StripedCounter,
    d4_misses: StripedCounter,
    d5_hits: StripedCounter,
    d5_misses: StripedCounter,
    storage_hits: StripedCounter,
    storage_misses: StripedCounter,
    pinned_contract_hits: StripedCounter,
}

#[derive(Debug)]
pub struct V2DeepAnchorCache {
    core: Arc<V2DeepAnchorCore>,
    /// Monotonic durable epoch of the `DiskVersion` this handle represents (`>= 1`).
    epoch: u64,
}

impl V2DeepAnchorCache {
    /// Construct a lazily-allocated deep anchor cache sized safely for `cache_bytes`.
    /// Returns `None` when `cache_bytes == 0` (uncached mode).
    pub fn new_for_cache_bytes(cache_bytes: usize) -> Option<Self> {
        Self::new_for_cache_bytes_inner(cache_bytes, None)
    }

    /// Construct a lazily-allocated deep anchor cache with an explicit hard cap on pinned
    /// `Tag 5` anchor entries (`overflow` routes cleanly to SIEVE preserving single-tier ownership).
    pub fn new_for_cache_bytes_with_pin_cap(
        cache_bytes: usize,
        max_pinned_entries: usize,
    ) -> Option<Self> {
        Self::new_for_cache_bytes_inner(cache_bytes, Some(max_pinned_entries))
    }

    fn new_for_cache_bytes_inner(
        cache_bytes: usize,
        pin_cap_override: Option<usize>,
    ) -> Option<Self> {
        if cache_bytes == 0 {
            return None;
        }
        // Milestone 24: Byte-budgeted multi-GiB scaling for 496 GiB Mainnet (`>= 1.5 GiB` unlocks
        // full `262,144` D=5 & Tag 5 SIEVE capacities + top-64 `D=0..=3` pinned contracts capped
        // strictly at `<= 65,536` entries ~`16–24 MiB`!).
        let (d4, d5_total, stor_total) = if cache_bytes >= 1_536 * 1024 * 1024 {
            let direct: Vec<RwLock<D4DirectShard>> = (0..D4_DIRECT_SHARDS)
                .map(|_| RwLock::new(D4DirectShard::new()))
                .collect();
            (D4AnchorStore::Direct(direct), 262_144usize, 262_144usize)
        } else if cache_bytes >= 900 * 1024 * 1024 {
            let direct: Vec<RwLock<D4DirectShard>> = (0..D4_DIRECT_SHARDS)
                .map(|_| RwLock::new(D4DirectShard::new()))
                .collect();
            (D4AnchorStore::Direct(direct), 131_072usize, 131_072usize)
        } else if cache_bytes >= 256 * 1024 * 1024 {
            let direct: Vec<RwLock<D4DirectShard>> = (0..D4_DIRECT_SHARDS)
                .map(|_| RwLock::new(D4DirectShard::new()))
                .collect();
            (D4AnchorStore::Direct(direct), 32_768usize, 32_768usize)
        } else {
            let approx_slots = (cache_bytes / 1024).clamp(64, 16_384);
            let d4_total = (approx_slots / 2).clamp(32, 8_192);
            let d5_total = (approx_slots / 4).clamp(16, 4_096);
            let stor_total = (approx_slots / 4).clamp(16, 4_096);
            let base = d4_total / DEEP_CLOCK_SHARDS;
            let rem = d4_total % DEEP_CLOCK_SHARDS;
            let shards: Vec<RwLock<SieveAnchorShard<u16, SubtreeSummary>>> = (0..DEEP_CLOCK_SHARDS)
                .map(|i| RwLock::new(SieveAnchorShard::new((base + usize::from(i < rem)).max(1))))
                .collect();
            let actual_d4: usize = shards.iter().map(|s| s.read().unwrap().cap).sum();
            (
                D4AnchorStore::Bounded {
                    shards,
                    capacity: actual_d4,
                },
                d5_total,
                stor_total,
            )
        };

        let make_d5 = |total: usize| -> (D5ShardVec, usize) {
            let base = total / DEEP_CLOCK_SHARDS;
            let rem = total % DEEP_CLOCK_SHARDS;
            let shards: D5ShardVec = (0..DEEP_CLOCK_SHARDS)
                .map(|i| RwLock::new(SieveAnchorShard::new((base + usize::from(i < rem)).max(1))))
                .collect();
            let cap = shards.iter().map(|s| s.read().unwrap().cap).sum();
            (shards, cap)
        };
        let make_stor = |total: usize| -> (StorageShardVec, usize) {
            let base = total / DEEP_CLOCK_SHARDS;
            let rem = total % DEEP_CLOCK_SHARDS;
            let shards: StorageShardVec = (0..DEEP_CLOCK_SHARDS)
                .map(|i| RwLock::new(SieveAnchorShard::new((base + usize::from(i < rem)).max(1))))
                .collect();
            let cap = shards.iter().map(|s| s.read().unwrap().cap).sum();
            (shards, cap)
        };

        let (d5_shards, d5_capacity) = make_d5(d5_total);
        let (storage_shards, storage_capacity) = make_stor(stor_total);
        let (
            coloc_state_shards,
            coloc_state_capacity,
            coloc_storage_shards,
            coloc_storage_capacity,
        ) = if cache_bytes >= COLOC_DEEP_CACHE_MIN_BYTES {
            let coloc_total = 65_536usize;
            let base = coloc_total / DEEP_CLOCK_SHARDS;
            let rem = coloc_total % DEEP_CLOCK_SHARDS;
            let s_shards: ColocStateShardVec = (0..DEEP_CLOCK_SHARDS)
                .map(|i| RwLock::new(SieveAnchorShard::new((base + usize::from(i < rem)).max(1))))
                .collect();
            let s_cap = s_shards.iter().map(|s| s.read().unwrap().cap).sum();
            let (st_shards, st_cap) = make_stor(coloc_total);
            (s_shards, s_cap, st_shards, st_cap)
        } else {
            (Vec::new(), 0, Vec::new(), 0)
        };
        let (max_pinned_contracts, max_deep_pinned_contracts, default_max_pinned_entries) =
            if cache_bytes >= 3_500 * 1024 * 1024 {
                (512, 64, 65_536)
            } else if cache_bytes >= 1_536 * 1024 * 1024 {
                (384, 64, 65_536)
            } else if cache_bytes >= 900 * 1024 * 1024 {
                (256, 48, 32_768)
            } else if cache_bytes >= 256 * 1024 * 1024 {
                (256, 32, 16_384)
            } else if cache_bytes >= 32 * 1024 * 1024 {
                (64, 8, 4_096)
            } else {
                (16, 4, 2_048)
            };
        let max_pinned_entries = pin_cap_override.unwrap_or(default_max_pinned_entries);
        let pinned_shards =
            std::array::from_fn(|_| RwLock::new(HashMap::with_hasher(FastBuildHasher)));

        Some(Self {
            core: Arc::new(V2DeepAnchorCore {
                epoch_seq: AtomicU64::new(2), // epoch 1 -> even seq 2
                epoch_gate: RwLock::new(()),
                prev_epoch_dirty: RwLock::new(PrevEpochDirtySet::default()),
                d4,
                d5_shards,
                d5_capacity,
                storage_shards,
                storage_capacity,
                coloc_state_shards,
                coloc_state_capacity,
                coloc_storage_shards,
                coloc_storage_capacity,
                max_pinned_contracts,
                max_deep_pinned_contracts,
                max_pinned_entries,
                pinned_entry_count: AtomicUsize::new(0),
                pinned_tier_full: AtomicBool::new(max_pinned_contracts == 0),
                deep_pinned_tier_full: AtomicBool::new(max_deep_pinned_contracts == 0),
                pinned_table: RwLock::new(HotContractPinTable::new(
                    max_pinned_contracts,
                    max_deep_pinned_contracts,
                )),
                pinned_shards,
                d4_hits: StripedCounter::new(),
                d4_misses: StripedCounter::new(),
                d5_hits: StripedCounter::new(),
                d5_misses: StripedCounter::new(),
                storage_hits: StripedCounter::new(),
                storage_misses: StripedCounter::new(),
                pinned_contract_hits: StripedCounter::new(),
            }),
            epoch: 1,
        })
    }

    #[inline]
    fn expected_seq(&self) -> u64 {
        self.epoch * 2
    }

    #[inline]
    fn pinned_shard_idx(acct: AccountHash) -> usize {
        (acct.0.0[0] & 0x3F) as usize
    }

    #[inline]
    fn d5_shard_idx(b5: u32) -> usize {
        let h = (b5 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        ((h ^ (h >> 32)) as usize) & (DEEP_CLOCK_SHARDS - 1)
    }

    #[inline]
    fn storage_shard_idx(acct: AccountHash, prefix: CompactAnchorPrefix) -> usize {
        let a0 = u64::from_le_bytes(acct.0.0[0..8].try_into().unwrap());
        let p0 = prefix.raw_u32() as u64;
        let h = a0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ p0.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        ((h ^ (h >> 32)) as usize) & (DEEP_CLOCK_SHARDS - 1)
    }

    #[inline]
    fn coloc_state_shard_idx(prefix: CompactAnchorPrefix) -> usize {
        let h = (prefix.raw_u32() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        ((h ^ (h >> 32)) as usize) & (DEEP_CLOCK_SHARDS - 1)
    }

    /// Milestone 58-W3: Whether Format v6 co-located `SplitBranch16` anchor caching is active
    /// (enabled automatically on `>= 2 GiB` caches).
    #[inline]
    pub fn coloc_enabled(&self) -> bool {
        !self.core.coloc_state_shards.is_empty()
    }

    /// Lookup a durable Format v6 co-located state `SplitBranch16` anchor (`physical_root`).
    #[inline]
    pub fn get_coloc_state(&self, prefix: CompactAnchorPrefix) -> Option<SubtreeSummary> {
        if self.core.coloc_state_shards.is_empty() {
            return None;
        }
        let want = self.expected_seq();
        let seq = self.core.epoch_seq.load(Ordering::Acquire);
        let active_seq = if seq == want {
            want
        } else if seq == want + 2 {
            let dirty = self.core.prev_epoch_dirty.read().unwrap();
            if dirty.valid_for_epoch != self.epoch
                || dirty.coloc_bypass
                || dirty.coloc_state_dirty.contains(&prefix)
            {
                return None;
            }
            seq
        } else {
            return None;
        };
        let sh = self.core.coloc_state_shards[Self::coloc_state_shard_idx(prefix)]
            .read()
            .unwrap();
        let val = sh.get(&prefix);
        drop(sh);
        if self.core.epoch_seq.load(Ordering::Acquire) != active_seq {
            return None;
        }
        val
    }

    /// Admit a verified durable Format v6 co-located state `SplitBranch16` anchor (`physical_root`).
    #[inline]
    pub fn insert_coloc_state(&self, prefix: CompactAnchorPrefix, val: SubtreeSummary) {
        if self.core.coloc_state_shards.is_empty() || !val.is_split() {
            return;
        }
        let want = self.expected_seq();
        if self.core.epoch_seq.load(Ordering::Acquire) != want {
            return;
        }
        let _gate = self.core.epoch_gate.read().unwrap();
        if self.core.epoch_seq.load(Ordering::Acquire) != want {
            return;
        }
        let mut sh = self.core.coloc_state_shards[Self::coloc_state_shard_idx(prefix)]
            .write()
            .unwrap();
        sh.insert(prefix, val);
    }

    /// Lookup a durable Format v6 co-located storage `SplitBranch16` anchor (`physical_root`).
    #[inline]
    pub fn get_coloc_storage(
        &self,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
    ) -> Option<(u64, SubtreeSummary)> {
        if self.core.coloc_storage_shards.is_empty() {
            return None;
        }
        let want = self.expected_seq();
        let seq = self.core.epoch_seq.load(Ordering::Acquire);
        let active_seq = if seq == want {
            want
        } else if seq == want + 2 {
            let dirty = self.core.prev_epoch_dirty.read().unwrap();
            if dirty.valid_for_epoch != self.epoch
                || dirty.coloc_bypass
                || dirty.wiped_owners.contains(&acct)
                || dirty.coloc_storage_dirty.contains(&(acct, prefix))
            {
                return None;
            }
            seq
        } else {
            return None;
        };
        let sh = self.core.coloc_storage_shards[Self::storage_shard_idx(acct, prefix)]
            .read()
            .unwrap();
        let val = sh.get(&(acct, prefix));
        drop(sh);
        if self.core.epoch_seq.load(Ordering::Acquire) != active_seq {
            return None;
        }
        val
    }

    /// Admit a verified durable Format v6 co-located storage `SplitBranch16` anchor (`physical_root`).
    #[inline]
    pub fn insert_coloc_storage(
        &self,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
        storage_gen: u64,
        val: SubtreeSummary,
    ) {
        if self.core.coloc_storage_shards.is_empty() || !val.is_split() {
            return;
        }
        let want = self.expected_seq();
        if self.core.epoch_seq.load(Ordering::Acquire) != want {
            return;
        }
        let _gate = self.core.epoch_gate.read().unwrap();
        if self.core.epoch_seq.load(Ordering::Acquire) != want {
            return;
        }
        let mut sh = self.core.coloc_storage_shards[Self::storage_shard_idx(acct, prefix)]
            .write()
            .unwrap();
        sh.insert((acct, prefix), (storage_gen, val));
    }

    /// Lookup a durable `D = 4` `Tag 4` anchor (`b4 in 0..65536`).
    /// Serves active epoch (`seq == 2*E`) lock-free and 1-epoch-behind in-flight sessions
    /// (`seq == 2*(E+1)`) via `prev_epoch_dirty` (eliminating mid-block `0%` hit-rate cliffs
    /// while remaining 100% tombstone-free and MVCC-safe!).
    #[inline]
    pub fn get_d4(&self, b4: usize) -> Option<SubtreeSummary> {
        let want = self.expected_seq();
        let seq = self.core.epoch_seq.load(Ordering::Acquire);
        let active_seq = if seq == want {
            want
        } else if seq == want + 2 {
            let dirty = self.core.prev_epoch_dirty.read().unwrap();
            if dirty.valid_for_epoch != self.epoch || dirty.d4_dirty.contains(&b4) {
                drop(dirty);
                self.core.d4_misses.inc();
                return None;
            }
            seq
        } else {
            self.core.d4_misses.inc();
            return None;
        };
        let res = match &self.core.d4 {
            D4AnchorStore::Direct(shards) => {
                let s_idx = b4 >> 10;
                let local = b4 & (D4_SLOTS_PER_SHARD - 1);
                shards[s_idx].read().unwrap().get(local)
            }
            D4AnchorStore::Bounded { shards, .. } => {
                let s_idx = (b4.wrapping_mul(0x9e37) >> 4) & (DEEP_CLOCK_SHARDS - 1);
                shards[s_idx].read().unwrap().get(&(b4 as u16))
            }
        };
        if self.core.epoch_seq.load(Ordering::Acquire) != active_seq {
            self.core.d4_misses.inc();
            return None;
        }
        if res.is_some() {
            self.core.d4_hits.inc();
        } else {
            self.core.d4_misses.inc();
        }
        res
    }

    #[inline]
    pub fn contains_d4(&self, b4: usize) -> bool {
        let want = self.expected_seq();
        let seq = self.core.epoch_seq.load(Ordering::Acquire);
        let active_seq = if seq == want {
            want
        } else if seq == want + 2 {
            let dirty = self.core.prev_epoch_dirty.read().unwrap();
            if dirty.valid_for_epoch != self.epoch || dirty.d4_dirty.contains(&b4) {
                return false;
            }
            seq
        } else {
            return false;
        };
        let present = match &self.core.d4 {
            D4AnchorStore::Direct(shards) => {
                let s_idx = b4 >> 10;
                let local = b4 & (D4_SLOTS_PER_SHARD - 1);
                shards[s_idx].read().unwrap().contains(local)
            }
            D4AnchorStore::Bounded { shards, .. } => {
                let s_idx = (b4.wrapping_mul(0x9e37) >> 4) & (DEEP_CLOCK_SHARDS - 1);
                shards[s_idx].read().unwrap().contains(&(b4 as u16))
            }
        };
        present && self.core.epoch_seq.load(Ordering::Acquire) == active_seq
    }

    #[inline]
    pub fn insert_d4(&self, b4: usize, val: SubtreeSummary) {
        let want = self.expected_seq();
        if self.core.epoch_seq.load(Ordering::Acquire) != want {
            return;
        }
        let _gate = self.core.epoch_gate.read().unwrap();
        if self.core.epoch_seq.load(Ordering::Acquire) != want {
            return;
        }
        match &self.core.d4 {
            D4AnchorStore::Direct(shards) => {
                let s_idx = b4 >> 10;
                let local = b4 & (D4_SLOTS_PER_SHARD - 1);
                shards[s_idx].write().unwrap().insert(local, val);
            }
            D4AnchorStore::Bounded { shards, .. } => {
                let s_idx = (b4.wrapping_mul(0x9e37) >> 4) & (DEEP_CLOCK_SHARDS - 1);
                shards[s_idx].write().unwrap().insert(b4 as u16, val);
            }
        }
    }

    #[inline]
    pub fn get_d5(&self, b5: u32) -> Option<SubtreeSummary> {
        let want = self.expected_seq();
        let seq = self.core.epoch_seq.load(Ordering::Acquire);
        let active_seq = if seq == want {
            want
        } else if seq == want + 2 {
            let dirty = self.core.prev_epoch_dirty.read().unwrap();
            if dirty.valid_for_epoch != self.epoch || dirty.d5_dirty.contains(&b5) {
                drop(dirty);
                self.core.d5_misses.inc();
                return None;
            }
            seq
        } else {
            self.core.d5_misses.inc();
            return None;
        };
        let res = self.core.d5_shards[Self::d5_shard_idx(b5)]
            .read()
            .unwrap()
            .get(&b5);
        if self.core.epoch_seq.load(Ordering::Acquire) != active_seq {
            self.core.d5_misses.inc();
            return None;
        }
        if res.is_some() {
            self.core.d5_hits.inc();
        } else {
            self.core.d5_misses.inc();
        }
        res
    }

    #[inline]
    pub fn contains_d5(&self, b5: u32) -> bool {
        let want = self.expected_seq();
        let seq = self.core.epoch_seq.load(Ordering::Acquire);
        let active_seq = if seq == want {
            want
        } else if seq == want + 2 {
            let dirty = self.core.prev_epoch_dirty.read().unwrap();
            if dirty.valid_for_epoch != self.epoch || dirty.d5_dirty.contains(&b5) {
                return false;
            }
            seq
        } else {
            return false;
        };
        let present = self.core.d5_shards[Self::d5_shard_idx(b5)]
            .read()
            .unwrap()
            .contains(&b5);
        present && self.core.epoch_seq.load(Ordering::Acquire) == active_seq
    }

    #[inline]
    pub fn insert_d5(&self, b5: u32, val: SubtreeSummary) {
        let want = self.expected_seq();
        if self.core.epoch_seq.load(Ordering::Acquire) != want {
            return;
        }
        let _gate = self.core.epoch_gate.read().unwrap();
        if self.core.epoch_seq.load(Ordering::Acquire) != want {
            return;
        }
        self.core.d5_shards[Self::d5_shard_idx(b5)]
            .write()
            .unwrap()
            .insert(b5, val);
    }

    #[inline]
    pub fn get_storage(
        &self,
        acct: AccountHash,
        prefix: NibblePath,
    ) -> Option<(u64, SubtreeSummary)> {
        let cp = CompactAnchorPrefix::from_nibble_path(&prefix)?;
        self.get_storage_compact(acct, cp)
    }

    #[inline]
    pub fn get_storage_compact(
        &self,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
    ) -> Option<(u64, SubtreeSummary)> {
        let want = self.expected_seq();
        let seq = self.core.epoch_seq.load(Ordering::Acquire);
        let active_seq = if seq == want {
            want
        } else if seq == want + 2 {
            let dirty = self.core.prev_epoch_dirty.read().unwrap();
            if dirty.valid_for_epoch != self.epoch
                || dirty.wiped_owners.contains(&acct)
                || dirty.storage_dirty.contains(&(acct, prefix))
            {
                drop(dirty);
                self.core.storage_misses.inc();
                return None;
            }
            seq
        } else {
            self.core.storage_misses.inc();
            return None;
        };
        if prefix.len() <= HOT_PINNED_DEEP_DEPTH {
            let pshard = self.core.pinned_shards[Self::pinned_shard_idx(acct)]
                .read()
                .unwrap();
            if let Some(val) = pshard.get(&(acct, prefix)) {
                let cloned = val.clone();
                drop(pshard);
                if self.core.epoch_seq.load(Ordering::Acquire) != active_seq {
                    self.core.storage_misses.inc();
                    return None;
                }
                self.core.pinned_contract_hits.inc();
                self.core.storage_hits.inc();
                return Some(cloned);
            }
        }
        let res = self.core.storage_shards[Self::storage_shard_idx(acct, prefix)]
            .read()
            .unwrap()
            .get(&(acct, prefix));
        if self.core.epoch_seq.load(Ordering::Acquire) != active_seq {
            self.core.storage_misses.inc();
            return None;
        }
        if let Some(ref hit) = res {
            self.core.storage_hits.inc();
            if active_seq == want && prefix.len() <= HOT_PINNED_DEEP_DEPTH {
                // Milestone 35 + 37: Once the relevant pinned contract tier (`pinned` for `D<=2`,
                // `deep_pinned` for `D==3`) OR hard entry cap is populated, sample promotion via
                // account-salted TLS (1/64 hits, ~0.5 ns Shared-MESI load) instead of hammering
                // global `epoch_gate.read()` + `pinned_table.write()` across 16 parallel workers!
                let tier_full = if prefix.len() <= HOT_PINNED_MAX_DEPTH {
                    self.core.pinned_tier_full.load(Ordering::Relaxed)
                } else {
                    self.core.deep_pinned_tier_full.load(Ordering::Relaxed)
                };
                let should_promote = if tier_full
                    || self.core.pinned_entry_count.load(Ordering::Relaxed)
                        >= self.core.max_pinned_entries
                {
                    std::thread_local! {
                        static PROMO_TICK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
                    }
                    PROMO_TICK.with(|c| {
                        let t = c.get().wrapping_add(1);
                        c.set(t);
                        let b = acct.0.as_bytes();
                        let salt = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        // Multiply after mixing `t + salt` into top 6 bits so alternating-parity
                        // accesses across two contracts can never lock-step out of sampling.
                        (t.wrapping_add(salt).wrapping_mul(0x9e37_79b9) >> 26) == 0
                    })
                } else {
                    true
                };
                if should_promote {
                    self.maybe_promote_hot_contract(acct, prefix, hit.0, &hit.1);
                }
            }
        } else {
            self.core.storage_misses.inc();
        }
        res
    }

    #[inline]
    pub fn contains_storage(&self, acct: AccountHash, prefix: NibblePath) -> bool {
        CompactAnchorPrefix::from_nibble_path(&prefix)
            .is_some_and(|cp| self.contains_storage_compact(acct, cp))
    }

    #[inline]
    pub fn contains_storage_compact(&self, acct: AccountHash, prefix: CompactAnchorPrefix) -> bool {
        let want = self.expected_seq();
        let seq = self.core.epoch_seq.load(Ordering::Acquire);
        let active_seq = if seq == want {
            want
        } else if seq == want + 2 {
            let dirty = self.core.prev_epoch_dirty.read().unwrap();
            if dirty.valid_for_epoch != self.epoch
                || dirty.wiped_owners.contains(&acct)
                || dirty.storage_dirty.contains(&(acct, prefix))
            {
                return false;
            }
            seq
        } else {
            return false;
        };
        let present = if prefix.len() <= HOT_PINNED_DEEP_DEPTH
            && self.core.pinned_shards[Self::pinned_shard_idx(acct)]
                .read()
                .unwrap()
                .contains_key(&(acct, prefix))
        {
            true
        } else {
            self.core.storage_shards[Self::storage_shard_idx(acct, prefix)]
                .read()
                .unwrap()
                .contains(&(acct, prefix))
        };
        present && self.core.epoch_seq.load(Ordering::Acquire) == active_seq
    }

    /// Insert `(acct, prefix)` into `pinned_shards` if already resident (overwrite in place) OR if
    /// `pinned_entry_count < max_pinned_entries`. Returns `true` when stored in `pinned_shards`
    /// (and removed from `storage_shards`), or `false` when the hard entry cap is full (leaving
    /// `pinned_shards` untouched so the caller can safely store it in SIEVE with zero shadowing!).
    fn try_insert_pinned_single_tier(
        &self,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
        owner_gen: u64,
        summary: SubtreeSummary,
    ) -> Result<(), SubtreeSummary> {
        let mut psh = self.core.pinned_shards[Self::pinned_shard_idx(acct)]
            .write()
            .unwrap();
        if let Some(existing) = psh.get_mut(&(acct, prefix)) {
            *existing = (owner_gen, summary);
            drop(psh);
            self.core.storage_shards[Self::storage_shard_idx(acct, prefix)]
                .write()
                .unwrap()
                .remove(&(acct, prefix));
            return Ok(());
        }
        let mut cur = self.core.pinned_entry_count.load(Ordering::Relaxed);
        let reserved = loop {
            if cur >= self.core.max_pinned_entries {
                break false;
            }
            match self.core.pinned_entry_count.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break true,
                Err(next) => cur = next,
            }
        };
        if !reserved {
            drop(psh);
            return Err(summary);
        }
        psh.insert((acct, prefix), (owner_gen, summary));
        drop(psh);
        self.core.storage_shards[Self::storage_shard_idx(acct, prefix)]
            .write()
            .unwrap()
            .remove(&(acct, prefix));
        Ok(())
    }

    #[inline]
    fn remove_pinned_entry(&self, acct: AccountHash, prefix: CompactAnchorPrefix) {
        let removed = self.core.pinned_shards[Self::pinned_shard_idx(acct)]
            .write()
            .unwrap()
            .remove(&(acct, prefix))
            .is_some();
        if removed {
            self.core.pinned_entry_count.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn apply_pin_evictions(&self, outcome: &PinTouchOutcome) {
        if let Some(victim) = outcome.evicted_pinned {
            let mut psh = self.core.pinned_shards[Self::pinned_shard_idx(victim)]
                .write()
                .unwrap();
            let before = psh.len();
            psh.retain(|(a, _), _| *a != victim);
            let removed = before - psh.len();
            if removed > 0 {
                self.core
                    .pinned_entry_count
                    .fetch_sub(removed, Ordering::Relaxed);
            }
        }
        if let Some(demoted) = outcome.demoted_deep {
            let mut psh = self.core.pinned_shards[Self::pinned_shard_idx(demoted)]
                .write()
                .unwrap();
            let before = psh.len();
            psh.retain(|(a, p), _| *a != demoted || p.len() <= HOT_PINNED_MAX_DEPTH);
            let removed = before - psh.len();
            if removed > 0 {
                self.core
                    .pinned_entry_count
                    .fetch_sub(removed, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub fn insert_storage(
        &self,
        acct: AccountHash,
        prefix: NibblePath,
        owner_gen: u64,
        summary: SubtreeSummary,
    ) {
        if let Some(cp) = CompactAnchorPrefix::from_nibble_path(&prefix) {
            self.insert_storage_compact(acct, cp, owner_gen, summary);
        }
    }

    #[inline]
    pub fn insert_storage_compact(
        &self,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
        owner_gen: u64,
        mut summary: SubtreeSummary,
    ) {
        let want = self.expected_seq();
        if self.core.epoch_seq.load(Ordering::Acquire) != want {
            return;
        }
        let _gate = self.core.epoch_gate.read().unwrap();
        if self.core.epoch_seq.load(Ordering::Acquire) != want {
            return;
        }
        let depth = prefix.len();
        if depth <= HOT_PINNED_DEEP_DEPTH {
            let allowed = self
                .core
                .pinned_table
                .read()
                .unwrap()
                .max_pinned_depth(&acct);
            if allowed.is_some_and(|d| depth <= d) {
                match self.try_insert_pinned_single_tier(acct, prefix, owner_gen, summary) {
                    Ok(()) => return,
                    Err(returned) => summary = returned,
                }
            } else {
                let outcome = {
                    let mut ptable = self.core.pinned_table.write().unwrap();
                    let out = ptable.record_touch(acct);
                    ptable.sync_tier_full_flags(
                        &self.core.pinned_tier_full,
                        &self.core.deep_pinned_tier_full,
                    );
                    out
                };
                self.apply_pin_evictions(&outcome);
                if outcome.allowed_depth.is_some_and(|d| depth <= d) {
                    match self.try_insert_pinned_single_tier(acct, prefix, owner_gen, summary) {
                        Ok(()) => return,
                        Err(returned) => summary = returned,
                    }
                } else {
                    // P0 coherence: ensure no stale pinned entry shadows the SIEVE tier!
                    self.remove_pinned_entry(acct, prefix);
                }
            }
        }
        self.core.storage_shards[Self::storage_shard_idx(acct, prefix)]
            .write()
            .unwrap()
            .insert((acct, prefix), (owner_gen, summary));
    }

    fn maybe_promote_hot_contract(
        &self,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
        owner_gen: u64,
        summary: &SubtreeSummary,
    ) {
        let want = self.expected_seq();
        if self.core.epoch_seq.load(Ordering::Acquire) != want {
            return;
        }
        let _gate = self.core.epoch_gate.read().unwrap();
        if self.core.epoch_seq.load(Ordering::Acquire) != want {
            return;
        }
        let outcome = {
            let mut ptable = self.core.pinned_table.write().unwrap();
            let out = ptable.record_touch(acct);
            ptable.sync_tier_full_flags(
                &self.core.pinned_tier_full,
                &self.core.deep_pinned_tier_full,
            );
            out
        };
        self.apply_pin_evictions(&outcome);
        if outcome.allowed_depth.is_some_and(|d| prefix.len() <= d) {
            let _ = self.try_insert_pinned_single_tier(acct, prefix, owner_gen, summary.clone());
        }
    }

    /// Milestone 19 #1 + #4: Advance the deep anchor cache for `new_root` in **O(dirty_updates)**
    /// with ZERO `131k`-entry deep cloning in the steady-state checkpoint path!
    ///
    /// - Uses the Acquire/Release even/odd seqlock (`epoch_seq`) + `epoch_gate.write()` to fence
    ///   off all old-epoch readers/inserters, mutate ONLY the dirty entries in place, enforce P0
    ///   coherence between `pinned_shards` and `storage_shards` (retain + cross-remove), and
    ///   publish `epoch + 1`.
    /// - If called on an already-superseded handle (epoch mismatch, e.g. a sibling fork from an
    ///   older `DiskVersion`), starts the child with a fresh **empty** independent
    ///   `V2DeepAnchorCore` (preserving exact configured capacities and zero stale/sibling entries!)
    ///   so a superseded handle can NEVER inherit untouched summaries from a sibling lineage.
    pub fn clone_with_checkpoint_updates<S: std::hash::BuildHasher>(
        &self,
        d4_updates: &[(usize, Option<SubtreeSummary>)],
        d5_updates: &[(u32, Option<SubtreeSummary>)],
        wiped_owners: &HashSet<AccountHash, S>,
        storage_updates: &[StorageAnchorUpdate],
    ) -> Self {
        self.clone_with_checkpoint_updates_inner(
            d4_updates,
            d5_updates,
            wiped_owners,
            storage_updates,
            None,
        )
    }

    pub fn clone_with_checkpoint_updates_coloc<S: std::hash::BuildHasher>(
        &self,
        d4_updates: &[(usize, Option<SubtreeSummary>)],
        d5_updates: &[(u32, Option<SubtreeSummary>)],
        wiped_owners: &HashSet<AccountHash, S>,
        storage_updates: &[StorageAnchorUpdate],
        coloc_state_updates: &[(CompactAnchorPrefix, Option<SubtreeSummary>)],
        coloc_storage_updates: &[StorageAnchorUpdate],
    ) -> Self {
        self.clone_with_checkpoint_updates_inner(
            d4_updates,
            d5_updates,
            wiped_owners,
            storage_updates,
            Some((coloc_state_updates, coloc_storage_updates)),
        )
    }

    #[allow(clippy::type_complexity)]
    fn clone_with_checkpoint_updates_inner<S: std::hash::BuildHasher>(
        &self,
        d4_updates: &[(usize, Option<SubtreeSummary>)],
        d5_updates: &[(u32, Option<SubtreeSummary>)],
        wiped_owners: &HashSet<AccountHash, S>,
        storage_updates: &[StorageAnchorUpdate],
        coloc_updates: Option<(
            &[(CompactAnchorPrefix, Option<SubtreeSummary>)],
            &[StorageAnchorUpdate],
        )>,
    ) -> Self {
        let expected_seq = self.expected_seq();
        let next_epoch = self.epoch + 1;

        // Fast path (100% of production checkpoints): O(dirty_updates) in-place seqlock advance!
        if self
            .core
            .epoch_seq
            .compare_exchange(
                expected_seq,
                expected_seq + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            let _gate = self.core.epoch_gate.write().unwrap();

            // 1. Apply dirty D=4 updates in place.
            match &self.core.d4 {
                D4AnchorStore::Direct(shards) => {
                    for (b4, val) in d4_updates {
                        let s_idx = *b4 >> 10;
                        let local = *b4 & (D4_SLOTS_PER_SHARD - 1);
                        let mut sh = shards[s_idx].write().unwrap();
                        match val {
                            Some(s) => sh.insert(local, s.clone()),
                            None => sh.remove(local),
                        }
                    }
                }
                D4AnchorStore::Bounded { shards, .. } => {
                    for (b4, val) in d4_updates {
                        let s_idx = (b4.wrapping_mul(0x9e37) >> 4) & (DEEP_CLOCK_SHARDS - 1);
                        let mut sh = shards[s_idx].write().unwrap();
                        match val {
                            Some(s) => sh.insert(*b4 as u16, s.clone()),
                            None => sh.remove(&(*b4 as u16)),
                        }
                    }
                }
            }

            // 2. Apply dirty D=5 updates in place.
            for (b5, val) in d5_updates {
                let mut sh = self.core.d5_shards[Self::d5_shard_idx(*b5)]
                    .write()
                    .unwrap();
                match val {
                    Some(s) => sh.insert(*b5, s.clone()),
                    None => sh.remove(b5),
                }
            }

            // 3. Purge SELFDESTRUCT / wiped owners + enforce P0 pin-table coherence!
            let mut ptable = self.core.pinned_table.write().unwrap();
            if !wiped_owners.is_empty() {
                for sh in &self.core.storage_shards {
                    sh.write()
                        .unwrap()
                        .remove_matching(|(acct, _)| wiped_owners.contains(acct));
                }
                let mut total_removed = 0usize;
                for sh in &self.core.pinned_shards {
                    let mut psh = sh.write().unwrap();
                    let before = psh.len();
                    psh.retain(|(acct, _), _| !wiped_owners.contains(acct));
                    total_removed += before - psh.len();
                }
                if total_removed > 0 {
                    self.core
                        .pinned_entry_count
                        .fetch_sub(total_removed, Ordering::Relaxed);
                }
                for wiped in wiped_owners {
                    ptable.pinned.remove(wiped);
                    ptable.deep_pinned.remove(wiped);
                    ptable.touches.remove(wiped);
                }
                ptable.min_pinned_touches = 0;
                ptable.min_deep_pinned_touches = 0;
                ptable.sync_tier_full_flags(
                    &self.core.pinned_tier_full,
                    &self.core.deep_pinned_tier_full,
                );
            }

            // P0 coherence invariant: every entry in `pinned_shards` MUST belong to a contract
            // currently in `ptable` within its allowed pinned depth (`D <= 2` or `D <= 3`).
            // Short-circuit completely in O(1) when zero evictions/demotions occurred since the
            // previous checkpoint (all wipes were already pruned above under `epoch_gate.write()`).
            if ptable.needs_prune {
                let mut exact_pinned = 0usize;
                for sh in &self.core.pinned_shards {
                    let mut psh = sh.write().unwrap();
                    psh.retain(|(acct, prefix), _| {
                        ptable
                            .max_pinned_depth(acct)
                            .is_some_and(|max_d| prefix.len() <= max_d)
                    });
                    exact_pinned += psh.len();
                }
                self.core
                    .pinned_entry_count
                    .store(exact_pinned, Ordering::Relaxed);
                ptable.needs_prune = false;
            }

            // 4. Apply dirty Tag 5 storage updates with strict cross-tier removal so stale entries
            //    can NEVER shadow fresh updates across `pinned_shards` and `storage_shards`!
            for ((acct, prefix), val) in storage_updates {
                let in_pinned = ptable
                    .max_pinned_depth(acct)
                    .is_some_and(|max_d| prefix.len() <= max_d);
                if in_pinned {
                    match val {
                        Some((g, s)) => {
                            if let Err(returned) =
                                self.try_insert_pinned_single_tier(*acct, *prefix, *g, s.clone())
                            {
                                self.core.storage_shards[Self::storage_shard_idx(*acct, *prefix)]
                                    .write()
                                    .unwrap()
                                    .insert((*acct, *prefix), (*g, returned));
                            }
                        }
                        None => {
                            self.remove_pinned_entry(*acct, *prefix);
                            self.core.storage_shards[Self::storage_shard_idx(*acct, *prefix)]
                                .write()
                                .unwrap()
                                .remove(&(*acct, *prefix));
                        }
                    }
                } else {
                    let mut ssh = self.core.storage_shards[Self::storage_shard_idx(*acct, *prefix)]
                        .write()
                        .unwrap();
                    match val {
                        Some((g, s)) => ssh.insert((*acct, *prefix), (*g, s.clone())),
                        None => ssh.remove(&(*acct, *prefix)),
                    }
                    drop(ssh);
                    if prefix.len() <= HOT_PINNED_DEEP_DEPTH {
                        self.remove_pinned_entry(*acct, *prefix);
                    }
                }
            }
            drop(ptable);

            // 4b. Milestone 58-W3: Purge wiped owners + apply dirty Format v6 co-located
            //     `SplitBranch16` anchor updates under `epoch_gate.write()`. If called via the
            //     legacy 4-arg wrapper (`coloc_updates == None`), clear all co-located shards and
            //     set `coloc_bypass = true` so neither old nor new epochs ever see stale entries!
            let coloc_bypass = coloc_updates.is_none();
            if let Some((coloc_state_updates, coloc_storage_updates)) = coloc_updates {
                if !self.core.coloc_storage_shards.is_empty() {
                    if !wiped_owners.is_empty() {
                        for sh in &self.core.coloc_storage_shards {
                            sh.write()
                                .unwrap()
                                .remove_matching(|(acct, _)| wiped_owners.contains(acct));
                        }
                    }
                    for ((acct, prefix), val) in coloc_storage_updates {
                        let mut csh = self.core.coloc_storage_shards
                            [Self::storage_shard_idx(*acct, *prefix)]
                        .write()
                        .unwrap();
                        match val {
                            Some((g, s)) if s.is_split() => {
                                csh.insert((*acct, *prefix), (*g, s.clone()));
                            }
                            _ => csh.remove(&(*acct, *prefix)),
                        }
                    }
                }
                if !self.core.coloc_state_shards.is_empty() {
                    for (prefix, val) in coloc_state_updates {
                        let mut csh = self.core.coloc_state_shards
                            [Self::coloc_state_shard_idx(*prefix)]
                        .write()
                        .unwrap();
                        match val {
                            Some(s) if s.is_split() => csh.insert(*prefix, s.clone()),
                            _ => csh.remove(prefix),
                        }
                    }
                }
            } else {
                for sh in &self.core.coloc_storage_shards {
                    sh.write().unwrap().remove_matching(|_| true);
                }
                for sh in &self.core.coloc_state_shards {
                    sh.write().unwrap().remove_matching(|_| true);
                }
            }

            // Record the exact dirty keys mutated by `self.epoch -> next_epoch` BEFORE publishing
            // `next_epoch * 2`, so any in-flight `self.epoch` session handle keeps serving ~99.5%
            // hits for untouched keys while returning `None` for mutated/wiped keys!
            {
                let mut prev = self.core.prev_epoch_dirty.write().unwrap();
                prev.valid_for_epoch = self.epoch;
                prev.d4_dirty.clear();
                prev.d4_dirty.extend(d4_updates.iter().map(|&(b4, _)| b4));
                prev.d5_dirty.clear();
                prev.d5_dirty.extend(d5_updates.iter().map(|&(b5, _)| b5));
                prev.wiped_owners.clear();
                prev.wiped_owners.extend(wiped_owners.iter().copied());
                prev.storage_dirty.clear();
                prev.storage_dirty
                    .extend(storage_updates.iter().map(|&(k, _)| k));
                prev.coloc_state_dirty.clear();
                prev.coloc_storage_dirty.clear();
                prev.coloc_bypass = coloc_bypass;
                if let Some((coloc_state_updates, coloc_storage_updates)) = coloc_updates {
                    prev.coloc_state_dirty
                        .extend(coloc_state_updates.iter().map(|&(k, _)| k));
                    prev.coloc_storage_dirty
                        .extend(coloc_storage_updates.iter().map(|&(k, _)| k));
                }
            }

            self.core.epoch_seq.store(next_epoch * 2, Ordering::Release);
            drop(_gate);
            return Self {
                core: Arc::clone(&self.core),
                epoch: next_epoch,
            };
        }

        // Epoch-mismatch fallback (stale or forked handle whose `self.core` already advanced along
        // a sibling lineage): NEVER copy shards from `self.core` (which now contains sibling
        // mutations!). Start the child with a clean **empty** independent `V2DeepAnchorCore`
        // preserving exact configured capacities and zero stale entries; future reads warm it
        // lazily against this child's immutable `DiskVersion` pages.
        let d4 = match &self.core.d4 {
            D4AnchorStore::Direct(_) => D4AnchorStore::Direct(
                (0..D4_DIRECT_SHARDS)
                    .map(|_| RwLock::new(D4DirectShard::new()))
                    .collect(),
            ),
            D4AnchorStore::Bounded { capacity, .. } => {
                let base = *capacity / DEEP_CLOCK_SHARDS;
                let rem = *capacity % DEEP_CLOCK_SHARDS;
                let shards: Vec<RwLock<SieveAnchorShard<u16, SubtreeSummary>>> = (0
                    ..DEEP_CLOCK_SHARDS)
                    .map(|i| {
                        RwLock::new(SieveAnchorShard::new((base + usize::from(i < rem)).max(1)))
                    })
                    .collect();
                let actual_cap = shards.iter().map(|s| s.read().unwrap().cap).sum();
                D4AnchorStore::Bounded {
                    shards,
                    capacity: actual_cap,
                }
            }
        };

        let make_empty_d5 = |total: usize| -> (D5ShardVec, usize) {
            let base = total / DEEP_CLOCK_SHARDS;
            let rem = total % DEEP_CLOCK_SHARDS;
            let shards: D5ShardVec = (0..DEEP_CLOCK_SHARDS)
                .map(|i| RwLock::new(SieveAnchorShard::new((base + usize::from(i < rem)).max(1))))
                .collect();
            let cap = shards.iter().map(|s| s.read().unwrap().cap).sum();
            (shards, cap)
        };
        let make_empty_stor = |total: usize| -> (StorageShardVec, usize) {
            let base = total / DEEP_CLOCK_SHARDS;
            let rem = total % DEEP_CLOCK_SHARDS;
            let shards: StorageShardVec = (0..DEEP_CLOCK_SHARDS)
                .map(|i| RwLock::new(SieveAnchorShard::new((base + usize::from(i < rem)).max(1))))
                .collect();
            let cap = shards.iter().map(|s| s.read().unwrap().cap).sum();
            (shards, cap)
        };
        let (d5_shards, d5_capacity) = make_empty_d5(self.core.d5_capacity);
        let (storage_shards, storage_capacity) = make_empty_stor(self.core.storage_capacity);
        let (
            coloc_state_shards,
            coloc_state_capacity,
            coloc_storage_shards,
            coloc_storage_capacity,
        ) = if self.core.coloc_state_capacity > 0 {
            let base = self.core.coloc_state_capacity / DEEP_CLOCK_SHARDS;
            let rem = self.core.coloc_state_capacity % DEEP_CLOCK_SHARDS;
            let s_shards: ColocStateShardVec = (0..DEEP_CLOCK_SHARDS)
                .map(|i| RwLock::new(SieveAnchorShard::new((base + usize::from(i < rem)).max(1))))
                .collect();
            let s_cap = s_shards.iter().map(|s| s.read().unwrap().cap).sum();
            let (st_shards, st_cap) = make_empty_stor(self.core.coloc_storage_capacity);
            (s_shards, s_cap, st_shards, st_cap)
        } else {
            (Vec::new(), 0, Vec::new(), 0)
        };
        let pinned_shards =
            std::array::from_fn(|_| RwLock::new(HashMap::with_hasher(FastBuildHasher)));

        Self {
            core: Arc::new(V2DeepAnchorCore {
                epoch_seq: AtomicU64::new(next_epoch * 2),
                epoch_gate: RwLock::new(()),
                prev_epoch_dirty: RwLock::new(PrevEpochDirtySet::default()),
                d4,
                d5_shards,
                d5_capacity,
                storage_shards,
                storage_capacity,
                coloc_state_shards,
                coloc_state_capacity,
                coloc_storage_shards,
                coloc_storage_capacity,
                max_pinned_contracts: self.core.max_pinned_contracts,
                max_deep_pinned_contracts: self.core.max_deep_pinned_contracts,
                max_pinned_entries: self.core.max_pinned_entries,
                pinned_entry_count: AtomicUsize::new(0),
                pinned_tier_full: AtomicBool::new(self.core.max_pinned_contracts == 0),
                deep_pinned_tier_full: AtomicBool::new(self.core.max_deep_pinned_contracts == 0),
                pinned_table: RwLock::new(HotContractPinTable::new(
                    self.core.max_pinned_contracts,
                    self.core.max_deep_pinned_contracts,
                )),
                pinned_shards,
                d4_hits: StripedCounter::new(),
                d4_misses: StripedCounter::new(),
                d5_hits: StripedCounter::new(),
                d5_misses: StripedCounter::new(),
                storage_hits: StripedCounter::new(),
                storage_misses: StripedCounter::new(),
                pinned_contract_hits: StripedCounter::new(),
            }),
            epoch: next_epoch,
        }
    }

    pub fn stats(&self) -> V2DeepAnchorStats {
        let (d4_entries, d4_capacity) = match &self.core.d4 {
            D4AnchorStore::Direct(shards) => (
                shards.iter().map(|s| s.read().unwrap().populated).sum(),
                D4_DIRECT_SHARDS * D4_SLOTS_PER_SHARD,
            ),
            D4AnchorStore::Bounded { shards, capacity } => (
                shards.iter().map(|s| s.read().unwrap().index.len()).sum(),
                *capacity,
            ),
        };
        let d5_entries = self
            .core
            .d5_shards
            .iter()
            .map(|s| s.read().unwrap().index.len())
            .sum();
        let storage_entries = self
            .core
            .storage_shards
            .iter()
            .map(|s| s.read().unwrap().index.len())
            .sum();
        let pinned_contracts = self.core.pinned_table.read().unwrap().pinned.len();
        let pinned_entries: usize = self
            .core
            .pinned_shards
            .iter()
            .map(|s| s.read().unwrap().len())
            .sum();
        V2DeepAnchorStats {
            d4_hits: self.core.d4_hits.load(),
            d4_misses: self.core.d4_misses.load(),
            d4_entries,
            d4_capacity,
            d5_hits: self.core.d5_hits.load(),
            d5_misses: self.core.d5_misses.load(),
            d5_entries,
            d5_capacity: self.core.d5_capacity,
            storage_hits: self.core.storage_hits.load(),
            storage_misses: self.core.storage_misses.load(),
            storage_entries,
            storage_capacity: self.core.storage_capacity,
            pinned_contract_hits: self.core.pinned_contract_hits.load(),
            pinned_contracts,
            max_deep_pinned_contracts: self.core.max_deep_pinned_contracts,
            pinned_entries,
            max_pinned_entries: self.core.max_pinned_entries,
        }
    }
}

/// State-trie summaries above the `D = 3` buckets for one exact `root`. Immutable and shared, so a
/// child block re-hashes only the ancestors of its own dirty buckets.
#[derive(Clone, Debug)]
pub(crate) struct UpperLevels {
    pub(crate) root: H256,
    pub(crate) level2: Arc<[SubtreeSummary; 256]>,
    pub(crate) level1: Arc<[SubtreeSummary; 16]>,
}

/// In-RAM cache of the `4,096` `D = 3` state-trie bucket summaries, their precomputed upper
/// parent levels (`D = 2` [256], `D = 1` [16], `D = 0` [1]), AND Milestone 9's lazy
/// checkpoint-coherent deep anchor cache (`D = 4` `Tag 4`, hot `D = 5` `Tag 4`, and hot
/// `D = 0..5` `Tag 5` storage anchors) for an immutable `DiskVersion`.
#[derive(Debug)]
pub struct V2StateAnchorCache {
    pub physical_root: PageRef,
    pub level3: Vec<SubtreeSummary>, // 4,096 entries
    pub level2: Vec<SubtreeSummary>, // 256 entries
    pub level1: [SubtreeSummary; 16],
    pub root: SubtreeSummary,
    pub deep: Option<Arc<V2DeepAnchorCache>>,
}

impl V2StateAnchorCache {
    /// Build a complete in-RAM upper anchor tree from `4,096` `D = 3` bucket summaries.
    pub fn from_level3(physical_root: PageRef, level3: Vec<SubtreeSummary>) -> Self {
        Self::from_level3_with_budget(physical_root, level3, 0)
    }

    /// Build a complete in-RAM upper anchor tree plus Milestone 9's lazy deep anchor cache
    /// (`D = 4` + bounded hot `D = 5` / `Tag 5`) sized for `cache_bytes`.
    pub fn from_level3_with_budget(
        physical_root: PageRef,
        level3: Vec<SubtreeSummary>,
        cache_bytes: usize,
    ) -> Self {
        debug_assert_eq!(level3.len(), 4096);
        let mut level2 = Vec::with_capacity(256);
        for p2 in 0..256 {
            let prefix = prefix_from_bucket_index(p2, 2);
            let ch: &[SubtreeSummary; 16] = level3[p2 * 16..(p2 + 1) * 16]
                .try_into()
                .expect("16 l3 children");
            level2.push(combine_children(prefix, ch));
        }
        let mut level1: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
        for (p1, slot) in level1.iter_mut().enumerate() {
            let prefix = prefix_from_bucket_index(p1, 1);
            let ch: &[SubtreeSummary; 16] = level2[p1 * 16..(p1 + 1) * 16]
                .try_into()
                .expect("16 l2 children");
            *slot = combine_children(prefix, ch);
        }
        let root = combine_children(NibblePath::empty(), &level1);
        let deep = V2DeepAnchorCache::new_for_cache_bytes(cache_bytes).map(Arc::new);
        Self {
            physical_root,
            level3,
            level2,
            level1,
            root,
            deep,
        }
    }

    /// Build a fresh independent `V2StateAnchorCache` for `new_root` by applying committed
    /// `D = 3` updates plus deep (`D = 4`, `D = 5`, wiped owners, `D = 0..5` `Tag 5`) updates!
    /// Never shares mutable deep-cache locks with the previous `DiskVersion`!
    pub fn with_checkpoint_updates<S: std::hash::BuildHasher>(
        &self,
        new_root: PageRef,
        l3_updates: &[(usize, SubtreeSummary)],
        d4_updates: &[(usize, Option<SubtreeSummary>)],
        d5_updates: &[(u32, Option<SubtreeSummary>)],
        wiped_owners: &HashSet<AccountHash, S>,
        storage_updates: &[StorageAnchorUpdate],
    ) -> Self {
        let mut next = Self {
            physical_root: self.physical_root,
            level3: self.level3.clone(),
            level2: self.level2.clone(),
            level1: self.level1.clone(),
            root: self.root.clone(),
            deep: self.deep.as_ref().map(|d| {
                Arc::new(d.clone_with_checkpoint_updates(
                    d4_updates,
                    d5_updates,
                    wiped_owners,
                    storage_updates,
                ))
            }),
        };
        next.apply_committed_updates(new_root, l3_updates);
        next
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_checkpoint_updates_coloc<S: std::hash::BuildHasher>(
        &self,
        new_root: PageRef,
        l3_updates: &[(usize, SubtreeSummary)],
        d4_updates: &[(usize, Option<SubtreeSummary>)],
        d5_updates: &[(u32, Option<SubtreeSummary>)],
        wiped_owners: &HashSet<AccountHash, S>,
        storage_updates: &[StorageAnchorUpdate],
        coloc_state_updates: &[(CompactAnchorPrefix, Option<SubtreeSummary>)],
        coloc_storage_updates: &[StorageAnchorUpdate],
    ) -> Self {
        let mut next = Self {
            physical_root: self.physical_root,
            level3: self.level3.clone(),
            level2: self.level2.clone(),
            level1: self.level1.clone(),
            root: self.root.clone(),
            deep: self.deep.as_ref().map(|d| {
                Arc::new(d.clone_with_checkpoint_updates_coloc(
                    d4_updates,
                    d5_updates,
                    wiped_owners,
                    storage_updates,
                    coloc_state_updates,
                    coloc_storage_updates,
                ))
            }),
        };
        next.apply_committed_updates(new_root, l3_updates);
        next
    }

    /// Compute the exact new Ethereum `state_root` given sparse `D = 3` bucket overrides
    /// (`overrides`) WITHOUT cloning the 4,096-entry table — bubbles ONLY dirty ancestors!
    pub fn compute_root_with_overrides<S: std::hash::BuildHasher>(
        &self,
        overrides: &HashMap<usize, SubtreeSummary, S>,
    ) -> H256 {
        if overrides.is_empty() {
            return self.root.to_root_hash();
        }
        let mut dirty_l2: Vec<usize> = overrides.keys().map(|&b| b >> 4).collect();
        dirty_l2.sort_unstable();
        dirty_l2.dedup();

        let mut l2_overrides: HashMap<usize, SubtreeSummary, FastBuildHasher> =
            HashMap::with_capacity_and_hasher(dirty_l2.len(), FastBuildHasher);
        let mut dirty_l1: Vec<usize> = Vec::with_capacity(16);

        for &p2 in &dirty_l2 {
            let prefix = prefix_from_bucket_index(p2, 2);
            let base = p2 * 16;
            let children: [&SubtreeSummary; 16] = std::array::from_fn(|c| {
                let idx = base + c;
                overrides.get(&idx).unwrap_or(&self.level3[idx])
            });
            l2_overrides.insert(p2, combine_child_refs(prefix, &children));
            dirty_l1.push(p2 >> 4);
        }

        dirty_l1.sort_unstable();
        dirty_l1.dedup();

        let mut l1_final = self.level1.clone();
        for &p1 in &dirty_l1 {
            let prefix = prefix_from_bucket_index(p1, 1);
            let base = p1 * 16;
            let children: [&SubtreeSummary; 16] = std::array::from_fn(|c| {
                let idx = base + c;
                l2_overrides.get(&idx).unwrap_or(&self.level2[idx])
            });
            l1_final[p1] = combine_child_refs(prefix, &children);
        }

        combine_children(NibblePath::empty(), &l1_final).to_root_hash()
    }

    /// Zero-clone, zero-`HashMap`-allocation layered root computation combining immutable
    /// `base_overrides` (from prior uncheckpointed overlays) with `delta_updates` (this block's
    /// newly computed `D = 3` buckets), using a 256-bit `dirty_l2` bitmask and flattened 32 KiB
    /// `[Option<&SubtreeSummary>; 4096]` lookup array!
    pub fn compute_root_with_layered_overrides<S: std::hash::BuildHasher>(
        &self,
        base_overrides: &HashMap<usize, SubtreeSummary, S>,
        delta_updates: &[(usize, SubtreeSummary)],
    ) -> H256 {
        if base_overrides.is_empty() && delta_updates.is_empty() {
            return self.root.to_root_hash();
        }
        let mut l3_eff: [Option<&SubtreeSummary>; 4096] = [None; 4096];
        let mut dirty_l2_bits = [0u64; 4];
        for (&b, s) in base_overrides {
            l3_eff[b] = Some(s);
            let p2 = b >> 4;
            dirty_l2_bits[p2 >> 6] |= 1u64 << (p2 & 63);
        }
        for (b, s) in delta_updates {
            l3_eff[*b] = Some(s);
            let p2 = *b >> 4;
            dirty_l2_bits[p2 >> 6] |= 1u64 << (p2 & 63);
        }

        let mut l2_over: [Option<SubtreeSummary>; 256] = std::array::from_fn(|_| None);
        let mut dirty_l1_mask: u16 = 0;
        let mut l2_indices: Vec<usize> = Vec::with_capacity(64);
        let mut l2_groups: Vec<(NibblePath, [&SubtreeSummary; 16])> = Vec::with_capacity(64);
        for (word_idx, &word) in dirty_l2_bits.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let p2 = (word_idx << 6) | tz;
                let prefix = prefix_from_bucket_index(p2, 2);
                let base = p2 * 16;
                let children: [&SubtreeSummary; 16] = std::array::from_fn(|c| {
                    let idx = base + c;
                    l3_eff[idx].unwrap_or(&self.level3[idx])
                });
                l2_indices.push(p2);
                l2_groups.push((prefix, children));
                dirty_l1_mask |= 1u16 << (p2 >> 4);
            }
        }
        let mut l2_results = Vec::with_capacity(l2_groups.len());
        combine_child_refs_batch(&l2_groups, &mut l2_results);
        for (p2, summary) in l2_indices.into_iter().zip(l2_results) {
            l2_over[p2] = Some(summary);
        }

        let mut l1_final = self.level1.clone();
        let mut l1_indices: Vec<usize> = Vec::with_capacity(16);
        let mut l1_groups: Vec<(NibblePath, [&SubtreeSummary; 16])> = Vec::with_capacity(16);
        let mut l1_bits = dirty_l1_mask;
        while l1_bits != 0 {
            let p1 = l1_bits.trailing_zeros() as usize;
            l1_bits &= l1_bits - 1;
            let prefix = prefix_from_bucket_index(p1, 1);
            let base = p1 * 16;
            let children: [&SubtreeSummary; 16] = std::array::from_fn(|c| {
                let idx = base + c;
                l2_over[idx].as_ref().unwrap_or(&self.level2[idx])
            });
            l1_indices.push(p1);
            l1_groups.push((prefix, children));
        }
        let mut l1_results = Vec::with_capacity(l1_groups.len());
        combine_child_refs_batch(&l1_groups, &mut l1_results);
        for (p1, summary) in l1_indices.into_iter().zip(l1_results) {
            l1_final[p1] = summary;
        }

        combine_children(NibblePath::empty(), &l1_final).to_root_hash()
    }

    /// Incremental state-root computation reusing the previous tip block's cached `D = 2` level.
    /// - `parent_l2 = Some(prev_l2)` re-hashes only the ancestors of `delta_updates`.
    /// - `parent_l2 = None` (checkpoint flip, reorg, restart) rebuilds every overridden ancestor
    ///   and returns the fresh `D = 2` level for the next block.
    pub fn compute_root_and_l2_with_parent<S: std::hash::BuildHasher>(
        &self,
        base_overrides: &HashMap<usize, SubtreeSummary, S>,
        delta_updates: &[(usize, SubtreeSummary)],
        parent_l2: Option<(H256, &Arc<[SubtreeSummary; 256]>)>,
    ) -> (H256, Arc<[SubtreeSummary; 256]>) {
        let parent = parent_l2.map(|(root, level2)| UpperLevels {
            root,
            level2: Arc::clone(level2),
            level1: Arc::new(std::array::from_fn(|p1| {
                let children: [&SubtreeSummary; 16] = std::array::from_fn(|c| &level2[p1 * 16 + c]);
                combine_child_refs(prefix_from_bucket_index(p1, 1), &children)
            })),
        });
        let upper = self.compute_upper_levels(
            || base_overrides.iter().map(|(&bucket, summary)| (bucket, summary)),
            |bucket| base_overrides.get(&bucket),
            delta_updates,
            parent,
        );
        (upper.root, upper.level2)
    }

    /// Compute the levels above `D = 3` for `self`, overridden by the base, overridden by
    /// `delta_updates` (the last entry wins when a bucket repeats).
    ///
    /// `base_iter` and `base_get` are two views of the same overrides. `parent` must hold the
    /// levels of `self` plus that base. With a parent, only the ancestors of `delta_updates` are
    /// re-hashed and `base_iter` is never called. Its levels are updated in place unless shared.
    pub(crate) fn compute_upper_levels<'a, I: Iterator<Item = (usize, &'a SubtreeSummary)>>(
        &'a self,
        base_iter: impl FnOnce() -> I,
        base_get: impl Fn(usize) -> Option<&'a SubtreeSummary>,
        delta_updates: &'a [(usize, SubtreeSummary)],
        parent: Option<UpperLevels>,
    ) -> UpperLevels {
        let parent = match parent {
            Some(parent) if delta_updates.is_empty() => return parent,
            parent => parent,
        };
        let mut l2_indices: Vec<usize> = Vec::with_capacity(64);
        let mut l2_groups: Vec<(NibblePath, [&SubtreeSummary; 16])> = Vec::with_capacity(64);
        let (mut level2, mut level1) = if let Some(parent) = parent {
            // The stable sort keeps repeated buckets in order, so the last one is stored last.
            let mut delta: Vec<(usize, &SubtreeSummary)> =
                delta_updates.iter().map(|(b, s)| (*b, s)).collect();
            delta.sort_by_key(|&(b, _)| b);
            for group in delta.chunk_by(|a, b| a.0 >> 4 == b.0 >> 4) {
                let p2 = group[0].0 >> 4;
                let mut children: [&SubtreeSummary; 16] = std::array::from_fn(|c| {
                    let idx = p2 * 16 + c;
                    base_get(idx).unwrap_or(&self.level3[idx])
                });
                for &(b, summary) in group {
                    children[b & 15] = summary;
                }
                l2_indices.push(p2);
                l2_groups.push((prefix_from_bucket_index(p2, 2), children));
            }
            (parent.level2, parent.level1)
        } else {
            let mut l3_eff: [Option<&SubtreeSummary>; 4096] = [None; 4096];
            let mut dirty_l2_bits = [0u64; 4];
            for (b, summary) in base_iter().chain(delta_updates.iter().map(|(b, s)| (*b, s))) {
                l3_eff[b] = Some(summary);
                let p2 = b >> 4;
                dirty_l2_bits[p2 >> 6] |= 1u64 << (p2 & 63);
            }
            for (word_idx, &word) in dirty_l2_bits.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let p2 = (word_idx << 6) | bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let children: [&SubtreeSummary; 16] = std::array::from_fn(|c| {
                        let idx = p2 * 16 + c;
                        l3_eff[idx].unwrap_or(&self.level3[idx])
                    });
                    l2_indices.push(p2);
                    l2_groups.push((prefix_from_bucket_index(p2, 2), children));
                }
            }
            (
                Arc::new(std::array::from_fn(|i| self.level2[i].clone())),
                Arc::new(self.level1.clone()),
            )
        };

        let mut dirty_l1_mask: u16 = 0;
        if !l2_groups.is_empty() {
            let next = Arc::make_mut(&mut level2);
            let mut l2_results = Vec::with_capacity(l2_groups.len());
            combine_child_refs_batch(&l2_groups, &mut l2_results);
            for (p2, summary) in l2_indices.into_iter().zip(l2_results) {
                next[p2] = summary;
                dirty_l1_mask |= 1u16 << (p2 >> 4);
            }
        }

        if dirty_l1_mask != 0 {
            let dirty_l1: Vec<usize> = (0..16).filter(|p1| dirty_l1_mask >> p1 & 1 != 0).collect();
            let l1_groups: Vec<(NibblePath, [&SubtreeSummary; 16])> = dirty_l1
                .iter()
                .map(|&p1| {
                    let children = std::array::from_fn(|c| &level2[p1 * 16 + c]);
                    (prefix_from_bucket_index(p1, 1), children)
                })
                .collect();
            let mut l1_results = Vec::with_capacity(l1_groups.len());
            combine_child_refs_batch(&l1_groups, &mut l1_results);
            let next = Arc::make_mut(&mut level1);
            for (p1, summary) in dirty_l1.into_iter().zip(l1_results) {
                next[p1] = summary;
            }
        }

        UpperLevels {
            root: combine_children(NibblePath::empty(), &level1).to_root_hash(),
            level2,
            level1,
        }
    }

    /// Combines 4,096 depth-3 state anchors into the 16 depth-1 summaries (`0x0..=0xf`).
    pub fn combine_level3_to_level1(level3: &[SubtreeSummary]) -> [SubtreeSummary; 16] {
        debug_assert_eq!(level3.len(), 4096);
        let l2: [SubtreeSummary; 256] = std::array::from_fn(|p2| {
            let prefix = prefix_from_bucket_index(p2, 2);
            let base = p2 * 16;
            let children: &[SubtreeSummary; 16] =
                level3[base..base + 16].try_into().expect("16 l3 children");
            combine_children(prefix, children)
        });
        std::array::from_fn(|p1| {
            let prefix = prefix_from_bucket_index(p1, 1);
            let base = p1 * 16;
            let children: &[SubtreeSummary; 16] =
                l2[base..base + 16].try_into().expect("16 l2 children");
            combine_children(prefix, children)
        })
    }

    /// Incrementally update this cache in-place after a checkpoint publishes `new_root`,
    /// rebubbling ONLY the modified `D = 3` buckets!
    pub fn apply_committed_updates(
        &mut self,
        new_root: PageRef,
        updates: &[(usize, SubtreeSummary)],
    ) {
        self.physical_root = new_root;
        if updates.is_empty() {
            return;
        }
        let mut dirty_l2 = Vec::with_capacity(updates.len());
        for (idx, summary) in updates {
            self.level3[*idx] = summary.clone();
            dirty_l2.push(*idx >> 4);
        }
        dirty_l2.sort_unstable();
        dirty_l2.dedup();

        let mut dirty_l1 = Vec::with_capacity(16);
        {
            let l2_groups: Vec<(NibblePath, [&SubtreeSummary; 16])> = dirty_l2
                .iter()
                .map(|&p2| {
                    let prefix = prefix_from_bucket_index(p2, 2);
                    let base = p2 * 16;
                    let ch: [&SubtreeSummary; 16] = std::array::from_fn(|c| &self.level3[base + c]);
                    (prefix, ch)
                })
                .collect();
            let mut l2_out = Vec::with_capacity(l2_groups.len());
            combine_child_refs_batch(&l2_groups, &mut l2_out);
            for (&p2, summary) in dirty_l2.iter().zip(l2_out) {
                self.level2[p2] = summary;
                dirty_l1.push(p2 >> 4);
            }
        }
        dirty_l1.sort_unstable();
        dirty_l1.dedup();

        {
            let l1_groups: Vec<(NibblePath, [&SubtreeSummary; 16])> = dirty_l1
                .iter()
                .map(|&p1| {
                    let prefix = prefix_from_bucket_index(p1, 1);
                    let base = p1 * 16;
                    let ch: [&SubtreeSummary; 16] = std::array::from_fn(|c| &self.level2[base + c]);
                    (prefix, ch)
                })
                .collect();
            let mut l1_out = Vec::with_capacity(l1_groups.len());
            combine_child_refs_batch(&l1_groups, &mut l1_out);
            for (&p1, summary) in dirty_l1.iter().zip(l1_out) {
                self.level1[p1] = summary;
            }
        }
        self.root = combine_children(NibblePath::empty(), &self.level1);
    }
}

// =====================================================================
// On-Demand Yellow Paper Merkle Proof Generation & Independent Verification
// =====================================================================

/// Error returned when verifying an Ethereum Yellow Paper MPT proof.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ProofError {
    #[error("empty proof for non-empty root {0}")]
    EmptyProof(H256),
    #[error("proof node hash mismatch at depth {step}: expected {expected}, got {actual}")]
    HashMismatch {
        step: usize,
        expected: H256,
        actual: H256,
    },
    #[error("malformed proof RLP at depth {step}: {msg}")]
    MalformedRlp { step: usize, msg: String },
    #[error("unexpected proof termination at depth {step}")]
    TruncatedProof { step: usize },
}

/// Canonical Ethereum `eth_getProof` storage slot proof generated on demand from Format v2 pages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StorageProofV2 {
    pub slot: SlotHash,
    pub value: U256,
    /// RLP-encoded MPT nodes from the account's `storage_root` down to the slot leaf or exclusion node.
    pub proof: Vec<Vec<u8>>,
}

/// Canonical Ethereum `eth_getProof` account + storage proof generated on demand from Format v2 pages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccountProofV2 {
    pub account: AccountHash,
    pub state: Option<AccountState>,
    /// RLP-encoded MPT nodes from the block's `state_root` down to the account leaf or exclusion node.
    pub account_proof: Vec<Vec<u8>>,
    pub storage_proofs: Vec<StorageProofV2>,
}

/// Synthesize canonical Yellow Paper MPT proof RLP nodes from root (`depth = 0`) down to `target`
/// over a sorted flat `(64-nibble key, value_rlp)` slice.
///
/// Works for BOTH inclusion (`target` present) AND cryptographic non-existence (`target` absent)!
///
/// Returns an empty proof, which verifies against no root but the empty one, when the keys of
/// `entries` do not strictly ascend.
pub fn build_mpt_proof_from_sorted_flat(
    entries: &[(NibblePath, Vec<u8>)],
    target: &NibblePath,
) -> Vec<Vec<u8>> {
    ProofLeaves::new(entries)
        .map(|leaves| prove_in_sorted_flat(&leaves, target))
        .unwrap_or_default()
        .into_rlps()
}

/// Whether every key is greater than the one before it, so that none repeats.
fn strictly_ascending<K: Ord, V>(rows: &[(K, V)]) -> bool {
    rows.windows(2).all(|pair| pair[0].0 < pair[1].0)
}

/// Strictly ascending `(64-nibble key, value_rlp)` rows of one leaf bucket, for any number of
/// proofs that end in it. The leaves are hashed together once.
///
/// [`Self::new`] is the only way to get one. The proof builder relies on the order: it walks runs
/// of keys that share a nibble, and rows in any other order overrun a branch or never end.
pub(crate) struct ProofLeaves<'a, V> {
    entries: &'a [(NibblePath, V)],
    /// What the parent branch of each entry holds for it. Empty for a single entry, which has no
    /// parent branch in the bucket.
    refs: Vec<MptChildRef>,
}

impl<'a, V: AsRef<[u8]>> ProofLeaves<'a, V> {
    pub(crate) fn new(entries: &'a [(NibblePath, V)]) -> Result<Self, CodecError> {
        if !strictly_ascending(entries) {
            return Err(CodecError::MalformedRlp(
                "proof leaf entries are not strictly sorted",
            ));
        }
        let refs = if entries.len() > 1 {
            precompute_flat_leaf_refs_simd(entries)
        } else {
            Vec::new()
        };
        Ok(Self { entries, refs })
    }
}

/// [`build_mpt_proof_from_sorted_flat`] for callers that check the proof.
pub(crate) fn prove_in_sorted_flat<V: AsRef<[u8]>>(
    leaves: &ProofLeaves<'_, V>,
    target: &NibblePath,
) -> UncheckedProof {
    let mut out = UncheckedProof::default();
    if !leaves.entries.is_empty() {
        build_proof_recursive(leaves.entries, &leaves.refs, 0, target, true, &mut out.0);
    }
    out
}

/// An encoded trie node and the reference its parent holds, computed once from these very bytes.
#[derive(Clone)]
pub(crate) struct EncodedNode {
    rlp: Vec<u8>,
    node_ref: MptChildRef,
}

impl EncodedNode {
    fn new(rlp: Vec<u8>) -> Self {
        Self {
            node_ref: MptChildRef::from_node_rlp(&rlp),
            rlp,
        }
    }

    /// [`Self::new`] for every one of `rlps`, hashed together.
    fn batch(rlps: Vec<Vec<u8>>) -> impl Iterator<Item = Self> {
        let hashed: Vec<&[u8]> = rlps
            .iter()
            .map(Vec::as_slice)
            .filter(|rlp| rlp.len() >= 32)
            .collect();
        let mut hashes = vec![H256::ZERO; hashed.len()];
        keccak256_batch(&hashed, &mut hashes);
        let mut hashes = hashes.into_iter();
        rlps.into_iter().map(move |rlp| {
            // `hashes` holds one entry per node of 32 bytes or more, in order.
            let hash = (rlp.len() >= 32).then(|| hashes.next()).flatten();
            match hash {
                Some(hash) => Self {
                    node_ref: MptChildRef::Hash(hash),
                    rlp,
                },
                None => Self::new(rlp),
            }
        })
    }

    /// Whether the node is a proof node of its own. One shorter than 32 bytes is embedded in its
    /// parent, unless it is the root.
    fn stands_alone(&self, is_root: bool) -> bool {
        is_root || self.rlp.len() >= 32
    }
}

/// A proof as built from anchors and rows that may disagree. [`Self::check`] is how other modules
/// get at its nodes.
#[derive(Default)]
pub(crate) struct UncheckedProof(Vec<EncodedNode>);

/// Why a built proof must not be returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProofFault {
    /// Its first node hashes to this instead of the root it was built for.
    Root(H256),
    /// It leads elsewhere than from that root to the value reported with it.
    Inconsistent(&'static str),
}

impl UncheckedProof {
    fn into_rlps(self) -> Vec<Vec<u8>> {
        self.0.into_iter().map(|node| node.rlp).collect()
    }

    /// The nodes, once they lead from `root` to `target` and establish exactly `expected`: that
    /// RLP value, or absence. This is the walk of [`verify_mpt_proof`], with node hashes reused
    /// from encoding, and it allows no node past the proof's end.
    pub(crate) fn check(
        self,
        root: H256,
        target: &NibblePath,
        expected: Option<&[u8]>,
    ) -> Result<Vec<Vec<u8>>, ProofFault> {
        let nodes = &self.0;
        let walk = walk_mpt_proof(root, target, |step| {
            let node = nodes.get(step)?;
            let hash = match node.node_ref {
                MptChildRef::Hash(hash) => Some(hash),
                MptChildRef::Empty | MptChildRef::Inline { .. } => None,
            };
            Some((node.rlp.as_slice(), hash))
        })
        .map_err(|e| match e {
            ProofError::EmptyProof(_) => ProofFault::Root(EMPTY_TRIE_HASH),
            ProofError::HashMismatch {
                step: 0, actual, ..
            } => ProofFault::Root(actual),
            _ => ProofFault::Inconsistent("Merkle anchors and rows do not form one trie"),
        })?;
        if walk.nodes_used != nodes.len() {
            return Err(ProofFault::Inconsistent("proof has nodes past its end"));
        }
        if walk.value != expected {
            return Err(ProofFault::Inconsistent(
                "stored row differs from the value its proof commits to",
            ));
        }
        Ok(self.into_rlps())
    }
}

/// Append the nodes from `depth` towards `target` to `out` and return the reference to the first.
/// `leaf_refs` belong to `entries`, see [`ProofLeaves`].
fn build_proof_recursive<V: AsRef<[u8]>>(
    entries: &[(NibblePath, V)],
    leaf_refs: &[MptChildRef],
    depth: usize,
    target: &NibblePath,
    is_root: bool,
    out: &mut Vec<EncodedNode>,
) -> MptChildRef {
    if entries.len() == 1 {
        let leaf = EncodedNode::new(encode_leaf_rlp_vec(
            &entries[0].0.slice(depth, 64),
            entries[0].1.as_ref(),
        ));
        let leaf_ref = leaf.node_ref;
        if leaf.stands_alone(is_root) {
            out.push(leaf);
        }
        return leaf_ref;
    }

    let lcp = entries[0]
        .0
        .common_prefix_len(&entries[entries.len() - 1].0);

    let target_matches_prefix = (depth..lcp).all(|i| target.get(i) == entries[0].0.get(i));

    // Prove the child on the way to `target` first. Everything beside it only needs its reference,
    // so those siblings are hashed together.
    let mut sub_proof_nodes: Vec<EncodedNode> = Vec::new();
    let mut target_child = None;
    if target_matches_prefix && lcp < 64 {
        let nib = target.get(lcp);
        let on_path = |(key, _): &(NibblePath, V)| key.get(lcp) == nib;
        // The keys are distinct, so the first and the last one differ at `lcp`. A run that agrees
        // there is shorter than `entries`, and the recursion ends.
        if let Some(start) = entries.iter().position(on_path) {
            let run = entries[start..].iter().take_while(|entry| on_path(entry));
            let run = start..start + run.count();
            let child_ref = build_proof_recursive(
                &entries[run.clone()],
                &leaf_refs[run],
                lcp + 1,
                target,
                false,
                &mut sub_proof_nodes,
            );
            target_child = Some((nib as usize, child_ref));
        }
    }
    let branch = compute_branch_node_prehashed_inner(
        &|i| &entries[i].0,
        leaf_refs,
        0,
        entries.len(),
        lcp,
        target_child,
    );

    let branch = EncodedNode::new(encode_branch_rlp_vec(&branch.children));
    let branch_ref = branch.node_ref;

    if lcp > depth {
        let ext = EncodedNode::new(encode_extension_rlp_vec(
            &entries[0].0.slice(depth, lcp),
            branch_ref,
        ));
        let ext_ref = ext.node_ref;
        if ext.stands_alone(is_root) {
            out.push(ext);
        }
        if target_matches_prefix {
            if branch.stands_alone(false) {
                out.push(branch);
            }
            out.extend(sub_proof_nodes);
        }
        ext_ref
    } else {
        if branch.stands_alone(is_root) {
            out.push(branch);
        }
        out.extend(sub_proof_nodes);
        branch_ref
    }
}

/// Build an on-demand Ethereum Yellow Paper MPT proof for `target` combining the upper `D = 3`
/// anchor tree (`level3` 4,096 summaries) with the single target bucket's sorted flat entries!
///
/// Only scans **1 single bucket** (~1–2 co-located 4 KiB pages) instead of the entire state trie!
///
/// # Panics
///
/// If `level3` does not hold exactly 4,096 summaries.
pub fn build_mpt_proof_with_level3_anchors(
    level3: &[SubtreeSummary],
    target: &NibblePath,
    target_bucket_entries: &[(NibblePath, Vec<u8>)],
) -> Vec<Vec<u8>> {
    build_mpt_proof_with_level3_and_split_chain(level3, &[], target, target_bucket_entries)
}

/// Build an on-demand Ethereum Yellow Paper MPT proof for `target` combining `level3` (`D = 0..2`)
/// with a recursive `SplitBranch16` inline-child chain (`D = 3..=5`) and ONLY the final unsplit
/// leaf sub-bucket (`<= 20` rows = 1 single 4 KiB page even on 300M-account mainnet!).
///
/// Returns an empty proof, which verifies against no root but the empty one, when the anchors
/// and `leaf_entries` do not describe one trie.
///
/// # Panics
///
/// If `level3` does not hold exactly 4,096 summaries.
pub fn build_mpt_proof_with_level3_and_split_chain(
    level3: &[SubtreeSummary],
    split_chain: &[(usize, Arc<SplitChildren16>)],
    target: &NibblePath,
    leaf_entries: &[(NibblePath, Vec<u8>)],
) -> Vec<Vec<u8>> {
    assert_eq!(
        level3.len(),
        LEVEL3_BUCKETS,
        "level3 must hold one summary per depth-three bucket"
    );
    let (level2, level1) = upper_levels(level3);
    ProofLeaves::new(leaf_entries)
        .and_then(|leaves| {
            prove_through_upper_levels(
                &level1,
                &level2,
                level3,
                split_chain,
                target,
                &leaves,
                None,
            )
        })
        .unwrap_or_default()
        .into_rlps()
}

/// Depth-three buckets of the state trie.
const LEVEL3_BUCKETS: usize = 4096;

fn prove_through_upper_levels<V: AsRef<[u8]>>(
    level1: &[SubtreeSummary; 16],
    level2: &[SubtreeSummary],
    level3: &[SubtreeSummary],
    split_chain: &[(usize, Arc<SplitChildren16>)],
    target: &NibblePath,
    leaves: &ProofLeaves<'_, V>,
    shared: Option<&[OnceLock<EncodedNode>]>,
) -> Result<UncheckedProof, CodecError> {
    let b3 = bucket_index_from_path(target, 3);
    let b2 = b3 >> 4;
    let b1 = b2 >> 4;
    let mut out = UncheckedProof::default();
    emit_upper_proof(
        level1,
        level2,
        level3,
        0,
        0,
        b1,
        b2,
        b3,
        split_chain,
        target,
        leaves,
        true,
        shared,
        &mut out.0,
    )?;
    Ok(out)
}

/// Combine the 4,096 depth-three summaries into the 256 depth-two and 16 depth-one summaries,
/// hashing each level in one batch.
fn upper_levels(level3: &[SubtreeSummary]) -> (Vec<SubtreeSummary>, [SubtreeSummary; 16]) {
    let combine = |children: &[SubtreeSummary], depth: usize| {
        let groups: Vec<_> = children
            .as_chunks::<16>()
            .0
            .iter()
            .enumerate()
            .map(|(i, group)| (prefix_from_bucket_index(i, depth), group.each_ref()))
            .collect();
        let mut combined = Vec::new();
        combine_child_refs_batch(&groups, &mut combined);
        combined
    };
    let level2 = combine(level3, 2);
    let mut level1 = combine(&level2, 1).into_iter();
    let level1 = std::array::from_fn(|_| level1.next().unwrap_or_default());
    (level2, level1)
}

/// Branch nodes above the depth-three anchors: the root, 16 at depth one, 256 at depth two.
const UPPER_BRANCHES: usize = 1 + 16 + 256;

#[inline]
fn upper_branch_index(depth: usize, idx: usize) -> usize {
    match depth {
        0 => 0,
        1 => 1 + idx,
        _ => 17 + idx,
    }
}

/// RLP of the branch node whose 16 children sit at `child_depth`, encoded without cloning them.
/// Children that are leaves or extensions are hashed together.
fn encode_split_branch_rlp_direct(children: &SplitChildren16, child_depth: usize) -> Vec<u8> {
    encode_branch_rlp_vec(&resolve_split_children16_simd(children, child_depth).children)
}

/// [`encode_split_branch_rlp_direct`] for summaries, as a node.
fn encode_branch_over(children: &[SubtreeSummary; 16], child_depth: usize) -> EncodedNode {
    let mut branch = InlineBranchNode::default();
    for (i, ch) in children.iter().enumerate() {
        branch.children[i] = ch.to_child_ref(child_depth);
    }
    EncodedNode::new(encode_branch_rlp_vec(&branch.children))
}

/// The state trie above the 4,096 depth-three anchors of one state.
///
/// Levels one and two are combined once at construction. Proofs are byte-identical to
/// [`build_mpt_proof_with_level3_and_split_chain`] over the same `level3`.
pub(crate) struct UpperStateTrie {
    level3: Vec<SubtreeSummary>,
    level2: Vec<SubtreeSummary>,
    level1: [SubtreeSummary; 16],
    root_hash: H256,
    /// Upper branch nodes by [`upper_branch_index`], each encoded and hashed the first time a
    /// proof passes through it. Absent for a trie that serves a single proof.
    shared: Option<Vec<OnceLock<EncodedNode>>>,
}

impl UpperStateTrie {
    pub(crate) fn new(level3: Vec<SubtreeSummary>) -> Result<Self, CodecError> {
        if level3.len() != LEVEL3_BUCKETS {
            return Err(Self::MISSING_BUCKETS);
        }
        let (level2, level1) = upper_levels(&level3);
        let root_hash = combine_children(NibblePath::empty(), &level1).to_root_hash();
        Self::from_precomputed_levels(level3, level2, level1, root_hash)
    }

    /// The trie of levels that were already combined, without hashing anything.
    ///
    /// The caller vouches that `level2`, `level1` and `root_hash` were combined from `level3`. If
    /// they were not, proofs do not lead from the root to their value and fail
    /// [`UncheckedProof::check`].
    pub(crate) fn from_precomputed_levels(
        level3: Vec<SubtreeSummary>,
        level2: Vec<SubtreeSummary>,
        level1: [SubtreeSummary; 16],
        root_hash: H256,
    ) -> Result<Self, CodecError> {
        if level3.len() != LEVEL3_BUCKETS || level2.len() != LEVEL3_BUCKETS / 16 {
            return Err(Self::MISSING_BUCKETS);
        }
        Ok(Self {
            level3,
            level2,
            level1,
            root_hash,
            shared: None,
        })
    }

    const MISSING_BUCKETS: CodecError =
        CodecError::MalformedRlp("state trie needs one summary per depth-three bucket");

    /// Keep each upper branch node once a proof has used it, for tries that serve many proofs.
    pub(crate) fn sharing_nodes(mut self) -> Self {
        self.shared = Some((0..UPPER_BRANCHES).map(|_| OnceLock::new()).collect());
        self
    }

    #[inline]
    pub(crate) fn level3(&self) -> &[SubtreeSummary] {
        &self.level3
    }

    /// State root these anchors commit to.
    #[inline]
    pub(crate) fn root_hash(&self) -> H256 {
        self.root_hash
    }

    /// Proof for `target` through these upper levels, then `split_chain` and `leaf_entries`.
    pub(crate) fn prove(
        &self,
        split_chain: &[(usize, Arc<SplitChildren16>)],
        target: &NibblePath,
        leaf_entries: &[(NibblePath, Vec<u8>)],
    ) -> Result<UncheckedProof, CodecError> {
        prove_through_upper_levels(
            &self.level1,
            &self.level2,
            &self.level3,
            split_chain,
            target,
            &ProofLeaves::new(leaf_entries)?,
            self.shared.as_deref(),
        )
    }
}

/// Split-chain branch nodes of one storage trie, keyed by the node's prefix.
pub(crate) type SharedSplitNodes = HashMap<NibblePath, EncodedNode, FastBuildHasher>;

/// Encode every branch node on the `(target, split chain)` walks of one storage trie, each once,
/// and hash them all in one batch.
///
/// The walks must agree on the children under a prefix, as walks that share their anchor lookups
/// do. A level with a single child has no branch node and is left out.
pub(crate) fn prehash_split_chain_branches<'a>(
    walks: impl Iterator<Item = (NibblePath, &'a [(usize, Arc<SplitChildren16>)])>,
) -> SharedSplitNodes {
    let mut branches: HashMap<NibblePath, &SplitChildren16, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    for (target, chain) in walks {
        for (depth, children) in chain {
            if children.iter().filter(|child| !child.is_empty()).count() > 1 {
                branches.insert(target.slice(0, *depth), children);
            }
        }
    }
    let (prefixes, rlps): (Vec<NibblePath>, Vec<Vec<u8>>) = branches
        .into_iter()
        .map(|(prefix, children)| {
            let rlp = encode_split_branch_rlp_direct(children, prefix.len() + 1);
            (prefix, rlp)
        })
        .unzip();
    prefixes.into_iter().zip(EncodedNode::batch(rlps)).collect()
}

/// Build an on-demand Ethereum Yellow Paper MPT proof from root (`depth = 0`) down a recursive
/// `SplitBranch16` inline-child chain (`D = 0..=5`, e.g., 10M-slot USDT/WETH mega-contract
/// storage tries!) scanning ONLY the final unsplit leaf sub-bucket (`<= 20` slots = 1 single page!).
///
/// Returns an empty proof, which verifies against no root but the empty one, when `split_chain`
/// and `leaf_entries` do not describe one trie.
pub fn build_mpt_proof_with_split_chain(
    split_chain: &[(usize, Arc<SplitChildren16>)],
    target: &NibblePath,
    leaf_entries: &[(NibblePath, Vec<u8>)],
) -> Vec<Vec<u8>> {
    ProofLeaves::new(leaf_entries)
        .and_then(|leaves| prove_through_split_chain(split_chain, target, &leaves, None))
        .unwrap_or_default()
        .into_rlps()
}

/// Fallible [`build_mpt_proof_with_split_chain`]. Proofs in one trie can pass the same `shared`
/// from [`prehash_split_chain_branches`]. A branch node that is not in there is encoded on its own.
pub(crate) fn prove_through_split_chain<V: AsRef<[u8]>>(
    split_chain: &[(usize, Arc<SplitChildren16>)],
    target: &NibblePath,
    leaves: &ProofLeaves<'_, V>,
    shared: Option<&SharedSplitNodes>,
) -> Result<UncheckedProof, CodecError> {
    let mut out = UncheckedProof::default();
    if split_chain.is_empty() && leaves.entries.is_empty() {
        return Ok(out);
    }
    emit_split_chain_proof(
        split_chain,
        0,
        0,
        target,
        leaves,
        true,
        shared,
        &mut out.0,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn emit_split_chain_proof<V: AsRef<[u8]>>(
    split_chain: &[(usize, Arc<SplitChildren16>)],
    idx: usize,
    entry_depth: usize,
    target: &NibblePath,
    leaves: &ProofLeaves<'_, V>,
    is_root: bool,
    shared: Option<&SharedSplitNodes>,
    out: &mut Vec<EncodedNode>,
) -> Result<(), CodecError> {
    if idx >= split_chain.len() {
        // Callers only descend into a non-empty subtree.
        if leaves.entries.is_empty() {
            return Err(CodecError::MalformedRlp(
                "Merkle anchor covers keys but no row was found under it",
            ));
        }
        build_proof_recursive(leaves.entries, &leaves.refs, entry_depth, target, is_root, out);
        return Ok(());
    }

    let (cur_depth, ref children) = split_chain[idx];
    let mut non_empty = 0usize;
    let mut only_nib = 0usize;
    for (i, ch) in children.iter().enumerate() {
        if !matches!(ch, InlineChild::Empty) {
            non_empty += 1;
            only_nib = i;
        }
    }
    if non_empty == 0 {
        return Err(CodecError::MalformedRlp(
            "SplitBranch16 anchor without children",
        ));
    }

    let target_nib = target.get(cur_depth) as usize;

    if non_empty == 1 {
        // The branch sits deeper than this anchor, so no node is emitted at this depth.
        let only = children.get_summary(only_nib);
        if matches!(
            only,
            SubtreeSummary::SingleLeaf { .. } | SubtreeSummary::HashedSingleLeaf { .. }
        ) {
            return Err(CodecError::MalformedRlp(
                "SplitBranch16 anchor over a single leaf",
            ));
        }
        if only_nib == target_nib {
            return emit_split_chain_proof(
                split_chain,
                idx + 1,
                entry_depth,
                target,
                leaves,
                is_root,
                shared,
                out,
            );
        }
        return emit_last_node(&only, entry_depth, is_root, out);
    }

    let child_depth = cur_depth + 1;
    let branch = shared
        .and_then(|nodes| nodes.get(&target.slice(0, cur_depth)).cloned())
        .unwrap_or_else(|| {
            EncodedNode::new(encode_split_branch_rlp_direct(children, child_depth))
        });

    if cur_depth > entry_depth {
        let ext = EncodedNode::new(encode_extension_rlp_vec(
            &target.slice(entry_depth, cur_depth),
            branch.node_ref,
        ));
        if ext.stands_alone(is_root) {
            out.push(ext);
        }
        if branch.stands_alone(false) {
            out.push(branch);
        }
    } else if branch.stands_alone(is_root) {
        out.push(branch);
    }

    match children.get_summary(target_nib) {
        SubtreeSummary::Empty => Ok(()),
        leaf @ SubtreeSummary::SingleLeaf { .. } => emit_last_node(&leaf, child_depth, false, out),
        _ => emit_split_chain_proof(
            split_chain,
            idx + 1,
            child_depth,
            target,
            leaves,
            false,
            shared,
            out,
        ),
    }
}

/// Emit the leaf or extension node of `summary`, the last node of a proof whose target is that
/// leaf or leaves the trie there. Nodes shorter than 32 bytes are embedded in their parent.
fn emit_last_node(
    summary: &SubtreeSummary,
    entry_depth: usize,
    is_root: bool,
    out: &mut Vec<EncodedNode>,
) -> Result<(), CodecError> {
    let node = match summary {
        SubtreeSummary::SingleLeaf { key, value_rlp } => {
            encode_leaf_rlp_vec(&key.slice(entry_depth, 64).to_nibble_path(), value_rlp)
        }
        SubtreeSummary::BranchAt {
            branch_path,
            branch_ref,
        }
        | SubtreeSummary::SplitBranchAt {
            branch_path,
            branch_ref,
        }
        | SubtreeSummary::CoLocatedSplitBranchAt {
            branch_path,
            branch_ref,
        }
        | SubtreeSummary::SplitBranch16 {
            branch_path,
            branch_ref,
            ..
        } if branch_path.len() > entry_depth => encode_extension_rlp_vec(
            &branch_path
                .slice(entry_depth, branch_path.len())
                .to_nibble_path(),
            *branch_ref,
        ),
        _ => {
            return Err(CodecError::MalformedRlp(
                "Merkle anchor holds no leaf or extension to end the proof with",
            ));
        }
    };
    let node = EncodedNode::new(node);
    if node.stands_alone(is_root) {
        out.push(node);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_upper_proof<V: AsRef<[u8]>>(
    level1: &[SubtreeSummary; 16],
    level2: &[SubtreeSummary],
    level3: &[SubtreeSummary],
    cur_depth: usize,
    cur_idx: usize,
    b1: usize,
    b2: usize,
    b3: usize,
    split_chain: &[(usize, Arc<SplitChildren16>)],
    target: &NibblePath,
    leaves: &ProofLeaves<'_, V>,
    is_root: bool,
    shared: Option<&[OnceLock<EncodedNode>]>,
    out: &mut Vec<EncodedNode>,
) -> Result<(), CodecError> {
    let level = match cur_depth {
        0 => &level1[..],
        1 => level2,
        _ => level3,
    };
    let Some(children) = level.as_chunks::<16>().0.get(cur_idx) else {
        return Err(CodecError::MalformedRlp("state trie level too short"));
    };

    let mut non_empty = 0usize;
    let mut only_nib = 0usize;
    for (i, ch) in children.iter().enumerate() {
        if !matches!(ch, SubtreeSummary::Empty) {
            non_empty += 1;
            only_nib = i;
        }
    }
    // Only the root of an empty trie has no children: deeper calls follow a non-empty child.
    if non_empty == 0 {
        return Ok(());
    }
    if non_empty == 1 {
        let next_idx = cur_idx * 16 + only_nib;
        let on_target_path = match cur_depth {
            0 => next_idx == b1,
            1 => next_idx == b2,
            2 => next_idx == b3,
            _ => false,
        };
        if cur_depth < 2 && on_target_path {
            return emit_upper_proof(
                level1,
                level2,
                level3,
                cur_depth + 1,
                next_idx,
                b1,
                b2,
                b3,
                split_chain,
                target,
                leaves,
                is_root,
                shared,
                out,
            );
        }
        let start_depth = if is_root { 0 } else { cur_depth };
        if cur_depth == 2 && on_target_path {
            return emit_split_chain_proof(
                split_chain,
                0,
                start_depth,
                target,
                leaves,
                is_root,
                None,
                out,
            );
        }
        return emit_last_node(&children[only_nib], start_depth, is_root, out);
    }

    let branch_prefix = prefix_from_bucket_index(cur_idx, cur_depth);
    let child_depth = cur_depth + 1;
    let branch = match shared {
        Some(nodes) => nodes[upper_branch_index(cur_depth, cur_idx)]
            .get_or_init(|| encode_branch_over(children, child_depth))
            .clone(),
        None => encode_branch_over(children, child_depth),
    };

    if is_root && cur_depth > 0 {
        out.push(EncodedNode::new(encode_extension_rlp_vec(
            &branch_prefix,
            branch.node_ref,
        )));
        if branch.stands_alone(false) {
            out.push(branch);
        }
    } else if branch.stands_alone(is_root) {
        out.push(branch);
    }

    let target_nib = target.get(cur_depth) as usize;
    let child = &children[target_nib];
    if matches!(child, SubtreeSummary::Empty) {
        return Ok(());
    }

    let next_idx = cur_idx * 16 + target_nib;
    if cur_depth >= 2 {
        return emit_split_chain_proof(split_chain, 0, 3, target, leaves, false, None, out);
    }
    let branch_path = match child {
        SubtreeSummary::BranchAt { branch_path, .. }
        | SubtreeSummary::SplitBranchAt { branch_path, .. }
        | SubtreeSummary::CoLocatedSplitBranchAt { branch_path, .. }
        | SubtreeSummary::SplitBranch16 { branch_path, .. } => branch_path,
        SubtreeSummary::Empty
        | SubtreeSummary::SingleLeaf { .. }
        | SubtreeSummary::HashedSingleLeaf { .. } => {
            return emit_last_node(child, child_depth, false, out);
        }
    };
    if branch_path.len() == child_depth {
        return emit_upper_proof(
            level1,
            level2,
            level3,
            cur_depth + 1,
            next_idx,
            b1,
            b2,
            b3,
            split_chain,
            target,
            leaves,
            false,
            shared,
            out,
        );
    }
    let bp_np = branch_path.to_nibble_path();
    if branch_path.len() >= 3 && bucket_index_from_path(&bp_np, 3) == b3 {
        return emit_split_chain_proof(
            split_chain,
            0,
            child_depth,
            target,
            leaves,
            false,
            None,
            out,
        );
    }
    emit_last_node(child, child_depth, false, out)?;
    let target_matches_ext =
        (child_depth..branch_path.len()).all(|i| target.get(i) == branch_path.get(i));
    if branch_path.len() < 3 && target_matches_ext {
        return emit_upper_proof(
            level1,
            level2,
            level3,
            2,
            bucket_index_from_path(&bp_np, 2),
            b1,
            b2,
            b3,
            split_chain,
            target,
            leaves,
            false,
            shared,
            out,
        );
    }
    Ok(())
}

/// Independent Ethereum Yellow Paper MPT proof verifier.
///
/// Cryptographically verifies `proof` against `expected_root` for `key_64_nibbles`:
/// - Returns `Ok(Some(value_rlp))` for a valid inclusion proof.
/// - Returns `Ok(None)` for a valid non-existence (exclusion) proof.
/// - Returns `Err(ProofError)` if ANY hash, inline embedding, or RLP node is tampered with!
pub fn verify_mpt_proof(
    expected_root: H256,
    key_64_nibbles: &NibblePath,
    proof: &[Vec<u8>],
) -> Result<Option<Vec<u8>>, ProofError> {
    let walk = walk_mpt_proof(expected_root, key_64_nibbles, |step| {
        Some((proof.get(step)?.as_slice(), None))
    })?;
    Ok(walk.value.map(<[u8]>::to_vec))
}

/// What a proof establishes about its key.
struct ProofWalk<'a> {
    /// The value's RLP, or `None` for a proven absence.
    value: Option<&'a [u8]>,
    /// Leading proof nodes the walk went through. Any others prove nothing.
    nodes_used: usize,
}

/// [`verify_mpt_proof`] without copies. `node(i)` is the proof's node `i`, with its hash if the
/// caller computed it from these bytes. A node without one is hashed here.
fn walk_mpt_proof<'a>(
    expected_root: H256,
    key_64_nibbles: &NibblePath,
    node: impl Fn(usize) -> Option<(&'a [u8], Option<H256>)>,
) -> Result<ProofWalk<'a>, ProofError> {
    if expected_root == EMPTY_TRIE_HASH {
        return Ok(ProofWalk {
            value: None,
            nodes_used: 0,
        });
    }
    if node(0).is_none() {
        return Err(ProofError::EmptyProof(expected_root));
    }

    let mut step = 0usize;
    let mut key_pos = 0usize;
    let mut expected_hash = expected_root;
    let mut inline_node: Option<&[u8]> = None;

    loop {
        let node_rlp: &[u8] = if let Some(inline) = inline_node {
            inline
        } else {
            let Some((raw, hash)) = node(step) else {
                return Err(ProofError::TruncatedProof { step });
            };
            let actual = hash.unwrap_or_else(|| keccak256(raw));
            if actual != expected_hash {
                return Err(ProofError::HashMismatch {
                    step,
                    expected: expected_hash,
                    actual,
                });
            }
            step += 1;
            raw
        };
        let malformed = |msg: String| ProofError::MalformedRlp { step, msg };
        let decoded = |value| ProofWalk {
            value,
            nodes_used: step,
        };

        let (items, arity) = rlp_node_items(node_rlp).map_err(|e| malformed(e.to_string()))?;
        let child = match arity {
            17 => {
                if key_pos >= key_64_nibbles.len() {
                    let val = rlp_decode_bytes(items[16]).map_err(|e| malformed(e.to_string()))?;
                    return Ok(decoded((!val.is_empty()).then_some(val)));
                }
                let child = items[key_64_nibbles.get(key_pos) as usize];
                key_pos += 1;
                if child == [0x80] {
                    return Ok(decoded(None));
                }
                child
            }
            2 => {
                let hp = rlp_decode_bytes(items[0]).map_err(|e| malformed(e.to_string()))?;
                let Some((&first, packed)) = hp.split_first() else {
                    return Err(malformed("empty HP path".into()));
                };
                let flag = first >> 4;
                let is_leaf = matches!(flag, 2 | 3);
                let is_odd = matches!(flag, 1 | 3);
                if flag > 3 {
                    return Err(malformed("invalid HP flag".into()));
                }
                let path_len = usize::from(is_odd) + packed.len() * 2;
                let path_nibs = is_odd
                    .then_some(first & 0x0f)
                    .into_iter()
                    .chain(packed.iter().flat_map(|&b| [b >> 4, b & 0x0f]));
                let matches = key_pos + path_len <= key_64_nibbles.len()
                    && path_nibs
                        .enumerate()
                        .all(|(i, n)| key_64_nibbles.get(key_pos + i) == n);

                if is_leaf {
                    if matches && key_pos + path_len == key_64_nibbles.len() {
                        let val =
                            rlp_decode_bytes(items[1]).map_err(|e| malformed(e.to_string()))?;
                        return Ok(decoded(Some(val)));
                    }
                    return Ok(decoded(None));
                }

                if !matches {
                    return Ok(decoded(None));
                }
                key_pos += path_len;
                items[1]
            }
            _ => return Err(malformed(format!("invalid MPT node arity {arity}"))),
        };
        // A 32-byte child is the hash of the next proof node. A shorter one is that node itself.
        inline_node = match child {
            [0xa0, hash @ ..] if hash.len() == 32 => {
                expected_hash = H256(hash.try_into().expect("32 bytes"));
                None
            }
            _ => Some(child),
        };
    }
}

/// Items of an RLP list, each with its header, and how many it has. Only the first 17 are kept,
/// the most a trie node can have.
fn rlp_node_items(node: &[u8]) -> Result<([&[u8]; 17], usize), CodecError> {
    let mut rest = parse_rlp_list_payload(node)?;
    let mut items = [&[][..]; 17];
    let mut count = 0usize;
    while !rest.is_empty() {
        let (item, after) = rlp_split_item(rest)?;
        if let Some(slot) = items.get_mut(count) {
            *slot = item;
        }
        count += 1;
        rest = after;
    }
    Ok((items, count))
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Proves each of the 273 upper branch nodes has its own slot in `shared`: every index is in
    /// range, and two nodes share one only if they are the same node.
    #[kani::proof]
    fn kani_upper_branch_index_in_range_and_injective() {
        let node = || {
            let depth: usize = kani::any();
            let idx: usize = kani::any();
            kani::assume(depth <= 2 && idx < 1usize << (4 * depth));
            (depth, idx)
        };
        let (a, b) = (node(), node());
        let (slot_a, slot_b) = (upper_branch_index(a.0, a.1), upper_branch_index(b.0, b.1));
        assert!(slot_a < UPPER_BRANCHES && slot_b < UPPER_BRANCHES);
        assert_eq!(slot_a == slot_b, a == b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::FastBuildHasher;
    use crate::page::PageRef;
    use crate::{
        AccountHash, AccountState, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256, U256, keccak256,
    };

    /// Compare incremental upper levels with a full rebuild and with the older independent walk,
    /// over chains with deletions, empty deltas, repeated buckets and forks.
    #[test]
    fn incremental_upper_levels_match_full_rebuilds() {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |bound: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng % bound) as usize
        };
        let summary = |bucket: usize, tag: usize| {
            if tag.is_multiple_of(4) {
                return SubtreeSummary::Empty;
            }
            let mut key = keccak256(&tag.to_be_bytes()).0;
            key[0] = (bucket >> 4) as u8;
            key[1] = ((bucket << 4) as u8) | (key[1] & 0x0f);
            let account = AccountState { nonce: tag as u64, ..Default::default() };
            SubtreeSummary::SingleLeaf {
                key: CompactPath::from_h256(&H256(key)),
                value_rlp: SmallRlp::from_vec(account.encode_rlp()),
            }
        };
        let mut l3 = vec![SubtreeSummary::Empty; 4096];
        for _ in 0..200 {
            let bucket = next(4096);
            l3[bucket] = summary(bucket, next(1 << 30));
        }
        let cache = V2StateAnchorCache::from_level3(PageRef::new(0, 0), l3);
        type Base = HashMap<usize, SubtreeSummary, FastBuildHasher>;
        let mut chain: Vec<(Base, Option<UpperLevels>)> = vec![(Base::default(), None)];
        let mut repeated = 0;
        for step in 0..60 {
            // Mostly extend the newest state, sometimes fork an older one.
            let parent = if step % 7 == 6 { next(chain.len() as u64) } else { chain.len() - 1 };
            let (mut base, upper) = chain[parent].clone();
            let mut delta: Vec<(usize, SubtreeSummary)> = Vec::new();
            for _ in 0..[0, 1, 5, 40][next(4)] {
                let bucket = if next(3) == 0 { next(32) } else { next(4096) };
                repeated += usize::from(delta.iter().any(|(b, _)| *b == bucket));
                delta.push((bucket, summary(bucket, next(1 << 30))));
            }
            let levels = |parent: Option<&UpperLevels>| {
                cache.compute_upper_levels(
                    || base.iter().map(|(&b, s)| (b, s)),
                    |b| base.get(&b),
                    &delta,
                    parent.cloned(),
                )
            };
            let full = levels(None);
            assert_eq!(full.root, cache.compute_root_with_layered_overrides(&base, &delta));
            let got = levels(upper.as_ref());
            assert_eq!(got.root, full.root, "step {step}");
            assert_eq!(got.level2, full.level2, "step {step}");
            assert_eq!(got.level1, full.level1, "step {step}");
            base.extend(delta);
            chain.push((base, Some(got)));
        }
        assert!(repeated > 0);
    }

    /// Keep the references of a few nodes over random changes of their children, and compare them
    /// with a combine of all 16. The nodes sit where leaves are embedded, and where they are hashed.
    #[test]
    fn refreshed_branches_match_full_combines() {
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = |bound: usize| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng % bound as u64) as usize
        };
        struct Tracked {
            prefix: NibblePath,
            children: SplitChildren16,
            refs: BranchRefs,
            /// The children marked since the last refresh.
            marked: u16,
            collapsed: bool,
        }
        let seed = NibblePath::from_h256(&keccak256(b"prefix"));
        let mut nodes: Vec<Tracked> = [0, 2, 3, 7, 30, 59, 61]
            .map(|len| Tracked {
                prefix: seed.slice(0, len),
                children: SplitChildren16::default(),
                refs: BranchRefs::default(),
                marked: u16::MAX,
                collapsed: false,
            })
            .into();
        let (mut kinds, mut regrown, mut partial) = ([0usize; 9], 0, 0);
        for round in 0..3_000u32 {
            for node in &mut nodes {
                let depth = node.prefix.len() + 1;
                // Alternate between filling nodes and emptying them, which leaves few children.
                let draining = round / 40 % 2 == 1;
                for _ in 0..next(4) {
                    let nib = next(16);
                    let kind = if draining && next(8) != 0 { 0 } else { next(9) };
                    let tail = NibblePath::from_h256(&keccak256(&next(1 << 30).to_be_bytes()));
                    let mut path: Vec<u8> = (0..depth - 1).map(|i| node.prefix.get(i)).collect();
                    path.push(nib as u8);
                    path.extend((depth..64).map(|i| tail.get(i)));
                    let path = CompactPath::from_nibbles(&path).unwrap();
                    let deeper = path.slice(0, depth + next(64 - depth));
                    let hash = MptChildRef::Hash(keccak256(&[nib as u8, kind as u8]));
                    let small = MptChildRef::from_node_rlp(&[0xc2, nib as u8, 0x80]);
                    let leaf = |len: usize| SubtreeSummary::SingleLeaf {
                        key: path,
                        value_rlp: SmallRlp::from_vec(vec![nib as u8 + 1; len]),
                    };
                    let child = match kind {
                        0 => SubtreeSummary::Empty,
                        1 => leaf(1),
                        2 => leaf(33),
                        3 => leaf(100),
                        4 => leaf(250),
                        5 => SubtreeSummary::HashedSingleLeaf {
                            key: path,
                            leaf_hash: keccak256(&[nib as u8, 5, 5]),
                            child_depth: depth as u8,
                        },
                        6 => SubtreeSummary::BranchAt {
                            branch_path: path.slice(0, depth),
                            branch_ref: hash,
                        },
                        7 => SubtreeSummary::SplitBranchAt {
                            branch_path: deeper,
                            branch_ref: hash,
                        },
                        _ => SubtreeSummary::CoLocatedSplitBranchAt {
                            branch_path: deeper,
                            branch_ref: small,
                        },
                    };
                    kinds[kind] += 1;
                    node.children.set_compact_slot(nib, child, false);
                    node.refs.mark(nib);
                    node.marked |= 1 << nib;
                }
            }

            let mut expected = Vec::new();
            for node in &mut nodes {
                let (children, marked) = (&node.children, node.marked);
                let live = node.refs.live(|nib| {
                    assert!(marked >> nib & 1 != 0, "asked about a child that did not change");
                    children[nib].is_empty()
                });
                let count = (0..16).filter(|&nib| !children[nib].is_empty()).count();
                assert_eq!(live.count_ones() as usize, count);
                if count >= 2 {
                    regrown += usize::from(node.collapsed);
                    expected.push(combine_split_children16(node.prefix, children));
                } else {
                    node.collapsed = node.marked != u16::MAX;
                }
            }
            let live = |n: &Tracked| n.children.iter().filter(|c| !c.is_empty()).count();
            let branches = nodes.iter_mut().filter(|n| live(n) >= 2);
            let got = refresh_branches(branches.map(|node| {
                let (children, marked) = (&node.children, std::mem::take(&mut node.marked));
                node.collapsed = false;
                partial += usize::from(marked.count_ones() < 16);
                let child = move |nib: usize| {
                    assert!(marked >> nib & 1 != 0, "encoded a child that did not change");
                    children.view(nib)
                };
                (node.prefix.len() + 1, &mut node.refs, child)
            }));
            assert_eq!(got.len(), expected.len());
            for (got, expected) in got.into_iter().zip(expected) {
                let SubtreeSummary::BranchAt { branch_ref, .. } = expected else {
                    panic!("two children always make a branch");
                };
                assert_eq!(got, branch_ref, "round {round}");
            }
            for node in nodes.iter().filter(|n| n.marked == 0) {
                let depth = node.prefix.len() + 1;
                let summaries = node.children.to_summary_array();
                for (nib, child) in summaries.iter().enumerate() {
                    assert_eq!(node.refs.fresh(nib), Some(child.to_child_ref(depth)));
                }
                // The upper levels of the state trie pass summaries instead of slots.
                let mut refs = BranchRefs::default();
                let child = |nib: usize| summaries[nib].view();
                refresh_branches(std::iter::once((depth, &mut refs, child)));
                assert_eq!(refs.refs, node.refs.refs);
            }
        }
        assert!(kinds.iter().all(|&n| n > 500), "{kinds:?}");
        assert!(regrown > 100 && partial > 5_000, "{regrown} {partial}");
    }

    /// Keys with chosen leading nibbles, so tries can collapse at any upper level.
    fn key_with_nibbles(seed: u64, nibbles: &[u8]) -> H256 {
        let mut h = keccak256(&seed.to_be_bytes());
        for (i, &n) in nibbles.iter().enumerate() {
            let b = &mut h.0[i / 2];
            *b = if i % 2 == 0 {
                (n << 4) | (*b & 0x0f)
            } else {
                (*b & 0xf0) | n
            };
        }
        h
    }

    #[test]
    fn upper_state_trie_matches_per_call_builder_and_flat_proofs() {
        let random = |n: u64, salt: u64| -> Vec<H256> {
            (0..n)
                .map(|i| keccak256(&(salt << 32 | i).to_be_bytes()))
                .collect()
        };
        let shapes: Vec<Vec<H256>> = vec![
            vec![],
            vec![key_with_nibbles(1, &[])],
            vec![
                key_with_nibbles(1, &[1, 2, 3, 4]),
                key_with_nibbles(2, &[1, 2, 3, 5]),
            ],
            vec![key_with_nibbles(1, &[1]), key_with_nibbles(2, &[9])],
            vec![key_with_nibbles(1, &[4, 1]), key_with_nibbles(2, &[4, 2])],
            vec![
                key_with_nibbles(1, &[4, 1, 7]),
                key_with_nibbles(2, &[4, 1, 8]),
            ],
            vec![
                key_with_nibbles(1, &[4, 1, 7]),
                key_with_nibbles(2, &[4, 1, 8]),
                key_with_nibbles(3, &[4, 2]),
            ],
            (0..30)
                .map(|i| key_with_nibbles(i, &[0xa, 0xb, 0xc]))
                .collect(),
            (0..30).map(|i| key_with_nibbles(i, &[0xa, 0xb])).collect(),
            random(3, 1),
            random(60, 2),
            random(5000, 3),
        ];
        for keys in shapes {
            let mut accounts: Vec<(NibblePath, AccountState)> = keys
                .iter()
                .enumerate()
                .map(|(i, k)| {
                    let state = AccountState {
                        nonce: i as u64 + 1,
                        ..Default::default()
                    };
                    (NibblePath::from_h256(k), state)
                })
                .collect();
            accounts.sort_by_key(|(p, _)| *p);
            accounts.dedup_by_key(|(p, _)| *p);
            let mut level3 = vec![SubtreeSummary::Empty; 4096];
            for bucket in accounts
                .chunk_by(|a, b| bucket_index_from_path(&a.0, 3) == bucket_index_from_path(&b.0, 3))
            {
                level3[bucket_index_from_path(&bucket[0].0, 3)] =
                    compute_summary_from_sorted_accounts(bucket);
            }
            let flat: Vec<(NibblePath, Vec<u8>)> =
                accounts.iter().map(|(p, s)| (*p, s.encode_rlp())).collect();
            let root = compute_root_from_sorted_flat(&flat);

            let mut targets: Vec<H256> = keys.iter().take(200).copied().collect();
            targets.extend(random(20, 99));
            for (i, k) in keys.iter().take(20).enumerate() {
                for depth in 0..5 {
                    let mut nibbles: Vec<u8> = (0..depth)
                        .map(|d| NibblePath::from_h256(k).get(d))
                        .collect();
                    nibbles.push((NibblePath::from_h256(k).get(depth) + 1) % 16);
                    targets.push(key_with_nibbles(1000 + i as u64, &nibbles));
                }
            }

            let upper = UpperStateTrie::new(level3.clone()).unwrap();
            assert_eq!(upper.root_hash(), root);
            let sharing = UpperStateTrie::new(level3.clone()).unwrap().sharing_nodes();
            // Combine each node on its own, which the batches of `upper_levels` have to match.
            let one_by_one = |children: &[SubtreeSummary], depth: usize| -> Vec<SubtreeSummary> {
                let groups = children.as_chunks::<16>().0.iter().enumerate();
                groups
                    .map(|(i, ch)| combine_children(prefix_from_bucket_index(i, depth), ch))
                    .collect()
            };
            let level2 = one_by_one(&level3, 2);
            let level1: [SubtreeSummary; 16] = one_by_one(&level2, 1).try_into().unwrap();
            assert_eq!(upper.level2, level2);
            assert_eq!(upper.level1, level1);
            let combined_before =
                UpperStateTrie::from_precomputed_levels(level3.clone(), level2, level1, root)
                    .unwrap();
            // Repeated proofs reuse the branch nodes the earlier ones encoded.
            for _ in 0..2 {
                for t in &targets {
                    let target = NibblePath::from_h256(t);
                    let b3 = bucket_index_from_path(&target, 3);
                    let bucket: Vec<(NibblePath, Vec<u8>)> = flat
                        .iter()
                        .filter(|(p, _)| bucket_index_from_path(p, 3) == b3)
                        .cloned()
                        .collect();
                    let expected =
                        build_mpt_proof_with_level3_and_split_chain(&level3, &[], &target, &bucket);
                    let value = flat
                        .binary_search_by_key(&target, |(p, _)| *p)
                        .ok()
                        .map(|i| flat[i].1.clone());
                    for upper in [&upper, &sharing, &combined_before] {
                        let prove = || upper.prove(&[], &target, &bucket).unwrap();
                        assert_eq!(
                            prove().check(root, &target, value.as_deref()).unwrap(),
                            expected
                        );
                        // The same nodes under another root, or with another value, are refused.
                        let elsewhere = H256([0x44; 32]);
                        assert_eq!(
                            prove().check(elsewhere, &target, value.as_deref()),
                            Err(ProofFault::Root(root))
                        );
                        let other = if value.is_some() {
                            None
                        } else {
                            Some(&[1u8][..])
                        };
                        assert!(matches!(
                            prove().check(root, &target, other),
                            Err(ProofFault::Inconsistent(_))
                        ));
                    }
                    assert_eq!(build_mpt_proof_from_sorted_flat(&flat, &target), expected);
                    assert_eq!(verify_mpt_proof(root, &target, &expected).unwrap(), value);
                }
            }
        }
    }

    #[test]
    fn anchors_that_do_not_form_a_trie_yield_no_proof() {
        let key = |nibbles: &[u8]| NibblePath::from_h256(&key_with_nibbles(7, nibbles));
        let leaf_key = CompactPath::from_mpt_path(key(&[5]));
        let leaf = SubtreeSummary::SingleLeaf {
            key: leaf_key,
            value_rlp: SmallRlp::from_vec(vec![1]),
        };
        let hashed = SubtreeSummary::HashedSingleLeaf {
            key: leaf_key,
            leaf_hash: H256([7; 32]),
            child_depth: 1,
        };
        let chain_of = |child: SubtreeSummary| {
            let mut children = SplitChildren16::empty();
            children.set_slot(5, child);
            vec![(0usize, Arc::new(children))]
        };
        let rows = [(key(&[5]), vec![1u8])];
        for (what, child) in [
            ("no child", SubtreeSummary::Empty),
            ("one leaf", leaf),
            ("one hashed leaf", hashed),
        ] {
            let chain = chain_of(child);
            for target in [key(&[5]), key(&[6])] {
                for rows in [&rows[..], &[]] {
                    assert!(
                        ProofLeaves::new(rows)
                            .and_then(|leaves| {
                                prove_through_split_chain(&chain, &target, &leaves, None)
                            })
                            .is_err(),
                        "{what}"
                    );
                    assert!(build_mpt_proof_with_split_chain(&chain, &target, rows).is_empty());
                }
            }
        }

        // An anchor over keys whose rows are missing.
        let flat: Vec<(NibblePath, Vec<u8>)> = (0..4u8).map(|i| (key(&[5, i]), vec![1])).collect();
        let lcp = SubtreeSummary::BranchAt {
            branch_path: CompactPath::from_mpt_path(flat[0].0.slice(0, 1)),
            branch_ref: MptChildRef::Hash(H256([9; 32])),
        };
        let chain = chain_of(lcp);
        let prove = |rows| {
            let leaves = ProofLeaves::new(rows).unwrap();
            prove_through_split_chain(&chain, &flat[0].0, &leaves, None)
        };
        assert!(prove(&flat).is_ok());
        assert!(prove(&[]).is_err());
    }

    #[test]
    fn upper_state_trie_needs_every_bucket() {
        let empty = |len| vec![SubtreeSummary::Empty; len];
        let precomputed = |level3, level2| {
            let level1 = std::array::from_fn(|_| SubtreeSummary::Empty);
            UpperStateTrie::from_precomputed_levels(
                empty(level3),
                empty(level2),
                level1,
                EMPTY_TRIE_HASH,
            )
        };
        for len in [0, 1, 4095, 4097] {
            assert!(UpperStateTrie::new(empty(len)).is_err());
            assert!(precomputed(len, 256).is_err());
        }
        for len in [0, 16, 255, 257, 4096] {
            assert!(precomputed(4096, len).is_err());
        }
        assert!(precomputed(4096, 256).is_ok());
        let empty = UpperStateTrie::new(vec![SubtreeSummary::Empty; 4096]).unwrap();
        assert_eq!(empty.root_hash(), EMPTY_TRIE_HASH);
        let target = NibblePath::from_h256(&H256([3; 32]));
        let proof = || empty.prove(&[], &target, &[]).unwrap();
        assert_eq!(proof().check(EMPTY_TRIE_HASH, &target, None), Ok(vec![]));
        assert_eq!(
            proof().check(H256([1; 32]), &target, None),
            Err(ProofFault::Root(EMPTY_TRIE_HASH))
        );
    }

    /// The proof builder that hashes one node at a time, kept as the reference for the batched one.
    mod scalar {
        use super::super::*;

        pub(super) fn compute_branch_ref_sorted(entries: &[(NibblePath, Vec<u8>)], branch_depth: usize) -> MptChildRef {
            let mut branch = InlineBranchNode::default();
            let mut i = 0usize;
            let n = entries.len();
            while i < n {
                let nib = entries[i].0.get(branch_depth) as usize;
                let start = i;
                i += 1;
                while i < n && entries[i].0.get(branch_depth) as usize == nib {
                    i += 1;
                }
                let sub = &entries[start..i];
                branch.children[nib] = if sub.len() == 1 {
                    encode_leaf_mpt_ref(&sub[0].0.slice(branch_depth + 1, 64), &sub[0].1)
                } else {
                    let sub_lcp = sub[0].0.common_prefix_len(&sub[sub.len() - 1].0);
                    let sub_branch = compute_branch_ref_sorted(sub, sub_lcp);
                    if sub_lcp > branch_depth + 1 {
                        encode_extension_mpt_ref(&sub[0].0.slice(branch_depth + 1, sub_lcp), sub_branch)
                    } else {
                        sub_branch
                    }
                };
            }
            branch.compute_mpt_ref()
        }

        pub(super) fn build_proof_recursive(
            entries: &[(NibblePath, Vec<u8>)],
            depth: usize,
            target: &NibblePath,
            is_root: bool,
            out: &mut Vec<EncodedNode>,
        ) -> MptChildRef {
            if entries.len() == 1 {
                let leaf = EncodedNode::new(encode_leaf_rlp_vec(
                    &entries[0].0.slice(depth, 64),
                    &entries[0].1,
                ));
                let leaf_ref = leaf.node_ref;
                if leaf.stands_alone(is_root) {
                    out.push(leaf);
                }
                return leaf_ref;
            }

            let lcp = entries[0]
                .0
                .common_prefix_len(&entries[entries.len() - 1].0);

            let target_matches_prefix = (depth..lcp).all(|i| target.get(i) == entries[0].0.get(i));

            let mut branch = InlineBranchNode::default();
            let mut sub_proof_nodes: Vec<EncodedNode> = Vec::new();
            let target_nib = if target_matches_prefix && lcp < 64 {
                Some(target.get(lcp) as usize)
            } else {
                None
            };

            let mut i = 0usize;
            let n = entries.len();
            while i < n {
                let nib = entries[i].0.get(lcp) as usize;
                let start = i;
                i += 1;
                while i < n && entries[i].0.get(lcp) as usize == nib {
                    i += 1;
                }
                let sub = &entries[start..i];
                if Some(nib) == target_nib {
                    branch.children[nib] =
                        build_proof_recursive(sub, lcp + 1, target, false, &mut sub_proof_nodes);
                } else {
                    branch.children[nib] = if sub.len() == 1 {
                        encode_leaf_mpt_ref(&sub[0].0.slice(lcp + 1, 64), &sub[0].1)
                    } else {
                        let sub_lcp = sub[0].0.common_prefix_len(&sub[sub.len() - 1].0);
                        let sub_b = compute_branch_ref_sorted(sub, sub_lcp);
                        if sub_lcp > lcp + 1 {
                            encode_extension_mpt_ref(&sub[0].0.slice(lcp + 1, sub_lcp), sub_b)
                        } else {
                            sub_b
                        }
                    };
                }
            }

            let branch = EncodedNode::new(encode_branch_rlp_vec(&branch.children));
            let branch_ref = branch.node_ref;

            if lcp > depth {
                let ext = EncodedNode::new(encode_extension_rlp_vec(
                    &entries[0].0.slice(depth, lcp),
                    branch_ref,
                ));
                let ext_ref = ext.node_ref;
                if ext.stands_alone(is_root) {
                    out.push(ext);
                }
                if target_matches_prefix {
                    if branch.stands_alone(false) {
                        out.push(branch);
                    }
                    out.extend(sub_proof_nodes);
                }
                ext_ref
            } else {
                if branch.stands_alone(is_root) {
                    out.push(branch);
                }
                out.extend(sub_proof_nodes);
                branch_ref
            }
        }

        pub(super) fn prove(entries: &[(NibblePath, Vec<u8>)], target: &NibblePath) -> Vec<Vec<u8>> {
            let mut out = UncheckedProof::default();
            if !entries.is_empty() {
                build_proof_recursive(entries, 0, target, true, &mut out.0);
            }
            out.into_rlps()
        }
    }

    type Rows = Vec<(NibblePath, Vec<u8>)>;
    type Chain = Vec<(usize, Arc<SplitChildren16>)>;

    /// Sorted keys of several shapes: spread out, sharing prefixes of many lengths, and differing
    /// only at the end, where leaves and branches are shorter than 32 bytes.
    fn key_sets() -> Vec<Vec<NibblePath>> {
        let mut sets: Vec<Vec<H256>> = [1u64, 2, 3, 7, 8, 9, 17, 20, 40, 300]
            .iter()
            .map(|&n| (0..n).map(|i| keccak256(&(n << 32 | i).to_be_bytes())).collect())
            .collect();
        for lead in 1..=6usize {
            let lead: Vec<u8> = (0..lead as u8).map(|i| i + 3).collect();
            sets.push((0..20).map(|i| key_with_nibbles(i, &lead)).collect());
            sets.push(
                (0..30)
                    .map(|i| key_with_nibbles(i, &lead[..i as usize % (lead.len() + 1)]))
                    .collect(),
            );
        }
        for count in [2u8, 5, 40] {
            let base = keccak256(&[count]);
            let mut ends: Vec<H256> = (0..count)
                .map(|i| {
                    let mut key = base;
                    key.0[31] = i.wrapping_mul(7);
                    key
                })
                .collect();
            sets.push(ends.clone());
            ends.extend((0..20u64).map(|i| keccak256(&i.to_be_bytes())));
            sets.push(ends);
        }
        sets.into_iter()
            .map(|set| {
                let mut keys: Vec<_> = set.iter().map(NibblePath::from_h256).collect();
                keys.sort();
                keys.dedup();
                keys
            })
            .collect()
    }

    /// One-byte values give short leaves, 33-byte ones the longest storage leaves.
    fn slot_rows(keys: &[NibblePath], wide: usize) -> Rows {
        let value = |i: usize| match i % 3 {
            _ if wide == 0 => vec![1 + (i % 100) as u8],
            0 if wide == 1 => vec![1 + (i % 100) as u8],
            _ => {
                let mut rlp = vec![0xa0];
                rlp.extend_from_slice(&keccak256(&i.to_be_bytes()).0);
                rlp
            }
        };
        keys.iter().enumerate().map(|(i, k)| (*k, value(i))).collect()
    }

    /// Every key and, next to some, keys that leave the trie at each depth.
    fn targets_around(keys: &[NibblePath]) -> Vec<NibblePath> {
        let mut targets: Vec<NibblePath> = keys.iter().step_by(1 + keys.len() / 40).copied().collect();
        for key in keys.iter().step_by(1 + keys.len() / 4) {
            for depth in (0..8).chain([30, 61, 62, 63]) {
                let mut nibbles: Vec<u8> = (0..64).map(|i| key.get(i)).collect();
                nibbles[depth] = (nibbles[depth] + 1) % 16;
                targets.push(NibblePath::from_nibbles(&nibbles).unwrap());
            }
        }
        targets
    }

    fn assert_proves(root: H256, rows: &[(NibblePath, Vec<u8>)], target: &NibblePath, proof: &[Vec<u8>]) {
        let value = rows.binary_search_by_key(target, |(key, _)| *key).ok();
        assert_eq!(
            verify_mpt_proof(root, target, proof).unwrap(),
            value.map(|i| rows[i].1.clone())
        );
    }

    #[test]
    fn batched_bucket_proofs_match_the_scalar_reference() {
        let (mut proofs, mut embedded) = (0, 0);
        for keys in key_sets() {
            for wide in 0..3 {
                let rows = slot_rows(&keys, wide);
                let lcp = keys[0].common_prefix_len(&keys[keys.len() - 1]);
                let root = if rows.len() > 1 {
                    let expected = scalar::compute_branch_ref_sorted(&rows, lcp);
                    let SubtreeSummary::BranchAt { branch_ref, .. } =
                        compute_summary_from_sorted_flat(&rows)
                    else {
                        panic!("several rows make a branch");
                    };
                    assert_eq!(branch_ref, expected);
                    compute_root_from_sorted_flat(&rows)
                } else {
                    keccak256(&encode_leaf_rlp_vec(&rows[0].0, &rows[0].1))
                };
                let leaves = ProofLeaves::new(&rows).unwrap();
                let inline: Vec<_> = rows
                    .iter()
                    .map(|(key, rlp)| (*key, SmallRlp::from_slice(rlp)))
                    .collect();
                let inline = ProofLeaves::new(&inline).unwrap();
                embedded += leaves
                    .refs
                    .iter()
                    .filter(|leaf| matches!(leaf, MptChildRef::Inline { .. }))
                    .count();
                for target in targets_around(&keys) {
                    let expected = scalar::prove(&rows, &target);
                    assert_eq!(prove_in_sorted_flat(&leaves, &target).into_rlps(), expected);
                    assert_eq!(prove_in_sorted_flat(&inline, &target).into_rlps(), expected);
                    assert_eq!(build_mpt_proof_from_sorted_flat(&rows, &target), expected);
                    assert_proves(root, &rows, &target, &expected);
                    proofs += 1;
                }
            }
        }
        assert!(proofs > 2_000 && embedded > 50, "{proofs} {embedded}");
    }

    /// The branches of `rows` on the way to `target` down to `max_depth`, as split anchors hold
    /// them, and the rows of the bucket below.
    fn split_chain_to(
        rows: &[(NibblePath, Vec<u8>)],
        target: &NibblePath,
        max_depth: usize,
        prehashed_leaves: bool,
    ) -> (Chain, Rows) {
        let under = |prefix: &NibblePath| -> Rows {
            let depth = prefix.len();
            rows.iter().filter(|(key, _)| key.slice(0, depth) == *prefix).cloned().collect()
        };
        let mut chain = Vec::new();
        for depth in 0..=max_depth {
            let mut children: [SubtreeSummary; 16] = std::array::from_fn(|nib| {
                let mut nibbles: Vec<u8> = (0..depth).map(|i| target.get(i)).collect();
                nibbles.push(nib as u8);
                let prefix = NibblePath::from_nibbles(&nibbles).unwrap();
                compute_summary_from_sorted_flat(&under(&prefix))
            });
            // A split anchor covers at least two keys.
            if children.iter().all(|child| {
                matches!(child, SubtreeSummary::Empty | SubtreeSummary::SingleLeaf { .. })
            }) && children.iter().filter(|child| **child != SubtreeSummary::Empty).count() < 2
            {
                break;
            }
            for child in &mut children {
                let child_ref = child.to_child_ref(depth + 1);
                if let &mut SubtreeSummary::SingleLeaf { key, .. } = child
                    && let MptChildRef::Hash(leaf_hash) = child_ref
                    && prehashed_leaves
                {
                    *child = SubtreeSummary::HashedSingleLeaf {
                        key,
                        leaf_hash,
                        child_depth: depth as u8 + 1,
                    };
                }
            }
            let next = children[target.get(depth) as usize].clone();
            chain.push((depth, Arc::new(SplitChildren16::from_array(children))));
            match next {
                SubtreeSummary::Empty | SubtreeSummary::SingleLeaf { .. } => {
                    return (chain, Vec::new());
                }
                SubtreeSummary::HashedSingleLeaf { .. } => break,
                _ => {}
            }
        }
        let depth = chain.last().map_or(0, |(depth, _)| depth + 1);
        (chain, under(&target.slice(0, depth)))
    }

    #[test]
    fn prehashed_split_chains_match_single_proofs_and_the_scalar_reference() {
        let (mut proofs, mut reused) = (0, 0);
        for keys in key_sets() {
            let rows = slot_rows(&keys, 1);
            let root = compute_root_from_sorted_flat(&rows);
            let targets = targets_around(&keys);
            for (max_depth, prehashed_leaves) in (0..=5).flat_map(|d| [(d, false), (d, true)]) {
                let chains: Vec<_> = targets
                    .iter()
                    .map(|target| split_chain_to(&rows, target, max_depth, prehashed_leaves))
                    .collect();
                let walks = || {
                    let chains = chains.iter().map(|(chain, _)| chain.as_slice());
                    targets.iter().copied().zip(chains)
                };
                let shared = prehash_split_chain_branches(walks());
                // Exactly the levels with a branch node are in there, encoded as before.
                let mut expected = SharedSplitNodes::with_hasher(FastBuildHasher);
                for (target, chain) in walks() {
                    for (depth, children) in chain {
                        let summaries = children.to_summary_array();
                        let live = summaries.iter().filter(|c| **c != SubtreeSummary::Empty);
                        if live.count() > 1 {
                            let node = encode_branch_over(&summaries, depth + 1);
                            expected.insert(target.slice(0, *depth), node);
                        }
                    }
                }
                assert_eq!(shared.len(), expected.len());
                for (prefix, node) in &expected {
                    assert_eq!(shared[prefix].rlp, node.rlp);
                    assert_eq!(shared[prefix].node_ref, node.node_ref);
                }
                // Marked nodes show that a proof takes its branches from the map.
                let mut marked = shared.clone();
                marked.values_mut().for_each(|node| node.rlp.push(0xee));

                for (target, (chain, bucket)) in targets.iter().zip(&chains) {
                    let expected = scalar::prove(&rows, target);
                    let leaves = ProofLeaves::new(bucket).unwrap();
                    let prove = |shared| {
                        prove_through_split_chain(chain, target, &leaves, shared)
                            .unwrap()
                            .into_rlps()
                    };
                    assert_eq!(prove(None), expected);
                    assert_eq!(prove(Some(&shared)), expected);
                    assert_proves(root, &rows, target, &expected);
                    let levels = chain
                        .iter()
                        .filter_map(|(depth, _)| shared.get(&target.slice(0, *depth)))
                        .filter(|node| node.rlp.len() >= 32)
                        .count();
                    let from_map = prove(Some(&marked));
                    let taken = from_map.iter().filter(|rlp| rlp.last() == Some(&0xee)).count();
                    assert_eq!(taken, levels, "a branch node was encoded again");
                    proofs += 1;
                    reused += taken;
                }
            }
        }
        assert!(proofs > 5_000 && reused > 5_000, "{proofs} {reused}");
    }

    #[test]
    fn split_branches_encode_like_their_summaries() {
        // Every kind of child, at depths where leaves and extensions are embedded and hashed.
        let mut seen = std::collections::BTreeMap::<&str, usize>::new();
        for seed in 0..4_000u64 {
            let random = keccak256(&seed.to_be_bytes()).0;
            let child_depth = 1 + usize::from(random[0]) % 62;
            let mut children = SplitChildren16::empty();
            for nib in 0..16usize {
                let bytes = keccak256(&[&random[..], &[nib as u8]].concat());
                let key = CompactPath::from_h256(&bytes);
                let longer = 1 + usize::from(bytes.0[1]) % (64 - child_depth);
                let branch_path = key.slice(0, child_depth + if seed % 2 == 0 { 0 } else { longer });
                let branch_ref = if bytes.0[2].is_multiple_of(2) {
                    MptChildRef::Hash(bytes)
                } else {
                    MptChildRef::from_node_rlp(&encode_leaf_rlp_vec(
                        &NibblePath::from_nibbles(&[1, 2, 3]).unwrap(),
                        &bytes.0[..1 + usize::from(bytes.0[3]) % 20],
                    ))
                };
                let value_rlp = match bytes.0[4] % 3 {
                    0 => vec![0x7f],
                    1 => bytes.0.to_vec(),
                    _ => bytes.0.repeat(1 + usize::from(bytes.0[5]) % 7),
                };
                let child = match bytes.0[0] % 7 {
                    0 => SubtreeSummary::Empty,
                    1 | 2 => SubtreeSummary::SingleLeaf {
                        key,
                        value_rlp: SmallRlp::from_vec(value_rlp),
                    },
                    3 => SubtreeSummary::HashedSingleLeaf {
                        key,
                        leaf_hash: bytes,
                        child_depth: child_depth as u8,
                    },
                    4 => SubtreeSummary::BranchAt { branch_path, branch_ref },
                    5 => SubtreeSummary::SplitBranchAt { branch_path, branch_ref },
                    _ => SubtreeSummary::CoLocatedSplitBranchAt { branch_path, branch_ref },
                };
                let kind = match (&child, child.to_child_ref(child_depth)) {
                    (SubtreeSummary::Empty, _) => "empty",
                    (SubtreeSummary::SingleLeaf { .. }, MptChildRef::Hash(_)) => "hashed leaf",
                    (SubtreeSummary::SingleLeaf { .. }, _) => "embedded leaf",
                    (SubtreeSummary::HashedSingleLeaf { .. }, _) => "leaf by hash",
                    (_, MptChildRef::Hash(_)) => "hashed branch",
                    _ => "embedded branch",
                };
                *seen.entry(kind).or_default() += 1;
                let heap = matches!(&child, SubtreeSummary::SingleLeaf { value_rlp, .. } if !value_rlp.is_inline());
                *seen.entry("leaf value on the heap").or_default() += usize::from(heap);
                children.set_slot(nib, child);
            }
            let rlp = encode_split_branch_rlp_direct(&children, child_depth);
            let expected = encode_branch_over(&children.to_summary_array(), child_depth);
            assert_eq!(rlp, expected.rlp, "seed {seed}");
            let batched: Vec<_> = EncodedNode::batch(vec![rlp]).collect();
            assert_eq!(batched[0].node_ref, expected.node_ref);
        }
        assert_eq!(seen.len(), 7);
        assert!(seen.values().all(|&count| count > 100), "{seen:?}");
    }

    #[test]
    fn nodes_hashed_together_keep_their_own_hashes() {
        // Short nodes in between must not shift the hashes of the others.
        for lanes in 0..20usize {
            let rlps: Vec<Vec<u8>> = (0..lanes * 3)
                .map(|i| vec![i as u8; [31, 32, 0, 1, 600, 136, 135, 33][(i * 5 + lanes) % 8]])
                .collect();
            let batched: Vec<_> = EncodedNode::batch(rlps.clone()).collect();
            assert_eq!(batched.len(), rlps.len());
            for (node, rlp) in batched.iter().zip(rlps) {
                let alone = EncodedNode::new(rlp);
                assert_eq!(node.node_ref, alone.node_ref);
                assert_eq!(node.rlp, alone.rlp);
            }
        }
    }

    #[test]
    fn upper_levels_of_another_state_never_prove_anything() {
        let level3_of = |salt: u64| {
            let mut accounts: Vec<(NibblePath, AccountState)> = (0..3_000u64)
                .map(|i| {
                    let nonce = if i % 50 == 0 { salt + 1 } else { 1 };
                    let key = NibblePath::from_h256(&keccak256(&i.to_be_bytes()));
                    (key, AccountState { nonce, ..Default::default() })
                })
                .collect();
            accounts.sort_by_key(|(key, _)| *key);
            let mut level3 = vec![SubtreeSummary::Empty; 4096];
            for bucket in accounts
                .chunk_by(|a, b| bucket_index_from_path(&a.0, 3) == bucket_index_from_path(&b.0, 3))
            {
                level3[bucket_index_from_path(&bucket[0].0, 3)] =
                    compute_summary_from_sorted_accounts(bucket);
            }
            (level3, accounts)
        };
        let (level3, accounts) = level3_of(1);
        let (other3, _) = level3_of(2);
        let (level2, level1) = upper_levels(&level3);
        let root = UpperStateTrie::new(level3).unwrap().root_hash();
        let mixed = UpperStateTrie::from_precomputed_levels(other3, level2, level1, root).unwrap();
        let mut refused = 0;
        for (target, account) in &accounts {
            let b3 = bucket_index_from_path(target, 3);
            let bucket: Vec<_> = accounts
                .iter()
                .filter(|(key, _)| bucket_index_from_path(key, 3) == b3)
                .map(|(key, account)| (*key, account.encode_rlp()))
                .collect();
            let rlp = account.encode_rlp();
            let proof = mixed.prove(&[], target, &bucket).unwrap();
            match proof.check(root, target, Some(&rlp)) {
                Ok(proof) => assert_eq!(verify_mpt_proof(root, target, &proof), Ok(Some(rlp))),
                Err(_) => refused += 1,
            }
        }
        assert!(refused > 100, "{refused}");
    }

    /// 38 rows of the depth-three bucket `123`, as two halves that each ascend. Nine nibbles hold a
    /// pair of rows in both halves, so taken together they make 18 runs, more than a branch has
    /// children.
    fn rows_in_two_halves() -> Rows {
        let half = |from: u8| {
            let row = move |i: u8| {
                let key = key_with_nibbles(7, &[1, 2, 3, i / 2, from + i % 2]);
                (NibblePath::from_h256(&key), vec![i + 1])
            };
            (0..19).map(row)
        };
        half(0).chain(half(4)).collect()
    }

    /// Whether every way to build a proof from `rows` refuses them, or every one accepts them.
    /// Accepted proofs are checked.
    fn rows_are_refused(rows: &[(NibblePath, Vec<u8>)]) -> bool {
        const WHY: CodecError =
            CodecError::MalformedRlp("proof leaf entries are not strictly sorted");
        let mut sorted = rows.to_vec();
        sorted.sort();
        sorted.dedup_by_key(|(key, _)| *key);
        let mut level3 = vec![SubtreeSummary::Empty; 4096];
        level3[0x123] = compute_summary_from_sorted_flat(&sorted);
        let upper = UpperStateTrie::new(level3.clone()).unwrap();
        let root = upper.root_hash();

        let refused = ProofLeaves::new(rows).is_err();
        // A row, one more under its nibble, and nibbles that only a sibling or nothing holds.
        for nibbles in [[0, 0], [0, 9], [9, 0], [0xf, 0]] {
            let target = [1, 2, 3, nibbles[0], nibbles[1]];
            let target = NibblePath::from_h256(&key_with_nibbles(7, &target));
            let leaves = ProofLeaves::new(rows);
            let fallible = [
                leaves.map(|leaves| prove_in_sorted_flat(&leaves, &target)),
                ProofLeaves::new(rows)
                    .and_then(|leaves| prove_through_split_chain(&[], &target, &leaves, None)),
                upper.prove(&[], &target, rows),
            ];
            let infallible = [
                build_mpt_proof_from_sorted_flat(rows, &target),
                build_mpt_proof_with_split_chain(&[], &target, rows),
                build_mpt_proof_with_level3_anchors(&level3, &target, rows),
                build_mpt_proof_with_level3_and_split_chain(&level3, &[], &target, rows),
            ];
            for proof in fallible {
                match proof {
                    Err(why) => assert!(refused && why == WHY, "{why}"),
                    Ok(proof) => {
                        assert!(!refused);
                        assert_proves(root, rows, &target, &proof.into_rlps());
                    }
                }
            }
            for proof in infallible {
                assert_eq!(proof.is_empty(), refused);
                if !refused {
                    assert_proves(root, rows, &target, &proof);
                }
            }
        }
        refused
    }

    #[test]
    fn rows_out_of_order_are_refused_instead_of_overrunning_a_branch() {
        let halves = rows_in_two_halves();
        assert_eq!(halves.len(), 38);
        assert!(ProofLeaves::new(&halves).is_err());
        assert!(rows_are_refused(&halves));
        let mut sorted = halves;
        sorted.sort();
        assert!(!rows_are_refused(&sorted));
        assert!(!rows_are_refused(&sorted[..1]));

        assert!(rows_are_refused(&sorted.iter().rev().cloned().collect::<Vec<_>>()));
        for at in 1..sorted.len() {
            let mut rows = sorted.clone();
            rows.swap(at - 1, at);
            assert!(rows_are_refused(&rows), "rows {} and {at} traded", at - 1);
        }
    }

    #[test]
    fn repeated_rows_are_refused_instead_of_running_past_their_keys() {
        let mut sorted = rows_in_two_halves();
        sorted.sort();
        for at in 0..sorted.len() {
            for value in [sorted[at].1.clone(), vec![0x7f]] {
                let mut rows = sorted.clone();
                rows.insert(at, (sorted[at].0, value));
                assert!(rows_are_refused(&rows), "row {at} repeated");
            }
        }
        for count in [2, 3, 40] {
            assert!(rows_are_refused(&vec![sorted[0].clone(); count]));
        }
    }

    #[test]
    fn a_built_proof_is_checked_node_by_node() {
        let flat: Vec<(NibblePath, Vec<u8>)> = {
            let mut keys: Vec<NibblePath> = (0..300u64)
                .map(|i| NibblePath::from_h256(&keccak256(&i.to_be_bytes())))
                .collect();
            keys.sort();
            keys.into_iter()
                .map(|k| (k, vec![0x85, 1, 2, 3, 4, 5]))
                .collect()
        };
        let root = compute_root_from_sorted_flat(&flat);
        let (target, value) = (&flat[150].0, Some(&flat[150].1[..]));
        let leaves = ProofLeaves::new(&flat).unwrap();
        let built = || prove_in_sorted_flat(&leaves, target).0;
        let depth = built().len();
        assert!(depth >= 3);
        assert!(UncheckedProof(built()).check(root, target, value).is_ok());
        for at in 0..depth {
            // Encoding a changed node again gives it a consistent hash, but not its parent's.
            let mut nodes = built();
            let mut rlp = nodes[at].rlp.clone();
            *rlp.last_mut().unwrap() ^= 1;
            nodes[at] = EncodedNode::new(rlp);
            let fault = UncheckedProof(nodes)
                .check(root, target, value)
                .unwrap_err();
            assert_eq!(matches!(fault, ProofFault::Root(_)), at == 0, "node {at}");

            let mut nodes = built();
            nodes.remove(at);
            assert!(UncheckedProof(nodes).check(root, target, value).is_err());

            // A node that proves nothing is not passed on, wherever it sits.
            let mut nodes = built();
            nodes.insert(at + 1, nodes[at].clone());
            assert!(UncheckedProof(nodes).check(root, target, value).is_err());
        }
    }

    #[test]
    #[should_panic(expected = "level3 must hold one summary per depth-three bucket")]
    fn proof_builder_rejects_a_short_level3() {
        let target = NibblePath::from_h256(&H256([0xff; 32]));
        build_mpt_proof_with_level3_anchors(&[SubtreeSummary::Empty], &target, &[]);
    }

    #[test]
    fn sparse_branch_batches_match_individual_hashes_across_lane_boundaries() {
        let branches: Vec<[SubtreeSummary; 16]> = (0..40)
            .map(|idx| {
                std::array::from_fn(|nib| {
                    if nib >= [0, 1, 2, 5, 16][idx % 5] {
                        return SubtreeSummary::Empty;
                    }
                    let mut raw = keccak256(&[idx as u8, nib as u8]).0;
                    raw[0] = idx as u8;
                    raw[1] = (nib as u8) << 4;
                    SubtreeSummary::SingleLeaf {
                        key: CompactPath::from_mpt_path(NibblePath::from_h256(&H256(raw))),
                        value_rlp: SmallRlp::from_vec(vec![1]),
                    }
                })
            })
            .collect();
        let groups: Vec<_> = branches
            .iter()
            .enumerate()
            .map(|(idx, ch)| (prefix_from_bucket_index(idx, 2), ch.each_ref()))
            .collect();
        let expected: Vec<_> = groups
            .iter()
            .map(|(prefix, refs)| combine_child_refs(*prefix, refs))
            .collect();
        let mut out = Vec::new();
        for len in (0..=groups.len()).rev() {
            combine_child_refs_batch(&groups[..len], &mut out);
            assert_eq!(out, expected[..len]);
        }
    }

    #[test]
    fn milestone39_flattened_layered_root_matches_full_recomputation() {
        let mut base_l3 = vec![SubtreeSummary::Empty; 4096];
        let make_acct =
            |tag: &str, nib0: u8, nib1: u8, nib2: u8, bal: u64| -> (NibblePath, AccountState) {
                let mut raw = keccak256(tag.as_bytes()).0;
                raw[0] = (nib0 << 4) | nib1;
                raw[1] = (nib2 << 4) | (raw[1] & 0x0F);
                let p = NibblePath::from_account(AccountHash(H256(raw)));
                let st = AccountState {
                    nonce: bal,
                    balance: U256::from_u64(bal * 500),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                };
                (p, st)
            };
        let single = |p: NibblePath, st: AccountState| SubtreeSummary::SingleLeaf {
            key: CompactPath::from_mpt_path(p),
            value_rlp: SmallRlp::from_vec(st.encode_rlp()),
        };
        let (p0, s0) = make_acct("m39-0", 0x1, 0x2, 0x0, 1);
        let (p1, s1) = make_acct("m39-1", 0x1, 0x2, 0x1, 2);
        let (p2_a, s2_a) = make_acct("m39-2a", 0x5, 0x6, 0x3, 3);
        let (p2_b, s2_b) = make_acct("m39-2b", 0x5, 0x6, 0x4, 4);
        base_l3[0x120] = single(p0, s0);
        let cache = V2StateAnchorCache::from_level3(PageRef::new(0, 0), base_l3);

        let mut base_l3_ov: HashMap<usize, SubtreeSummary, FastBuildHasher> =
            HashMap::with_hasher(FastBuildHasher);
        let d1 = vec![(0x121, single(p1, s1)), (0x563, single(p2_a, s2_a))];
        let root1 = cache.compute_root_with_layered_overrides(&base_l3_ov, &d1);
        let mut exp1 = vec![(p0, s0), (p1, s1), (p2_a, s2_a)];
        exp1.sort_unstable_by_key(|(p, _)| *p);
        assert_eq!(root1, compute_root_from_sorted_accounts(&exp1));

        for (b, s) in &d1 {
            base_l3_ov.insert(*b, s.clone());
        }
        let d2 = vec![(0x564, single(p2_b, s2_b)), (0x120, SubtreeSummary::Empty)];
        let root2 = cache.compute_root_with_layered_overrides(&base_l3_ov, &d2);
        let mut exp2 = vec![(p1, s1), (p2_a, s2_a), (p2_b, s2_b)];
        exp2.sort_unstable_by_key(|(p, _)| *p);
        assert_eq!(root2, compute_root_from_sorted_accounts(&exp2));
    }

    #[test]
    fn milestone53_storage_bucket_auth_exact_parity_all_edge_cases() {
        use std::collections::BTreeMap;

        fn mk_slot(prefix: &[u8], nib: u8, sub_nibs: &[u8], seed: u64) -> NibblePath {
            let mut h = keccak256(&seed.to_le_bytes()).0;
            let mut nibs = [0u8; 64];
            for i in 0..32 {
                nibs[i * 2] = h[i] >> 4;
                nibs[i * 2 + 1] = h[i] & 0x0f;
            }
            for (i, &b) in prefix.iter().enumerate() {
                nibs[i] = b;
            }
            nibs[prefix.len()] = nib;
            for (j, &b) in sub_nibs.iter().enumerate() {
                nibs[prefix.len() + 1 + j] = b;
            }
            for i in 0..32 {
                h[i] = (nibs[i * 2] << 4) | nibs[i * 2 + 1];
            }
            NibblePath::from_h256(&H256(h))
        }

        fn verify_case(
            prefix_nibs: &[u8],
            base: &[(NibblePath, U256)],
            muts: &[(NibblePath, Option<U256>)],
        ) {
            let depth = prefix_nibs.len();
            let prefix = NibblePath::from_nibbles(prefix_nibs).unwrap();
            let mut base_sorted = base.to_vec();
            base_sorted.sort_unstable_by_key(|(p, _)| *p);
            let auth = compute_storage_bucket_auth(depth, &base_sorted);
            let compact: Vec<(CompactPath, U256)> = base_sorted
                .iter()
                .map(|&(p, v)| (CompactPath::from_mpt_path(p), v))
                .collect();

            // Reference: full map merge + compute_summary_from_sorted_slots
            let mut full: BTreeMap<NibblePath, U256> = base_sorted.iter().copied().collect();
            let mut dirty_nibs: BTreeMap<usize, Vec<(NibblePath, Option<U256>)>> = BTreeMap::new();
            for &(p, v) in muts {
                match v {
                    Some(val) => {
                        full.insert(p, val);
                    }
                    None => {
                        full.remove(&p);
                    }
                }
                dirty_nibs
                    .entry(p.get(depth) as usize)
                    .or_default()
                    .push((p, v));
            }
            let expected_vec: Vec<(NibblePath, U256)> = full.into_iter().collect();
            let expected = compute_summary_from_sorted_slots(&expected_vec);

            // Fast path via StorageBucketAuth + combine_auth_with_dirty_children
            let mut dirty_updates = Vec::new();
            for (nib, nmuts) in dirty_nibs {
                let st = auth.child_offsets[nib] as usize;
                let en = auth.child_offsets[nib + 1] as usize;
                let mut nmap: BTreeMap<NibblePath, U256> =
                    base_sorted[st..en].iter().copied().collect();
                for (p, v) in nmuts {
                    match v {
                        Some(val) => {
                            nmap.insert(p, val);
                        }
                        None => {
                            nmap.remove(&p);
                        }
                    }
                }
                let nvec: Vec<(NibblePath, U256)> = nmap.into_iter().collect();
                dirty_updates.push((nib, compute_summary_from_sorted_slots(&nvec)));
            }
            let actual = combine_auth_with_dirty_children(prefix, &auth, &compact, &dirty_updates);
            assert_eq!(
                actual,
                expected,
                "StorageBucketAuth mismatch at depth={depth}, base={}, muts={}",
                base_sorted.len(),
                muts.len()
            );
            assert_eq!(actual.to_root_hash(), expected.to_root_hash());
        }

        // 1. 0-slot collapse (delete all 4 slots across 4 nibbles -> Empty)
        let p0 = &[][..];
        let base4 = vec![
            (mk_slot(p0, 0x1, &[], 1), U256::from_u64(1)),
            (mk_slot(p0, 0x3, &[], 2), U256::from_u64(2)),
            (mk_slot(p0, 0x7, &[], 3), U256::from_u64(3)),
            (mk_slot(p0, 0xf, &[], 4), U256::from_u64(4)),
        ];
        verify_case(
            p0,
            &base4,
            &base4.iter().map(|&(p, _)| (p, None)).collect::<Vec<_>>(),
        );

        // 2. 1-slot collapse where surviving slot is CLEAN (delete 3 nibbles, 1 clean survives)
        verify_case(
            p0,
            &base4,
            &base4[1..]
                .iter()
                .map(|&(p, _)| (p, None))
                .collect::<Vec<_>>(),
        );

        // 3. 1-slot collapse where surviving slot is DIRTY (delete 3, overwrite 1)
        verify_case(
            p0,
            &base4,
            &[
                (base4[0].0, Some(U256::from_u64(999))),
                (base4[1].0, None),
                (base4[2].0, None),
                (base4[3].0, None),
            ],
        );

        // 4. All 4 base slots in ONE single nibble (shared deep extension) + add new nibble
        let p2 = &[0xa, 0xb][..];
        let single_nib_base = vec![
            (
                mk_slot(p2, 0x5, &[0x9, 0x9, 0x9, 0x1], 10),
                U256::from_u64(10),
            ),
            (
                mk_slot(p2, 0x5, &[0x9, 0x9, 0x9, 0x2], 11),
                U256::from_u64(20),
            ),
            (
                mk_slot(p2, 0x5, &[0x9, 0x9, 0x9, 0x3], 12),
                U256::from_u64(30),
            ),
            (
                mk_slot(p2, 0x5, &[0x9, 0x9, 0x9, 0x4], 13),
                U256::from_u64(40),
            ),
        ];
        // Add a slot in a different nibble (triggers clean nibble extension reuse!)
        verify_case(
            p2,
            &single_nib_base,
            &[(mk_slot(p2, 0xc, &[], 14), Some(U256::from_u64(50)))],
        );
        // Mutate inside the same single nibble (collapses back to single nibble BranchAt!)
        verify_case(
            p2,
            &single_nib_base,
            &[(single_nib_base[0].0, Some(U256::from_u64(111)))],
        );
        // Delete 3 of 4 in same nibble -> SingleLeaf!
        verify_case(
            p2,
            &single_nib_base,
            &[
                (single_nib_base[1].0, None),
                (single_nib_base[2].0, None),
                (single_nib_base[3].0, None),
            ],
        );

        // 5. Collapse to 1 surviving clean multi-slot nibble (extension preservation!)
        let mut ext_base = single_nib_base.clone();
        ext_base.push((mk_slot(p2, 0xd, &[], 15), U256::from_u64(60)));
        verify_case(p2, &ext_base, &[(ext_base[4].0, None)]);

        // 5b. Inline (<32 B) vs Hashed (>=32 B) leaf RLP boundary at deep depth (depth = 48):
        //     remaining path = 15 nibbles (8 B HP) + 1 B U256(1) -> ~12 B (<32 B, MptChildRef::Inline!)
        //     vs U256::MAX (33 B RLP) -> >40 B (>=32 B, MptChildRef::Hash!).
        let deep_pfx: Vec<u8> = (0..48u8).map(|i| i & 0x0f).collect();
        let deep_base = vec![
            (mk_slot(&deep_pfx, 0x1, &[], 501), U256::from_u64(1)),
            (mk_slot(&deep_pfx, 0x2, &[], 502), U256::from_u64(2)),
            (mk_slot(&deep_pfx, 0x3, &[], 503), U256([0xff; 32])),
            (mk_slot(&deep_pfx, 0x4, &[], 504), U256::from_u64(4)),
        ];
        // Verify clean inline leaf + dirty inline leaf + dirty hashed leaf!
        verify_case(
            &deep_pfx,
            &deep_base,
            &[
                (deep_base[1].0, Some(U256::from_u64(7))),
                (deep_base[2].0, Some(U256::from_u64(3))),
                (mk_slot(&deep_pfx, 0x9, &[], 505), Some(U256([0xab; 32]))),
            ],
        );

        // 5c. >64 survivors inside a single dirty nibble (exercises heap path at max_d):
        let mut big_muts: Vec<(NibblePath, Option<U256>)> = Vec::with_capacity(70);
        for i in 0..70u64 {
            big_muts.push((mk_slot(p0, 0x2, &[], 9000 + i), Some(U256::from_u64(i + 1))));
        }
        verify_case(p0, &base4, &big_muts);

        // 6. Randomized fuzzing across depths 0..=7, 4..=20 base slots, 0..=10 mutations
        let mut rng_state = 0x53a7_1337_dead_beef_u64;
        let mut next_u64 = || -> u64 {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            rng_state
        };
        for case in 0..500u64 {
            let depth = (next_u64() % 8) as usize;
            let pfx: Vec<u8> = (0..depth).map(|_| (next_u64() & 0x0f) as u8).collect();
            let base_cnt = 4 + (next_u64() % 17) as usize; // 4..=20
            let mut base_map = BTreeMap::new();
            let mut seed_i = case * 1000;
            while base_map.len() < base_cnt {
                seed_i += 1;
                // Occasionally force collisions in the same nibble / sub-extension
                let nib = if (next_u64() & 3) == 0 {
                    (next_u64() & 3) as u8
                } else {
                    (next_u64() & 0x0f) as u8
                };
                let sub = if (next_u64() & 7) == 0 {
                    &[0x2u8, 0x3][..]
                } else {
                    &[][..]
                };
                let sp = mk_slot(&pfx, nib, sub, seed_i);
                let val = U256::from_u64((next_u64() % 1_000_000) + 1);
                base_map.insert(sp, val);
            }
            let base: Vec<(NibblePath, U256)> = base_map.into_iter().collect();
            let mut_cnt = (next_u64() % 9) as usize;
            let mut mut_map = BTreeMap::new();
            for _ in 0..mut_cnt {
                let kind = next_u64() % 3;
                if kind == 0 {
                    let idx = (next_u64() as usize) % base.len();
                    mut_map.insert(base[idx].0, None);
                } else if kind == 1 {
                    let idx = (next_u64() as usize) % base.len();
                    mut_map.insert(base[idx].0, Some(U256::from_u64((next_u64() % 999) + 1)));
                } else {
                    seed_i += 1;
                    let nib = (next_u64() & 0x0f) as u8;
                    let sp = mk_slot(&pfx, nib, &[], seed_i);
                    mut_map.insert(sp, Some(U256::from_u64((next_u64() % 999) + 1)));
                }
            }
            let muts: Vec<(NibblePath, Option<U256>)> = mut_map.into_iter().collect();
            verify_case(&pfx, &base, &muts);
        }
    }

    #[test]
    fn state_bucket_auth_matches_full_summary_across_all_edge_cases() {
        use std::collections::BTreeMap;

        let mk_acct_path = |prefix: &[u8], nib: u8, sub_ext: &[u8], seed: u64| -> NibblePath {
            let h = keccak256(&seed.to_le_bytes());
            let mut nibs = Vec::with_capacity(64);
            nibs.extend_from_slice(prefix);
            nibs.push(nib);
            nibs.extend_from_slice(sub_ext);
            let mut idx = 0usize;
            while nibs.len() < 64 {
                let byte = h.0[idx / 2];
                let n = if idx.is_multiple_of(2) {
                    byte >> 4
                } else {
                    byte & 0x0f
                };
                nibs.push(n);
                idx += 1;
            }
            NibblePath::from_nibbles(&nibs).unwrap()
        };
        let mk_state = |seed: u64| -> AccountState {
            AccountState {
                nonce: seed,
                balance: U256::from_u64(seed.wrapping_mul(1_000_003)),
                storage_root: if seed.is_multiple_of(3) {
                    EMPTY_TRIE_HASH
                } else {
                    keccak256(&[b"sr", &seed.to_le_bytes()[..]].concat())
                },
                code_hash: if seed.is_multiple_of(2) {
                    EMPTY_KECCAK_HASH
                } else {
                    keccak256(&[b"ch", &seed.to_le_bytes()[..]].concat())
                },
            }
        };

        let verify_case = |prefix_nibs: &[u8],
                           base: &[(NibblePath, AccountState)],
                           muts: &[(NibblePath, Option<AccountState>)]| {
            let prefix = NibblePath::from_nibbles(prefix_nibs).unwrap();
            let depth = prefix.len();
            let mut base_sorted = base.to_vec();
            base_sorted.sort_unstable_by_key(|(p, _)| *p);
            let auth = compute_state_bucket_auth(depth, &base_sorted);
            let compact: Vec<(CompactPath, AccountState)> = base_sorted
                .iter()
                .map(|&(p, a)| (CompactPath::from_mpt_path(p), a))
                .collect();

            let mut expected_map: BTreeMap<NibblePath, AccountState> =
                base_sorted.iter().copied().collect();
            let mut dirty_nibs: BTreeMap<usize, Vec<(NibblePath, Option<AccountState>)>> =
                BTreeMap::new();
            for &(p, v) in muts {
                match v {
                    Some(a) => {
                        expected_map.insert(p, a);
                    }
                    None => {
                        expected_map.remove(&p);
                    }
                }
                dirty_nibs
                    .entry(p.get(depth) as usize)
                    .or_default()
                    .push((p, v));
            }
            let expected_vec: Vec<(NibblePath, AccountState)> = expected_map.into_iter().collect();
            let expected_summary = compute_summary_from_sorted_accounts(&expected_vec);

            let mut dirty_updates: Vec<(usize, SubtreeSummary)> = Vec::new();
            for (nib, mut nib_muts) in dirty_nibs {
                nib_muts.sort_unstable_by_key(|(p, _)| *p);
                let s = auth.child_offsets[nib] as usize;
                let e = auth.child_offsets[nib + 1] as usize;
                let mut m: BTreeMap<NibblePath, AccountState> = compact[s..e]
                    .iter()
                    .map(|&(cp, a)| (cp.to_nibble_path(), a))
                    .collect();
                for (p, v) in nib_muts {
                    match v {
                        Some(a) => {
                            m.insert(p, a);
                        }
                        None => {
                            m.remove(&p);
                        }
                    }
                }
                let merged: Vec<(NibblePath, AccountState)> = m.into_iter().collect();
                dirty_updates.push((nib, compute_summary_from_sorted_accounts(&merged)));
            }
            let got_summary =
                combine_state_auth_with_dirty_children(prefix, &auth, &compact, &dirty_updates);
            assert_eq!(
                got_summary,
                expected_summary,
                "StateBucketAuth mismatch at depth={depth}, base={}, muts={}",
                base.len(),
                muts.len()
            );
        };

        let p3 = &[0x0a, 0x0b, 0x0c];
        let base4 = vec![
            (mk_acct_path(p3, 0x1, &[], 1), mk_state(1)),
            (mk_acct_path(p3, 0x3, &[], 2), mk_state(2)),
            (mk_acct_path(p3, 0x7, &[], 3), mk_state(3)),
            (mk_acct_path(p3, 0xe, &[], 4), mk_state(4)),
        ];
        // 0-account collapse
        verify_case(
            p3,
            &base4,
            &base4.iter().map(|&(p, _)| (p, None)).collect::<Vec<_>>(),
        );
        // 1-account clean collapse
        verify_case(
            p3,
            &base4,
            &[(base4[0].0, None), (base4[1].0, None), (base4[2].0, None)],
        );
        // 1-account dirty collapse
        verify_case(
            p3,
            &base4,
            &[
                (base4[0].0, None),
                (base4[1].0, None),
                (base4[2].0, None),
                (base4[3].0, Some(mk_state(99))),
            ],
        );
        // Single-nibble-base + new-nibble-insert AND deep single-nibble clean collapse
        let single_nib_base = vec![
            (mk_acct_path(p3, 0x5, &[0x2, 0x9], 10), mk_state(10)),
            (mk_acct_path(p3, 0x5, &[0x2, 0x9], 11), mk_state(11)),
            (mk_acct_path(p3, 0x5, &[0x2, 0x9], 12), mk_state(12)),
            (mk_acct_path(p3, 0x5, &[0x2, 0x9], 13), mk_state(13)),
        ];
        verify_case(
            p3,
            &single_nib_base,
            &[(mk_acct_path(p3, 0x8, &[], 99), Some(mk_state(77)))],
        );
        verify_case(
            p3,
            &single_nib_base,
            &[(mk_acct_path(p3, 0x8, &[], 99), None)],
        );

        // Randomized fuzzing across depths 0, 3, 4, 5, 6 and 4..=64 base accounts
        let mut rng_state = 0x56a7_cafe_beef_1234_u64;
        let mut next_u64 = || -> u64 {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            rng_state
        };
        for case in 0..300u64 {
            let depth = match next_u64() % 5 {
                0 => 0,
                1 => 3,
                2 => 4,
                3 => 5,
                _ => 6,
            };
            let pfx: Vec<u8> = (0..depth).map(|_| (next_u64() & 0x0f) as u8).collect();
            let base_cnt = if case.is_multiple_of(25) {
                64
            } else {
                4 + (next_u64() % 20) as usize
            };
            let mut base_map = BTreeMap::new();
            let mut seed_i = case * 1000;
            while base_map.len() < base_cnt {
                seed_i += 1;
                let nib = (next_u64() & 0x0f) as u8;
                let sub = if (next_u64() & 7) == 0 {
                    &[0x1u8, 0x4][..]
                } else {
                    &[][..]
                };
                base_map.insert(mk_acct_path(&pfx, nib, sub, seed_i), mk_state(seed_i));
            }
            let base: Vec<(NibblePath, AccountState)> = base_map.into_iter().collect();
            let mut_cnt = (next_u64() % 9) as usize;
            let mut mut_map = BTreeMap::new();
            for _ in 0..mut_cnt {
                let kind = next_u64() % 3;
                if kind == 0 {
                    let idx = (next_u64() as usize) % base.len();
                    mut_map.insert(base[idx].0, None);
                } else if kind == 1 {
                    let idx = (next_u64() as usize) % base.len();
                    mut_map.insert(base[idx].0, Some(mk_state(next_u64())));
                } else {
                    seed_i += 1;
                    let nib = (next_u64() & 0x0f) as u8;
                    mut_map.insert(mk_acct_path(&pfx, nib, &[], seed_i), Some(mk_state(seed_i)));
                }
            }
            let muts: Vec<(NibblePath, Option<AccountState>)> = mut_map.into_iter().collect();
            verify_case(&pfx, &base, &muts);
        }
    }

    #[test]
    fn incremental_l2_l1_bubbling_matches_full_recompute_across_small_and_wide_deltas() {
        let mk_summary = |seed: u64, bucket: usize| -> SubtreeSummary {
            let mut key = [0u8; 32];
            key[0] = ((bucket >> 4) & 0xff) as u8;
            key[1] = (((bucket & 0x0f) << 4) | ((seed & 0x0f) as usize)) as u8;
            key[24..32].copy_from_slice(&seed.to_be_bytes());
            let st = AccountState {
                nonce: seed,
                balance: crate::key::U256::from_u64(seed * 1000),
                storage_root: crate::key::EMPTY_TRIE_HASH,
                code_hash: crate::key::keccak256(&[]),
            };
            SubtreeSummary::SingleLeaf {
                key: CompactPath::from_h256(&H256(key)),
                value_rlp: SmallRlp::from_vec(st.encode_rlp()),
            }
        };

        let mut base_l3 = vec![SubtreeSummary::Empty; 4096];
        for i in (0..4096).step_by(17) {
            base_l3[i] = mk_summary(i as u64 + 1, i);
        }
        let cache = V2StateAnchorCache::from_level3(PageRef::new(0, 0), base_l3);
        let mut base_ov: HashMap<usize, SubtreeSummary, crate::cache::FastBuildHasher> =
            HashMap::with_hasher(crate::cache::FastBuildHasher);
        let mut parent: Option<UpperLevels> = None;

        let wide_delta: Vec<(usize, SubtreeSummary)> = (0..40)
            .map(|i| {
                let b = (i * 97) % 4096;
                (b, mk_summary(5000 + i as u64, b))
            })
            .collect();
        let steps: Vec<Vec<(usize, SubtreeSummary)>> = vec![
            // Seed initial overrides (cold parent = None)
            vec![
                (0x012, mk_summary(10, 0x012)),
                (0x789, mk_summary(11, 0x789)),
            ],
            // Small delta (<= 16 path) with overwrite + delete + duplicate bucket key (last-write-wins)
            vec![
                (0x012, mk_summary(20, 0x012)),
                (0x012, mk_summary(21, 0x012)),
                (0x789, SubtreeSummary::Empty),
                (0x000, SubtreeSummary::Empty),
            ],
            // Empty delta reuse
            vec![],
            // Wide delta (> 16 HashMap path) spanning all 16 L1 groups
            wide_delta,
            // Follow-up single-bucket mutation touching one L1 group while other 15 carry prior overrides
            vec![(0x013, mk_summary(999, 0x013))],
        ];

        for (step_idx, delta) in steps.into_iter().enumerate() {
            let levels = |parent| {
                cache.compute_upper_levels(
                    || base_ov.iter().map(|(&bucket, summary)| (bucket, summary)),
                    |bucket| base_ov.get(&bucket),
                    &delta,
                    parent,
                )
            };
            let (exp, got) = (levels(None), levels(parent.take()));
            assert_eq!(got.root, exp.root, "root mismatch at step {step_idx}");
            assert_eq!(*got.level2, *exp.level2, "l2 mismatch at step {step_idx}");
            assert_eq!(*got.level1, *exp.level1, "l1 mismatch at step {step_idx}");
            for (b, s) in delta {
                base_ov.insert(b, s);
            }
            parent = Some(got);
        }
    }

    #[test]
    fn split16_incremental_heap_bytes_and_arc_small_rlp_parity() {
        // Heap SmallRlp shares underlying Arc buffer on clone with identical bytes & heap_bytes.
        let big_rlp = SmallRlp::from_vec(vec![0xab; 128]);
        assert_eq!(big_rlp.heap_bytes(), 128);
        let big_clone = big_rlp.clone();
        assert_eq!(big_rlp.as_slice(), big_clone.as_slice());
        assert_eq!(big_clone.heap_bytes(), 128);

        let inline_rlp = SmallRlp::from_vec(vec![0xcd; 24]);
        assert_eq!(inline_rlp.heap_bytes(), 0);

        let key = CompactPath::from_nibble_path(&NibblePath::from_h256(&H256([0x11; 32]))).unwrap();
        let mut children: Arc<SplitChildren16> = Arc::new(SplitChildren16::empty());
        let mut heap_bytes = SubtreeSummary::compute_children_heap_bytes(&children);
        assert_eq!(heap_bytes, 0);

        // Insert heap leaf, inline leaf, overwrite heap leaf with smaller heap leaf, then clear.
        SubtreeSummary::set_split16_child(
            Arc::make_mut(&mut children),
            &mut heap_bytes,
            2,
            SubtreeSummary::SingleLeaf {
                key,
                value_rlp: big_rlp,
            },
            true,
        );
        assert_eq!(heap_bytes, SubtreeSummary::compute_children_heap_bytes(&children));
        assert_eq!(
            heap_bytes,
            (128 + std::mem::size_of::<[Option<Arc<[u8]>>; 16]>()) as u16
        );

        SubtreeSummary::set_split16_child(
            Arc::make_mut(&mut children),
            &mut heap_bytes,
            5,
            SubtreeSummary::SingleLeaf {
                key,
                value_rlp: inline_rlp,
            },
            true,
        );
        assert_eq!(heap_bytes, SubtreeSummary::compute_children_heap_bytes(&children));
        assert_eq!(
            heap_bytes,
            (128 + std::mem::size_of::<[Option<Arc<[u8]>>; 16]>()) as u16
        );

        // Replace with a nested SplitBranch16 that compacts to CoLocatedSplitBranchAt (v6) / SplitBranchAt (v4).
        let nested_v6 = SubtreeSummary::BranchAt {
            branch_path: CompactPath::empty(),
            branch_ref: MptChildRef::Hash(H256([0x33; 32])),
        }
        .into_split16_arc_with_heap(Arc::new(SplitChildren16::empty()), 0);
        SubtreeSummary::set_split16_child(
            Arc::make_mut(&mut children),
            &mut heap_bytes,
            2,
            nested_v6.clone(),
            true,
        );
        assert!(matches!(children[2], InlineChild::CoLocatedSplitBranchAt { .. }));
        assert_eq!(heap_bytes, 0);
        assert_eq!(heap_bytes, SubtreeSummary::compute_children_heap_bytes(&children));

        SubtreeSummary::set_split16_child(
            Arc::make_mut(&mut children),
            &mut heap_bytes,
            3,
            nested_v6,
            false,
        );
        assert!(matches!(children[3], InlineChild::SplitBranchAt { .. }));
        assert_eq!(heap_bytes, 0);

        // Verify u16::MAX overflow sentinel is sticky and heap_bytes() falls back to exact sum.
        let huge_rlp = SmallRlp::from_vec(vec![0xef; 70_000]);
        SubtreeSummary::set_split16_child(
            Arc::make_mut(&mut children),
            &mut heap_bytes,
            7,
            SubtreeSummary::SingleLeaf {
                key,
                value_rlp: huge_rlp,
            },
            true,
        );
        assert_eq!(heap_bytes, u16::MAX);
        // Clearing another slot keeps sentinel intact instead of underflowing.
        SubtreeSummary::set_split16_child(
            Arc::make_mut(&mut children),
            &mut heap_bytes,
            7,
            SubtreeSummary::Empty,
            true,
        );
        assert_eq!(heap_bytes, u16::MAX);
        let parent = SubtreeSummary::BranchAt {
            branch_path: CompactPath::empty(),
            branch_ref: MptChildRef::Hash(H256([0x44; 32])),
        }
        .into_split16_arc_with_heap(children, heap_bytes);
        assert_eq!(
            parent.heap_bytes(),
            16 + std::mem::size_of::<SplitChildren16>()
        );
    }

    #[test]
    fn split_children16_clone_eq_convert_and_batch_combine_parity() {
        let mk_key = |nib: u8, b: u8| {
            let mut raw = [b; 32];
            raw[0] = (nib << 4) | 0x05;
            CompactPath::from_h256(&H256(raw))
        };
        let mut arr1: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
        arr1[0] = SubtreeSummary::SingleLeaf {
            key: mk_key(0, 0x11),
            value_rlp: SmallRlp::from_vec(vec![0xaa; 32]),
        };
        arr1[3] = SubtreeSummary::SingleLeaf {
            key: mk_key(3, 0x22),
            value_rlp: SmallRlp::from_vec(vec![0xbb; 96]),
        };
        arr1[7] = SubtreeSummary::BranchAt {
            branch_path: CompactPath::from_nibbles(&[7, 1, 2]).unwrap(),
            branch_ref: MptChildRef::Hash(H256([0x77; 32])),
        };
        let mut arr2: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
        arr2[1] = SubtreeSummary::SingleLeaf {
            key: mk_key(1, 0x33),
            value_rlp: SmallRlp::from_vec(vec![0xcc; 12]),
        };
        arr2[9] = SubtreeSummary::SingleLeaf {
            key: mk_key(9, 0x44),
            value_rlp: SmallRlp::from_vec(vec![0xdd; 110]),
        };

        let mut c1 = SplitChildren16::from_array(arr1.clone());
        let c2 = SplitChildren16::from_array(arr2.clone());
        assert_eq!(c1, c1.clone());
        assert_ne!(c1, c2);

        // Batch combine parity vs combine_children across multi-group + singleton + empty!
        let empty = SplitChildren16::empty();
        let mut single_arr: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
        single_arr[4] = arr1[0].clone();
        let single = SplitChildren16::from_array(single_arr.clone());
        let p = NibblePath::empty();
        let mut batch_out = Vec::new();
        combine_split_children16_batch(
            &[(p, &c1), (p, &c2), (p, &empty), (p, &single)],
            &mut batch_out,
        );
        assert_eq!(batch_out[0], combine_children(p, &arr1));
        assert_eq!(batch_out[1], combine_children(p, &arr2));
        assert_eq!(batch_out[2], SubtreeSummary::Empty);
        assert_eq!(batch_out[3], combine_children(p, &single_arr));

        // Converting the sole heap leaf to HashedSingleLeaf reclaims heap_rlps Box + exact heap_bytes.
        let mut hb = c1.heap_bytes_u16();
        assert_eq!(
            hb as usize,
            96 + std::mem::size_of::<HeapRlpSlots>()
        );
        let comb_v6 = combine_split_children16_v6_colocated(p, &mut c1, &mut hb, 1u16 << 3);
        assert_eq!(comb_v6, combine_children(p, &arr1));
        assert!(c1[3].is_hashed_single_leaf());
        assert_eq!(hb, 0);
        assert_eq!(c1.heap_bytes_u16(), 0);
    }

    #[test]
    fn colocated_batch_and_sorted_accounts_batch_match_scalar_across_lane_boundaries() {
        let mk_key = |pfx: &[u8], nib: u8, tag: u8| {
            let mut nibs = Vec::with_capacity(64);
            nibs.extend_from_slice(pfx);
            nibs.push(nib);
            while nibs.len() < 64 {
                nibs.push((tag.wrapping_add(nibs.len() as u8)) & 0x0f);
            }
            CompactPath::from_mpt_path(NibblePath::from_nibbles(&nibs).unwrap())
        };

        // 1. Test `combine_split_children16_v6_colocated_batch` across 11 groups (crossing 8-lane
        //    AVX-512, 4-lane AVX2, 2-lane XMM, and 1-lane remainder) with empty, singleton,
        //    inline leaf, heap leaf (> 38 B), pre-hashed leaf, extension branch, and split child!
        let mut scalar_groups: Vec<(NibblePath, SplitChildren16, u16, u16)> = Vec::new();
        for g in 0..11usize {
            let pfx_nibs = [(g as u8) & 0x0f, ((g * 3) as u8) & 0x0f, 0x0a, 0x05];
            let pfx = NibblePath::from_nibbles(&pfx_nibs).unwrap();
            let mut arr: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
            let convert_mask = match g {
                0 => 0, // empty
                1 => {
                    arr[2] = SubtreeSummary::SingleLeaf {
                        key: mk_key(&pfx_nibs, 2, 1),
                        value_rlp: SmallRlp::from_vec(vec![0xaa; 80]),
                    };
                    1u16 << 2 // singleton collapse
                }
                2 => {
                    // Has a split child -> must NOT convert SingleLeaf to HashedSingleLeaf
                    arr[1] = SubtreeSummary::SingleLeaf {
                        key: mk_key(&pfx_nibs, 1, 2),
                        value_rlp: SmallRlp::from_vec(vec![0xbb; 90]),
                    };
                    arr[5] = SubtreeSummary::SplitBranchAt {
                        branch_path: CompactPath::from_nibbles(&[
                            pfx_nibs[0],
                            pfx_nibs[1],
                            pfx_nibs[2],
                            pfx_nibs[3],
                            5,
                            9,
                        ])
                        .unwrap(),
                        branch_ref: MptChildRef::Hash(H256([0x55; 32])),
                    };
                    1u16 << 1
                }
                _ => {
                    arr[0] = SubtreeSummary::SingleLeaf {
                        key: mk_key(&pfx_nibs, 0, g as u8),
                        value_rlp: SmallRlp::from_vec(vec![0x10 + g as u8; 16]),
                    };
                    arr[4] = SubtreeSummary::SingleLeaf {
                        key: mk_key(&pfx_nibs, 4, (g * 7) as u8),
                        value_rlp: SmallRlp::from_vec(vec![0x20 + g as u8; 96]),
                    };
                    arr[9] = SubtreeSummary::BranchAt {
                        branch_path: CompactPath::from_nibbles(&[
                            pfx_nibs[0],
                            pfx_nibs[1],
                            pfx_nibs[2],
                            pfx_nibs[3],
                            9,
                            ((g as u8) & 0x0f),
                        ])
                        .unwrap(),
                        branch_ref: MptChildRef::Hash(H256([0x80 + g as u8; 32])),
                    };
                    if g % 2 == 0 {
                        arr[12] = SubtreeSummary::HashedSingleLeaf {
                            key: mk_key(&pfx_nibs, 12, g as u8),
                            leaf_hash: H256([0xc0 + g as u8; 32]),
                            child_depth: 5,
                        };
                    }
                    (1u16 << 0) | (1u16 << 4)
                }
            };
            let ch = SplitChildren16::from_array_v6(arr);
            let hb = ch.heap_bytes_u16();
            scalar_groups.push((pfx, ch, hb, convert_mask));
        }

        let mut batch_groups = scalar_groups.clone();
        let scalar_out: Vec<SubtreeSummary> = scalar_groups
            .iter_mut()
            .map(|(pfx, ch, hb, mask)| {
                combine_split_children16_v6_colocated(*pfx, ch, hb, *mask)
            })
            .collect();
        let mut refs: Vec<(NibblePath, &mut SplitChildren16, &mut u16, u16)> = batch_groups
            .iter_mut()
            .map(|(pfx, ch, hb, mask)| (*pfx, ch, hb, *mask))
            .collect();
        let mut batch_out = Vec::new();
        combine_split_children16_v6_colocated_batch(&mut refs, &mut batch_out);
        drop(refs);

        assert_eq!(batch_out, scalar_out);
        for (s, b) in scalar_groups.iter().zip(batch_groups.iter()) {
            assert_eq!(b.1, s.1, "SplitChildren16 mutation/HashedSingleLeaf mismatch");
            assert_eq!(b.2, s.2, "child_heap_bytes mismatch");
        }

        // 2. Test `compute_summaries_from_sorted_accounts_batch` + 2-entry SIMD fast path across
        //    sizes 0, 1, 2, 3, 7, 8, 9, 17, 64, 65!
        let sizes = [0usize, 1, 2, 3, 7, 8, 9, 17, 64, 65];
        let mut owned_buckets: Vec<Vec<(NibblePath, AccountState)>> = Vec::new();
        for (b_i, &sz) in sizes.iter().enumerate() {
            let mut entries = Vec::with_capacity(sz);
            for k in 0..sz {
                let h = keccak256(&[b_i as u8, (k >> 8) as u8, (k & 0xff) as u8]);
                entries.push((
                    NibblePath::from_h256(&h),
                    AccountState {
                        nonce: (b_i * 100 + k) as u64,
                        balance: U256::from_u64((k as u64 + 1) * 1_000_000),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    },
                ));
            }
            entries.sort_unstable_by_key(|(p, _)| *p);
            owned_buckets.push(entries);
        }
        let bucket_refs: Vec<&[(NibblePath, AccountState)]> =
            owned_buckets.iter().map(Vec::as_slice).collect();
        let mut batched_acct_sums = Vec::new();
        compute_summaries_from_sorted_accounts_batch(&bucket_refs, &mut batched_acct_sums);
        for (entries, got) in owned_buckets.iter().zip(batched_acct_sums.iter()) {
            let expected_scalar = compute_summary_from_sorted_accounts(entries);
            assert_eq!(got, &expected_scalar);
            let flat: Vec<(NibblePath, Vec<u8>)> = entries
                .iter()
                .map(|(p, a)| (*p, a.encode_rlp()))
                .collect();
            assert_eq!(got, &compute_summary_from_sorted_flat(&flat));
        }

        // 3. Verify `compute_summary_from_sorted_slots` 2-entry SIMD fast path against flat ref
        //    (covering both short inline U256, full 32-byte U256, AND 31/32-byte inline MPT leaf
        //    RLP boundaries where two keys share a long prefix so suffix + value stays <32B vs >=32B!).
        for (v0, v1) in [
            (U256::from_u64(1), U256::from_u64(2)),
            (U256([0xff; 32]), U256([0xab; 32])),
        ] {
            let mut slots = vec![
                (NibblePath::from_h256(&keccak256(b"s2-a")), v0),
                (NibblePath::from_h256(&keccak256(b"s2-b")), v1),
            ];
            slots.sort_unstable_by_key(|(p, _)| *p);
            let got = compute_summary_from_sorted_slots(&slots);
            let flat: Vec<(NibblePath, Vec<u8>)> = slots
                .iter()
                .map(|(p, v)| {
                    let mut buf = [0u8; 33];
                    (*p, rlp_encode_u256_stack(v, &mut buf).to_vec())
                })
                .collect();
            assert_eq!(got, compute_summary_from_sorted_flat(&flat));
        }

        // Deterministic inline-RLP (<32B) and exact 32-byte boundary leaf fixtures:
        // Keys diverge at nibble 56 (`suffix_len = 7` nibbles => HP key = 4 B), so small U256
        // leaves encode to `< 32 B` (`MptChildRef::Inline`), while a 24-byte U256 crosses `32 B`!
        let mut base_a = [0x42u8; 32];
        let mut base_b = [0x42u8; 32];
        base_a[28] = 0x10;
        base_b[28] = 0x90;
        let k_a = NibblePath::from_h256(&H256(base_a));
        let k_b = NibblePath::from_h256(&H256(base_b));
        let mut v_24b = [0u8; 32];
        v_24b[8] = 0x01;
        v_24b[31] = 0x7f;
        let mut v_25b = [0u8; 32];
        v_25b[7] = 0x01;
        v_25b[31] = 0x7f;
        for (v0, v1) in [
            (U256::from_u64(1), U256::from_u64(2)),
            (U256(v_24b), U256::from_u64(3)),
            (U256(v_25b), U256(v_24b)),
            (U256(v_25b), U256([0xfe; 32])),
        ] {
            let slots = vec![(k_a, v0), (k_b, v1)];
            let got = compute_summary_from_sorted_slots(&slots);
            let flat: Vec<(NibblePath, Vec<u8>)> = slots
                .iter()
                .map(|(p, v)| {
                    let mut buf = [0u8; 33];
                    (*p, rlp_encode_u256_stack(v, &mut buf).to_vec())
                })
                .collect();
            assert_eq!(got, compute_summary_from_sorted_flat(&flat));
        }
    }
}
