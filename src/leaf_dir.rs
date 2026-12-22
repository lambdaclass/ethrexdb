#![forbid(unsafe_code)]

//! Milestone 57: Compact 1-Hop `.lidx` Leaf Directory (`LeafDirectory`) + MVCC `RetiredLeafSet`.
//!
//! Eliminates `L2 -> L1` internal B+ tree NVMe hops on cold `FlatAccount` and `FlatStorage`
//! lookups (`point_get_with_jump_and_lidx`, `point_get_pair_with_jump_and_lidx`,
//! `multi_get_with_jump_and_lidx`) with **ZERO Format v1–v6 on-disk change** (pure `.lidx`
//! sidecar built directly from `L1` branches with zero `L0` leaf reads!) and `~320–330 MiB` RAM
//! for the entire 496 GiB Ethereum Mainnet (`~38M` leaves).
//!
//! ## Soundness Invariant (CoW Live-Leaf Interior Theorem)
//! - `LeafDirectory` is built at `(db_uuid, state_root, block_hash, snapshot_gen, physical_root,
//!   next_id)` strictly from `physical_root`'s `L1` branch pages.
//! - Every `Published` MVCC snapshot tracks `PublishedLeafDir { dir, retired, bound_physical_root }`:
//!   `retired` is the monotonic set of every `PageId` retired from `physical_root` since
//!   `snapshot_gen`, and `bound_physical_root` binds the pair strictly to the exact `physical_root`
//!   it describes (reorgs only pop overlays and leave `physical_root` unchanged; compaction or
//!   exceeding `MAX_RETIRED_LEAVES` detaches `.lidx`).
//! - Before trusting any candidate `expected_ref = PageRef { id, birth_generation }`:
//!   1. Verify `pld.bound_physical_root() == physical_root` and `!retired.contains(pid)` BEFORE
//!      probing `S3FifoPageCache` or disk.
//!   2. Verify CRC32C (on disk read), exact `own_ref == expected_ref`, `birth_generation <= snapshot_gen`,
//!      `view.is_leaf()`, and `!view.is_empty()`.
//!   3. If `view.get_with(key)` finds `Some(val)` -> **100% exact hit**.
//!   4. If absent AND `view.len() >= 2 && view.key_at(0) < key && key < view.key_at(view.len() - 1)`
//!      -> **100% exact miss** (no other leaf in a B+ tree can contain a key strictly interior to a
//!      live leaf).
//!   5. Otherwise (boundary/gap key, retired leaf, or mismatch/error) -> **fall back cleanly to
//!      authoritative B+ tree descent** (which propagates any real I/O or CRC error on the true path!).

use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use thiserror::Error;

use crate::cache::{CacheKey, FastBuildHasher, S3FifoPageCache, StripedCounter};
use crate::io::{IoError, PageStore};
use crate::key::{DbKey, H256, KeyTag, NibblePath};
use crate::page::{
    AlignedPage, FanOutPageView, KvPageView, PAGE_SIZE, PageError, PageId, PageKind, PageRef,
    RootPage, fanout_bucket_for_key, page_kind_fast,
};

/// On-disk magic for `.lidx` v1 sidecar files.
pub const LIDX_MAGIC_V1: &[u8; 8] = b"EDBLIDX1";
/// On-disk format version for `.lidx`.
pub const LIDX_VERSION_V1: u32 = 1;
/// Fixed header size (160 bytes) + 32-byte `fanout_non_null_mask`.
const LIDX_HEADER_LEN: usize = 160;
const LIDX_FANOUT_MASK_LEN: usize = 32;
const LIDX_PREFIX_LEN: usize = LIDX_HEADER_LEN + LIDX_FANOUT_MASK_LEN;
const LIDX_TRAILER_LEN: usize = 4;
const LIDX_BUCKETS: usize = 65_537;
const LIDX_FLAG_HAS_FANOUT_MASK: u32 = 1;

/// Maximum number of retired `physical_root` pages tracked before automatically detaching `.lidx`.
pub const MAX_RETIRED_LEAVES: usize = 2_000_000;

/// Milestone 58-C1: Maximum number of live newly-written leaf spans tracked in [`DeltaLeafOverlay`]
/// (`250_000` spans ≈ `30–36 MiB` RAM cap). Once reached, retired spans continue to be pruned while
/// additional new spans fall back cleanly to the authoritative B+ tree (zero soundness risk).
pub const MAX_DELTA_LEAF_SPANS: usize = 250_000;

/// Hard upper bound on `.lidx` table entry counts (~128M entries ~= 1 GiB) protecting against
/// malformed/sparse sidecar files attempting OOM on load.
const MAX_LIDX_ENTRIES: usize = 128_000_000;

/// Pages per CoW bitmap chunk in [`RetiredLeafSet`] (`128 * 64 = 8,192` pages = `1 KiB`/chunk).
const RETIRED_CHUNK_WORDS: usize = 128;
const RETIRED_CHUNK_SHIFT: u32 = 13; // 2^13 = 8,192
const RETIRED_CHUNK_MASK: u32 = (1u32 << RETIRED_CHUNK_SHIFT) - 1;

/// Bounded chunk size for ascending `L1`/`L2` branch reads during `.lidx` construction
/// (`256 * 4 KiB = 1 MiB` max buffered pages per worker!).
const BUILD_READ_BATCH_PAGES: usize = 256;

/// Errors returned while building, saving, or loading a [`LeafDirectory`].
#[derive(Debug, Error)]
pub enum LeafDirError {
    #[error("I/O error: {0}")]
    Io(#[from] IoError),
    #[error("page decode/integrity error: {0}")]
    Page(#[from] PageError),
    #[error("no valid root page found in database file")]
    NoValidRoot,
    #[error("root slot UUID mismatch")]
    UuidMismatch,
    #[error("leaf page id {0} exceeds u32::MAX supported by compact .lidx")]
    PageIdOverflow(PageId),
    #[error("entry count overflow while constructing .lidx")]
    EntryCountOverflow,
    #[error("unexpected tree level: expected {expected}, actual {actual}")]
    LevelMismatch { expected: u8, actual: u8 },
}

/// Cryptographic + physical database head identity binding a `.lidx` sidecar to ONE exact state.
///
/// Binding `state_root`, `block_hash`, and `next_id` alongside `(db_uuid, snapshot_gen,
/// physical_root)` prevents a valid `.lidx` from a divergent snapshot copy (which preserves
/// `db_uuid` and could reuse the same generation/root PageRef) from ever attaching!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafDirIdentity {
    pub db_uuid: [u8; 16],
    pub state_root: H256,
    pub block_hash: H256,
    pub snapshot_gen: u64,
    pub physical_root: PageRef,
    pub next_id: PageId,
}

impl LeafDirIdentity {
    #[inline]
    pub fn from_root_page(root: &RootPage) -> Self {
        Self {
            db_uuid: root.db_uuid,
            state_root: root.state_root,
            block_hash: root.block_hash,
            snapshot_gen: root.generation,
            physical_root: root.physical_root,
            next_id: root.next_id,
        }
    }
}

/// Compact 8-byte leaf directory entry (`48`-bit key prefix with top 16 bits implicit in bucket).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactLeafEntry {
    pub key_mid32: u32,
    pub page_id: u32,
}

const _: () = assert!(std::mem::size_of::<CompactLeafEntry>() == 8);

/// Span of `multi_slot_entries` covering a multi-leaf contract account (`>= 2` leaves).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiOwnerSpan {
    pub acct: [u8; 32],
    pub start: u32,
    pub len: u32,
}

const _: () = assert!(std::mem::size_of::<MultiOwnerSpan>() == 40);

/// Default `.lidx` sidecar path for a database file (`<db_path>.lidx`).
pub fn default_lidx_path(db_path: &Path) -> PathBuf {
    let mut os = OsString::from(db_path.as_os_str());
    os.push(".lidx");
    PathBuf::from(os)
}

/// Persistent 2-level CoW chunked bitmap tracking every `physical_root` `PageId` retired since
/// `LeafDirectory::snapshot_gen`.
///
/// - O(1) lock-free `contains(pid)` (~1 ns, 1 array index + 1 bit test).
/// - O(touched chunks) CoW update on checkpoints (immutable sharing across MVCC `ReadSnapshot`s).
#[derive(Clone, Debug, Default)]
pub struct RetiredLeafSet {
    chunks: Vec<Option<Arc<[u64; RETIRED_CHUNK_WORDS]>>>,
    retired_count: usize,
}

/// Result of advancing a [`RetiredLeafSet`] across a checkpoint's retired physical pages.
#[derive(Clone, Debug)]
pub enum RetireUpdate {
    /// None of the checkpoint's retired pages fell within `[0, max_page_id]` or all were already retired.
    Unchanged,
    /// Updated immutable snapshot with newly retired pages recorded.
    Updated(Arc<RetiredLeafSet>),
    /// Cumulative retired count exceeded `max_retired`; caller MUST detach `.lidx`.
    CapExceeded,
}

impl RetiredLeafSet {
    /// Deterministic compile-time fingerprint of `.lidx` & `RetiredLeafSet` protocol constants.
    #[doc(hidden)]
    pub const fn soundness_layout_fingerprint() -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let vals = [
            LIDX_VERSION_V1 as u64,
            LIDX_HEADER_LEN as u64,
            LIDX_FANOUT_MASK_LEN as u64,
            LIDX_TRAILER_LEN as u64,
            LIDX_BUCKETS as u64,
            LIDX_FLAG_HAS_FANOUT_MASK as u64,
            MAX_RETIRED_LEAVES as u64,
            RETIRED_CHUNK_WORDS as u64,
            RETIRED_CHUNK_SHIFT as u64,
            RETIRED_CHUNK_MASK as u64,
        ];
        let mut i = 0;
        while i < vals.len() {
            h ^= vals[i];
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            i += 1;
        }
        h
    }

    #[inline]
    pub fn empty() -> Self {
        Self {
            chunks: Vec::new(),
            retired_count: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.retired_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.retired_count == 0
    }

    #[inline]
    pub fn contains(&self, pid: u32) -> bool {
        let chunk_idx = (pid >> RETIRED_CHUNK_SHIFT) as usize;
        let Some(chunk) = self.chunks.get(chunk_idx).and_then(|c| c.as_deref()) else {
            return false;
        };
        let bit_in_chunk = (pid & RETIRED_CHUNK_MASK) as usize;
        let word = chunk[bit_in_chunk >> 6];
        (word & (1u64 << (bit_in_chunk & 63))) != 0
    }

    /// Produce a new persistent snapshot with `pids` marked retired (ignoring pages `> max_page_id`),
    /// or `RetireUpdate::CapExceeded` if the cumulative retired count would exceed `max_retired`.
    pub fn advance(&self, pids: &[PageId], max_page_id: u64, max_retired: usize) -> RetireUpdate {
        if pids.is_empty() {
            return RetireUpdate::Unchanged;
        }
        let remaining_budget = max_retired.saturating_sub(self.retired_count);
        let max_u32 = max_page_id.min(u32::MAX as u64);
        let mut to_add: Vec<u32> = Vec::new();
        for &pid in pids {
            if pid <= max_u32 {
                let p32 = pid as u32;
                if !self.contains(p32) {
                    if remaining_budget == 0 {
                        return RetireUpdate::CapExceeded;
                    }
                    to_add.push(p32);
                }
            }
        }
        if to_add.is_empty() {
            return RetireUpdate::Unchanged;
        }
        if to_add.len() > 1 {
            to_add.sort_unstable();
            to_add.dedup();
        }
        if to_add.len() > remaining_budget {
            return RetireUpdate::CapExceeded;
        }
        let new_count = self.retired_count + to_add.len();

        let max_chunk_needed = (*to_add.last().unwrap() >> RETIRED_CHUNK_SHIFT) as usize;
        let mut next_chunks = self.chunks.clone();
        if next_chunks.len() <= max_chunk_needed {
            next_chunks.resize(max_chunk_needed + 1, None);
        }

        let mut i = 0;
        while i < to_add.len() {
            let chunk_idx = (to_add[i] >> RETIRED_CHUNK_SHIFT) as usize;
            let mut words = next_chunks[chunk_idx]
                .as_deref()
                .copied()
                .unwrap_or([0u64; RETIRED_CHUNK_WORDS]);
            while i < to_add.len() && ((to_add[i] >> RETIRED_CHUNK_SHIFT) as usize) == chunk_idx {
                let bit = (to_add[i] & RETIRED_CHUNK_MASK) as usize;
                words[bit >> 6] |= 1u64 << (bit & 63);
                i += 1;
            }
            next_chunks[chunk_idx] = Some(Arc::new(words));
        }

        RetireUpdate::Updated(Arc::new(Self {
            chunks: next_chunks,
            retired_count: new_count,
        }))
    }
}

/// Milestone 58-C1: Live key-range span for a newly written `physical_root` `L0` leaf extracted
/// directly from `CowTx`'s `PendingEncode::Data` on checkpoint (zero extra disk reads/decodes!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaLeafSpan {
    pub first_key: DbKey,
    pub last_key: DbKey,
    pub page_ref: PageRef,
}

/// Persistent 256-bucket sorted overlay of newly written `physical_root` `L0` leaves since
/// `LeafDirectory::snapshot_gen`.
///
/// - Each bucket `b` (`0..=255`) stores disjoint, strictly ascending `[first_key, last_key]` spans
///   sharing `fanout_bucket_for_key == Some(b)`.
/// - CoW per bucket across checkpoints: untouched buckets share their `Arc<Vec<DeltaLeafSpan>>` in
///   O(1), while retired `page_ref.id`s are unconditionally pruned so no retired leaf is ever
///   returned.
/// - Strictly bounded by `MAX_DELTA_LEAF_SPANS` (`250_000` spans ≈ `30–36 MiB`).
#[derive(Clone, Debug)]
pub struct DeltaLeafOverlay {
    buckets: Box<[Option<Arc<Vec<DeltaLeafSpan>>>; 256]>,
    span_count: usize,
}

impl Default for DeltaLeafOverlay {
    fn default() -> Self {
        Self::empty()
    }
}

impl DeltaLeafOverlay {
    /// Deterministic compile-time fingerprint of `DeltaLeafOverlay` protocol constants.
    #[doc(hidden)]
    pub const fn soundness_layout_fingerprint() -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let vals = [
            256u64,
            MAX_DELTA_LEAF_SPANS as u64,
            std::mem::size_of::<DeltaLeafSpan>() as u64,
        ];
        let mut i = 0;
        while i < vals.len() {
            h ^= vals[i];
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            i += 1;
        }
        h
    }

    pub fn empty() -> Self {
        Self {
            buckets: Box::new(std::array::from_fn(|_| None)),
            span_count: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.span_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.span_count == 0
    }

    /// Binary-search `buckets[first_byte]` for a live delta leaf covering `key`.
    #[inline]
    pub fn lookup_key(&self, key: &DbKey) -> Option<PageRef> {
        if self.span_count == 0 {
            return None;
        }
        let b = fanout_bucket_for_key(key)?;
        let bucket = self.buckets[b as usize].as_deref()?;
        let pos = bucket.partition_point(|s| s.first_key <= *key);
        if pos == 0 {
            return None;
        }
        let span = &bucket[pos - 1];
        if *key <= span.last_key {
            Some(span.page_ref)
        } else {
            None
        }
    }

    /// Produce the next persistent [`DeltaLeafOverlay`] for a checkpoint by:
    /// 1. Unconditionally pruning every existing span whose `page_ref.id` is in
    ///    `retired_physical_pages` (regardless of `LeafDirectory::max_page_id`), AND
    /// 2. Merging valid single-bucket `new_spans` up to `max_spans` while enforcing strict
    ///    non-overlapping sorted order per bucket.
    ///
    /// Returns `None` if the overlay is unchanged (caller reuses its existing `Option<Arc<Self>>`).
    pub fn advance(
        prev: Option<&Arc<Self>>,
        retired_physical_pages: &[PageId],
        new_spans: &[DeltaLeafSpan],
        max_spans: usize,
    ) -> Option<Option<Arc<Self>>> {
        let prev_empty = prev.is_none_or(|d| d.is_empty());
        if prev_empty && new_spans.is_empty() {
            return None;
        }
        if retired_physical_pages.is_empty() && new_spans.is_empty() {
            return None;
        }

        let retired_set: HashSet<PageId, FastBuildHasher> =
            if !prev_empty && !retired_physical_pages.is_empty() {
                let mut set =
                    HashSet::with_capacity_and_hasher(retired_physical_pages.len(), FastBuildHasher);
                for &pid in retired_physical_pages {
                    set.insert(pid);
                }
                set
            } else {
                HashSet::with_hasher(FastBuildHasher)
            };

        // Single-pass prune: retain surviving spans per bucket without rescanning or re-sorting
        // already-sorted surviving subsequences. Untouched buckets share their existing `Arc`.
        let mut pruned_vecs: [Option<Vec<DeltaLeafSpan>>; 256] = std::array::from_fn(|_| None);
        let mut pruned_total = 0usize;
        let mut any_pruned = false;
        if let Some(prev_overlay) = prev {
            for (b, existing_opt) in prev_overlay.buckets.iter().enumerate() {
                let Some(existing) = existing_opt.as_deref() else {
                    continue;
                };
                if retired_set.is_empty() {
                    pruned_total += existing.len();
                    continue;
                }
                if let Some(first_hit) = existing
                    .iter()
                    .position(|s| retired_set.contains(&s.page_ref.id))
                {
                    any_pruned = true;
                    let mut kept = Vec::with_capacity(existing.len().saturating_sub(1));
                    kept.extend_from_slice(&existing[..first_hit]);
                    for &s in &existing[first_hit + 1..] {
                        if !retired_set.contains(&s.page_ref.id) {
                            kept.push(s);
                        }
                    }
                    pruned_total += kept.len();
                    pruned_vecs[b] = Some(kept);
                } else {
                    pruned_total += existing.len();
                }
            }
        }

        let remaining_add_budget = max_spans.saturating_sub(pruned_total);
        let mut new_by_bucket: [Vec<DeltaLeafSpan>; 256] = std::array::from_fn(|_| Vec::new());
        let mut new_valid_total = 0usize;
        if remaining_add_budget > 0 {
            for &span in new_spans {
                if new_valid_total >= remaining_add_budget {
                    break;
                }
                if span.first_key > span.last_key {
                    continue;
                }
                if let (Some(b_lo), Some(b_hi)) = (
                    fanout_bucket_for_key(&span.first_key),
                    fanout_bucket_for_key(&span.last_key),
                ) && b_lo == b_hi
                {
                    new_by_bucket[b_lo as usize].push(span);
                    new_valid_total += 1;
                }
            }
        }

        if !any_pruned && new_valid_total == 0 {
            return None;
        }

        let mut next_buckets: Box<[Option<Arc<Vec<DeltaLeafSpan>>>; 256]> = match prev {
            Some(prev_overlay) => prev_overlay.buckets.clone(),
            None => Box::new(std::array::from_fn(|_| None)),
        };
        let mut total_spans = 0usize;

        let span_cmp = |a: &DeltaLeafSpan, b: &DeltaLeafSpan| {
            a.first_key.cmp(&b.first_key).then_with(|| {
                b.page_ref
                    .birth_generation
                    .cmp(&a.page_ref.birth_generation)
            })
        };
        let push_non_overlapping = |clean: &mut Vec<DeltaLeafSpan>, span: DeltaLeafSpan| {
            if let Some(last) = clean.last().copied()
                && span.first_key <= last.last_key
            {
                if span.page_ref.birth_generation > last.page_ref.birth_generation {
                    clean.pop();
                    clean.push(span);
                } else if span.page_ref.birth_generation == last.page_ref.birth_generation {
                    clean.pop();
                }
                return;
            }
            clean.push(span);
        };

        for b in 0..256 {
            let pruned_opt = pruned_vecs[b].take();
            let add_vec = &mut new_by_bucket[b];

            if pruned_opt.is_none() && add_vec.is_empty() {
                if let Some(existing) = next_buckets[b].as_deref() {
                    total_spans += existing.len();
                }
                continue;
            }

            // Fast path: prune-only bucket (already strictly sorted & non-overlapping!).
            if add_vec.is_empty() {
                let kept = pruned_opt.unwrap();
                if kept.is_empty() {
                    next_buckets[b] = None;
                } else {
                    total_spans += kept.len();
                    next_buckets[b] = Some(Arc::new(kept));
                }
                continue;
            }

            if add_vec.len() > 1 {
                add_vec.sort_unstable_by(span_cmp);
            }
            let existing_slice: &[DeltaLeafSpan] = match pruned_opt.as_deref() {
                Some(v) => v,
                None => next_buckets[b].as_deref().map_or(&[], Vec::as_slice),
            };

            let mut clean = Vec::with_capacity(existing_slice.len() + add_vec.len());
            let mut i = 0usize;
            let mut j = 0usize;
            while i < existing_slice.len() && j < add_vec.len() {
                if span_cmp(&existing_slice[i], &add_vec[j]) != std::cmp::Ordering::Greater {
                    push_non_overlapping(&mut clean, existing_slice[i]);
                    i += 1;
                } else {
                    push_non_overlapping(&mut clean, add_vec[j]);
                    j += 1;
                }
            }
            while i < existing_slice.len() {
                push_non_overlapping(&mut clean, existing_slice[i]);
                i += 1;
            }
            while j < add_vec.len() {
                push_non_overlapping(&mut clean, add_vec[j]);
                j += 1;
            }

            if clean.is_empty() {
                next_buckets[b] = None;
            } else {
                total_spans += clean.len();
                next_buckets[b] = Some(Arc::new(clean));
            }
        }

        if total_spans == 0 {
            Some(None)
        } else {
            Some(Some(Arc::new(Self {
                buckets: next_buckets,
                span_count: total_spans,
            })))
        }
    }
}

/// MVCC-consistent descriptor attached to each [`crate::ring::Published`] snapshot, binding a
/// [`LeafDirectory`], its [`RetiredLeafSet`], and its Milestone 58-C1 [`DeltaLeafOverlay`]
/// strictly to the exact `(bound_physical_root, bound_disk_gen)` they describe.
#[derive(Clone, Debug)]
pub struct PublishedLeafDir {
    pub dir: Arc<LeafDirectory>,
    pub retired: Arc<RetiredLeafSet>,
    pub delta: Option<Arc<DeltaLeafOverlay>>,
    bound_physical_root: PageRef,
    bound_disk_gen: u64,
}

impl PublishedLeafDir {
    #[inline]
    pub(crate) fn new(dir: Arc<LeafDirectory>) -> Self {
        let bound_physical_root = dir.base_physical_root();
        let bound_disk_gen = dir.snapshot_gen();
        Self {
            dir,
            retired: Arc::new(RetiredLeafSet::empty()),
            delta: None,
            bound_physical_root,
            bound_disk_gen,
        }
    }

    /// Exact `physical_root` `PageRef` to which `(dir, retired, delta)` is mathematically bound.
    #[inline]
    pub fn bound_physical_root(&self) -> PageRef {
        self.bound_physical_root
    }

    /// Exact durable `disk.generation` to which `(dir, retired, delta)` is mathematically bound.
    /// Every live leaf in `dir` (unretired) or `delta` satisfies `birth_generation <= bound_disk_gen`.
    #[inline]
    pub fn bound_disk_gen(&self) -> u64 {
        self.bound_disk_gen
    }

    /// Number of newly-written live leaf spans currently indexed in [`DeltaLeafOverlay`].
    #[inline]
    pub fn delta_span_count(&self) -> usize {
        self.delta.as_deref().map_or(0, DeltaLeafOverlay::len)
    }

    /// Snapshot telemetry including both retired leaves and active `DeltaLeafOverlay` spans.
    #[inline]
    pub fn stats(&self) -> LeafDirStats {
        self.dir
            .stats_with_delta(self.retired.len(), self.delta_span_count())
    }

    /// Compute the next MVCC [`PublishedLeafDir`] after a checkpoint (pure, lock-free so callers
    /// can compute this BEFORE acquiring `pub_lock` / `coord_lock`!).
    pub(crate) fn advance_for_checkpoint(
        &self,
        new_disk_gen: u64,
        new_physical_root: PageRef,
        retired_physical_pages: &[PageId],
        new_leaf_spans: &[DeltaLeafSpan],
    ) -> Option<Arc<Self>> {
        if new_disk_gen < self.bound_disk_gen || new_disk_gen < self.dir.snapshot_gen() {
            return None;
        }
        let next_retired = match self.retired.advance(
            retired_physical_pages,
            self.dir.max_page_id(),
            MAX_RETIRED_LEAVES,
        ) {
            RetireUpdate::Unchanged => Arc::clone(&self.retired),
            RetireUpdate::Updated(r) => r,
            RetireUpdate::CapExceeded => return None,
        };
        let next_delta = match DeltaLeafOverlay::advance(
            self.delta.as_ref(),
            retired_physical_pages,
            new_leaf_spans,
            MAX_DELTA_LEAF_SPANS,
        ) {
            Some(updated) => updated,
            None => self.delta.clone(),
        };
        Some(Arc::new(Self {
            dir: Arc::clone(&self.dir),
            retired: next_retired,
            delta: next_delta,
            bound_physical_root: new_physical_root,
            bound_disk_gen: new_disk_gen,
        }))
    }

    /// Resolve a key to its live, unretired `PageRef`.
    ///
    /// Checks base `.lidx` first (strictly enforcing `birth_generation <= dir.snapshot_gen()` and
    /// `!retired.contains(id)`); if absent or retired in base `.lidx`, binary-searches
    /// `DeltaLeafOverlay::buckets[first_byte]`, strictly enforcing `birth_generation <= bound_disk_gen`.
    ///
    /// Returns `None` (caller falls back cleanly to authoritative B+ tree) on any miss.
    #[inline]
    pub fn lookup_live_key(&self, key: &DbKey) -> Option<PageRef> {
        if let Some(pref) = self.dir.lookup_key(key)
            && pref.id <= u32::MAX as u64
            && pref.birth_generation <= self.dir.snapshot_gen()
            && !self.retired.contains(pref.id as u32)
        {
            return Some(pref);
        }
        self.delta
            .as_deref()
            .and_then(|d| d.lookup_key(key))
            .filter(|pref| pref.birth_generation <= self.bound_disk_gen)
    }
}

/// Telemetry and shape snapshot for an active [`LeafDirectory`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LeafDirStats {
    pub leaf_count: u64,
    pub base_entries: usize,
    pub multi_owners: usize,
    pub multi_slot_entries: usize,
    pub birth_gen_overrides: usize,
    pub memory_bytes: usize,
    pub snapshot_gen: u64,
    pub retired_leaves: usize,
    pub delta_spans: usize,
    pub hits: u64,
    pub fallbacks: u64,
    pub disk_reads: u64,
}

/// Compact 1-Hop Leaf Directory indexing every `L0` leaf of `physical_root` directly from `L1`
/// branches (zero `L0` reads during build; `~8 B/leaf` RAM).
#[derive(Debug)]
pub struct LeafDirectory {
    identity: LeafDirIdentity,
    max_page_id: u64,
    total_leaf_count: u64,
    base_birth_gen: u64,
    birth_gen_overrides: HashMap<u32, u64, FastBuildHasher>,
    fanout_non_null_mask: [u64; 4],
    base_buckets: Box<[u32; LIDX_BUCKETS]>,
    base_entries: Vec<CompactLeafEntry>,
    multi_owner_buckets: Box<[u32; LIDX_BUCKETS]>,
    multi_owners: Vec<MultiOwnerSpan>,
    multi_slot_entries: Vec<CompactLeafEntry>,
    hits: StripedCounter,
    fallbacks: StripedCounter,
    disk_reads: StripedCounter,
}

impl LeafDirectory {
    #[inline]
    pub fn identity(&self) -> LeafDirIdentity {
        self.identity
    }

    #[inline]
    pub fn db_uuid(&self) -> [u8; 16] {
        self.identity.db_uuid
    }

    #[inline]
    pub fn snapshot_gen(&self) -> u64 {
        self.identity.snapshot_gen
    }

    #[inline]
    pub fn base_physical_root(&self) -> PageRef {
        self.identity.physical_root
    }

    #[inline]
    pub fn max_page_id(&self) -> u64 {
        self.max_page_id
    }

    #[inline]
    pub fn leaf_count(&self) -> u64 {
        self.total_leaf_count
    }

    #[inline]
    pub fn multi_owner_count(&self) -> usize {
        self.multi_owners.len()
    }

    #[inline]
    pub fn record_hit(&self) {
        #[cfg(feature = "storage-read-trace")]
        crate::db::read_trace::directory(1, 0);
        self.hits.inc();
    }

    #[inline]
    pub fn record_hits(&self, n: u64) {
        #[cfg(feature = "storage-read-trace")]
        crate::db::read_trace::directory(n, 0);
        self.hits.add(n);
    }

    #[inline]
    pub fn record_fallback(&self) {
        #[cfg(feature = "storage-read-trace")]
        crate::db::read_trace::directory(0, 1);
        self.fallbacks.inc();
    }

    #[inline]
    pub fn record_fallbacks(&self, n: u64) {
        #[cfg(feature = "storage-read-trace")]
        crate::db::read_trace::directory(0, n);
        self.fallbacks.add(n);
    }

    #[inline]
    pub fn record_disk_read(&self) {
        self.disk_reads.inc();
    }

    #[inline]
    pub fn record_disk_reads(&self, n: u64) {
        self.disk_reads.add(n);
    }

    /// Approximate in-memory footprint in bytes of all compact lookup tables.
    pub fn memory_bytes(&self) -> usize {
        let base_buckets_bytes = LIDX_BUCKETS * std::mem::size_of::<u32>();
        let multi_buckets_bytes = LIDX_BUCKETS * std::mem::size_of::<u32>();
        let base_entries_bytes = self.base_entries.len() * std::mem::size_of::<CompactLeafEntry>();
        let multi_owners_bytes = self.multi_owners.len() * std::mem::size_of::<MultiOwnerSpan>();
        let multi_slot_bytes =
            self.multi_slot_entries.len() * std::mem::size_of::<CompactLeafEntry>();
        let overrides_bytes = self.birth_gen_overrides.len() * 24;
        std::mem::size_of::<Self>()
            + base_buckets_bytes
            + multi_buckets_bytes
            + base_entries_bytes
            + multi_owners_bytes
            + multi_slot_bytes
            + overrides_bytes
    }

    /// Snapshot current telemetry and table shape statistics.
    pub fn stats(&self, retired_leaves: usize) -> LeafDirStats {
        self.stats_with_delta(retired_leaves, 0)
    }

    /// Snapshot current telemetry including active `DeltaLeafOverlay` span count.
    pub fn stats_with_delta(&self, retired_leaves: usize, delta_spans: usize) -> LeafDirStats {
        LeafDirStats {
            leaf_count: self.total_leaf_count,
            base_entries: self.base_entries.len(),
            multi_owners: self.multi_owners.len(),
            multi_slot_entries: self.multi_slot_entries.len(),
            birth_gen_overrides: self.birth_gen_overrides.len(),
            memory_bytes: self.memory_bytes(),
            snapshot_gen: self.identity.snapshot_gen,
            retired_leaves,
            delta_spans,
            hits: self.hits.load(),
            fallbacks: self.fallbacks.load(),
            disk_reads: self.disk_reads.load(),
        }
    }

    /// Exact `PageRef` reconstruction for an indexed leaf `pid` (0 extra bytes for `base_birth_gen`
    /// leaves, exact override lookup for `< 0.1%` non-base leaves).
    #[inline]
    pub fn page_ref_for_id(&self, pid: u32) -> PageRef {
        let birth_generation = if self.birth_gen_overrides.is_empty() {
            self.base_birth_gen
        } else {
            self.birth_gen_overrides
                .get(&pid)
                .copied()
                .unwrap_or(self.base_birth_gen)
        };
        PageRef {
            id: pid as PageId,
            birth_generation,
        }
    }

    #[inline]
    fn fanout_bucket_present(&self, first_byte: u8) -> bool {
        let idx = first_byte as usize;
        (self.fanout_non_null_mask[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Exact `slice.partition_point(|e| e.key_mid32 <= target)` accelerated for uniformly
    /// distributed Keccak-256 `key_mid32` prefixes via 1-step linear interpolation (plus slope
    /// refinement for large multi-leaf contracts) and bounded exponential gallop (`O(log N)`
    /// worst-case on arbitrary sorted inputs).
    #[inline]
    fn partition_point_mid32(slice: &[CompactLeafEntry], target: u32) -> usize {
        let len = slice.len();
        if len <= 8 {
            let mut pos = 0usize;
            for e in slice {
                pos += usize::from(e.key_mid32 <= target);
            }
            return pos;
        }

        let mut est = (((target as u64) * (len as u64)) >> 32) as usize;
        if est >= len {
            est = len - 1;
        }

        let k0 = slice[est].key_mid32;
        if len >= 512 && k0 != target {
            let refined = if k0 < target {
                let delta = ((((target - k0) as u64) * (len as u64)) >> 32) as usize;
                est.saturating_add(delta).min(len - 1)
            } else {
                let delta = ((((k0 - target) as u64) * (len as u64)) >> 32) as usize;
                est.saturating_sub(delta)
            };
            if refined != est {
                let k1 = slice[refined].key_mid32;
                if (k0 < target && k1 >= k0) || (k0 > target && k1 <= k0) {
                    est = refined;
                }
            }
        }

        let (lo, hi) = if slice[est].key_mid32 <= target {
            let mut lo = est + 1;
            let mut step = 8usize;
            let mut hi = lo.saturating_add(step).min(len);
            while hi < len && slice[hi - 1].key_mid32 <= target {
                lo = hi;
                step <<= 1;
                hi = lo.saturating_add(step).min(len);
            }
            (lo, hi)
        } else {
            let mut hi = est;
            let mut step = 8usize;
            let mut lo = hi.saturating_sub(step);
            while lo > 0 && slice[lo].key_mid32 > target {
                hi = lo;
                step <<= 1;
                lo = hi.saturating_sub(step);
            }
            (lo, hi)
        };

        if hi - lo <= 8 {
            let mut pos = lo;
            for e in &slice[lo..hi] {
                pos += usize::from(e.key_mid32 <= target);
            }
            pos
        } else {
            lo + slice[lo..hi].partition_point(|e| e.key_mid32 <= target)
        }
    }

    #[inline(always)]
    fn fast_cmp_32(a: &[u8; 32], b: &[u8; 32]) -> std::cmp::Ordering {
        let (ac, _) = a.as_chunks::<8>();
        let (bc, _) = b.as_chunks::<8>();
        for i in 0..4 {
            let aw = u64::from_be_bytes(ac[i]);
            let bw = u64::from_be_bytes(bc[i]);
            if aw != bw {
                return aw.cmp(&bw);
            }
        }
        std::cmp::Ordering::Equal
    }

    #[inline]
    fn find_multi_owner<'a>(
        owners: &'a [MultiOwnerSpan],
        acct: &[u8; 32],
    ) -> Option<&'a MultiOwnerSpan> {
        if owners.len() <= 4 {
            let target_head = u64::from_ne_bytes(acct[..8].try_into().unwrap());
            for o in owners {
                if u64::from_ne_bytes(o.acct[..8].try_into().unwrap()) == target_head
                    && o.acct == *acct
                {
                    return Some(o);
                }
            }
            None
        } else {
            owners
                .binary_search_by(|o| Self::fast_cmp_32(&o.acct, acct))
                .ok()
                .map(|rel| &owners[rel])
        }
    }

    /// Lookup candidate `L0` leaf `PageRef` for `FlatAccount(acct)`.
    #[inline]
    pub fn lookup_account(&self, acct: &[u8; 32]) -> Option<PageRef> {
        if self.base_entries.is_empty() || !self.fanout_bucket_present(acct[0]) {
            return None;
        }
        let bucket = u16::from_be_bytes([acct[0], acct[1]]) as usize;
        let target_mid32 = u32::from_be_bytes([acct[2], acct[3], acct[4], acct[5]]);
        let start = self.base_buckets[bucket] as usize;
        let end = self.base_buckets[bucket + 1] as usize;
        let slice = &self.base_entries[start..end];
        let pos = Self::partition_point_mid32(slice, target_mid32);
        let entry = if pos > 0 {
            slice[pos - 1]
        } else if start > 0 {
            self.base_entries[start - 1]
        } else {
            return None;
        };
        Some(self.page_ref_for_id(entry.page_id))
    }

    /// Lookup candidate `L0` leaf `PageRef` for `FlatStorage(acct, slot)`.
    #[inline]
    pub fn lookup_storage(&self, acct: &[u8; 32], slot: &[u8; 32]) -> Option<PageRef> {
        if !self.fanout_bucket_present(acct[0]) {
            return None;
        }
        let bucket = u16::from_be_bytes([acct[0], acct[1]]) as usize;
        let m_start = self.multi_owner_buckets[bucket] as usize;
        let m_end = self.multi_owner_buckets[bucket + 1] as usize;
        if m_start < m_end
            && let Some(span) = Self::find_multi_owner(&self.multi_owners[m_start..m_end], acct)
        {
            let s_start = span.start as usize;
            let s_end = s_start + span.len as usize;
            let entries = &self.multi_slot_entries[s_start..s_end];
            if entries.is_empty() {
                return None;
            }
            let target_slot_mid32 = u32::from_be_bytes([slot[0], slot[1], slot[2], slot[3]]);
            let pos = Self::partition_point_mid32(entries, target_slot_mid32);
            if pos > 0 {
                return Some(self.page_ref_for_id(entries[pos - 1].page_id));
            }
            return None;
        }
        self.lookup_account(acct)
    }

    /// Dispatch a `DbKey` lookup (`FlatAccount`, `FlatStorage`, and Format v6 co-located
    /// `StateMerkleAnchor` / `StorageMerkleAnchor` keys; returns `None` for other keys).
    #[inline]
    pub fn lookup_key(&self, key: &DbKey) -> Option<PageRef> {
        match key.tag {
            KeyTag::FlatAccount if key.path.len() == 64 => {
                let pb = key.path.packed_bytes();
                let acct: &[u8; 32] = pb[..32].try_into().ok()?;
                self.lookup_account(acct)
            }
            KeyTag::FlatStorage if key.path.len() == 128 => {
                let pb = key.path.packed_bytes();
                let acct: &[u8; 32] = pb[..32].try_into().ok()?;
                let slot: &[u8; 32] = pb[32..64].try_into().ok()?;
                self.lookup_storage(acct, slot)
            }
            KeyTag::StateMerkleAnchor if (2..=63).contains(&key.path.len()) => {
                let pb = key.path.packed_bytes();
                let mut acct_lo = [0u8; 32];
                let n = pb.len().min(32);
                acct_lo[..n].copy_from_slice(&pb[..n]);
                self.lookup_account(&acct_lo)
            }
            KeyTag::StorageMerkleAnchor if (64..=127).contains(&key.path.len()) => {
                let pb = key.path.packed_bytes();
                let acct: &[u8; 32] = pb[..32].try_into().ok()?;
                let mut slot_lo = [0u8; 32];
                if pb.len() > 32 {
                    let tail = &pb[32..];
                    let n = tail.len().min(32);
                    slot_lo[..n].copy_from_slice(&tail[..n]);
                }
                self.lookup_storage(acct, &slot_lo)
            }
            _ => None,
        }
    }

    /// Build a [`LeafDirectory`] strictly from `identity.physical_root`'s `L1` branch pages (ZERO
    /// `L0` leaf reads!). Handles trees of any height (`H = 1..=6`) and both `FanOutPage` (v3–v6)
    /// and `Branch`/`Data` (v1–v2) roots in bounded `1 MiB`/worker page-read chunks.
    pub fn build_from_physical_root(
        identity: LeafDirIdentity,
        store: &dyn PageStore,
        cache: Option<&S3FifoPageCache>,
    ) -> Result<Self, LeafDirError> {
        let physical_root = identity.physical_root;
        let max_next_id = identity.next_id;
        let max_page_id = max_next_id.saturating_sub(1);
        let root_page = read_page_cached_or_store(physical_root, store, cache)?;

        let (fanout_non_null_mask, parts) = if page_kind_fast(&root_page) == Some(PageKind::FanOut)
        {
            let fview = FanOutPageView::decode(&root_page, Some(physical_root), Some(max_next_id))?;
            let mut mask = [0u64; 4];
            let mut subtrees: Vec<(u8, PageRef, u8)> = Vec::with_capacity(256);
            for (b, cref, clvl) in fview.iter_non_null() {
                let idx = b as usize;
                mask[idx >> 6] |= 1u64 << (idx & 63);
                subtrees.push((b, cref, clvl));
            }
            let parts = build_fanout_subtrees(&subtrees, max_next_id, store, cache)?;
            (mask, parts)
        } else {
            let view = KvPageView::decode(&root_page, Some(physical_root), None, Some(max_next_id))?;
            let lb = DbKey {
                path: NibblePath::empty(),
                tag: KeyTag::StateNode,
            };
            let mut part = BucketBuildPart::new(None);
            if view.is_leaf() {
                part.push_leaf(&lb, physical_root)?;
            } else {
                collect_subtree_into_part(
                    physical_root,
                    view.header.tree_level,
                    lb,
                    max_next_id,
                    store,
                    cache,
                    &mut part,
                )?;
            }
            part.finish();
            ([u64::MAX; 4], vec![part])
        };

        finalize_parts(identity, max_page_id, fanout_non_null_mask, parts)
    }

    /// Open-less read-only builder for offline CLI tools (`ethrexdb-lidx`): reads `RootPage`
    /// slots `0` and `1` with zero writes, selects the winning durable root using identical
    /// rules to `Database::open`, and builds `LeafDirectory` from `L1` branches only.
    ///
    /// Returns `(directory, format_major, block_number)`.
    pub fn build_from_store_readonly(
        store: &dyn PageStore,
    ) -> Result<(Self, u16, u64), LeafDirError> {
        let (winner, format_major) = read_winning_root_readonly(store)?;
        let identity = LeafDirIdentity::from_root_page(&winner);
        let dir = Self::build_from_physical_root(identity, store, None)?;
        Ok((dir, format_major, winner.block_number))
    }

    /// Open-less read-only sidecar verifier: reads ONLY `RootPage` slots `0` and `1` (2 pages)
    /// and validates `path` against the winning root's full [`LeafDirIdentity`].
    pub fn verify_from_store_readonly(
        path: &Path,
        store: &dyn PageStore,
    ) -> Result<Option<(Self, u16, u64)>, LeafDirError> {
        let (winner, format_major) = read_winning_root_readonly(store)?;
        let identity = LeafDirIdentity::from_root_page(&winner);
        let loaded = Self::load_from_path(path, identity)?;
        Ok(loaded.map(|dir| (dir, format_major, winner.block_number)))
    }

    /// Persist this [`LeafDirectory`] atomically to `path` via an exclusively created (`O_EXCL`)
    /// unique same-directory temporary file + `sync_all` + `rename` + parent-dir fsync in
    /// `EDBLIDX1` format protected by a full-file CRC32C checksum.
    pub fn save_to_path(&self, path: &Path) -> Result<(), LeafDirError> {
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("ethrexdb.lidx");
        let tmp_name = format!(".{file_name}.tmp.{}", uuid::Uuid::new_v4());
        let tmp_path = parent.join(tmp_name);

        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(IoError::from)?;

        let write_res = self.write_to_file(file);
        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
        if let Err(err) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(LeafDirError::Io(IoError::from(err)));
        }
        crate::io::posix::sync_parent_dir(path)?;
        Ok(())
    }

    fn write_to_file(&self, file: File) -> Result<(), LeafDirError> {
        let mut writer = BufWriter::with_capacity(1024 * 1024, file);
        let mut crc = 0u32;

        let base_entries_len =
            u32::try_from(self.base_entries.len()).map_err(|_| LeafDirError::EntryCountOverflow)?;
        let multi_owners_len =
            u32::try_from(self.multi_owners.len()).map_err(|_| LeafDirError::EntryCountOverflow)?;
        let multi_slot_entries_len = u32::try_from(self.multi_slot_entries.len())
            .map_err(|_| LeafDirError::EntryCountOverflow)?;
        let overrides_len = u32::try_from(self.birth_gen_overrides.len())
            .map_err(|_| LeafDirError::EntryCountOverflow)?;

        let mut header = [0u8; LIDX_HEADER_LEN];
        header[0..8].copy_from_slice(LIDX_MAGIC_V1);
        header[8..12].copy_from_slice(&LIDX_VERSION_V1.to_le_bytes());
        header[12..16].copy_from_slice(&LIDX_FLAG_HAS_FANOUT_MASK.to_le_bytes());
        header[16..32].copy_from_slice(&self.identity.db_uuid);
        header[32..40].copy_from_slice(&self.identity.snapshot_gen.to_le_bytes());
        header[40..48].copy_from_slice(&self.identity.physical_root.id.to_le_bytes());
        header[48..56].copy_from_slice(&self.identity.physical_root.birth_generation.to_le_bytes());
        header[56..64].copy_from_slice(&self.max_page_id.to_le_bytes());
        header[64..72].copy_from_slice(&self.base_birth_gen.to_le_bytes());
        header[72..76].copy_from_slice(&base_entries_len.to_le_bytes());
        header[76..80].copy_from_slice(&multi_owners_len.to_le_bytes());
        header[80..84].copy_from_slice(&multi_slot_entries_len.to_le_bytes());
        header[84..88].copy_from_slice(&overrides_len.to_le_bytes());
        header[88..96].copy_from_slice(&self.total_leaf_count.to_le_bytes());
        header[96..128].copy_from_slice(self.identity.state_root.as_bytes());
        header[128..160].copy_from_slice(self.identity.block_hash.as_bytes());
        write_bytes_hashed(&mut writer, &header, &mut crc)?;

        let mut mask_buf = [0u8; LIDX_FANOUT_MASK_LEN];
        for (i, w) in self.fanout_non_null_mask.iter().enumerate() {
            mask_buf[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        write_bytes_hashed(&mut writer, &mask_buf, &mut crc)?;

        write_u32_slice_hashed(&mut writer, self.base_buckets.as_slice(), &mut crc)?;
        write_entries_hashed(&mut writer, &self.base_entries, &mut crc)?;
        write_u32_slice_hashed(&mut writer, self.multi_owner_buckets.as_slice(), &mut crc)?;
        write_multi_owners_hashed(&mut writer, &self.multi_owners, &mut crc)?;
        write_entries_hashed(&mut writer, &self.multi_slot_entries, &mut crc)?;

        let mut overrides_sorted: Vec<(u32, u64)> = self
            .birth_gen_overrides
            .iter()
            .map(|(&pid, &g)| (pid, g))
            .collect();
        overrides_sorted.sort_unstable_by_key(|&(pid, _)| pid);
        let mut ov_chunk = Vec::with_capacity(64 * 1024);
        for &(pid, g) in &overrides_sorted {
            ov_chunk.extend_from_slice(&pid.to_le_bytes());
            ov_chunk.extend_from_slice(&g.to_le_bytes());
            if ov_chunk.len() >= 64 * 1024 - 12 {
                write_bytes_hashed(&mut writer, &ov_chunk, &mut crc)?;
                ov_chunk.clear();
            }
        }
        if !ov_chunk.is_empty() {
            write_bytes_hashed(&mut writer, &ov_chunk, &mut crc)?;
        }

        writer.write_all(&crc.to_le_bytes()).map_err(IoError::from)?;
        writer.flush().map_err(IoError::from)?;
        let file = writer
            .into_inner()
            .map_err(|e| IoError::from(e.into_error()))?;
        file.sync_all().map_err(IoError::from)?;
        Ok(())
    }

    /// Load and strictly verify a `.lidx` sidecar file against the exact [`LeafDirIdentity`].
    ///
    /// Fails closed (`Ok(None)`) if the file is missing, truncated, corrupt (CRC32C mismatch),
    /// structurally invalid, exceeds allocation bounds, or does not match `expected`.
    /// Real media/OS read errors (e.g. `EIO`) are propagated as `Err(LeafDirError::Io(_))`.
    pub fn load_from_path(
        path: &Path,
        expected: LeafDirIdentity,
    ) -> Result<Option<Self>, LeafDirError> {
        let file = match File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(LeafDirError::Io(IoError::from(e))),
        };
        let file_len = file.metadata().map_err(IoError::from)?.len();
        if file_len < (LIDX_PREFIX_LEN + LIDX_TRAILER_LEN) as u64 {
            return Ok(None);
        }

        let mut reader = BufReader::with_capacity(1024 * 1024, file);
        let mut header = [0u8; LIDX_HEADER_LEN];
        if !read_exact_or_eof(&mut reader, &mut header)? {
            return Ok(None);
        }
        let Some(parsed_hdr) = parse_lidx_header_bytes(&header, file_len, expected) else {
            return Ok(None);
        };
        let ParsedLidxHeader {
            snapshot_gen,
            max_page_id,
            base_birth_gen,
            base_entries_len,
            multi_owners_len,
            multi_slot_entries_len,
            overrides_len,
            total_leaf_count,
        } = parsed_hdr;

        let mut crc = crc32c::crc32c(&header);

        let mut mask_buf = [0u8; LIDX_FANOUT_MASK_LEN];
        if !read_exact_or_eof(&mut reader, &mut mask_buf)? {
            return Ok(None);
        }
        crc = crc32c::crc32c_append(crc, &mask_buf);
        let mut fanout_non_null_mask = [0u64; 4];
        for (i, w) in fanout_non_null_mask.iter_mut().enumerate() {
            *w = u64::from_le_bytes(mask_buf[i * 8..(i + 1) * 8].try_into().unwrap());
        }

        let Some(base_buckets) = read_buckets_hashed(&mut reader, &mut crc)? else {
            return Ok(None);
        };
        let Some(base_entries) = read_entries_hashed(&mut reader, base_entries_len, &mut crc)?
        else {
            return Ok(None);
        };
        let Some(multi_owner_buckets) = read_buckets_hashed(&mut reader, &mut crc)? else {
            return Ok(None);
        };
        let Some(multi_owners) =
            read_multi_owners_hashed(&mut reader, multi_owners_len, &mut crc)?
        else {
            return Ok(None);
        };
        let Some(multi_slot_entries) =
            read_entries_hashed(&mut reader, multi_slot_entries_len, &mut crc)?
        else {
            return Ok(None);
        };

        let mut birth_gen_overrides = HashMap::with_hasher(FastBuildHasher);
        if birth_gen_overrides.try_reserve(overrides_len).is_err() {
            return Ok(None);
        }
        let mut ov_buf = [0u8; 12];
        for _ in 0..overrides_len {
            if !read_exact_or_eof(&mut reader, &mut ov_buf)? {
                return Ok(None);
            }
            crc = crc32c::crc32c_append(crc, &ov_buf);
            let pid = u32::from_le_bytes(ov_buf[0..4].try_into().unwrap());
            let birth_gen = u64::from_le_bytes(ov_buf[4..12].try_into().unwrap());
            if (pid as u64) > max_page_id || birth_gen > snapshot_gen {
                return Ok(None);
            }
            birth_gen_overrides.insert(pid, birth_gen);
        }

        let mut trailer = [0u8; 4];
        if !read_exact_or_eof(&mut reader, &mut trailer)? {
            return Ok(None);
        }
        let stored_crc = u32::from_le_bytes(trailer);
        if stored_crc != crc {
            return Ok(None);
        }

        // Strict O(N) structural validation (disjoint contiguous spans, sorted buckets, valid pids).
        if !validate_structure(
            &base_buckets,
            &base_entries,
            &multi_owner_buckets,
            &multi_owners,
            &multi_slot_entries,
            max_page_id,
            base_birth_gen,
            snapshot_gen,
        ) {
            return Ok(None);
        }

        Ok(Some(Self {
            identity: expected,
            max_page_id,
            total_leaf_count,
            base_birth_gen,
            birth_gen_overrides,
            fanout_non_null_mask,
            base_buckets,
            base_entries,
            multi_owner_buckets,
            multi_owners,
            multi_slot_entries,
            hits: StripedCounter::new(),
            fallbacks: StripedCounter::new(),
            disk_reads: StripedCounter::new(),
        }))
    }
}

// ============================================================================
// Internal builder helpers (streaming, L1-only, bounded 1 MiB/worker RAM)
// ============================================================================

/// Read `RootPage` slots 0 & 1 without modifying the file and return the winning root.
pub(crate) fn read_winning_root_readonly(
    store: &dyn PageStore,
) -> Result<(RootPage, u16), LeafDirError> {
    let file_len = store.len_bytes()?;
    if file_len < (2 * PAGE_SIZE) as u64 {
        return Err(LeafDirError::NoValidRoot);
    }
    let batch = store.read_pages(&[0, 1])?;
    let mut decoded_slots: [Option<(RootPage, u16)>; 2] = [None, None];
    for (slot, outcome) in batch.outcomes.into_iter().enumerate() {
        let page = outcome?;
        match RootPage::decode_with_major(&page, slot as u64) {
            Ok((root, major)) => {
                let req_bytes = root.next_id.saturating_mul(PAGE_SIZE as u64);
                if file_len >= req_bytes {
                    decoded_slots[slot] = Some((root, major));
                }
            }
            Err(e @ (PageError::UnsupportedFeatures(_) | PageError::UnsupportedVersion { .. })) => {
                return Err(LeafDirError::Page(e));
            }
            Err(_) => {}
        }
    }
    match (decoded_slots[0], decoded_slots[1]) {
        (None, None) => Err(LeafDirError::NoValidRoot),
        (Some(r0), None) => Ok(r0),
        (None, Some(r1)) => Ok(r1),
        (Some((r0, m0)), Some((r1, m1))) => {
            if r0.db_uuid != r1.db_uuid {
                return Err(LeafDirError::UuidMismatch);
            }
            if r1.generation > r0.generation {
                Ok((r1, m1))
            } else {
                Ok((r0, m0))
            }
        }
    }
}

#[inline]
fn is_storage_continuation(sep: &DbKey) -> bool {
    sep.path.len() > 64 || (sep.path.len() == 64 && sep.tag > KeyTag::FlatAccount)
}

#[inline]
fn extract_acct_bucket_and_mid32(path: &NibblePath) -> (u16, u32) {
    let pb = path.packed_bytes();
    let mut buf = [0u8; 6];
    let n = pb.len().min(6);
    buf[..n].copy_from_slice(&pb[..n]);
    let bucket = u16::from_be_bytes([buf[0], buf[1]]);
    let mid32 = u32::from_be_bytes([buf[2], buf[3], buf[4], buf[5]]);
    (bucket, mid32)
}

#[inline]
fn extract_slot_mid32(path: &NibblePath) -> u32 {
    if path.len() <= 64 {
        return 0;
    }
    let pb = path.packed_bytes();
    let mut buf = [0u8; 4];
    if pb.len() > 32 {
        let avail = (pb.len() - 32).min(4);
        buf[..avail].copy_from_slice(&pb[32..32 + avail]);
    }
    u32::from_be_bytes(buf)
}

#[inline]
fn add_one_48(acct: &[u8; 32]) -> Option<(u16, u32)> {
    let v = ((acct[0] as u64) << 40)
        | ((acct[1] as u64) << 32)
        | ((acct[2] as u64) << 24)
        | ((acct[3] as u64) << 16)
        | ((acct[4] as u64) << 8)
        | (acct[5] as u64);
    if v >= 0x0000_FFFF_FFFF_FFFF {
        return None;
    }
    let next = v + 1;
    Some(((next >> 32) as u16, (next & 0xFFFF_FFFF) as u32))
}

#[derive(Default)]
struct BucketBuildPart {
    fanout_bucket: Option<u8>,
    leaf_count: u64,
    base_bucket_counts: HashMap<u16, u32, FastBuildHasher>,
    base_entries: Vec<CompactLeafEntry>,
    multi_owners: Vec<MultiOwnerSpan>,
    multi_slot_entries: Vec<CompactLeafEntry>,
    first_gen: Option<u64>,
    gen_counts: HashMap<u64, u64, FastBuildHasher>,
    other_gens: Vec<(u32, u64)>,
    prev_leaf: Option<PageRef>,
    cur_multi_acct: Option<[u8; 32]>,
    cur_multi_last_pid: Option<u32>,
    last_base_48: Option<(u16, u32)>,
}

impl BucketBuildPart {
    fn new(fanout_bucket: Option<u8>) -> Self {
        Self {
            fanout_bucket,
            ..Default::default()
        }
    }

    fn flush_multi_tail(&mut self, next_base_48: Option<(u16, u32)>) {
        let Some(acct) = self.cur_multi_acct.take() else {
            return;
        };
        let Some(last_pid) = self.cur_multi_last_pid.take() else {
            return;
        };
        let Some((tail_b16, tail_mid32)) = add_one_48(&acct) else {
            return;
        };
        if let Some(fb) = self.fanout_bucket
            && ((tail_b16 >> 8) as u8) != fb
        {
            return;
        }
        if let Some(prev) = self.last_base_48
            && (tail_b16, tail_mid32) < prev
        {
            return;
        }
        if let Some(next) = next_base_48
            && (tail_b16, tail_mid32) >= next
        {
            return;
        }
        *self.base_bucket_counts.entry(tail_b16).or_insert(0) += 1;
        self.base_entries.push(CompactLeafEntry {
            key_mid32: tail_mid32,
            page_id: last_pid,
        });
        self.last_base_48 = Some((tail_b16, tail_mid32));
    }

    fn finish(&mut self) {
        self.flush_multi_tail(None);
    }

    fn record_gen(&mut self, pid: u32, birth_gen: u64) {
        *self.gen_counts.entry(birth_gen).or_insert(0) += 1;
        match self.first_gen {
            None => self.first_gen = Some(birth_gen),
            Some(fg) if fg == birth_gen => {}
            Some(_) => self.other_gens.push((pid, birth_gen)),
        }
    }

    fn push_leaf(&mut self, sep: &DbKey, leaf_ref: PageRef) -> Result<(), LeafDirError> {
        let pid =
            u32::try_from(leaf_ref.id).map_err(|_| LeafDirError::PageIdOverflow(leaf_ref.id))?;
        self.leaf_count += 1;
        self.record_gen(pid, leaf_ref.birth_generation);

        if is_storage_continuation(sep) {
            let pb = sep.path.packed_bytes();
            let mut acct = [0u8; 32];
            acct.copy_from_slice(&pb[..32]);
            let slot_mid32 = extract_slot_mid32(&sep.path);
            if self.cur_multi_acct != Some(acct) {
                let next_48 = extract_acct_bucket_and_mid32(&sep.path);
                self.flush_multi_tail(Some(next_48));
                let start = u32::try_from(self.multi_slot_entries.len())
                    .map_err(|_| LeafDirError::EntryCountOverflow)?;
                if sep.path.len() > 64
                    && let Some(prev_ref) = self.prev_leaf
                {
                    let prev_pid = u32::try_from(prev_ref.id)
                        .map_err(|_| LeafDirError::PageIdOverflow(prev_ref.id))?;
                    self.multi_slot_entries.push(CompactLeafEntry {
                        key_mid32: 0,
                        page_id: prev_pid,
                    });
                }
                self.multi_owners.push(MultiOwnerSpan {
                    acct,
                    start,
                    len: 0,
                });
                self.cur_multi_acct = Some(acct);
            }
            self.multi_slot_entries.push(CompactLeafEntry {
                key_mid32: slot_mid32,
                page_id: pid,
            });
            self.cur_multi_last_pid = Some(pid);
            let owner = self.multi_owners.last_mut().unwrap();
            let cur_len = u32::try_from(self.multi_slot_entries.len())
                .map_err(|_| LeafDirError::EntryCountOverflow)?;
            owner.len = cur_len - owner.start;
        } else {
            let (bucket_u16, key_mid32) = extract_acct_bucket_and_mid32(&sep.path);
            self.flush_multi_tail(Some((bucket_u16, key_mid32)));
            *self.base_bucket_counts.entry(bucket_u16).or_insert(0) += 1;
            self.base_entries.push(CompactLeafEntry {
                key_mid32,
                page_id: pid,
            });
            self.last_base_48 = Some((bucket_u16, key_mid32));
        }

        self.prev_leaf = Some(leaf_ref);
        Ok(())
    }
}

fn read_page_cached_or_store(
    pref: PageRef,
    store: &dyn PageStore,
    cache: Option<&S3FifoPageCache>,
) -> Result<Arc<AlignedPage>, LeafDirError> {
    if let Some(c) = cache {
        let ckey = CacheKey {
            instance_id: store.instance_id(),
            page_id: pref.id,
            birth_generation: pref.birth_generation,
        };
        if let Some(page) = c.get(ckey) {
            return Ok(page);
        }
    }
    let mut batch = store.read_pages(&[pref.id])?;
    let page = batch
        .outcomes
        .pop()
        .expect("single-page read_pages returns one outcome")?;
    Ok(page)
}

/// Fetch one bounded chunk (`<= BUILD_READ_BATCH_PAGES` = `1 MiB`) of frontier pages in ascending
/// `PageId` order, returning them in the chunk's original logical key order.
fn read_frontier_chunk(
    chunk: &[(DbKey, PageRef)],
    store: &dyn PageStore,
    cache: Option<&S3FifoPageCache>,
    missing_buf: &mut Vec<(PageId, usize)>,
    pid_buf: &mut Vec<PageId>,
) -> Result<Vec<Arc<AlignedPage>>, LeafDirError> {
    let n = chunk.len();
    let mut pages: Vec<Option<Arc<AlignedPage>>> = vec![None; n];
    missing_buf.clear();
    let instance_id = store.instance_id();

    if let Some(c) = cache {
        for (idx, &(_, pref)) in chunk.iter().enumerate() {
            let ckey = CacheKey {
                instance_id,
                page_id: pref.id,
                birth_generation: pref.birth_generation,
            };
            if let Some(page) = c.get(ckey) {
                pages[idx] = Some(page);
            } else {
                missing_buf.push((pref.id, idx));
            }
        }
    } else {
        for (idx, &(_, pref)) in chunk.iter().enumerate() {
            missing_buf.push((pref.id, idx));
        }
    }

    if !missing_buf.is_empty() {
        missing_buf.sort_unstable_by_key(|&(pid, _)| pid);
        pid_buf.clear();
        pid_buf.extend(missing_buf.iter().map(|&(pid, _)| pid));
        let batch = store.read_pages(pid_buf)?;
        for (&(_, orig_idx), outcome) in missing_buf.iter().zip(batch.outcomes) {
            pages[orig_idx] = Some(outcome?);
        }
    }

    Ok(pages.into_iter().map(|p| p.expect("all pages fetched")).collect())
}

fn collect_subtree_into_part(
    root_ref: PageRef,
    root_level: u8,
    root_lb: DbKey,
    max_next_id: PageId,
    store: &dyn PageStore,
    cache: Option<&S3FifoPageCache>,
    part: &mut BucketBuildPart,
) -> Result<(), LeafDirError> {
    if root_level == 0 {
        return part.push_leaf(&root_lb, root_ref);
    }

    let mut cur_level = root_level;
    let mut frontier: Vec<(DbKey, PageRef)> = vec![(root_lb, root_ref)];
    let mut missing_buf: Vec<(PageId, usize)> = Vec::with_capacity(BUILD_READ_BATCH_PAGES);
    let mut pid_buf: Vec<PageId> = Vec::with_capacity(BUILD_READ_BATCH_PAGES);

    while cur_level > 1 {
        let mut next_frontier: Vec<(DbKey, PageRef)> = Vec::with_capacity(frontier.len() * 16);
        for chunk in frontier.chunks(BUILD_READ_BATCH_PAGES) {
            let pages = read_frontier_chunk(chunk, store, cache, &mut missing_buf, &mut pid_buf)?;
            for ((lb, pref), page) in chunk.iter().zip(pages.iter()) {
                let view = KvPageView::decode(page, Some(*pref), None, Some(max_next_id))?;
                if !view.is_branch() {
                    return Err(LeafDirError::Page(PageError::UnexpectedKind {
                        expected: PageKind::Branch,
                        actual: view.header.kind,
                    }));
                }
                if view.header.tree_level != cur_level {
                    return Err(LeafDirError::LevelMismatch {
                        expected: cur_level,
                        actual: view.header.tree_level,
                    });
                }
                next_frontier.push((*lb, view.header.aux_ref));
                for i in 0..view.len() {
                    next_frontier.push((view.key_at(i), view.child_ref_at(i)));
                }
            }
        }
        frontier = next_frontier;
        cur_level -= 1;
    }

    // `cur_level == 1`: stream L1 branches in bounded 256-page (`1 MiB`) chunks and emit every
    // L0 leaf directly into `part` without reading any L0 page or retaining old L1 pages!
    for chunk in frontier.chunks(BUILD_READ_BATCH_PAGES) {
        let l1_pages = read_frontier_chunk(chunk, store, cache, &mut missing_buf, &mut pid_buf)?;
        for ((lb, pref), page) in chunk.iter().zip(l1_pages.iter()) {
            let view = KvPageView::decode(page, Some(*pref), None, Some(max_next_id))?;
            if !view.is_branch() {
                return Err(LeafDirError::Page(PageError::UnexpectedKind {
                    expected: PageKind::Branch,
                    actual: view.header.kind,
                }));
            }
            if view.header.tree_level != 1 {
                return Err(LeafDirError::LevelMismatch {
                    expected: 1,
                    actual: view.header.tree_level,
                });
            }
            part.push_leaf(lb, view.header.aux_ref)?;
            for i in 0..view.len() {
                let sep = view.key_at(i);
                let child_ref = view.child_ref_at(i);
                part.push_leaf(&sep, child_ref)?;
            }
        }
    }
    Ok(())
}

fn build_fanout_subtrees(
    subtrees: &[(u8, PageRef, u8)],
    max_next_id: PageId,
    store: &dyn PageStore,
    cache: Option<&S3FifoPageCache>,
) -> Result<Vec<BucketBuildPart>, LeafDirError> {
    if subtrees.is_empty() {
        return Ok(Vec::new());
    }
    let avail = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let workers = if subtrees.len() >= 8 {
        avail.clamp(1, 8).min(subtrees.len())
    } else {
        1
    };

    if workers <= 1 {
        let mut parts = Vec::with_capacity(subtrees.len());
        for &(b, cref, clvl) in subtrees {
            let lb = DbKey {
                path: NibblePath::from_packed_checked(&[b], 2).expect("2-nibble bucket path"),
                tag: KeyTag::StateNode,
            };
            let mut part = BucketBuildPart::new(Some(b));
            collect_subtree_into_part(cref, clvl, lb, max_next_id, store, cache, &mut part)?;
            part.finish();
            parts.push(part);
        }
        return Ok(parts);
    }

    let chunk_size = subtrees.len().div_ceil(workers);
    let mut results: Vec<Result<Vec<BucketBuildPart>, LeafDirError>> = Vec::with_capacity(workers);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for chunk in subtrees.chunks(chunk_size) {
            handles.push(s.spawn(move || -> Result<Vec<BucketBuildPart>, LeafDirError> {
                let mut local = Vec::with_capacity(chunk.len());
                for &(b, cref, clvl) in chunk {
                    let lb = DbKey {
                        path: NibblePath::from_packed_checked(&[b], 2)
                            .expect("2-nibble bucket path"),
                        tag: KeyTag::StateNode,
                    };
                    let mut part = BucketBuildPart::new(Some(b));
                    collect_subtree_into_part(
                        cref,
                        clvl,
                        lb,
                        max_next_id,
                        store,
                        cache,
                        &mut part,
                    )?;
                    part.finish();
                    local.push(part);
                }
                Ok(local)
            }));
        }
        for h in handles {
            results.push(h.join().expect("lidx builder worker panicked"));
        }
    });

    let mut all_parts = Vec::with_capacity(subtrees.len());
    for res in results {
        all_parts.extend(res?);
    }
    Ok(all_parts)
}

fn finalize_parts(
    identity: LeafDirIdentity,
    max_page_id: u64,
    fanout_non_null_mask: [u64; 4],
    parts: Vec<BucketBuildPart>,
) -> Result<LeafDirectory, LeafDirError> {
    let mut total_leaf_count = 0u64;
    let mut total_base_entries = 0usize;
    let mut total_multi_owners = 0usize;
    let mut total_multi_slots = 0usize;
    let mut global_gen_counts: HashMap<u64, u64, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);

    for p in &parts {
        total_leaf_count += p.leaf_count;
        total_base_entries += p.base_entries.len();
        total_multi_owners += p.multi_owners.len();
        total_multi_slots += p.multi_slot_entries.len();
        for (&g, &cnt) in &p.gen_counts {
            *global_gen_counts.entry(g).or_insert(0) += cnt;
        }
    }

    let base_birth_gen = global_gen_counts
        .into_iter()
        .max_by(|(g1, c1), (g2, c2)| c1.cmp(c2).then_with(|| g2.cmp(g1)))
        .map(|(g, _)| g)
        .unwrap_or(identity.snapshot_gen.min(1));

    let _ = u32::try_from(total_base_entries).map_err(|_| LeafDirError::EntryCountOverflow)?;
    let _ = u32::try_from(total_multi_owners).map_err(|_| LeafDirError::EntryCountOverflow)?;
    let _ = u32::try_from(total_multi_slots).map_err(|_| LeafDirError::EntryCountOverflow)?;

    let mut base_buckets: Box<[u32; LIDX_BUCKETS]> = vec![0u32; LIDX_BUCKETS]
        .into_boxed_slice()
        .try_into()
        .expect("exact bucket len");
    let mut base_entries = Vec::with_capacity(total_base_entries);
    let mut multi_owner_buckets: Box<[u32; LIDX_BUCKETS]> = vec![0u32; LIDX_BUCKETS]
        .into_boxed_slice()
        .try_into()
        .expect("exact bucket len");
    let mut multi_owners = Vec::with_capacity(total_multi_owners);
    let mut multi_slot_entries = Vec::with_capacity(total_multi_slots);
    let mut birth_gen_overrides: HashMap<u32, u64, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);

    for part in parts {
        for (&b16, &cnt) in &part.base_bucket_counts {
            base_buckets[b16 as usize + 1] += cnt;
        }

        let slot_offset = multi_slot_entries.len() as u32;
        for mut owner in part.multi_owners {
            owner.start += slot_offset;
            let b16 = u16::from_be_bytes([owner.acct[0], owner.acct[1]]) as usize;
            multi_owner_buckets[b16 + 1] += 1;
            multi_owners.push(owner);
        }

        if let Some(fg) = part.first_gen {
            if fg == base_birth_gen {
                for &(pid, g) in &part.other_gens {
                    if g != base_birth_gen {
                        birth_gen_overrides.insert(pid, g);
                    }
                }
            } else {
                let mut other_map: HashMap<u32, u64, FastBuildHasher> =
                    HashMap::with_capacity_and_hasher(part.other_gens.len(), FastBuildHasher);
                for &(pid, g) in &part.other_gens {
                    other_map.insert(pid, g);
                }
                for e in &part.base_entries {
                    let g = other_map.get(&e.page_id).copied().unwrap_or(fg);
                    if g != base_birth_gen {
                        birth_gen_overrides.insert(e.page_id, g);
                    }
                }
                for e in &part.multi_slot_entries {
                    let g = other_map.get(&e.page_id).copied().unwrap_or(fg);
                    if g != base_birth_gen {
                        birth_gen_overrides.insert(e.page_id, g);
                    }
                }
            }
        }

        base_entries.extend(part.base_entries);
        multi_slot_entries.extend(part.multi_slot_entries);
    }

    // Prefix-sum both bucket offset arrays.
    let mut acc = 0u32;
    for slot in &mut base_buckets[1..] {
        acc += *slot;
        *slot = acc;
    }
    debug_assert_eq!(base_buckets[0], 0);
    debug_assert_eq!(base_buckets[LIDX_BUCKETS - 1] as usize, base_entries.len());

    let mut m_acc = 0u32;
    for slot in &mut multi_owner_buckets[1..] {
        m_acc += *slot;
        *slot = m_acc;
    }
    debug_assert_eq!(multi_owner_buckets[0], 0);
    debug_assert_eq!(
        multi_owner_buckets[LIDX_BUCKETS - 1] as usize,
        multi_owners.len()
    );

    base_entries.shrink_to_fit();
    multi_owners.shrink_to_fit();
    multi_slot_entries.shrink_to_fit();
    birth_gen_overrides.shrink_to_fit();

    Ok(LeafDirectory {
        identity,
        max_page_id,
        total_leaf_count,
        base_birth_gen,
        birth_gen_overrides,
        fanout_non_null_mask,
        base_buckets,
        base_entries,
        multi_owner_buckets,
        multi_owners,
        multi_slot_entries,
        hits: StripedCounter::new(),
        fallbacks: StripedCounter::new(),
        disk_reads: StripedCounter::new(),
    })
}

// ============================================================================
// Serialization / Deserialization helpers
// ============================================================================

struct ParsedLidxHeader {
    snapshot_gen: u64,
    max_page_id: u64,
    base_birth_gen: u64,
    base_entries_len: usize,
    multi_owners_len: usize,
    multi_slot_entries_len: usize,
    overrides_len: usize,
    total_leaf_count: u64,
}

fn parse_lidx_header_bytes(
    header: &[u8; LIDX_HEADER_LEN],
    file_len: u64,
    expected: LeafDirIdentity,
) -> Option<ParsedLidxHeader> {
    if &header[0..8] != LIDX_MAGIC_V1 {
        return None;
    }
    let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
    let flags = u32::from_le_bytes(header[12..16].try_into().unwrap());
    if version != LIDX_VERSION_V1 || (flags & !LIDX_FLAG_HAS_FANOUT_MASK) != 0 {
        return None;
    }

    let mut db_uuid = [0u8; 16];
    db_uuid.copy_from_slice(&header[16..32]);
    let snapshot_gen = u64::from_le_bytes(header[32..40].try_into().unwrap());
    let root_id = u64::from_le_bytes(header[40..48].try_into().unwrap());
    let root_birth = u64::from_le_bytes(header[48..56].try_into().unwrap());
    let max_page_id = u64::from_le_bytes(header[56..64].try_into().unwrap());
    let base_birth_gen = u64::from_le_bytes(header[64..72].try_into().unwrap());
    let base_entries_len = u32::from_le_bytes(header[72..76].try_into().unwrap()) as usize;
    let multi_owners_len = u32::from_le_bytes(header[76..80].try_into().unwrap()) as usize;
    let multi_slot_entries_len = u32::from_le_bytes(header[80..84].try_into().unwrap()) as usize;
    let overrides_len = u32::from_le_bytes(header[84..88].try_into().unwrap()) as usize;
    let total_leaf_count = u64::from_le_bytes(header[88..96].try_into().unwrap());
    let mut state_root = [0u8; 32];
    state_root.copy_from_slice(&header[96..128]);
    let mut block_hash = [0u8; 32];
    block_hash.copy_from_slice(&header[128..160]);

    let expected_max_page_id = expected.next_id.saturating_sub(1);
    if db_uuid != expected.db_uuid
        || snapshot_gen != expected.snapshot_gen
        || root_id != expected.physical_root.id
        || root_birth != expected.physical_root.birth_generation
        || max_page_id != expected_max_page_id
        || state_root != *expected.state_root.as_bytes()
        || block_hash != *expected.block_hash.as_bytes()
    {
        return None;
    }

    // Bound all header counts strictly against the actual DB page count AND hard memory caps
    // BEFORE allocating any tables (prevents sparse-file OOM DoS!).
    let page_bound = expected.next_id.min(MAX_LIDX_ENTRIES as u64) as usize;
    let max_base_or_slot = page_bound.saturating_mul(2).min(MAX_LIDX_ENTRIES);
    if base_entries_len > max_base_or_slot
        || multi_owners_len > page_bound
        || multi_slot_entries_len > max_base_or_slot
        || overrides_len > page_bound
        || total_leaf_count > expected.next_id
    {
        return None;
    }

    let expected_len = compute_expected_lidx_file_len(
        base_entries_len,
        multi_owners_len,
        multi_slot_entries_len,
        overrides_len,
    );
    if expected_len != Some(file_len) {
        return None;
    }

    Some(ParsedLidxHeader {
        snapshot_gen,
        max_page_id,
        base_birth_gen,
        base_entries_len,
        multi_owners_len,
        multi_slot_entries_len,
        overrides_len,
        total_leaf_count,
    })
}

fn compute_expected_lidx_file_len(
    base_entries_len: usize,
    multi_owners_len: usize,
    multi_slot_entries_len: usize,
    overrides_len: usize,
) -> Option<u64> {
    let buckets_bytes = (LIDX_BUCKETS as u64).checked_mul(4)?;
    (LIDX_PREFIX_LEN as u64)
        .checked_add(buckets_bytes)?
        .checked_add((base_entries_len as u64).checked_mul(8)?)?
        .checked_add(buckets_bytes)?
        .checked_add((multi_owners_len as u64).checked_mul(40)?)?
        .checked_add((multi_slot_entries_len as u64).checked_mul(8)?)?
        .checked_add((overrides_len as u64).checked_mul(12)?)?
        .checked_add(LIDX_TRAILER_LEN as u64)
}

/// Read exactly `buf.len()` bytes; returns `Ok(false)` on clean EOF/truncation and propagates
/// real storage errors (such as `EIO`) as `Err(LeafDirError::Io(_))`.
fn read_exact_or_eof(reader: &mut BufReader<File>, buf: &mut [u8]) -> Result<bool, LeafDirError> {
    match reader.read_exact(buf) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(LeafDirError::Io(IoError::from(e))),
    }
}

fn write_bytes_hashed(
    writer: &mut BufWriter<File>,
    bytes: &[u8],
    crc: &mut u32,
) -> Result<(), IoError> {
    *crc = crc32c::crc32c_append(*crc, bytes);
    writer.write_all(bytes).map_err(IoError::from)
}

fn write_u32_slice_hashed(
    writer: &mut BufWriter<File>,
    slice: &[u32],
    crc: &mut u32,
) -> Result<(), IoError> {
    let mut buf = Vec::with_capacity(64 * 1024);
    for &v in slice {
        buf.extend_from_slice(&v.to_le_bytes());
        if buf.len() >= 64 * 1024 {
            *crc = crc32c::crc32c_append(*crc, &buf);
            writer.write_all(&buf).map_err(IoError::from)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        *crc = crc32c::crc32c_append(*crc, &buf);
        writer.write_all(&buf).map_err(IoError::from)?;
    }
    Ok(())
}

fn write_entries_hashed(
    writer: &mut BufWriter<File>,
    entries: &[CompactLeafEntry],
    crc: &mut u32,
) -> Result<(), IoError> {
    let mut buf = Vec::with_capacity(64 * 1024);
    for e in entries {
        buf.extend_from_slice(&e.key_mid32.to_le_bytes());
        buf.extend_from_slice(&e.page_id.to_le_bytes());
        if buf.len() >= 64 * 1024 {
            *crc = crc32c::crc32c_append(*crc, &buf);
            writer.write_all(&buf).map_err(IoError::from)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        *crc = crc32c::crc32c_append(*crc, &buf);
        writer.write_all(&buf).map_err(IoError::from)?;
    }
    Ok(())
}

fn write_multi_owners_hashed(
    writer: &mut BufWriter<File>,
    owners: &[MultiOwnerSpan],
    crc: &mut u32,
) -> Result<(), IoError> {
    let mut buf = Vec::with_capacity(64 * 1024);
    for o in owners {
        buf.extend_from_slice(&o.acct);
        buf.extend_from_slice(&o.start.to_le_bytes());
        buf.extend_from_slice(&o.len.to_le_bytes());
        if buf.len() >= 64 * 1024 - 40 {
            *crc = crc32c::crc32c_append(*crc, &buf);
            writer.write_all(&buf).map_err(IoError::from)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        *crc = crc32c::crc32c_append(*crc, &buf);
        writer.write_all(&buf).map_err(IoError::from)?;
    }
    Ok(())
}

fn read_buckets_hashed(
    reader: &mut BufReader<File>,
    crc: &mut u32,
) -> Result<Option<Box<[u32; LIDX_BUCKETS]>>, LeafDirError> {
    let mut out = Vec::new();
    if out.try_reserve_exact(LIDX_BUCKETS).is_err() {
        return Ok(None);
    }
    out.resize(LIDX_BUCKETS, 0u32);
    let mut raw = vec![0u8; 64 * 1024];
    let mut idx = 0usize;
    while idx < LIDX_BUCKETS {
        let count = (LIDX_BUCKETS - idx).min(raw.len() / 4);
        let bytes = count * 4;
        if !read_exact_or_eof(reader, &mut raw[..bytes])? {
            return Ok(None);
        }
        *crc = crc32c::crc32c_append(*crc, &raw[..bytes]);
        for j in 0..count {
            let off = j * 4;
            out[idx + j] = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        }
        idx += count;
    }
    Ok(out.into_boxed_slice().try_into().ok())
}

fn read_entries_hashed(
    reader: &mut BufReader<File>,
    len: usize,
    crc: &mut u32,
) -> Result<Option<Vec<CompactLeafEntry>>, LeafDirError> {
    let mut out = Vec::new();
    if out.try_reserve_exact(len).is_err() {
        return Ok(None);
    }
    let mut raw = vec![0u8; 64 * 1024];
    let mut remaining = len;
    while remaining > 0 {
        let count = remaining.min(raw.len() / 8);
        let bytes = count * 8;
        if !read_exact_or_eof(reader, &mut raw[..bytes])? {
            return Ok(None);
        }
        *crc = crc32c::crc32c_append(*crc, &raw[..bytes]);
        for j in 0..count {
            let off = j * 8;
            out.push(CompactLeafEntry {
                key_mid32: u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()),
                page_id: u32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap()),
            });
        }
        remaining -= count;
    }
    Ok(Some(out))
}

fn read_multi_owners_hashed(
    reader: &mut BufReader<File>,
    len: usize,
    crc: &mut u32,
) -> Result<Option<Vec<MultiOwnerSpan>>, LeafDirError> {
    let mut out = Vec::new();
    if out.try_reserve_exact(len).is_err() {
        return Ok(None);
    }
    let mut raw = vec![0u8; 1600 * 40]; // 64,000 bytes exact multiple of 40
    let mut remaining = len;
    while remaining > 0 {
        let count = remaining.min(raw.len() / 40);
        let bytes = count * 40;
        if !read_exact_or_eof(reader, &mut raw[..bytes])? {
            return Ok(None);
        }
        *crc = crc32c::crc32c_append(*crc, &raw[..bytes]);
        for j in 0..count {
            let off = j * 40;
            let mut acct = [0u8; 32];
            acct.copy_from_slice(&raw[off..off + 32]);
            out.push(MultiOwnerSpan {
                acct,
                start: u32::from_le_bytes(raw[off + 32..off + 36].try_into().unwrap()),
                len: u32::from_le_bytes(raw[off + 36..off + 40].try_into().unwrap()),
            });
        }
        remaining -= count;
    }
    Ok(Some(out))
}

#[allow(clippy::too_many_arguments)]
fn validate_structure(
    base_buckets: &[u32; LIDX_BUCKETS],
    base_entries: &[CompactLeafEntry],
    multi_owner_buckets: &[u32; LIDX_BUCKETS],
    multi_owners: &[MultiOwnerSpan],
    multi_slot_entries: &[CompactLeafEntry],
    max_page_id: u64,
    base_birth_gen: u64,
    snapshot_gen: u64,
) -> bool {
    if base_birth_gen > snapshot_gen && !base_entries.is_empty() {
        return false;
    }
    if base_buckets[0] != 0 || base_buckets[LIDX_BUCKETS - 1] as usize != base_entries.len() {
        return false;
    }
    for b in 0..65_536 {
        let s = base_buckets[b] as usize;
        let e = base_buckets[b + 1] as usize;
        if s > e || e > base_entries.len() {
            return false;
        }
        for i in s..e {
            if (base_entries[i].page_id as u64) > max_page_id {
                return false;
            }
            if i > s && base_entries[i - 1].key_mid32 > base_entries[i].key_mid32 {
                return false;
            }
        }
    }

    if multi_owner_buckets[0] != 0
        || multi_owner_buckets[LIDX_BUCKETS - 1] as usize != multi_owners.len()
    {
        return false;
    }
    // Enforce strictly contiguous, non-overlapping spans partitioning `0..multi_slot_entries.len()`
    // so validation runs in strictly linear O(multi_owners + multi_slot_entries) time.
    let mut expected_span_start = 0usize;
    for b in 0..65_536 {
        let s = multi_owner_buckets[b] as usize;
        let e = multi_owner_buckets[b + 1] as usize;
        if s > e || e > multi_owners.len() {
            return false;
        }
        for i in s..e {
            let o = &multi_owners[i];
            if u16::from_be_bytes([o.acct[0], o.acct[1]]) as usize != b {
                return false;
            }
            if i > s && multi_owners[i - 1].acct >= o.acct {
                return false;
            }
            if o.len == 0 || (o.start as usize) != expected_span_start {
                return false;
            }
            let Some(span_end) = expected_span_start.checked_add(o.len as usize) else {
                return false;
            };
            if span_end > multi_slot_entries.len() {
                return false;
            }
            for j in expected_span_start..span_end {
                if (multi_slot_entries[j].page_id as u64) > max_page_id {
                    return false;
                }
                if j > expected_span_start
                    && multi_slot_entries[j - 1].key_mid32 > multi_slot_entries[j].key_mid32
                {
                    return false;
                }
            }
            expected_span_start = span_end;
        }
    }
    expected_span_start == multi_slot_entries.len()
}

#[cfg(test)]
mod search_tests {
    use super::*;

    fn mk_entries(keys: &[u32]) -> Vec<CompactLeafEntry> {
        keys.iter()
            .enumerate()
            .map(|(i, &k)| CompactLeafEntry {
                key_mid32: k,
                page_id: i as u32,
            })
            .collect()
    }

    #[test]
    fn partition_point_mid32_matches_std_across_distributions() {
        let mut datasets: Vec<Vec<u32>> = vec![
            vec![],
            vec![0],
            vec![u32::MAX],
            vec![10, 10, 10, 10, 10],
            vec![0, 1, 2, 3, 4, 5, 6, 7],
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
        ];
        // Uniform random-like Keccak distribution (len = 4096)
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut uniform = Vec::with_capacity(4096);
        for _ in 0..4096 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            uniform.push((x >> 32) as u32);
        }
        uniform.sort_unstable();
        datasets.push(uniform);

        // Heavily skewed + duplicate-heavy distribution (len = 2048)
        let mut skewed = Vec::with_capacity(2048);
        for i in 0..1500u32 {
            skewed.push(i / 8);
        }
        skewed.extend(std::iter::repeat_n(0x8000_0000, 200));
        for i in 0..348u32 {
            skewed.push(u32::MAX - 347 + i);
        }
        datasets.push(skewed);

        for ds in &datasets {
            let entries = mk_entries(ds);
            let mut probes = vec![0u32, 1, 2, 10, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, u32::MAX - 1, u32::MAX];
            for &v in ds.iter().step_by((ds.len() / 64).max(1)) {
                probes.push(v.saturating_sub(1));
                probes.push(v);
                probes.push(v.saturating_add(1));
            }
            for probe in probes {
                let got = LeafDirectory::partition_point_mid32(&entries, probe);
                let want = entries.partition_point(|e| e.key_mid32 <= probe);
                assert_eq!(got, want, "len={} probe={probe:#x}", entries.len());
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Proves `LeafDirectory::partition_point_mid32` linear fast-path (`len <= 8`) is bit-for-bit
    /// identical to `slice.partition_point(|e| e.key_mid32 <= target)` for ALL symbolic sorted
    /// slices of length `0..=8` and ALL symbolic `u32` targets.
    #[kani::proof]
    #[kani::unwind(10)]
    fn kani_partition_point_mid32_linear_equivalence() {
        let len: usize = kani::any();
        kani::assume(len <= 8);

        let mut entries = [CompactLeafEntry {
            key_mid32: 0,
            page_id: 0,
        }; 8];
        let mut prev = 0u32;
        for i in 0..len {
            let v: u32 = kani::any();
            if i > 0 {
                kani::assume(v >= prev);
            }
            entries[i].key_mid32 = v;
            entries[i].page_id = i as u32 + 2;
            prev = v;
        }
        let target: u32 = kani::any();
        let slice = &entries[..len];

        let got = LeafDirectory::partition_point_mid32(slice, target);
        let want = slice.partition_point(|e| e.key_mid32 <= target);
        assert_eq!(got, want);
    }

    /// Proves `LeafDirectory::partition_point_mid32` interpolation + exponential gallop +
    /// sub-slice binary-search refinement (`len = 20`, reaching BOTH the `hi - lo <= 8` linear
    /// tail AND the `hi - lo > 8` `partition_point` binary-search branch from upward & downward
    /// gallops) is bit-for-bit identical to `slice.partition_point(|e| e.key_mid32 <= target)`
    /// across ALL symbolic sorted 20-entry slices and ALL 2^32 `u32` targets.
    /// (Note: the `len >= 512` 2-level coarse-bin interpolation branch lies above this bounded size.)
    #[kani::proof]
    #[kani::unwind(22)]
    fn kani_partition_point_mid32_gallop_equivalence() {
        let mut entries = [CompactLeafEntry {
            key_mid32: 0,
            page_id: 0,
        }; 20];
        let mut prev = 0u32;
        for i in 0..20 {
            let v: u32 = kani::any();
            if i > 0 {
                kani::assume(v >= prev);
            }
            entries[i].key_mid32 = v;
            entries[i].page_id = i as u32 + 2;
            prev = v;
        }
        let target: u32 = kani::any();

        let got = LeafDirectory::partition_point_mid32(&entries, target);
        let want = entries.partition_point(|e| e.key_mid32 <= target);
        assert_eq!(got, want);
        assert!(got <= 20);
        if got > 0 {
            assert!(entries[got - 1].key_mid32 <= target);
        }
        if got < 20 {
            assert!(entries[got].key_mid32 > target);
        }
        // Explicitly verify reachability of inputs whose gallop window exceeds 8 entries
        // (`hi - lo > 8` binary-search refinement at line 904), both upward and downward.
        kani::cover!(
            entries[0].key_mid32 == 0
                && entries[19].key_mid32 == u32::MAX
                && target < (u32::MAX / 20)
                && entries[8].key_mid32 <= target
                && got == 12
        );
        kani::cover!(
            entries[0].key_mid32 == 0
                && entries[19].key_mid32 == u32::MAX
                && target > u32::MAX - (u32::MAX / 20)
                && entries[11].key_mid32 > target
                && got == 8
        );
    }

    /// Proves `LeafDirectory::fast_cmp_32` (`as_chunks::<8>` 4×u64 big-endian compare) is
    /// mathematically identical to lexicographic `[u8; 32]::cmp` for ALL 2^512 input pairs.
    #[kani::proof]
    fn kani_fast_cmp_32_exact_equivalence() {
        let a: [u8; 32] = kani::any();
        let b: [u8; 32] = kani::any();
        assert_eq!(LeafDirectory::fast_cmp_32(&a, &b), a.cmp(&b));
    }

    /// Proves `.lidx` expected file length arithmetic & 160-byte header validation never overflow
    /// or panic and enforce exact OOM/file-length bounds for all symbolic inputs.
    #[kani::proof]
    fn kani_lidx_header_and_file_len_bounds() {
        let base: usize = kani::any();
        let multi_owners: usize = kani::any();
        let multi_slots: usize = kani::any();
        let overrides: usize = kani::any();
        let exact_u128 = (LIDX_PREFIX_LEN as u128)
            + 2 * ((LIDX_BUCKETS as u128) * 4)
            + (base as u128) * 8
            + (multi_owners as u128) * 40
            + (multi_slots as u128) * 8
            + (overrides as u128) * 12
            + (LIDX_TRAILER_LEN as u128);
        match compute_expected_lidx_file_len(base, multi_owners, multi_slots, overrides) {
            Some(got) => assert_eq!(got as u128, exact_u128),
            None => assert!(exact_u128 > u64::MAX as u128),
        }

        let hdr: [u8; LIDX_HEADER_LEN] = kani::any();
        let file_len: u64 = kani::any();
        let expected = LeafDirIdentity {
            db_uuid: kani::any(),
            snapshot_gen: kani::any(),
            physical_root: PageRef::new(kani::any(), kani::any()),
            next_id: kani::any(),
            state_root: H256(kani::any()),
            block_hash: H256(kani::any()),
        };
        if let Some(parsed) = parse_lidx_header_bytes(&hdr, file_len, expected) {
            assert!(parsed.base_entries_len <= MAX_LIDX_ENTRIES);
            assert!(parsed.multi_owners_len <= MAX_LIDX_ENTRIES);
            assert!(parsed.multi_slot_entries_len <= MAX_LIDX_ENTRIES);
            assert!(parsed.overrides_len <= MAX_LIDX_ENTRIES);
            assert!(parsed.total_leaf_count <= expected.next_id);
            assert_eq!(
                compute_expected_lidx_file_len(
                    parsed.base_entries_len,
                    parsed.multi_owners_len,
                    parsed.multi_slot_entries_len,
                    parsed.overrides_len,
                ),
                Some(file_len)
            );
        }
    }

    /// Proves `RetiredLeafSet::contains` bit-indexing across ALL 2^32 `pid: u32` values never
    /// panics or OOB-indexes and matches exact `(chunk_idx, word_idx, bit_mask)` semantics, and
    /// that `RetiredLeafSet::advance` fails closed with `CapExceeded` when `max_retired == 0`
    /// and ignores `pid > max_page_id` with `Unchanged`.
    #[kani::proof]
    #[kani::unwind(4)]
    fn kani_retired_leaf_set_bit_indexing_and_guards() {
        let mut words = [0u64; RETIRED_CHUNK_WORDS];
        let set_pid: u32 = kani::any();
        kani::assume((set_pid as usize) < RETIRED_CHUNK_WORDS * 64);
        let w_idx = (set_pid as usize) >> 6;
        let bit_mask = 1u64 << (set_pid & 63);
        words[w_idx] = bit_mask;

        let set = RetiredLeafSet {
            chunks: vec![Some(Arc::new(words))],
            retired_count: 1,
        };
        let probe: u32 = kani::any();
        assert_eq!(set.contains(probe), probe == set_pid);

        // Guard checks on `advance` without allocating new chunk arrays:
        let empty = RetiredLeafSet::empty();
        let pid: u64 = kani::any();
        let max_page_id: u64 = kani::any();
        match empty.advance(&[pid], max_page_id, 0) {
            RetireUpdate::Unchanged => assert!(pid > max_page_id.min(u32::MAX as u64)),
            RetireUpdate::CapExceeded => assert!(pid <= max_page_id.min(u32::MAX as u64)),
            RetireUpdate::Updated(_) => panic!("max_retired == 0 must never update"),
        }
    }
}
