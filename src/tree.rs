#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use thiserror::Error;

use crate::alloc::{EpochAllocator, PageLifetime};
use crate::cache::{CacheKey, FastBuildHasher, S3FifoPageCache, UpperTreePinSnapshot};
use crate::io::{IoError, PageStore};
use crate::key::{AccountHash, DbKey, H256, KeyTag};
use crate::leaf_dir::{DeltaLeafSpan, PublishedLeafDir};
use crate::page::{
    AlignedPage, EncodeDataV5Scratch, FanOutPage, FanOutPageView, KvPageView, LeafLookup,
    PAGE_SIZE, PageError, PageId, PageKind, PageRef, ParsedBranch, SingleAccountChild,
    anchor_has_staging_refs, encode_branch_page_for_format, encode_data_page_for_format_cow,
    encode_data_page_for_format_cow_scratch, encode_data_page_with_flags,
    encode_data_page_with_flags_scratch, encoded_branch_page_bytes_for_format,
    encoded_data_page_bytes_with_flags, fanout_bucket_bounds, fanout_bucket_for_key,
    is_columnar_storage_eligible, materialize_offpage_staging_anchor, page_kind_fast,
};

#[derive(Debug, Error)]
pub enum TreeError {
    #[error("I/O error: {0}")]
    Io(#[from] IoError),
    #[error("page error: {0}")]
    Page(#[from] PageError),
    #[error("value too large for single 4 KiB page: {0} bytes")]
    ValueTooLarge(usize),
    #[error("tree level mismatch: expected {expected}, got {actual}")]
    LevelMismatch { expected: u8, actual: u8 },
}

/// Tree mutation operation applied during a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TreeOp {
    Put(Vec<u8>),
    Delete,
}

/// Metrics collected during a CoW checkpoint mutation pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MutationMetrics {
    pub dirty_pages: u64,
    pub retired_pages: u64,
    pub data_splits: u64,
    pub branch_splits: u64,
    pub merges: u64,
    pub redistributions: u64,
    pub root_collapses: u64,
}

/// Output of applying mutations to the CoW B+ tree.
#[derive(Debug)]
pub struct TreeCommitOutput {
    pub new_root: PageRef,
    pub dirty_pages: Vec<(PageId, AlignedPage)>,
    pub retired_pages: Vec<PageId>,
    pub new_leaf_spans: Vec<DeltaLeafSpan>,
    pub metrics: MutationMetrics,
}

/// Telemetry collected during a batched level-by-level `multi_get` traversal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TraversalStats {
    pub dependent_rounds: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub pages_fetched: u64,
    pub tree_height_observed: u8,
    pub level_hits: [u32; 8],
    pub level_misses: [u32; 8],
}

impl TraversalStats {
    #[inline(always)]
    pub(crate) fn merge_from(&mut self, other: &TraversalStats) {
        self.dependent_rounds += other.dependent_rounds;
        self.cache_hits += other.cache_hits;
        self.cache_misses += other.cache_misses;
        self.pages_fetched += other.pages_fetched;
        self.tree_height_observed = self.tree_height_observed.max(other.tree_height_observed);
        for lvl in 0..8 {
            self.level_hits[lvl] += other.level_hits[lvl];
            self.level_misses[lvl] += other.level_misses[lvl];
        }
    }
}

/// Zero-overhead `Copy` read context shared across all B+ tree traversal cores.
#[derive(Clone, Copy)]
struct TreeReadCtx<'a> {
    physical_root: PageRef,
    max_next_id: PageId,
    instance_id: u64,
    store: &'a dyn PageStore,
    cache: &'a S3FifoPageCache,
    jump_table: Option<&'a PrefixJumpTable>,
    lidx: Option<&'a PublishedLeafDir>,
}

impl<'a> TreeReadCtx<'a> {
    #[inline(always)]
    fn new(
        physical_root: PageRef,
        max_next_id: PageId,
        store: &'a dyn PageStore,
        cache: &'a S3FifoPageCache,
        jump_table: Option<&'a PrefixJumpTable>,
        lidx: Option<&'a PublishedLeafDir>,
    ) -> Self {
        Self {
            physical_root,
            max_next_id,
            instance_id: store.instance_id(),
            store,
            cache,
            jump_table: jump_table.filter(|jt| jt.physical_root == physical_root),
            lidx,
        }
    }

    #[inline(always)]
    fn bound_lidx(&self) -> Option<&'a PublishedLeafDir> {
        self.lidx
            .filter(|p| p.bound_physical_root() == self.physical_root)
    }

    #[inline(always)]
    fn ckey(&self, page_ref: PageRef) -> CacheKey {
        cache_key(self.instance_id, page_ref)
    }

    #[inline(always)]
    fn cache_enabled(&self) -> bool {
        self.cache.capacity_frames() > 0
    }

    #[inline(always)]
    fn start_for_key(&self, key: &DbKey) -> (PageRef, Option<u8>) {
        match self.jump_table.and_then(|jt| jt.lookup(key)) {
            Some((r, lvl)) => (r, Some(lvl)),
            None => (self.physical_root, None),
        }
    }

    #[inline(always)]
    fn start_for_range(&self, lo: &DbKey, hi: &DbKey) -> (PageRef, Option<u8>) {
        match self.jump_table.and_then(|jt| jt.lookup_range(lo, hi)) {
            Some((r, lvl)) => (r, Some(lvl)),
            None => (self.physical_root, None),
        }
    }
}

#[inline(always)]
fn cache_key(instance_id: u64, page_ref: PageRef) -> CacheKey {
    CacheKey {
        instance_id,
        page_id: page_ref.id,
        birth_generation: page_ref.birth_generation,
    }
}

#[inline(always)]
fn admit_leaf<const PIN_LEAVES: bool>(
    cache: &S3FifoPageCache,
    ckey: CacheKey,
    page: Arc<AlignedPage>,
) {
    if PIN_LEAVES {
        cache.insert_arc_pinned_leaf(ckey, page);
    } else {
        cache.insert_arc(ckey, page, 0);
    }
}

#[inline(always)]
fn is_cancelled<const HAS_CANCEL: bool>(cancel: Option<&AtomicBool>) -> bool {
    HAS_CANCEL && cancel.is_some_and(|c| c.load(Ordering::Acquire))
}

#[inline(always)]
fn check_expected_level(expected: Option<u8>, actual: u8) -> Result<(), TreeError> {
    if let Some(exp) = expected
        && actual != exp
    {
        return Err(TreeError::LevelMismatch {
            expected: exp,
            actual,
        });
    }
    Ok(())
}

#[inline(always)]
fn check_parsed_branch(
    branch: &ParsedBranch,
    expected_ref: PageRef,
    expected_level: Option<u8>,
) -> Result<(), TreeError> {
    if branch.own_ref != expected_ref {
        return Err(TreeError::Page(PageError::PageRefMismatch {
            expected: expected_ref,
            actual: branch.own_ref,
        }));
    }
    check_expected_level(expected_level, branch.tree_level)
}

#[inline(always)]
fn probe_upper_or_cache<T, F>(
    cache: &S3FifoPageCache,
    upper_snap: Option<&UpperTreePinSnapshot>,
    ckey: CacheKey,
    expected_level: Option<u8>,
    mut f: F,
) -> Option<T>
where
    F: FnMut(&AlignedPage, Option<&ParsedBranch>) -> T,
{
    if expected_level.is_none_or(|l| l >= 2)
        && let Some(snap) = upper_snap
        && let Some((page, parsed_branch)) = snap.get(&ckey)
    {
        cache.record_hit();
        Some(f(page, parsed_branch.as_deref()))
    } else {
        cache.get_with_branch(ckey, |page, parsed_branch| f(page, parsed_branch))
    }
}

#[inline(always)]
fn is_valid_lidx_leaf_view(
    view: &KvPageView<'_>,
    expected_ref: PageRef,
    snapshot_gen: u64,
    min_len: usize,
) -> bool {
    view.is_leaf()
        && view.header.own_ref == expected_ref
        && view.header.own_ref.birth_generation <= snapshot_gen
        && view.len() >= min_len
}

#[inline(always)]
fn with_decoded_page<const CACHED: bool, S, R, FF, FK>(
    page: &AlignedPage,
    expected_ref: PageRef,
    expected_level: Option<u8>,
    max_next_id: PageId,
    state: S,
    on_fanout: FF,
    on_kv: FK,
) -> Result<(R, u8), TreeError>
where
    FF: FnOnce(&FanOutPageView<'_>, u8, S) -> Result<R, TreeError>,
    FK: FnOnce(&KvPageView<'_>, u8, S) -> Result<R, TreeError>,
{
    if page_kind_fast(page) == Some(PageKind::FanOut) {
        let fview = if CACHED {
            FanOutPageView::from_verified_cached_checked(page, expected_ref)?
        } else {
            FanOutPageView::decode(page, Some(expected_ref), Some(max_next_id))
                .map_err(TreeError::Page)?
        };
        let lvl = fview.header.tree_level;
        check_expected_level(expected_level, lvl)?;
        return Ok((on_fanout(&fview, lvl, state)?, lvl));
    }
    let view = if CACHED {
        KvPageView::from_verified_cached_checked(page, expected_ref)?
    } else {
        KvPageView::decode(page, Some(expected_ref), None, Some(max_next_id))
            .map_err(TreeError::Page)?
    };
    let lvl = view.header.tree_level;
    check_expected_level(expected_level, lvl)?;
    Ok((on_kv(&view, lvl, state)?, lvl))
}

/// Structural tree statistics for benchmark reporting.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TreeStats {
    pub height: u8,
    pub leaf_pages: u64,
    pub branch_pages: u64,
    pub total_entries: u64,
    pub logical_bytes: u64,
    pub physical_bytes: u64,
    pub avg_fill_factor: f64,
}

// ============================================================================
// Batched level-by-level MultiGet frontier traversal (ARCHITECTURE.md §4)
// ============================================================================

/// Execute a batched lookup of `keys` against `physical_root` using level-by-level
/// frontier traversal: deduplicates `PageRef`s per level, probes `S3FifoPageCache`,
/// issues ONE `store.read_pages(...)` call per cold level, validates every returned page,
/// and scatters results to every original index (preserving duplicates, misses, and
/// per-page error isolation).
pub type MultiGetResults = Vec<Result<Option<Vec<u8>>, TreeError>>;

pub fn multi_get(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
) -> (MultiGetResults, TraversalStats) {
    let mut results: Vec<Result<Option<Vec<u8>>, TreeError>> =
        (0..keys.len()).map(|_| Ok(None)).collect();
    let stats = multi_get_with(
        physical_root,
        max_next_id,
        keys,
        store,
        cache,
        |pos, outcome| {
            results[pos] = outcome.map(|opt| opt.map(|s| s.to_vec()));
        },
    );
    (results, stats)
}

/// Compact, lock-free O(1) upper-tree prefix jump index (`~138 KiB`, L2-cache-resident).
///
/// Maps the leading 16 bits (4 nibbles) of any `DbKey` with `path.len() >= 4` directly to the
/// deepest single `(PageRef, tree_level)` whose key range is mathematically guaranteed to cover
/// 100% of `[min_key(bucket), max_key(bucket)]`.
///
/// For a 4-level mainnet B+ tree (`H = 4`), >99% of buckets jump directly to the exact level-1
/// `BranchPage` in 1 L2-cached array load (~2 ns), bypassing root & level-2 shard locks and
/// binary searches completely with zero atomics across concurrent reader threads.
#[derive(Debug)]
struct SwizzledTarget {
    page_ref: PageRef,
    level: u8,
    /// Milestone 11 (LeanStore pointer swizzling): direct immutable `Arc` references to the
    /// cached `BranchPage` + L1-hinted `ParsedBranch` so readers descend 1 extra tree level with
    /// ZERO `S3FifoPageCache` `RwLock` locks, ZERO `HashMap` probes, and ZERO atomics!
    swizzled: Option<(Arc<AlignedPage>, Arc<ParsedBranch>)>,
}

/// Lock-free O(1) 16-bit prefix jump table with LeanStore-style pointer swizzling over pinned
/// upper-tree `BranchPage`s.
///
/// Maps the leading 16 bits (4 nibbles) of any `DbKey` with `path.len() >= 4` directly to the
/// deepest single `(PageRef, tree_level)` whose key range is mathematically guaranteed to cover
/// 100% of `[min_key(bucket), max_key(bucket)]`, and when swizzled routes one additional branch
/// level completely lock-free before touching `S3FifoPageCache`!
#[derive(Debug)]
pub struct PrefixJumpTable {
    pub physical_root: PageRef,
    pub root_level: u8,
    /// Unique `(PageRef, tree_level)` targets (`<= 65_535` entries) with optional swizzled `Arc`s.
    targets: Box<[SwizzledTarget]>,
    /// 65,536-entry (`128 KiB`) flat table mapping 16-bit key prefix -> index into `targets`.
    buckets: Box<[u16; 65_536]>,
}

impl PrefixJumpTable {
    /// O(1) lock-free lookup for `key`, descending one extra level lock-free whenever the target
    /// `BranchPage` is swizzled. Returns `None` for short keys (`< 4` nibbles).
    #[inline]
    pub fn lookup(&self, key: &DbKey) -> Option<(PageRef, u8)> {
        if key.path.len() < 4 {
            return None;
        }
        let b = key.path.packed_bytes();
        let bucket = u16::from_be_bytes([b[0], b[1]]) as usize;
        let target = &self.targets[self.buckets[bucket] as usize];
        if let Some((ref page, ref branch)) = target.swizzled {
            debug_assert!(target.level >= 1);
            let child = branch.child_for(page, key);
            return Some((child, target.level - 1));
        }
        Some((target.page_ref, target.level))
    }

    /// O(1) lock-free range start lookup for `[lo, hi]` (`lo <= hi`): returns the deepest single
    /// `(PageRef, tree_level)` guaranteed to cover 100% of `[lo, hi]`, descending through swizzled
    /// branches when both endpoints route to the same child without falling back to `physical_root`!
    #[inline]
    pub fn lookup_range(&self, lo: &DbKey, hi: &DbKey) -> Option<(PageRef, u8)> {
        if lo.path.len() < 4 || hi.path.len() < 4 {
            return None;
        }
        let b_lo = lo.path.packed_bytes();
        let b_hi = hi.path.packed_bytes();
        let idx_lo = self.buckets[u16::from_be_bytes([b_lo[0], b_lo[1]]) as usize] as usize;
        let idx_hi = self.buckets[u16::from_be_bytes([b_hi[0], b_hi[1]]) as usize] as usize;
        let t_lo = &self.targets[idx_lo];
        let t_hi = &self.targets[idx_hi];
        if t_lo.page_ref != t_hi.page_ref || t_lo.level != t_hi.level {
            return None;
        }
        if let Some((ref page, ref branch)) = t_lo.swizzled {
            let c_lo = branch.child_for(page, lo);
            let c_hi = branch.child_for(page, hi);
            if c_lo == c_hi {
                return Some((c_lo, t_lo.level - 1));
            }
        }
        Some((t_lo.page_ref, t_lo.level))
    }

    #[inline]
    pub fn target_count(&self) -> usize {
        self.targets.len()
    }

    #[inline]
    pub fn swizzled_count(&self) -> usize {
        self.targets.iter().filter(|t| t.swizzled.is_some()).count()
    }

    #[inline]
    pub fn min_target_level(&self) -> u8 {
        self.targets
            .iter()
            .map(|t| {
                if t.swizzled.is_some() {
                    t.level.saturating_sub(1)
                } else {
                    t.level
                }
            })
            .min()
            .unwrap_or(self.root_level)
    }
}

#[inline]
fn min_key_for_bucket(bucket: usize) -> DbKey {
    let hi = (bucket >> 8) as u8;
    let lo = (bucket & 0xff) as u8;
    DbKey {
        path: crate::key::NibblePath::from_packed_checked(&[hi, lo], 4)
            .expect("valid 4-nibble min prefix"),
        tag: crate::key::KeyTag::StateNode,
    }
}

#[inline]
fn max_key_for_bucket(bucket: usize) -> DbKey {
    let mut packed = [0xffu8; 64];
    packed[0] = (bucket >> 8) as u8;
    packed[1] = (bucket & 0xff) as u8;
    DbKey {
        path: crate::key::NibblePath::from_packed_checked(&packed, 128)
            .expect("valid 128-nibble max prefix"),
        tag: crate::key::KeyTag::StorageMerkleAnchor,
    }
}

/// Build an immutable, mathematically exact 16-bit `PrefixJumpTable` for `physical_root` using
/// `O(m log 65536)` divide-and-conquer over upper `BranchPage`s (typically `~30–200 µs`).
///
/// Caps cold disk reads during build to `<= 64` pages and expanded branches per level to `<= 256`
/// so startup and checkpoint flips stay sub-millisecond even on billion-row mainnet databases.
pub fn build_prefix_jump_table(
    physical_root: PageRef,
    max_next_id: PageId,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
) -> Option<PrefixJumpTable> {
    if cache.capacity_frames() == 0 {
        return None;
    }
    let instance_id = store.instance_id();

    // Ensure root page is loaded & determine `root_level` (supporting Format v1/v2 `Branch` AND
    // Format v3 Paprika 256-way `FanOutPage`!).
    let root_ckey = CacheKey {
        instance_id,
        page_id: physical_root.id,
        birth_generation: physical_root.birth_generation,
    };
    let mut fanout_children: Option<Vec<(u8, PageRef, u8)>> = None;
    let root_level = match cache.get_with_branch(root_ckey, |page, parsed| {
        if let Some(b) = parsed {
            if b.own_ref == physical_root {
                return Some((b.tree_level, None));
            }
            return None;
        }
        if page_kind_fast(page) == Some(PageKind::FanOut) {
            return FanOutPageView::from_verified_cached_checked(page, physical_root)
                .ok()
                .map(|fv| (fv.header.tree_level, Some(fv.iter_non_null().collect())));
        }
        KvPageView::from_verified_cached_checked(page, physical_root)
            .ok()
            .map(|v| (v.header.tree_level, None))
    }) {
        Some(Some((lvl, fc))) => {
            fanout_children = fc;
            lvl
        }
        _ => {
            let mut batch = store.read_pages(&[physical_root.id]).ok()?;
            let page = batch.outcomes.pop()?.ok()?;
            if page_kind_fast(&page) == Some(PageKind::FanOut) {
                let fv =
                    FanOutPageView::decode(&page, Some(physical_root), Some(max_next_id)).ok()?;
                let lvl = fv.header.tree_level;
                fanout_children = Some(fv.iter_non_null().collect());
                cache.insert_arc(root_ckey, page, lvl);
                lvl
            } else {
                let view =
                    KvPageView::decode(&page, Some(physical_root), None, Some(max_next_id)).ok()?;
                let lvl = view.header.tree_level;
                cache.insert_arc(root_ckey, page, lvl);
                lvl
            }
        }
    };

    if root_level == 0 {
        return None;
    }

    let mut targets: Vec<(PageRef, u8)> = Vec::with_capacity(512);
    let mut target_map: HashMap<(PageRef, u8), u16, FastBuildHasher> =
        HashMap::with_capacity_and_hasher(512, FastBuildHasher);
    targets.push((physical_root, root_level));
    target_map.insert((physical_root, root_level), 0);

    let mut buckets: Box<[u16; 65_536]> = vec![0u16; 65_536]
        .into_boxed_slice()
        .try_into()
        .expect("65536 u16 buckets");

    let mut cur_work: Vec<(PageRef, u8, usize, usize)> = if let Some(fc) = fanout_children {
        // Format v3 `FanOutPage`: map all 256 1-byte radix buckets straight into the 16-bit
        // jump table in O(256) with ZERO binary search!
        let mut init_work = Vec::with_capacity(fc.len());
        for (bucket_byte, child_ref, child_lvl) in fc {
            let target_idx = if let Some(&idx) = target_map.get(&(child_ref, child_lvl)) {
                idx
            } else {
                if targets.len() >= u16::MAX as usize {
                    continue;
                }
                let idx = targets.len() as u16;
                targets.push((child_ref, child_lvl));
                target_map.insert((child_ref, child_lvl), idx);
                idx
            };
            let run_lo = (bucket_byte as usize) << 8;
            let run_hi = run_lo + 255;
            buckets[run_lo..=run_hi].fill(target_idx);
            if child_lvl >= 1 {
                init_work.push((child_ref, child_lvl, run_lo, run_hi));
            }
        }
        // Respect cold/warm expansion budget before descending into the 256 subtrees.
        // Milestone 24: On caches `>= 512` frames (`~2.2 MiB`), fetch all `<= 256` direct
        // `FanOutPage` children in ONE single coalesced `read_pages` call (`<= 1 MiB`) so every
        // subtree root is immediately pointer-swizzled and pinned in `UpperTreePinSnapshot`!
        let cold_count = init_work
            .iter()
            .filter(|&&(r, _, _, _)| {
                !cache.contains(CacheKey {
                    instance_id,
                    page_id: r.id,
                    birth_generation: r.birth_generation,
                })
            })
            .count();
        let max_expand = if cold_count == 0 { 4_096 } else { 256 };
        let cold_budget = if cache.capacity_frames() >= 512 {
            256
        } else {
            64
        };
        if init_work.len() > max_expand || cold_count > cold_budget {
            Vec::new()
        } else {
            init_work
        }
    } else {
        vec![(physical_root, root_level, 0, 65_535)]
    };

    let mut cur_cold_budget: usize = if cache.capacity_frames() >= 65_536 {
        4_096
    } else if cache.capacity_frames() >= 512 {
        256
    } else {
        64
    };
    while !cur_work.is_empty() {
        // Batch-fetch any uncached branches in `cur_work` in bounded 256-page chunks, strictly
        // respecting `cur_cold_budget` at I/O time even if cached pages were concurrently evicted!
        let mut missing_refs: Vec<(PageRef, u8)> = Vec::new();
        for &(pref, item_lvl, _, _) in &cur_work {
            if item_lvl == 0 {
                continue;
            }
            let ckey = CacheKey {
                instance_id,
                page_id: pref.id,
                birth_generation: pref.birth_generation,
            };
            if !cache.contains(ckey) {
                missing_refs.push((pref, item_lvl));
            }
        }
        if !missing_refs.is_empty() {
            missing_refs.sort_unstable_by_key(|(r, _)| r.id);
            missing_refs.dedup_by_key(|(r, _)| *r);
            if missing_refs.len() > cur_cold_budget {
                break;
            }
            for chunk in missing_refs.chunks(256) {
                let pids: Vec<PageId> = chunk.iter().map(|(r, _)| r.id).collect();
                if let Ok(batch) = store.read_pages(&pids) {
                    for (&(pref, item_lvl), outcome) in chunk.iter().zip(batch.outcomes) {
                        if let Ok(page) = outcome
                            && let Ok(view) =
                                KvPageView::decode(&page, Some(pref), None, Some(max_next_id))
                            && view.is_branch()
                            && view.header.tree_level == item_lvl
                        {
                            cache.insert_arc(
                                CacheKey {
                                    instance_id,
                                    page_id: pref.id,
                                    birth_generation: pref.birth_generation,
                                },
                                page,
                                item_lvl,
                            );
                        }
                    }
                }
            }
        }

        let mut next_work: Vec<(PageRef, u8, usize, usize)> = Vec::new();

        for &(pref, item_lvl, lo_b, hi_b) in &cur_work {
            if item_lvl == 0 {
                continue;
            }
            let child_level = item_lvl - 1;
            let ckey = CacheKey {
                instance_id,
                page_id: pref.id,
                birth_generation: pref.birth_generation,
            };
            let mut runs: Vec<(PageRef, usize, usize)> = Vec::new();
            let _ = cache.get_with_branch(ckey, |page, parsed| {
                #[allow(clippy::too_many_arguments)]
                fn divide_and_assign<F>(
                    route: &F,
                    lo: usize,
                    hi: usize,
                    out: &mut Vec<(PageRef, usize, usize)>,
                ) where
                    F: Fn(&DbKey) -> PageRef,
                {
                    let c_lo = route(&min_key_for_bucket(lo));
                    let c_hi = route(&max_key_for_bucket(hi));
                    if c_lo == c_hi {
                        if let Some(last) = out.last_mut()
                            && last.0 == c_lo
                            && last.2 + 1 == lo
                        {
                            last.2 = hi;
                        } else {
                            out.push((c_lo, lo, hi));
                        }
                        return;
                    }
                    if lo == hi {
                        return;
                    }
                    let mid = lo + (hi - lo) / 2;
                    divide_and_assign(route, lo, mid, out);
                    divide_and_assign(route, mid + 1, hi, out);
                }

                if let Some(branch) = parsed {
                    if branch.own_ref == pref && branch.tree_level == item_lvl {
                        divide_and_assign(&|k| branch.child_for(page, k), lo_b, hi_b, &mut runs);
                    }
                } else if let Ok(view) = KvPageView::from_verified_cached_checked(page, pref)
                    && view.is_branch()
                    && view.header.tree_level == item_lvl
                {
                    divide_and_assign(&|k| view.child_for(k), lo_b, hi_b, &mut runs);
                }
            });

            for (child_ref, run_lo, run_hi) in runs {
                let target_idx = if let Some(&idx) = target_map.get(&(child_ref, child_level)) {
                    idx
                } else {
                    if targets.len() >= u16::MAX as usize {
                        continue;
                    }
                    let idx = targets.len() as u16;
                    targets.push((child_ref, child_level));
                    target_map.insert((child_ref, child_level), idx);
                    idx
                };
                buckets[run_lo..=run_hi].fill(target_idx);
                if child_level >= 1 {
                    next_work.push((child_ref, child_level, run_lo, run_hi));
                }
            }
        }

        if next_work.is_empty() {
            break;
        }
        let cold_count = next_work
            .iter()
            .filter(|&&(r, _, _, _)| {
                !cache.contains(CacheKey {
                    instance_id,
                    page_id: r.id,
                    birth_generation: r.birth_generation,
                })
            })
            .count();
        // Milestone 56: On large caches (`>= 65_536` frames = `>= 256 MiB`, e.g., 1 GiB / 4 GiB
        // Mainnet nodes), expand & batch-fetch `L2+` branches (`next_min_level >= 2`) up to
        // `4,096` branches even when cold/CoW-rewritten at checkpoint so ALL `L2` branches are
        // pinned & pointer-swizzled lock-free in `PrefixJumpTable`! Keep conservative `<= 256` /
        // `<= 64` caps on smaller caches, and only expand `L1` when 100% warm (`cold_count == 0`).
        let next_min_level = next_work
            .iter()
            .map(|&(_, lvl, _, _)| lvl)
            .min()
            .unwrap_or(0);
        let large_cache = cache.capacity_frames() >= 65_536;
        let (max_expand, cold_budget) = if next_min_level >= 2 && large_cache {
            (4_096, 4_096)
        } else if cold_count == 0 {
            (4_096, 64)
        } else {
            (256, 64)
        };
        if next_work.len() > max_expand || cold_count > cold_budget {
            break;
        }
        cur_cold_budget = cold_budget;
        cur_work = next_work;
    }

    // Milestone 11 + 56 (LeanStore pointer swizzling): swizzle ONLY live `buckets`-referenced
    // cached upper `BranchPage` targets (`level >= 1`) directly into `PrefixJumpTable`, strictly
    // capped at `(cache.capacity_frames() / 8).min(8_192)` so both `L3` (256) and `L2`
    // (`~2,000–4,096`) fit inside `swizzled_targets` without wasting budget on dead upper targets.
    let mut referenced = vec![false; targets.len()];
    for &idx in buckets.iter() {
        if let Some(slot) = referenced.get_mut(idx as usize) {
            *slot = true;
        }
    }
    let swizzle_budget = (cache.capacity_frames() / 8).min(8_192);
    let mut swizzled_used = 0usize;
    let swizzled_targets: Vec<SwizzledTarget> = targets
        .into_iter()
        .enumerate()
        .map(|(idx, (page_ref, level))| {
            let swizzled = if referenced[idx] && level >= 1 && swizzled_used < swizzle_budget {
                let ckey = CacheKey {
                    instance_id,
                    page_id: page_ref.id,
                    birth_generation: page_ref.birth_generation,
                };
                if let Some((page, Some(branch))) = cache.get_arc_and_branch(ckey)
                    && branch.own_ref == page_ref
                    && branch.tree_level == level
                {
                    swizzled_used += 1;
                    Some((page, branch))
                } else {
                    None
                }
            } else {
                None
            };
            SwizzledTarget {
                page_ref,
                level,
                swizzled,
            }
        })
        .collect();

    // Milestone 24: Publish all resident `level >= 2` upper-tree pages (`FanOutPage` + L2/L3
    // `BranchV3`) into the lock-free `UpperTreePinSnapshot` once per open/checkpoint flip!
    let _ = cache.refresh_upper_pin_snapshot();

    Some(PrefixJumpTable {
        physical_root,
        root_level,
        targets: swizzled_targets.into_boxed_slice(),
        buckets,
    })
}

/// Zero-allocation single-key point lookup against a physical B+ tree root.
///
/// Walks the tree strictly on the stack (zero `Vec`s, zero `HashMap`s, zero heap allocations
/// on cache hits), routing cached `BranchPage`s through the L1-resident `ParsedBranch` index
/// and probing cached `DataPage`s via raw packed-byte suffix binary search, passing the raw
/// value slice directly into `on_leaf` under a shared cache shard read lock.
#[inline(always)]
pub fn point_get_with<R, F>(
    physical_root: PageRef,
    max_next_id: PageId,
    key: &DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    on_leaf: F,
) -> Result<R, TreeError>
where
    F: FnOnce(Option<&[u8]>) -> R,
{
    point_get_with_jump(physical_root, max_next_id, key, store, cache, None, on_leaf)
}

/// Zero-allocation single-key point lookup accelerated by an optional lock-free
/// [`PrefixJumpTable`], jumping straight to lower branches/leaves in 1 array load.
#[inline(always)]
pub fn point_get_with_jump<R, F>(
    physical_root: PageRef,
    max_next_id: PageId,
    key: &DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    on_leaf: F,
) -> Result<R, TreeError>
where
    F: FnOnce(Option<&[u8]>) -> R,
{
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, None);
    let (start_ref, start_lvl) = ctx.start_for_key(key);
    visit_leaf_for_key_from::<false, _, _>(
        ctx,
        start_ref,
        start_lvl,
        key,
        |view_opt| match view_opt {
            Some(view) => view.get_with(key, on_leaf),
            None => on_leaf(None),
        },
    )
}

/// Zero-allocation single-key point lookup accelerated by an optional lock-free
/// [`PrefixJumpTable`], releasing all cache shard read locks and TLS borrows BEFORE invoking
/// `on_leaf` so externally supplied callbacks may safely re-enter the database or clear cache
/// without deadlocking.
pub fn point_get_with_jump_unlocked<R, F>(
    physical_root: PageRef,
    max_next_id: PageId,
    key: &DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    on_leaf: F,
) -> Result<R, TreeError>
where
    F: FnOnce(Option<&[u8]>) -> R,
{
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, None);
    let (mut cur_ref, mut expected_level) = ctx.start_for_key(key);
    let upper_guard = if expected_level != Some(0) {
        Some(cache.load_upper_pin_snapshot())
    } else {
        None
    };
    let upper_snap = upper_guard.as_ref().and_then(|g| g.as_deref());

    let leaf_opt: Option<(PageRef, Arc<AlignedPage>)> = loop {
        let ckey = cache_key(ctx.instance_id, cur_ref);
        if expected_level == Some(0) {
            if let Some(page) = cache.get(ckey) {
                break Some((cur_ref, page));
            }
            let batch = store.read_pages(&[cur_ref.id]).map_err(TreeError::Io)?;
            let page = take_single_outcome(batch, cur_ref.id)?;
            let view = KvPageView::decode(&page, Some(cur_ref), None, Some(max_next_id))
                .map_err(TreeError::Page)?;
            if !view.is_leaf() {
                return Err(TreeError::Page(PageError::UnexpectedKind {
                    expected: PageKind::Data,
                    actual: view.header.kind,
                }));
            }
            cache.insert_arc(ckey, Arc::clone(&page), 0);
            break Some((cur_ref, page));
        }

        if expected_level.is_none() {
            if let Some(page) = cache.get(ckey) {
                let mut on_l = Some(|view_opt: Option<&KvPageView<'_>>| view_opt.map(|_| cur_ref));
                match step_key_cached(&page, None, cur_ref, None, key, &mut on_l)? {
                    KeyStep::Branch(next_ref, next_lvl) => {
                        cur_ref = next_ref;
                        expected_level = Some(next_lvl);
                        continue;
                    }
                    KeyStep::Leaf(None) => break None,
                    KeyStep::Leaf(Some(lref)) => break Some((lref, page)),
                }
            }
        } else {
            let cached =
                probe_upper_or_cache(cache, upper_snap, ckey, expected_level, |page, pb| {
                    let mut on_l =
                        Some(|view_opt: Option<&KvPageView<'_>>| view_opt.map(|_| cur_ref));
                    step_key_cached(page, pb, cur_ref, expected_level, key, &mut on_l)
                });
            match cached {
                Some(Ok(KeyStep::Branch(next_ref, next_lvl))) => {
                    cur_ref = next_ref;
                    expected_level = Some(next_lvl);
                    continue;
                }
                Some(Ok(KeyStep::Leaf(None))) => break None,
                Some(Ok(KeyStep::Leaf(Some(lref)))) => {
                    if let Some(page) = cache.get(cache_key(ctx.instance_id, lref)) {
                        break Some((lref, page));
                    }
                    cur_ref = lref;
                    expected_level = Some(0);
                    continue;
                }
                Some(Err(err)) => return Err(err),
                None => {}
            }
        }

        let batch = store.read_pages(&[cur_ref.id]).map_err(TreeError::Io)?;
        let page = take_single_outcome(batch, cur_ref.id)?;
        let mut on_l = Some(|view_opt: Option<&KvPageView<'_>>| view_opt.map(|_| cur_ref));
        match step_key_cold(&page, cur_ref, expected_level, max_next_id, key, &mut on_l)? {
            ColdKeyStep::Branch {
                next_ref,
                next_lvl,
                page_lvl,
            } => {
                cache.insert_arc(ckey, page, page_lvl);
                cur_ref = next_ref;
                expected_level = Some(next_lvl);
            }
            ColdKeyStep::EmptyFanOut { page_lvl } => {
                cache.insert_arc(ckey, page, page_lvl);
                break None;
            }
            ColdKeyStep::DataLeaf { out } => {
                let lref = out.unwrap_or(cur_ref);
                cache.insert_arc(ckey, Arc::clone(&page), 0);
                break Some((lref, page));
            }
        }
    };
    drop(upper_guard);
    match leaf_opt {
        Some((lref, page)) => {
            let res = {
                let view = match KvPageView::from_verified_cached_checked(&page, lref) {
                    Ok(v) => v,
                    Err(e) => {
                        cache.frame_pool().push(page);
                        return Err(TreeError::Page(e));
                    }
                };
                if !view.is_leaf() {
                    let actual = view.header.kind;
                    cache.frame_pool().push(page);
                    return Err(TreeError::Page(PageError::UnexpectedKind {
                        expected: PageKind::Data,
                        actual,
                    }));
                }
                view.get_with(key, on_leaf)
            };
            cache.frame_pool().push(page);
            Ok(res)
        }
        None => Ok(on_leaf(None)),
    }
}

#[inline]
fn take_single_outcome(
    mut batch: crate::io::ReadBatch,
    page_id: PageId,
) -> Result<Arc<AlignedPage>, TreeError> {
    if batch.outcomes.len() != 1 {
        return Err(TreeError::Io(IoError::UnexpectedEof { page_id, got: 0 }));
    }
    batch.outcomes.pop().unwrap().map_err(TreeError::Io)
}

const TLS_LEAF_SLOTS: usize = 4;

struct TlsLeafEntry {
    instance_id: u64,
    cache_gen: u64,
    page_id: PageId,
    birth_generation: u64,
    page: AlignedPage,
}

impl TlsLeafEntry {
    fn empty() -> Self {
        Self {
            instance_id: 0,
            cache_gen: 0,
            page_id: 0,
            birth_generation: 0,
            page: AlignedPage::zeroed(),
        }
    }
}

struct TlsLeafCache {
    slots: [TlsLeafEntry; TLS_LEAF_SLOTS],
    next_evict: usize,
}

impl TlsLeafCache {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| TlsLeafEntry::empty()),
            next_evict: 0,
        }
    }

    #[inline]
    fn find(&self, instance_id: u64, cache_gen: u64, lref: PageRef) -> Option<usize> {
        for (i, s) in self.slots.iter().enumerate() {
            if s.cache_gen == cache_gen
                && s.page_id == lref.id
                && s.birth_generation == lref.birth_generation
                && s.instance_id == instance_id
            {
                return Some(i);
            }
        }
        None
    }

    #[inline]
    fn alloc_victim(&mut self) -> usize {
        let idx = self.next_evict;
        self.next_evict = (idx + 1) & (TLS_LEAF_SLOTS - 1);
        // Invalidate BEFORE overwriting `page` so any I/O error, decode error, or unwind
        // never leaves stale metadata pointing at partially overwritten bytes.
        self.slots[idx].cache_gen = 0;
        idx
    }
}

thread_local! {
    /// 4-slot L1-hot per-thread cache (`16 KiB`/thread) of fully `KvPageView::decode`-verified
    /// `L0` leaf pages for buffered single-key point reads. Keyed by `(instance_id, cache_gen,
    /// page_id, birth_generation)` where `cache_gen` is process-global unique per `S3FifoPageCache`
    /// incarnation and advances on every `clear()`.
    static TLS_LEAF_CACHE: std::cell::RefCell<TlsLeafCache> =
        std::cell::RefCell::new(TlsLeafCache::new());
}

enum TlsLeafReadOutcome<R> {
    Done(Result<R, TreeError>),
    /// Shared `S3FifoPageCache` was already probed and missed, but the TLS cell was re-entrantly
    /// borrowed; caller should proceed directly to disk read without double-probing the cache.
    FallbackAfterCacheMiss,
}

/// Zero-allocation buffered `L0` leaf read + full `KvPageView::decode` path backed by the 4-slot
/// TLS leaf cache and shared `S3FifoPageCache`.
fn read_buffered_leaf_via_tls<R, F>(
    ctx: &TreeReadCtx<'_>,
    lref: PageRef,
    on_view: F,
) -> TlsLeafReadOutcome<R>
where
    F: FnOnce(&KvPageView<'_>) -> R,
{
    let cache_enabled = ctx.cache.capacity_frames() > 0;
    let cgen = ctx.cache.cache_gen();
    let ckey = ctx.ckey(lref);
    let mut on_view = Some(on_view);

    // Step 1: 4-slot L1-hot TLS hit (`~15 ns`, zero locks, zero syscalls, zero CRC).
    if cache_enabled {
        let tls_hit: Option<Result<R, TreeError>> = TLS_LEAF_CACHE.with(|cell| {
            let Ok(tls) = cell.try_borrow() else {
                return None;
            };
            let idx = tls.find(ctx.instance_id, cgen, lref)?;
            let res = KvPageView::from_verified_cached_checked(&tls.slots[idx].page, lref)
                .map_err(TreeError::Page)
                .and_then(|view| {
                    if !view.is_leaf() {
                        return Err(TreeError::Page(PageError::UnexpectedKind {
                            expected: PageKind::Data,
                            actual: view.header.kind,
                        }));
                    }
                    let f = on_view.take().expect("tls leaf callback unused");
                    Ok(f(&view))
                });
            Some(res)
        });
        if let Some(res) = tls_hit {
            ctx.cache.record_hit();
            return TlsLeafReadOutcome::Done(res);
        }
    }

    // Step 2: Shared `S3FifoPageCache` hit (`~60 ns`, zero syscalls, zero CRC).
    if let Some(res) = ctx.cache.get_with(ckey, |page| {
        KvPageView::from_verified_cached_checked(page, lref)
            .map_err(TreeError::Page)
            .and_then(|view| {
                if !view.is_leaf() {
                    return Err(TreeError::Page(PageError::UnexpectedKind {
                        expected: PageKind::Data,
                        actual: view.header.kind,
                    }));
                }
                let f = on_view.take().expect("cache leaf callback unused");
                Ok(f(&view))
            })
    }) {
        return TlsLeafReadOutcome::Done(res);
    }

    // Step 3: Buffered single-page miss -> `read_page_into` directly into a TLS scratch slot
    // (zero `ReadBatch` `Vec`, zero `Arc<AlignedPage::zeroed()>`, zero `memset(4096)`), full
    // `KvPageView::decode`, populate TLS strictly on success when cache is enabled, and admit
    // into `S3FifoPageCache` reusing pooled frames!
    TLS_LEAF_CACHE.with(|cell| {
        let Ok(mut tls) = cell.try_borrow_mut() else {
            return TlsLeafReadOutcome::FallbackAfterCacheMiss;
        };
        let idx = tls.alloc_victim();
        let slot = &mut tls.slots[idx];
        if let Err(io_err) = ctx.store.read_page_into(lref.id, &mut slot.page) {
            return TlsLeafReadOutcome::Done(Err(TreeError::Io(io_err)));
        }
        let view = match KvPageView::decode(&slot.page, Some(lref), None, Some(ctx.max_next_id)) {
            Ok(v) => v,
            Err(pe) => return TlsLeafReadOutcome::Done(Err(TreeError::Page(pe))),
        };
        if !view.is_leaf() {
            return TlsLeafReadOutcome::Done(Err(TreeError::Page(PageError::UnexpectedKind {
                expected: PageKind::Data,
                actual: view.header.kind,
            })));
        }
        let f = on_view.take().expect("cold tls leaf callback unused");
        let out = f(&view);
        if cache_enabled {
            slot.instance_id = ctx.instance_id;
            slot.cache_gen = cgen;
            slot.page_id = lref.id;
            slot.birth_generation = lref.birth_generation;
            ctx.cache.insert(ckey, &slot.page, 0);
        }
        TlsLeafReadOutcome::Done(Ok(out))
    })
}

enum LidxLeafProbe<R> {
    Resolved(R),
    Fallback,
}

enum KeyStep<R> {
    Branch(PageRef, u8),
    Leaf(R),
}

enum ColdKeyStep<R> {
    Branch {
        next_ref: PageRef,
        next_lvl: u8,
        page_lvl: u8,
    },
    EmptyFanOut {
        page_lvl: u8,
    },
    DataLeaf {
        out: R,
    },
}

/// Shared zero-overhead cached single-key page router (`ParsedBranch` -> `FanOut` -> `KvPageView`).
#[inline(always)]
fn step_key_cached_with_level<R, F: FnOnce(Option<&KvPageView<'_>>) -> R>(
    page: &AlignedPage,
    parsed_branch: Option<&ParsedBranch>,
    cur_ref: PageRef,
    expected_level: Option<u8>,
    key: &DbKey,
    on_leaf: &mut Option<F>,
) -> Result<(KeyStep<R>, u8), TreeError> {
    if let Some(branch) = parsed_branch {
        check_parsed_branch(branch, cur_ref, expected_level)?;
        let lvl = branch.tree_level;
        return Ok((KeyStep::Branch(branch.child_for(page, key), lvl - 1), lvl));
    }
    with_decoded_page::<true, _, _, _, _>(
        page,
        cur_ref,
        expected_level,
        0,
        on_leaf,
        |fview, _, on_leaf| {
            if let Some(b) = fanout_bucket_for_key(key)
                && let Some((child_ref, child_lvl)) = fview.child(b)
            {
                return Ok(KeyStep::Branch(child_ref, child_lvl));
            }
            let f = on_leaf.take().expect("key leaf callback invoked once");
            Ok(KeyStep::Leaf(f(None)))
        },
        |view, _, on_leaf| match view.header.kind {
            PageKind::Branch | PageKind::BranchV3 => Ok(KeyStep::Branch(
                view.child_for(key),
                view.header.tree_level - 1,
            )),
            PageKind::Data | PageKind::DataV5 => {
                let f = on_leaf.take().expect("key leaf callback invoked once");
                Ok(KeyStep::Leaf(f(Some(view))))
            }
            actual => Err(TreeError::Page(PageError::UnexpectedKind {
                expected: PageKind::Data,
                actual,
            })),
        },
    )
}

#[inline(always)]
fn step_key_cached<R, F: FnOnce(Option<&KvPageView<'_>>) -> R>(
    page: &AlignedPage,
    parsed_branch: Option<&ParsedBranch>,
    cur_ref: PageRef,
    expected_level: Option<u8>,
    key: &DbKey,
    on_leaf: &mut Option<F>,
) -> Result<KeyStep<R>, TreeError> {
    step_key_cached_with_level(page, parsed_branch, cur_ref, expected_level, key, on_leaf)
        .map(|(step, _)| step)
}

/// Shared zero-overhead cold single-key page decoder & router (`FanOut` -> `KvPageView`).
#[inline(always)]
fn step_key_cold<R, F: FnOnce(Option<&KvPageView<'_>>) -> R>(
    page: &AlignedPage,
    cur_ref: PageRef,
    expected_level: Option<u8>,
    max_next_id: PageId,
    key: &DbKey,
    on_leaf: &mut Option<F>,
) -> Result<ColdKeyStep<R>, TreeError> {
    with_decoded_page::<false, _, _, _, _>(
        page,
        cur_ref,
        expected_level,
        max_next_id,
        on_leaf,
        |fview, page_lvl, _| {
            if let Some(b) = fanout_bucket_for_key(key)
                && let Some((child_ref, child_lvl)) = fview.child(b)
            {
                return Ok(ColdKeyStep::Branch {
                    next_ref: child_ref,
                    next_lvl: child_lvl,
                    page_lvl,
                });
            }
            Ok(ColdKeyStep::EmptyFanOut { page_lvl })
        },
        |view, page_lvl, on_leaf| match view.header.kind {
            PageKind::Branch | PageKind::BranchV3 => Ok(ColdKeyStep::Branch {
                next_ref: view.child_for(key),
                next_lvl: page_lvl - 1,
                page_lvl,
            }),
            PageKind::Data | PageKind::DataV5 => {
                let f = on_leaf.take().expect("key leaf callback invoked once");
                Ok(ColdKeyStep::DataLeaf { out: f(Some(view)) })
            }
            actual => Err(TreeError::Page(PageError::UnexpectedKind {
                expected: PageKind::Data,
                actual,
            })),
        },
    )
    .map(|(step, _)| step)
}

/// CoW Live-Leaf Interior Theorem verifier for a single `.lidx` candidate leaf view.
#[inline(always)]
fn probe_lidx_leaf_view<R, F: FnOnce(Option<&[u8]>) -> R>(
    view: &KvPageView<'_>,
    expected_ref: PageRef,
    snapshot_gen: u64,
    key: &DbKey,
    on_leaf: &mut Option<F>,
) -> LidxLeafProbe<R> {
    if !is_valid_lidx_leaf_view(view, expected_ref, snapshot_gen, 1) {
        return LidxLeafProbe::Fallback;
    }
    match view.lookup_lidx_with(key, |bytes| {
        let f = on_leaf.take().expect("lidx leaf callback invoked once");
        f(Some(bytes))
    }) {
        LeafLookup::Found(res) => LidxLeafProbe::Resolved(res),
        LeafLookup::InteriorMiss => {
            let f = on_leaf.take().expect("lidx leaf callback invoked once");
            LidxLeafProbe::Resolved(f(None))
        }
        LeafLookup::BoundaryMiss => LidxLeafProbe::Fallback,
    }
}

/// CoW Live-Leaf verifier for whole-leaf visitors (`first_key <= key <= last_key`).
#[inline(always)]
fn probe_lidx_whole_leaf_view<R, F: FnOnce(Option<&KvPageView<'_>>) -> R>(
    view: &KvPageView<'_>,
    expected_ref: PageRef,
    snapshot_gen: u64,
    key: &DbKey,
    on_leaf: &mut Option<F>,
) -> LidxLeafProbe<R> {
    if is_valid_lidx_leaf_view(view, expected_ref, snapshot_gen, 1)
        && view.cmp_key_at(0, key) != std::cmp::Ordering::Greater
        && view.cmp_key_at(view.len() - 1, key) != std::cmp::Ordering::Less
    {
        let f = on_leaf.take().expect("lidx leaf visitor invoked once");
        LidxLeafProbe::Resolved(f(Some(view)))
    } else {
        LidxLeafProbe::Fallback
    }
}

/// Milestone 58-W1 / C2: Outcome of a zero-I/O pure-RAM descent (`PrefixJumpTable` ->
/// `UpperTreePinSnapshot` -> `S3FifoPageCache` `L1` branch).
pub(crate) enum RamDescentOutcome {
    /// Descended purely in RAM to the exact authoritative `L0` leaf (or `None` on null FanOut).
    Leaf(Option<PageRef>),
    /// Hit an internal branch/root cache miss (`missing_ref`, `expected_level`).
    MissedBranch {
        missing_ref: PageRef,
        expected_level: Option<u8>,
    },
    /// Cached page failed verification; caller falls back to authoritative descent.
    Error(TreeError),
}

#[inline(always)]
fn cmp_page_ref_lvl<L: Ord>(
    a_ref: PageRef,
    a_lvl: L,
    b_ref: PageRef,
    b_lvl: L,
) -> std::cmp::Ordering {
    a_ref
        .id
        .cmp(&b_ref.id)
        .then_with(|| a_ref.birth_generation.cmp(&b_ref.birth_generation))
        .then_with(|| a_lvl.cmp(&b_lvl))
}

/// Pure-RAM upper-tree descent (`0` disk I/O): walks `PrefixJumpTable` -> `UpperTreePinSnapshot`
/// -> `S3FifoPageCache` until reaching `level == 0` (`Leaf`) or the first missing internal branch
/// (`MissedBranch`). On cold caches (`capacity_frames == 0`), returns `MissedBranch` immediately.
#[allow(clippy::too_many_arguments)]
pub(crate) fn descend_ram_until_leaf_or_miss(
    physical_root: PageRef,
    key: &DbKey,
    instance_id: u64,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    upper_snap: Option<&UpperTreePinSnapshot>,
) -> RamDescentOutcome {
    descend_ram_until_leaf_or_miss_checked(
        physical_root,
        key,
        instance_id,
        cache,
        jump_table.filter(|jt| jt.physical_root == physical_root),
        upper_snap,
    )
}

/// Pure-RAM upper-tree descent (`0` disk I/O) with optional branch-hit telemetry accumulation.
#[derive(Default)]
struct RamDescentStats {
    cache_hits: u64,
    level_hits: [u32; 8],
    tree_height_observed: u8,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn descend_ram_until_leaf_or_miss_checked(
    physical_root: PageRef,
    key: &DbKey,
    instance_id: u64,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    upper_snap: Option<&UpperTreePinSnapshot>,
) -> RamDescentOutcome {
    descend_ram_until_leaf_or_miss_with_stats(
        physical_root,
        key,
        instance_id,
        cache,
        jump_table,
        upper_snap,
        None,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn descend_ram_until_leaf_or_miss_with_stats(
    physical_root: PageRef,
    key: &DbKey,
    instance_id: u64,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    upper_snap: Option<&UpperTreePinSnapshot>,
    mut stats: Option<&mut RamDescentStats>,
) -> RamDescentOutcome {
    if cache.capacity_frames() == 0 {
        return RamDescentOutcome::MissedBranch {
            missing_ref: physical_root,
            expected_level: None,
        };
    }

    let (mut cur_ref, mut expected_level) = match jump_table.and_then(|jt| jt.lookup(key)) {
        Some((r, lvl)) => (r, Some(lvl)),
        None => (physical_root, None),
    };

    loop {
        if expected_level == Some(0) {
            return RamDescentOutcome::Leaf(Some(cur_ref));
        }
        let ckey = cache_key(instance_id, cur_ref);
        let cached = probe_upper_or_cache(cache, upper_snap, ckey, expected_level, |page, pb| {
            let mut on_leaf = Some(|view_opt: Option<&KvPageView<'_>>| view_opt.map(|_| cur_ref));
            step_key_cached_with_level(page, pb, cur_ref, expected_level, key, &mut on_leaf)
        });

        match cached {
            Some(Ok((KeyStep::Branch(next_ref, next_lvl), lvl))) => {
                if let Some(st) = stats.as_deref_mut() {
                    st.cache_hits += 1;
                    st.level_hits[(lvl as usize).min(7)] =
                        st.level_hits[(lvl as usize).min(7)].saturating_add(1);
                    st.tree_height_observed = st.tree_height_observed.max(lvl.saturating_add(1));
                }
                cur_ref = next_ref;
                expected_level = Some(next_lvl);
            }
            Some(Ok((KeyStep::Leaf(lref_opt), lvl))) => {
                if let Some(st) = stats.as_deref_mut() {
                    if lref_opt.is_none() {
                        // Empty FanOut bucket resolved directly at branch level `lvl`.
                        st.cache_hits += 1;
                        st.level_hits[(lvl as usize).min(7)] =
                            st.level_hits[(lvl as usize).min(7)].saturating_add(1);
                    }
                    st.tree_height_observed = st.tree_height_observed.max(lvl.saturating_add(1));
                }
                return RamDescentOutcome::Leaf(lref_opt);
            }
            Some(Err(err)) => {
                if let Some(st) = stats.as_deref_mut() {
                    st.cache_hits += 1;
                    if let Some(lvl) = expected_level {
                        st.level_hits[(lvl as usize).min(7)] =
                            st.level_hits[(lvl as usize).min(7)].saturating_add(1);
                        st.tree_height_observed =
                            st.tree_height_observed.max(lvl.saturating_add(1));
                    }
                }
                return RamDescentOutcome::Error(err);
            }
            None => {
                return RamDescentOutcome::MissedBranch {
                    missing_ref: cur_ref,
                    expected_level,
                };
            }
        }
    }
}

/// Non-blocking cache admission queue used inside `read_pages_streaming` callbacks so a
/// contended `S3FifoPageCache` shard write lock NEVER blocks an active singleflight leader.
///
/// On the uncontended fast path (`try_write` succeeds), `pending` never allocates; any contended
/// pages are flushed via blocking `insert_arc` immediately after `read_pages_streaming` returns.
pub(crate) struct DeferredCacheAdmits {
    pending: Vec<(CacheKey, Arc<AlignedPage>, u8, bool)>,
    needs_upper_refresh: bool,
}

impl DeferredCacheAdmits {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            pending: Vec::new(),
            needs_upper_refresh: false,
        }
    }

    #[inline]
    pub(crate) fn admit(
        &mut self,
        cache: &S3FifoPageCache,
        key: CacheKey,
        page: Arc<AlignedPage>,
        level: u8,
        pinned_leaf: bool,
    ) {
        match cache.try_insert_arc_nonblocking(key, page, level, pinned_leaf) {
            Ok(needs_refresh) => {
                if needs_refresh {
                    self.needs_upper_refresh = true;
                }
            }
            Err(page) => self.pending.push((key, page, level, pinned_leaf)),
        }
    }

    #[inline]
    pub(crate) fn flush(self, cache: &S3FifoPageCache) {
        for (key, page, level, pinned_leaf) in self.pending {
            if pinned_leaf {
                cache.insert_arc_pinned_leaf(key, page);
            } else {
                cache.insert_arc(key, page, level);
            }
        }
        if self.needs_upper_refresh {
            cache.refresh_upper_pin_if_needed();
        }
    }
}

/// Milestone 58-C2: Verify and admit a speculative authoritative missing upper/branch page
/// fetched in the same coalesced ascending `io_uring` wave as `.lidx` cold `L0` leaves,
/// returning `Some(tree_level)` on admission so callers can attribute branch-level stats accurately.
#[inline]
pub(crate) fn admit_speculative_branch_page_with_level(
    expected_ref: PageRef,
    max_next_id: PageId,
    instance_id: u64,
    page: Arc<AlignedPage>,
    cache: &S3FifoPageCache,
) -> Option<u8> {
    admit_speculative_branch_page_with_level_nonblocking(
        expected_ref,
        max_next_id,
        instance_id,
        page,
        cache,
        None,
    )
}

fn admit_speculative_branch_page_with_level_nonblocking(
    expected_ref: PageRef,
    max_next_id: PageId,
    instance_id: u64,
    page: Arc<AlignedPage>,
    cache: &S3FifoPageCache,
    deferred: Option<&mut DeferredCacheAdmits>,
) -> Option<u8> {
    if cache.capacity_frames() == 0 {
        return None;
    }
    let ckey = cache_key(instance_id, expected_ref);
    let lvl = if page_kind_fast(&page) == Some(PageKind::FanOut) {
        FanOutPageView::decode(&page, Some(expected_ref), Some(max_next_id))
            .ok()?
            .header
            .tree_level
    } else {
        KvPageView::decode(&page, Some(expected_ref), None, Some(max_next_id))
            .ok()?
            .header
            .tree_level
    };
    if let Some(def) = deferred {
        def.admit(cache, ckey, page, lvl, false);
    } else {
        cache.insert_arc(ckey, page, lvl);
    }
    Some(lvl)
}

/// Milestone 58-C2: Verify and admit a speculative authoritative missing upper/branch page
/// fetched in the same coalesced ascending `io_uring` wave as `.lidx` cold `L0` leaves.
/// Any decode/I/O error is silently ignored here because the caller still descends authoritatively
/// for the fallback keys (which will propagate any real error on the true path!).
#[inline]
pub(crate) fn admit_speculative_branch_page(
    expected_ref: PageRef,
    max_next_id: PageId,
    instance_id: u64,
    page: Arc<AlignedPage>,
    cache: &S3FifoPageCache,
) -> bool {
    admit_speculative_branch_page_with_level(expected_ref, max_next_id, instance_id, page, cache)
        .is_some()
}

/// Unified M58-W1 L1-cache-hit-first hybrid `.lidx` core shared by `point_get_with_jump_and_lidx`
/// and `visit_leaf_for_key_with_jump_pinned_and_lidx`, monomorphized over `PIN_LEAVES` and both
/// `probe_lidx` / `apply_view` callbacks for zero runtime branching overhead.
fn visit_key_with_lidx_core<const PIN_LEAVES: bool, R, Cb, P, V>(
    ctx: &TreeReadCtx<'_>,
    pld: &PublishedLeafDir,
    key: &DbKey,
    cb: Cb,
    mut probe_lidx: P,
    apply_view: V,
) -> Result<R, TreeError>
where
    P: FnMut(&KvPageView<'_>, PageRef, u64, &mut Option<Cb>) -> LidxLeafProbe<R>,
    V: FnOnce(Option<&KvPageView<'_>>, Cb) -> R,
{
    let mut cb = Some(cb);
    let cache_enabled = ctx.cache_enabled();

    // Fast path (M58-W1): when cache is enabled, probe RAM-resident upper levels (`L2` -> `L1`)
    // FIRST so warm caches incur zero `.lidx` / `RetiredLeafSet` overhead.
    let resume = if cache_enabled {
        let upper_guard = ctx.cache.load_upper_pin_snapshot();
        match descend_ram_until_leaf_or_miss(
            ctx.physical_root,
            key,
            ctx.instance_id,
            ctx.cache,
            ctx.jump_table,
            upper_guard.as_deref(),
        ) {
            RamDescentOutcome::Leaf(None) => {
                let f = cb.take().expect("point/leaf callback unused");
                return Ok(apply_view(None, f));
            }
            RamDescentOutcome::Leaf(Some(lref)) => {
                let f = cb.take().expect("point/leaf callback unused");
                return visit_leaf_for_key_from::<PIN_LEAVES, _, _>(ctx, lref, Some(0), key, |v| {
                    apply_view(v, f)
                });
            }
            RamDescentOutcome::Error(err) => return Err(err),
            RamDescentOutcome::MissedBranch {
                missing_ref,
                expected_level,
            } => Some((missing_ref, expected_level)),
        }
    } else {
        None
    };

    // Lazy `.lidx` on `L1`/upper miss (or cold `cache_bytes == 0`): 1-hop straight to `L0`!
    if let Some(expected_ref) = pld.lookup_live_key(key).filter(|r| r.id < ctx.max_next_id) {
        let ckey = ctx.ckey(expected_ref);
        let snapshot_gen = pld.bound_disk_gen();
        if !PIN_LEAVES && !ctx.store.uses_direct_io() {
            let cgen = ctx.cache.cache_gen();
            let tls_probe = if cache_enabled {
                TLS_LEAF_CACHE.with(|cell| {
                    let Ok(tls) = cell.try_borrow() else {
                        return None;
                    };
                    let idx = tls.find(ctx.instance_id, cgen, expected_ref)?;
                    Some(
                        match KvPageView::from_verified_cached_checked(
                            &tls.slots[idx].page,
                            expected_ref,
                        ) {
                            Ok(view) => probe_lidx(&view, expected_ref, snapshot_gen, &mut cb),
                            Err(_) => LidxLeafProbe::Fallback,
                        },
                    )
                })
            } else {
                None
            };
            if let Some(probe) = tls_probe {
                ctx.cache.record_hit();
                match probe {
                    LidxLeafProbe::Resolved(val) => {
                        pld.dir.record_hit();
                        return Ok(val);
                    }
                    LidxLeafProbe::Fallback => {
                        pld.dir.record_fallback();
                    }
                }
            } else {
                let cached = ctx.cache.get_with(ckey, |page| {
                    match KvPageView::from_verified_cached_checked(page, expected_ref) {
                        Ok(view) => probe_lidx(&view, expected_ref, snapshot_gen, &mut cb),
                        Err(_) => LidxLeafProbe::Fallback,
                    }
                });
                match cached {
                    Some(LidxLeafProbe::Resolved(val)) => {
                        pld.dir.record_hit();
                        return Ok(val);
                    }
                    Some(LidxLeafProbe::Fallback) => {
                        pld.dir.record_fallback();
                    }
                    None => {
                        pld.dir.record_disk_read();
                        let cold_probe = TLS_LEAF_CACHE.with(|cell| {
                            let Ok(mut tls) = cell.try_borrow_mut() else {
                                return None;
                            };
                            let idx = tls.alloc_victim();
                            let slot = &mut tls.slots[idx];
                            if ctx
                                .store
                                .read_page_into(expected_ref.id, &mut slot.page)
                                .is_ok()
                                && let Ok(view) = KvPageView::decode(
                                    &slot.page,
                                    Some(expected_ref),
                                    None,
                                    Some(ctx.max_next_id),
                                )
                                && view.is_leaf()
                            {
                                let probe =
                                    probe_lidx(&view, expected_ref, snapshot_gen, &mut cb);
                                if cache_enabled {
                                    slot.instance_id = ctx.instance_id;
                                    slot.cache_gen = cgen;
                                    slot.page_id = expected_ref.id;
                                    slot.birth_generation = expected_ref.birth_generation;
                                    ctx.cache.insert(ckey, &slot.page, 0);
                                }
                                return Some(probe);
                            }
                            Some(LidxLeafProbe::Fallback)
                        });
                        match cold_probe {
                            Some(LidxLeafProbe::Resolved(val)) => {
                                pld.dir.record_hit();
                                return Ok(val);
                            }
                            Some(LidxLeafProbe::Fallback) => {
                                pld.dir.record_fallback();
                            }
                            None => {
                                // Re-entrant TLS borrow fallback: standard heap path.
                                if let Ok(mut batch) = ctx.store.read_pages(&[expected_ref.id])
                                    && let Some(Ok(page)) = batch.outcomes.pop()
                                    && let Ok(view) = KvPageView::decode(
                                        &page,
                                        Some(expected_ref),
                                        None,
                                        Some(ctx.max_next_id),
                                    )
                                {
                                    let probe =
                                        probe_lidx(&view, expected_ref, snapshot_gen, &mut cb);
                                    if view.is_leaf() {
                                        admit_leaf::<PIN_LEAVES>(ctx.cache, ckey, page);
                                    }
                                    if let LidxLeafProbe::Resolved(val) = probe {
                                        pld.dir.record_hit();
                                        return Ok(val);
                                    }
                                }
                                pld.dir.record_fallback();
                            }
                        }
                    }
                }
            }
        } else {
            let cached = ctx.cache.get_with(ckey, |page| {
                match KvPageView::from_verified_cached_checked(page, expected_ref) {
                    Ok(view) => probe_lidx(&view, expected_ref, snapshot_gen, &mut cb),
                    Err(_) => LidxLeafProbe::Fallback,
                }
            });
            match cached {
                Some(LidxLeafProbe::Resolved(val)) => {
                    pld.dir.record_hit();
                    return Ok(val);
                }
                Some(LidxLeafProbe::Fallback) => {
                    pld.dir.record_fallback();
                }
                None => {
                    pld.dir.record_disk_read();
                    if let Ok(mut batch) = ctx.store.read_pages(&[expected_ref.id])
                        && let Some(Ok(page)) = batch.outcomes.pop()
                        && let Ok(view) = KvPageView::decode(
                            &page,
                            Some(expected_ref),
                            None,
                            Some(ctx.max_next_id),
                        )
                    {
                        let probe = probe_lidx(&view, expected_ref, snapshot_gen, &mut cb);
                        let is_leaf = view.is_leaf();
                        if is_leaf {
                            admit_leaf::<PIN_LEAVES>(ctx.cache, ckey, page);
                        }
                        if let LidxLeafProbe::Resolved(val) = probe {
                            pld.dir.record_hit();
                            return Ok(val);
                        }
                    }
                    pld.dir.record_fallback();
                }
            }
        }
    } else {
        pld.dir.record_fallback();
    }

    let (resume_ref, resume_lvl) = resume.unwrap_or_else(|| ctx.start_for_key(key));
    let f = cb.expect("visit_key_with_lidx_core callback unused");
    visit_leaf_for_key_from::<PIN_LEAVES, _, _>(ctx, resume_ref, resume_lvl, key, |v| {
        apply_view(v, f)
    })
}

/// Milestone 57 / 58-W1: L1-cache-hit-first hybrid `.lidx` single-key point lookup ("Lazy `.lidx`
/// on `L1` Miss").
///
/// - When `L1` is RAM-resident (`S3FifoPageCache`), descends lock-free `PrefixJumpTable` ->
///   `UpperTreePinSnapshot` -> `L1` FIRST with **ZERO `.lidx` / `RetiredLeafSet` touch**!
/// - **ONLY** when an `L1`/upper branch misses `S3FifoPageCache` (or `cache_bytes == 0`), consults
///   `.lidx` (base + `DeltaLeafOverlay`) to jump straight to `L0` with zero `L1` NVMe read,
///   falling back cleanly from the exact `missing_ref` on retired/boundary keys!
///
/// # Locking contract
/// On a cache hit, `on_leaf` runs while holding the `S3FifoPageCache` shard read lock; callers
/// MUST NOT perform nested `S3FifoPageCache` lookups, admissions, or clears inside `on_leaf`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn point_get_with_jump_and_lidx<R, F>(
    physical_root: PageRef,
    max_next_id: PageId,
    key: &DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
    on_leaf: F,
) -> Result<R, TreeError>
where
    F: FnOnce(Option<&[u8]>) -> R,
{
    let Some(pld) = lidx.filter(|p| p.bound_physical_root() == physical_root) else {
        return point_get_with_jump(
            physical_root,
            max_next_id,
            key,
            store,
            cache,
            jump_table,
            on_leaf,
        );
    };
    let ctx = &TreeReadCtx::new(
        physical_root,
        max_next_id,
        store,
        cache,
        jump_table,
        Some(pld),
    );
    visit_key_with_lidx_core::<false, _, _, _, _>(
        ctx,
        pld,
        key,
        on_leaf,
        |view, expected_ref, snapshot_gen, cb| {
            probe_lidx_leaf_view(view, expected_ref, snapshot_gen, key, cb)
        },
        |view_opt, f| match view_opt {
            Some(view) => view.get_with(key, f),
            None => f(None),
        },
    )
}

/// Milestone 31: Same as [`point_get_with_jump`], with optional `pin_leaf` so Format v6
/// `merkle_root` leaves are admitted into `S3FifoPageCache`'s scan-immune `pinned_leaves` tier.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn point_get_with_jump_pinned<R, F>(
    physical_root: PageRef,
    max_next_id: PageId,
    key: &DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    pin_leaf: bool,
    on_leaf: F,
) -> Result<R, TreeError>
where
    F: FnOnce(Option<&[u8]>) -> R,
{
    visit_leaf_for_key_with_jump_pinned(
        physical_root,
        max_next_id,
        key,
        store,
        cache,
        jump_table,
        pin_leaf,
        |view_opt| match view_opt {
            Some(view) => view.get_with(key, on_leaf),
            None => on_leaf(None),
        },
    )
}

/// Milestone 57b / 58-W1: L1-cache-hit-first hybrid `.lidx` leaf visitor (used by Format v6
/// co-located anchor bundle loaders on `physical_root`): probes RAM `PrefixJumpTable` ->
/// `UpperTreePinSnapshot` -> `L1` FIRST, consulting `.lidx` ONLY on `L1`/upper miss (or
/// `cache_bytes == 0`), and resuming from the exact `missing_ref` on fallback!
///
/// # Locking contract
/// On a cache hit, `on_leaf` runs while holding the `S3FifoPageCache` shard read lock; callers
/// MUST NOT perform nested `S3FifoPageCache` lookups, admissions, or clears inside `on_leaf`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn visit_leaf_for_key_with_jump_pinned_and_lidx<R, F>(
    physical_root: PageRef,
    max_next_id: PageId,
    key: &DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
    pin_leaf: bool,
    on_leaf: F,
) -> Result<R, TreeError>
where
    F: FnOnce(Option<&KvPageView<'_>>) -> R,
{
    let Some(pld) = lidx.filter(|p| p.bound_physical_root() == physical_root) else {
        return visit_leaf_for_key_with_jump_pinned(
            physical_root,
            max_next_id,
            key,
            store,
            cache,
            jump_table,
            pin_leaf,
            on_leaf,
        );
    };
    let ctx = &TreeReadCtx::new(
        physical_root,
        max_next_id,
        store,
        cache,
        jump_table,
        Some(pld),
    );
    if pin_leaf {
        visit_key_with_lidx_core::<true, _, _, _, _>(
            ctx,
            pld,
            key,
            on_leaf,
            |view, expected_ref, snapshot_gen, cb| {
                probe_lidx_whole_leaf_view(view, expected_ref, snapshot_gen, key, cb)
            },
            |view_opt, f| f(view_opt),
        )
    } else {
        visit_key_with_lidx_core::<false, _, _, _, _>(
            ctx,
            pld,
            key,
            on_leaf,
            |view, expected_ref, snapshot_gen, cb| {
                probe_lidx_whole_leaf_view(view, expected_ref, snapshot_gen, key, cb)
            },
            |view_opt, f| f(view_opt),
        )
    }
}

/// Milestone 34: Descend ONCE to the verified leaf page containing `key` (using lock-free
/// `UpperTreePinSnapshot` for `level >= 2`) and invoke `on_leaf(Some(&KvPageView))` while holding
/// the cache shard read lock (or `on_leaf(None)` when `FanOutPage` has a null bucket).
///
/// # Locking contract
/// On a cache hit, `on_leaf` runs while holding the shard's read lock; callers MUST NOT perform
/// nested `S3FifoPageCache` lookups or admissions inside `on_leaf` (which would deadlock on a
/// same-shard write lock).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn visit_leaf_for_key_with_jump_pinned<R, F>(
    physical_root: PageRef,
    max_next_id: PageId,
    key: &DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    pin_leaf: bool,
    on_leaf: F,
) -> Result<R, TreeError>
where
    F: FnOnce(Option<&KvPageView<'_>>) -> R,
{
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, None);
    let (start_ref, start_level) = ctx.start_for_key(key);
    if pin_leaf {
        visit_leaf_for_key_from::<true, _, _>(ctx, start_ref, start_level, key, on_leaf)
    } else {
        visit_leaf_for_key_from::<false, _, _>(ctx, start_ref, start_level, key, on_leaf)
    }
}

fn visit_leaf_for_key_from<const PIN_LEAVES: bool, R, F>(
    ctx: &TreeReadCtx<'_>,
    start_ref: PageRef,
    start_level: Option<u8>,
    key: &DbKey,
    on_leaf: F,
) -> Result<R, TreeError>
where
    F: FnOnce(Option<&KvPageView<'_>>) -> R,
{
    let TreeReadCtx {
        max_next_id,
        instance_id,
        store,
        cache,
        ..
    } = *ctx;
    let mut cur_ref = start_ref;
    let mut expected_level = start_level;
    let mut on_leaf = Some(on_leaf);
    let upper_guard = if start_level != Some(0) {
        Some(cache.load_upper_pin_snapshot())
    } else {
        None
    };
    let upper_snap = upper_guard.as_ref().and_then(|g| g.as_deref());

    loop {
        let mut skip_cache_probe = false;
        if !PIN_LEAVES && expected_level == Some(0) && !store.uses_direct_io() {
            match read_buffered_leaf_via_tls(ctx, cur_ref, |view| {
                let f = on_leaf.take().expect("key leaf callback invoked once");
                f(Some(view))
            }) {
                TlsLeafReadOutcome::Done(res) => return res,
                TlsLeafReadOutcome::FallbackAfterCacheMiss => {
                    skip_cache_probe = true;
                }
            }
        }

        let ckey = cache_key(instance_id, cur_ref);

        if !skip_cache_probe {
            // Milestone 24: Lock-free `UpperTreePinSnapshot` fast-path for `level >= 2` (`0`
            // `RwLock`s, `0` `freq` atomics, `0` shard contention!).
            let cached =
                probe_upper_or_cache(cache, upper_snap, ckey, expected_level, |page, pb| {
                    step_key_cached(page, pb, cur_ref, expected_level, key, &mut on_leaf)
                });

            match cached {
                Some(Ok(KeyStep::Branch(next_ref, next_lvl))) => {
                    cur_ref = next_ref;
                    expected_level = Some(next_lvl);
                    continue;
                }
                Some(Ok(KeyStep::Leaf(val))) => return Ok(val),
                Some(Err(err)) => return Err(err),
                None => {}
            }
        }

        // Cold cache miss: fetch single 4 KiB page, verify CRC32C/bounds, insert into cache.
        let batch = store.read_pages(&[cur_ref.id]).map_err(TreeError::Io)?;
        let page = take_single_outcome(batch, cur_ref.id)?;
        match step_key_cold(&page, cur_ref, expected_level, max_next_id, key, &mut on_leaf)? {
            ColdKeyStep::Branch {
                next_ref,
                next_lvl,
                page_lvl,
            } => {
                cache.insert_arc(ckey, page, page_lvl);
                cur_ref = next_ref;
                expected_level = Some(next_lvl);
            }
            ColdKeyStep::EmptyFanOut { page_lvl } => {
                cache.insert_arc(ckey, page, page_lvl);
                let f = on_leaf.take().expect("key leaf callback invoked once");
                return Ok(f(None));
            }
            ColdKeyStep::DataLeaf { out } => {
                admit_leaf::<PIN_LEAVES>(cache, ckey, page);
                return Ok(out);
            }
        }
    }
}

#[inline(always)]
fn point_get_from<R, F: FnOnce(Option<&[u8]>) -> R>(
    ctx: &TreeReadCtx<'_>,
    start_ref: PageRef,
    start_level: Option<u8>,
    key: &DbKey,
    on_leaf: F,
) -> Result<R, TreeError> {
    visit_leaf_for_key_from::<false, _, _>(ctx, start_ref, start_level, key, |view_opt| {
        match view_opt {
            Some(view) => view.get_with(key, on_leaf),
            None => on_leaf(None),
        }
    })
}

type PageOutcome = Result<Arc<AlignedPage>, IoError>;

/// Issue ONE ascending 1-page (when `id0 == id1`) or 2-page `store.read_pages` call and return
/// outcomes mapped back to `(outcome_for_id0, outcome_for_id1)`.
#[inline]
fn read_pair_ascending(
    store: &dyn PageStore,
    id0: PageId,
    id1: PageId,
) -> Result<(PageOutcome, PageOutcome), IoError> {
    if id0 == id1 {
        let mut batch = store.read_pages(&[id0])?;
        let p = batch.outcomes.pop().unwrap();
        return Ok(match p {
            Ok(pg) => (Ok(Arc::clone(&pg)), Ok(pg)),
            Err(e) => (Err(e.clone_kind()), Err(e)),
        });
    }
    let swapped = id1 < id0;
    let ids = if swapped { [id1, id0] } else { [id0, id1] };
    let mut batch = store.read_pages(&ids)?;
    let second = batch.outcomes.pop().unwrap();
    let first = batch.outcomes.pop().unwrap();
    Ok(if swapped {
        (second, first)
    } else {
        (first, second)
    })
}

/// Probe a cached authoritative `L0` leaf page for a single key.
#[inline]
fn probe_cached_auth_leaf<R, F: FnOnce(Option<&[u8]>) -> R>(
    ctx: &TreeReadCtx<'_>,
    page_ref: PageRef,
    key: &DbKey,
    on_leaf: &mut Option<F>,
) -> Option<Result<R, TreeError>> {
    ctx.cache.get_with(ctx.ckey(page_ref), |page| {
        let view =
            KvPageView::from_verified_cached_checked(page, page_ref).map_err(TreeError::Page)?;
        if !view.is_leaf() {
            return Err(TreeError::Page(PageError::UnexpectedKind {
                expected: PageKind::Data,
                actual: view.header.kind,
            }));
        }
        let f = on_leaf.take().expect("leaf callback unused");
        Ok(view.get_with(key, f))
    })
}

/// Decode, probe, and cache-admit a cold authoritative `L0` leaf page; returns `None` on I/O or
/// decode failure so the caller falls through to authoritative error propagation.
#[inline]
fn decode_admit_auth_leaf<R, F: FnOnce(Option<&[u8]>) -> R>(
    ctx: &TreeReadCtx<'_>,
    page_ref: PageRef,
    outcome: Result<Arc<AlignedPage>, IoError>,
    key: &DbKey,
    on_leaf: &mut Option<F>,
) -> Option<Result<R, TreeError>> {
    let Ok(page) = outcome else {
        return None;
    };
    let Ok(view) = KvPageView::decode(&page, Some(page_ref), None, Some(ctx.max_next_id)) else {
        return None;
    };
    if !view.is_leaf() {
        return None;
    }
    let f = on_leaf.take().expect("leaf callback unused");
    let val = view.get_with(key, f);
    ctx.cache.insert_arc(ctx.ckey(page_ref), page, 0);
    Some(Ok(val))
}

/// Decode, verify under the CoW Live-Leaf Interior Theorem, and optionally cache-admit a cold
/// `.lidx` candidate leaf page for a single key.
#[inline]
fn decode_probe_lidx_leaf<R, F: FnOnce(Option<&[u8]>) -> R>(
    ctx: &TreeReadCtx<'_>,
    pld: &PublishedLeafDir,
    expected_ref: PageRef,
    outcome: Result<Arc<AlignedPage>, IoError>,
    key: &DbKey,
    admit_cache: bool,
    on_leaf: &mut Option<F>,
) -> Option<Result<R, TreeError>> {
    let Ok(page) = outcome else {
        return None;
    };
    let Ok(view) = KvPageView::decode(&page, Some(expected_ref), None, Some(ctx.max_next_id))
    else {
        return None;
    };
    let probe = probe_lidx_leaf_view(&view, expected_ref, pld.bound_disk_gen(), key, on_leaf);
    if admit_cache && view.is_leaf() {
        ctx.cache.insert_arc(ctx.ckey(expected_ref), page, 0);
    }
    if let LidxLeafProbe::Resolved(v) = probe {
        pld.dir.record_hit();
        Some(Ok(v))
    } else {
        None
    }
}

enum AsymPairOutcome<RLive, RPeer, FLive, FPeer> {
    Resolved(Result<RLive, TreeError>, Result<RPeer, TreeError>),
    FallbackBoth(FLive, FPeer),
}

/// Milestone 58-C4 & P2-7: Symmetric asymmetric-retired pair resolver when ONE key (`key_live`)
/// has a live `.lidx` leaf `r_live` and its peer (`key_peer`) is retired/absent in `.lidx`.
/// Coalesces `[r_live, peer_missing_page]` into ONE ascending `store.read_pages` call while
/// preserving exact key0-then-key1 callback, cache-admission, and fallback order via `LIVE_FIRST`
/// and returning `FallbackBoth` so the outer caller instantiates `point_get_pair_with_jump_ctx`
/// ONLY ONCE in its canonical `(R0, R1, F0, F1)` type order!
#[allow(clippy::too_many_arguments)]
fn resolve_asymmetric_lidx_pair<const LIVE_FIRST: bool, RLive, RPeer, FLive, FPeer>(
    ctx: &TreeReadCtx<'_>,
    pld: &PublishedLeafDir,
    upper_snap: Option<&UpperTreePinSnapshot>,
    r_live: PageRef,
    key_live: &DbKey,
    mut on_live: Option<FLive>,
    key_peer: &DbKey,
    mut on_peer: Option<FPeer>,
) -> AsymPairOutcome<RLive, RPeer, FLive, FPeer>
where
    FLive: FnOnce(Option<&[u8]>) -> RLive,
    FPeer: FnOnce(Option<&[u8]>) -> RPeer,
{
    let snapshot_gen = pld.bound_disk_gen();
    let cache_enabled = ctx.cache_enabled();

    // Preserve 0-I/O cache hit on the live key when the peer leaf is retired.
    if let Some(LidxLeafProbe::Resolved(v_live)) =
        ctx.cache.get_with(
            ctx.ckey(r_live),
            |page| match KvPageView::from_verified_cached_checked(page, r_live) {
                Ok(view) => {
                    probe_lidx_leaf_view(&view, r_live, snapshot_gen, key_live, &mut on_live)
                }
                Err(_) => LidxLeafProbe::Fallback,
            },
        )
    {
        pld.dir.record_hit();
        pld.dir.record_fallback();
        let (peer_ref, peer_lvl) = ctx.start_for_key(key_peer);
        return AsymPairOutcome::Resolved(
            Ok(v_live),
            point_get_from(
                ctx,
                peer_ref,
                peer_lvl,
                key_peer,
                on_peer.expect("peer callback unused"),
            ),
        );
    }

    if cache_enabled {
        match descend_ram_until_leaf_or_miss(
            ctx.physical_root,
            key_peer,
            ctx.instance_id,
            ctx.cache,
            ctx.jump_table,
            upper_snap,
        ) {
            RamDescentOutcome::Leaf(None) => {
                pld.dir.record_fallback();
                if LIVE_FIRST {
                    let res_live = point_get_with_jump_and_lidx(
                        ctx.physical_root,
                        ctx.max_next_id,
                        key_live,
                        ctx.store,
                        ctx.cache,
                        ctx.jump_table,
                        ctx.lidx,
                        on_live.expect("live callback unused"),
                    );
                    let f_peer = on_peer.take().expect("peer callback unused");
                    return AsymPairOutcome::Resolved(res_live, Ok(f_peer(None)));
                } else {
                    let f_peer = on_peer.take().expect("peer callback unused");
                    let res_peer = Ok(f_peer(None));
                    let res_live = point_get_with_jump_and_lidx(
                        ctx.physical_root,
                        ctx.max_next_id,
                        key_live,
                        ctx.store,
                        ctx.cache,
                        ctx.jump_table,
                        ctx.lidx,
                        on_live.expect("live callback unused"),
                    );
                    return AsymPairOutcome::Resolved(res_live, res_peer);
                }
            }
            RamDescentOutcome::Leaf(Some(p_peer)) => {
                if let Some(res_peer) = probe_cached_auth_leaf(ctx, p_peer, key_peer, &mut on_peer)
                {
                    pld.dir.record_fallback();
                    let res_live = point_get_with_jump_and_lidx(
                        ctx.physical_root,
                        ctx.max_next_id,
                        key_live,
                        ctx.store,
                        ctx.cache,
                        ctx.jump_table,
                        ctx.lidx,
                        on_live.expect("live callback unused"),
                    );
                    return AsymPairOutcome::Resolved(res_live, res_peer);
                }
                // Both `r_live` (live `.lidx` leaf) and `p_peer` (authoritative `L0` leaf) are cold!
                let mut out_live: Option<Result<RLive, TreeError>> = None;
                let mut out_peer: Option<Result<RPeer, TreeError>> = None;
                let mut deferred_o_live: Option<PageOutcome> = None;
                pld.dir.record_disk_read();
                if let Ok((o_live, o_peer)) = read_pair_ascending(ctx.store, r_live.id, p_peer.id) {
                    if LIVE_FIRST {
                        out_live = decode_probe_lidx_leaf(
                            ctx,
                            pld,
                            r_live,
                            o_live,
                            key_live,
                            true,
                            &mut on_live,
                        );
                        out_peer =
                            decode_admit_auth_leaf(ctx, p_peer, o_peer, key_peer, &mut on_peer);
                    } else {
                        out_peer =
                            decode_admit_auth_leaf(ctx, p_peer, o_peer, key_peer, &mut on_peer);
                        deferred_o_live = Some(o_live);
                    }
                }
                if LIVE_FIRST {
                    if out_live.is_none() {
                        pld.dir.record_fallback();
                    }
                    pld.dir.record_fallback();
                    let final_live = match out_live {
                        Some(r) => r,
                        None => {
                            let (sr, sl) = ctx.start_for_key(key_live);
                            point_get_from(
                                ctx,
                                sr,
                                sl,
                                key_live,
                                on_live.expect("live callback unused"),
                            )
                        }
                    };
                    let final_peer = match out_peer {
                        Some(r) => r,
                        None => point_get_from(
                            ctx,
                            p_peer,
                            Some(0),
                            key_peer,
                            on_peer.expect("peer callback unused"),
                        ),
                    };
                    return AsymPairOutcome::Resolved(final_live, final_peer);
                } else {
                    let final_peer = match out_peer {
                        Some(r) => r,
                        None => point_get_from(
                            ctx,
                            p_peer,
                            Some(0),
                            key_peer,
                            on_peer.expect("peer callback unused"),
                        ),
                    };
                    if let Some(o_live) = deferred_o_live {
                        out_live = decode_probe_lidx_leaf(
                            ctx,
                            pld,
                            r_live,
                            o_live,
                            key_live,
                            true,
                            &mut on_live,
                        );
                    }
                    if out_live.is_none() {
                        pld.dir.record_fallback();
                    }
                    pld.dir.record_fallback();
                    let final_live = match out_live {
                        Some(r) => r,
                        None => {
                            let (sr, sl) = ctx.start_for_key(key_live);
                            point_get_from(
                                ctx,
                                sr,
                                sl,
                                key_live,
                                on_live.expect("live callback unused"),
                            )
                        }
                    };
                    return AsymPairOutcome::Resolved(final_live, final_peer);
                }
            }
            RamDescentOutcome::MissedBranch {
                missing_ref: b_peer,
                expected_level: b_lvl,
            } if b_peer.id < ctx.max_next_id => {
                // Coalesce live `.lidx` leaf `r_live` + peer's first missing branch `b_peer` into
                // ONE ascending `store.read_pages` call!
                let mut out_live: Option<Result<RLive, TreeError>> = None;
                let mut deferred_o_live: Option<PageOutcome> = None;
                pld.dir.record_disk_read();
                if let Ok((o_live, o_peer)) = read_pair_ascending(ctx.store, r_live.id, b_peer.id) {
                    if LIVE_FIRST {
                        out_live = decode_probe_lidx_leaf(
                            ctx,
                            pld,
                            r_live,
                            o_live,
                            key_live,
                            true,
                            &mut on_live,
                        );
                        if let Ok(page_peer) = o_peer {
                            admit_speculative_branch_page(
                                b_peer,
                                ctx.max_next_id,
                                ctx.instance_id,
                                page_peer,
                                ctx.cache,
                            );
                        }
                    } else {
                        if let Ok(page_peer) = o_peer {
                            admit_speculative_branch_page(
                                b_peer,
                                ctx.max_next_id,
                                ctx.instance_id,
                                page_peer,
                                ctx.cache,
                            );
                        }
                        deferred_o_live = Some(o_live);
                    }
                }
                if LIVE_FIRST {
                    if out_live.is_none() {
                        pld.dir.record_fallback();
                    }
                    pld.dir.record_fallback();
                    let final_live = match out_live {
                        Some(r) => r,
                        None => {
                            let (sr, sl) = ctx.start_for_key(key_live);
                            point_get_from(
                                ctx,
                                sr,
                                sl,
                                key_live,
                                on_live.expect("live callback unused"),
                            )
                        }
                    };
                    let final_peer = point_get_from(
                        ctx,
                        b_peer,
                        b_lvl,
                        key_peer,
                        on_peer.expect("peer callback unused"),
                    );
                    return AsymPairOutcome::Resolved(final_live, final_peer);
                } else {
                    let final_peer = point_get_from(
                        ctx,
                        b_peer,
                        b_lvl,
                        key_peer,
                        on_peer.expect("peer callback unused"),
                    );
                    if let Some(o_live) = deferred_o_live {
                        out_live = decode_probe_lidx_leaf(
                            ctx,
                            pld,
                            r_live,
                            o_live,
                            key_live,
                            true,
                            &mut on_live,
                        );
                    }
                    if out_live.is_none() {
                        pld.dir.record_fallback();
                    }
                    pld.dir.record_fallback();
                    let final_live = match out_live {
                        Some(r) => r,
                        None => {
                            let (sr, sl) = ctx.start_for_key(key_live);
                            point_get_from(
                                ctx,
                                sr,
                                sl,
                                key_live,
                                on_live.expect("live callback unused"),
                            )
                        }
                    };
                    return AsymPairOutcome::Resolved(final_live, final_peer);
                }
            }
            RamDescentOutcome::Error(err) => {
                pld.dir.record_fallback();
                let res_live = point_get_with_jump_and_lidx(
                    ctx.physical_root,
                    ctx.max_next_id,
                    key_live,
                    ctx.store,
                    ctx.cache,
                    ctx.jump_table,
                    ctx.lidx,
                    on_live.expect("live callback unused"),
                );
                return AsymPairOutcome::Resolved(res_live, Err(err));
            }
            RamDescentOutcome::MissedBranch { .. } => {}
        }
    } else {
        // Milestone 58 P2-7 fix (`cache_bytes == 0`): preserve the live 1-hop `.lidx` candidate
        // `r_live` by coalescing it with `key_peer`'s root/jump page in ONE ascending read!
        let (peer_ref, peer_lvl) = ctx.start_for_key(key_peer);
        let mut out_live: Option<Result<RLive, TreeError>> = None;
        let mut out_peer: Option<Result<RPeer, TreeError>> = None;
        let mut next_peer: Option<(PageRef, Option<u8>)> = None;
        let mut deferred_o_live: Option<PageOutcome> = None;
        pld.dir.record_disk_read();
        if let Ok((o_live, o_peer)) = read_pair_ascending(ctx.store, r_live.id, peer_ref.id) {
            let mut apply_peer = |o_peer: PageOutcome| {
                if let Ok(page_peer) = o_peer {
                    let mut peer_cb = Some(|view_opt: Option<&KvPageView<'_>>| {
                        let f = on_peer.take().expect("peer callback unused");
                        match view_opt {
                            Some(v) => v.get_with(key_peer, f),
                            None => f(None),
                        }
                    });
                    if let Ok(step) = step_key_cold(
                        &page_peer,
                        peer_ref,
                        peer_lvl,
                        ctx.max_next_id,
                        key_peer,
                        &mut peer_cb,
                    ) {
                        match step {
                            ColdKeyStep::Branch {
                                next_ref, next_lvl, ..
                            } => next_peer = Some((next_ref, Some(next_lvl))),
                            ColdKeyStep::EmptyFanOut { .. } => {
                                let f = on_peer.take().expect("peer callback unused");
                                out_peer = Some(Ok(f(None)));
                            }
                            ColdKeyStep::DataLeaf { out } => out_peer = Some(Ok(out)),
                        }
                    }
                }
            };
            if LIVE_FIRST {
                out_live =
                    decode_probe_lidx_leaf(ctx, pld, r_live, o_live, key_live, false, &mut on_live);
                apply_peer(o_peer);
            } else {
                apply_peer(o_peer);
                deferred_o_live = Some(o_live);
            }
        }
        if LIVE_FIRST {
            if out_live.is_none() {
                pld.dir.record_fallback();
            }
            pld.dir.record_fallback();
            let final_live = match out_live {
                Some(r) => r,
                None => {
                    let (sr, sl) = ctx.start_for_key(key_live);
                    point_get_from(
                        ctx,
                        sr,
                        sl,
                        key_live,
                        on_live.expect("live callback unused"),
                    )
                }
            };
            let final_peer = match out_peer {
                Some(r) => r,
                None => {
                    let (sr, sl) = next_peer.unwrap_or((peer_ref, peer_lvl));
                    point_get_from(
                        ctx,
                        sr,
                        sl,
                        key_peer,
                        on_peer.expect("peer callback unused"),
                    )
                }
            };
            return AsymPairOutcome::Resolved(final_live, final_peer);
        } else {
            let final_peer = match out_peer {
                Some(r) => r,
                None => {
                    let (sr, sl) = next_peer.unwrap_or((peer_ref, peer_lvl));
                    point_get_from(
                        ctx,
                        sr,
                        sl,
                        key_peer,
                        on_peer.expect("peer callback unused"),
                    )
                }
            };
            if let Some(o_live) = deferred_o_live {
                out_live =
                    decode_probe_lidx_leaf(ctx, pld, r_live, o_live, key_live, false, &mut on_live);
            }
            if out_live.is_none() {
                pld.dir.record_fallback();
            }
            pld.dir.record_fallback();
            let final_live = match out_live {
                Some(r) => r,
                None => {
                    let (sr, sl) = ctx.start_for_key(key_live);
                    point_get_from(
                        ctx,
                        sr,
                        sl,
                        key_live,
                        on_live.expect("live callback unused"),
                    )
                }
            };
            return AsymPairOutcome::Resolved(final_live, final_peer);
        }
    }

    pld.dir.record_fallbacks(2);
    AsymPairOutcome::FallbackBoth(
        on_live.expect("live callback unused"),
        on_peer.expect("peer callback unused"),
    )
}

/// Milestone 57: 1-hop `.lidx`-accelerated 2-key coalesced lookup (used by cold `OwnerGen`
/// misses in `ReadSnapshot::storage` for `[FlatAccount(a), FlatStorage(a, s)]`): resolves BOTH
/// keys in ONE single 1-page (co-located) or 2-page ascending `io_uring` `read_pages` call with
/// zero `L2`/`L1` hops, falling back cleanly per unresolved key!
///
/// # Locking contract
/// On a cache hit, `on_key0` / `on_key1` run while holding the `S3FifoPageCache` shard read lock;
/// callers MUST NOT perform nested `S3FifoPageCache` lookups, admissions, or clears inside them.
#[allow(clippy::too_many_arguments)]
pub fn point_get_pair_with_jump_and_lidx<R0, R1, F0, F1>(
    physical_root: PageRef,
    max_next_id: PageId,
    key0: &DbKey,
    key1: &DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
    on_key0: F0,
    on_key1: F1,
) -> (Result<R0, TreeError>, Result<R1, TreeError>)
where
    F0: FnOnce(Option<&[u8]>) -> R0,
    F1: FnOnce(Option<&[u8]>) -> R1,
{
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, lidx);
    let Some(pld) = ctx.bound_lidx() else {
        return point_get_pair_with_jump_ctx(ctx, key0, key1, on_key0, on_key1);
    };

    let snapshot_gen = pld.bound_disk_gen();
    let mut on0 = Some(on_key0);
    let mut on1 = Some(on_key1);
    let cache_enabled = ctx.cache_enabled();
    let upper_guard = if cache_enabled {
        Some(ctx.cache.load_upper_pin_snapshot())
    } else {
        None
    };
    let upper_snap = upper_guard.as_ref().and_then(|g| g.as_deref());

    // Milestone 58-W1 / P2-7: When `S3FifoPageCache` is enabled, attempt pure-RAM L1 descent for
    // both keys BEFORE touching `.lidx` so warm caches incur zero `.lidx` / `RetiredLeafSet` work!
    if cache_enabled {
        let d0 = descend_ram_until_leaf_or_miss(
            ctx.physical_root,
            key0,
            ctx.instance_id,
            ctx.cache,
            ctx.jump_table,
            upper_snap,
        );
        let d1 = descend_ram_until_leaf_or_miss(
            ctx.physical_root,
            key1,
            ctx.instance_id,
            ctx.cache,
            ctx.jump_table,
            upper_snap,
        );
        match (d0, d1) {
            (RamDescentOutcome::Error(e0), RamDescentOutcome::Error(e1)) => {
                return (Err(e0), Err(e1));
            }
            (RamDescentOutcome::Error(e0), _) => {
                let res1 = point_get_with_jump_and_lidx(
                    ctx.physical_root,
                    ctx.max_next_id,
                    key1,
                    ctx.store,
                    ctx.cache,
                    ctx.jump_table,
                    ctx.lidx,
                    on1.expect("key1 callback unused"),
                );
                return (Err(e0), res1);
            }
            (_, RamDescentOutcome::Error(e1)) => {
                let res0 = point_get_with_jump_and_lidx(
                    ctx.physical_root,
                    ctx.max_next_id,
                    key0,
                    ctx.store,
                    ctx.cache,
                    ctx.jump_table,
                    ctx.lidx,
                    on0.expect("key0 callback unused"),
                );
                return (res0, Err(e1));
            }
            (RamDescentOutcome::Leaf(l0_opt), RamDescentOutcome::Leaf(l1_opt)) => {
                let (l0_opt, l1_opt) = (&l0_opt, &l1_opt);
                let mut out0: Option<Result<R0, TreeError>> = None;
                let mut out1: Option<Result<R1, TreeError>> = None;
                let mut need0 = false;
                let mut need1 = false;

                if let Some(p0) = *l0_opt {
                    if *l1_opt == Some(p0) {
                        if let Some((r0, r1)) = ctx.cache.get_with(ctx.ckey(p0), |page| {
                            let view = match KvPageView::from_verified_cached_checked(page, p0) {
                                Ok(v) if v.is_leaf() => v,
                                Ok(v) => {
                                    let actual = v.header.kind;
                                    return (
                                        Err(TreeError::Page(PageError::UnexpectedKind {
                                            expected: PageKind::Data,
                                            actual,
                                        })),
                                        Err(TreeError::Page(PageError::UnexpectedKind {
                                            expected: PageKind::Data,
                                            actual,
                                        })),
                                    );
                                }
                                Err(e) => {
                                    return (
                                        Err(TreeError::Page(e.clone())),
                                        Err(TreeError::Page(e)),
                                    );
                                }
                            };
                            let f0 = on0.take().expect("key0 callback unused");
                            let f1 = on1.take().expect("key1 callback unused");
                            (Ok(view.get_with(key0, f0)), Ok(view.get_with(key1, f1)))
                        }) {
                            return (r0, r1);
                        }
                        need0 = true;
                        need1 = true;
                    } else if let Some(r0) = probe_cached_auth_leaf(ctx, p0, key0, &mut on0) {
                        out0 = Some(r0);
                    } else {
                        need0 = true;
                    }
                } else {
                    let f0 = on0.take().expect("key0 callback unused");
                    out0 = Some(Ok(f0(None)));
                }

                if out1.is_none() && !need1 {
                    if let Some(p1) = *l1_opt {
                        if let Some(r1) = probe_cached_auth_leaf(ctx, p1, key1, &mut on1) {
                            out1 = Some(r1);
                        } else {
                            need1 = true;
                        }
                    } else {
                        let f1 = on1.take().expect("key1 callback unused");
                        out1 = Some(Ok(f1(None)));
                    }
                }

                if !need0 && !need1 {
                    return (out0.unwrap(), out1.unwrap());
                }
                // One or both authoritative `L0` leaves are cold: coalesce into 1 ascending read!
                if need0 && need1 {
                    let p0 = l0_opt.unwrap();
                    let p1 = l1_opt.unwrap();
                    if p0 == p1 {
                        if let Ok(mut batch) = ctx.store.read_pages(&[p0.id])
                            && let Some(Ok(page)) = batch.outcomes.pop()
                            && let Ok(view) =
                                KvPageView::decode(&page, Some(p0), None, Some(ctx.max_next_id))
                            && view.is_leaf()
                        {
                            let f0 = on0.take().expect("key0 callback unused");
                            let f1 = on1.take().expect("key1 callback unused");
                            let v0 = view.get_with(key0, f0);
                            let v1 = view.get_with(key1, f1);
                            ctx.cache.insert_arc(ctx.ckey(p0), page, 0);
                            return (Ok(v0), Ok(v1));
                        }
                    } else if let Ok((o0, o1)) = read_pair_ascending(ctx.store, p0.id, p1.id) {
                        out0 = decode_admit_auth_leaf(ctx, p0, o0, key0, &mut on0);
                        out1 = decode_admit_auth_leaf(ctx, p1, o1, key1, &mut on1);
                    }
                }
                let final0 = match out0 {
                    Some(r) => r,
                    None => point_get_from(
                        ctx,
                        l0_opt.unwrap(),
                        Some(0),
                        key0,
                        on0.expect("key0 callback unused"),
                    ),
                };
                let final1 = match out1 {
                    Some(r) => r,
                    None => point_get_from(
                        ctx,
                        l1_opt.unwrap(),
                        Some(0),
                        key1,
                        on1.expect("key1 callback unused"),
                    ),
                };
                return (final0, final1);
            }
            _ => {}
        }
    }

    let ref0 = pld.lookup_live_key(key0).filter(|r| r.id < ctx.max_next_id);
    let ref1 = pld.lookup_live_key(key1).filter(|r| r.id < ctx.max_next_id);

    let (r0, r1) = match (ref0, ref1) {
        (Some(r0), Some(r1)) => (r0, r1),
        (Some(r0), None) => {
            return match resolve_asymmetric_lidx_pair::<true, _, _, _, _>(
                ctx, pld, upper_snap, r0, key0, on0, key1, on1,
            ) {
                AsymPairOutcome::Resolved(a, b) => (a, b),
                AsymPairOutcome::FallbackBoth(f0, f1) => {
                    point_get_pair_with_jump_ctx(ctx, key0, key1, f0, f1)
                }
            };
        }
        (None, Some(r1)) => {
            return match resolve_asymmetric_lidx_pair::<false, _, _, _, _>(
                ctx, pld, upper_snap, r1, key1, on1, key0, on0,
            ) {
                AsymPairOutcome::Resolved(b, a) => (a, b),
                AsymPairOutcome::FallbackBoth(f1, f0) => {
                    point_get_pair_with_jump_ctx(ctx, key0, key1, f0, f1)
                }
            };
        }
        (None, None) => {
            pld.dir.record_fallbacks(2);
            return point_get_pair_with_jump_ctx(
                ctx,
                key0,
                key1,
                on0.expect("key0 callback unused"),
                on1.expect("key1 callback unused"),
            );
        }
    };

    let mut out0: Option<Result<R0, TreeError>> = None;
    let mut out1: Option<Result<R1, TreeError>> = None;
    let mut need0 = false;
    let mut need1 = false;

    if r0 == r1 {
        let hit =
            ctx.cache.get_with(
                ctx.ckey(r0),
                |page| match KvPageView::from_verified_cached_checked(page, r0) {
                    Ok(view) => (
                        probe_lidx_leaf_view(&view, r0, snapshot_gen, key0, &mut on0),
                        probe_lidx_leaf_view(&view, r0, snapshot_gen, key1, &mut on1),
                    ),
                    Err(_) => (LidxLeafProbe::Fallback, LidxLeafProbe::Fallback),
                },
            );
        match hit {
            Some((p0, p1)) => {
                if let LidxLeafProbe::Resolved(v) = p0 {
                    out0 = Some(Ok(v));
                    pld.dir.record_hit();
                } else {
                    pld.dir.record_fallback();
                }
                if let LidxLeafProbe::Resolved(v) = p1 {
                    out1 = Some(Ok(v));
                    pld.dir.record_hit();
                } else {
                    pld.dir.record_fallback();
                }
            }
            None => {
                need0 = true;
                need1 = true;
            }
        }
    } else {
        match ctx.cache.get_with(
            ctx.ckey(r0),
            |page| match KvPageView::from_verified_cached_checked(page, r0) {
                Ok(view) => probe_lidx_leaf_view(&view, r0, snapshot_gen, key0, &mut on0),
                Err(_) => LidxLeafProbe::Fallback,
            },
        ) {
            Some(LidxLeafProbe::Resolved(v)) => {
                out0 = Some(Ok(v));
                pld.dir.record_hit();
            }
            Some(LidxLeafProbe::Fallback) => pld.dir.record_fallback(),
            None => need0 = true,
        }
        match ctx.cache.get_with(
            ctx.ckey(r1),
            |page| match KvPageView::from_verified_cached_checked(page, r1) {
                Ok(view) => probe_lidx_leaf_view(&view, r1, snapshot_gen, key1, &mut on1),
                Err(_) => LidxLeafProbe::Fallback,
            },
        ) {
            Some(LidxLeafProbe::Resolved(v)) => {
                out1 = Some(Ok(v));
                pld.dir.record_hit();
            }
            Some(LidxLeafProbe::Fallback) => pld.dir.record_fallback(),
            None => need1 = true,
        }
    }

    if need0 && need1 && r0 == r1 {
        pld.dir.record_disk_read();
        if let Ok(mut batch) = ctx.store.read_pages(&[r0.id])
            && let Some(Ok(page)) = batch.outcomes.pop()
            && let Ok(view) = KvPageView::decode(&page, Some(r0), None, Some(ctx.max_next_id))
        {
            let p0 = probe_lidx_leaf_view(&view, r0, snapshot_gen, key0, &mut on0);
            let p1 = probe_lidx_leaf_view(&view, r0, snapshot_gen, key1, &mut on1);
            if view.is_leaf() {
                ctx.cache.insert_arc(ctx.ckey(r0), page, 0);
            }
            if let LidxLeafProbe::Resolved(v) = p0 {
                out0 = Some(Ok(v));
                pld.dir.record_hit();
            } else {
                pld.dir.record_fallback();
            }
            if let LidxLeafProbe::Resolved(v) = p1 {
                out1 = Some(Ok(v));
                pld.dir.record_hit();
            } else {
                pld.dir.record_fallback();
            }
        } else {
            pld.dir.record_fallbacks(2);
        }
    } else if need0 && need1 {
        pld.dir
            .record_disk_reads(if r0.id == r1.id { 1 } else { 2 });
        if let Ok((o0, o1)) = read_pair_ascending(ctx.store, r0.id, r1.id) {
            out0 = decode_probe_lidx_leaf(ctx, pld, r0, o0, key0, true, &mut on0);
            if out0.is_none() {
                pld.dir.record_fallback();
            }
            out1 = decode_probe_lidx_leaf(ctx, pld, r1, o1, key1, true, &mut on1);
            if out1.is_none() {
                pld.dir.record_fallback();
            }
        } else {
            pld.dir.record_fallbacks(2);
        }
    } else if need0 {
        pld.dir.record_disk_read();
        if let Ok(mut batch) = ctx.store.read_pages(&[r0.id])
            && let Some(outcome) = batch.outcomes.pop()
        {
            out0 = decode_probe_lidx_leaf(ctx, pld, r0, outcome, key0, true, &mut on0);
        }
        if out0.is_none() {
            pld.dir.record_fallback();
        }
    } else if need1 {
        pld.dir.record_disk_read();
        if let Ok(mut batch) = ctx.store.read_pages(&[r1.id])
            && let Some(outcome) = batch.outcomes.pop()
        {
            out1 = decode_probe_lidx_leaf(ctx, pld, r1, outcome, key1, true, &mut on1);
        }
        if out1.is_none() {
            pld.dir.record_fallback();
        }
    }

    match (out0, out1) {
        (Some(a), Some(b)) => (a, b),
        (Some(a), None) => {
            let (sr, sl) = ctx.start_for_key(key1);
            (
                a,
                point_get_from(ctx, sr, sl, key1, on1.expect("key1 callback unused")),
            )
        }
        (None, Some(b)) => {
            let (sr, sl) = ctx.start_for_key(key0);
            (
                point_get_from(ctx, sr, sl, key0, on0.expect("key0 callback unused")),
                b,
            )
        }
        (None, None) => point_get_pair_with_jump_ctx(
            ctx,
            key0,
            key1,
            on0.expect("key0 callback unused"),
            on1.expect("key1 callback unused"),
        ),
    }
}

/// Milestone 21: Stack-only, zero-heap-allocation 2-key coalesced lookup (used by cold `OwnerGen`
/// misses in `ReadSnapshot::storage` for `[FlatAccount(a), FlatStorage(a, s)]`, eliminating the 6
/// `Vec` heap allocations of `multi_get_with_jump` while still coalescing distinct cold pages into
/// ONE ascending `store.read_pages(&[lo_id, hi_id])` call — or ONE 1-page read when co-located!).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn point_get_pair_with_jump<R0, R1, F0, F1>(
    physical_root: PageRef,
    max_next_id: PageId,
    key0: &DbKey,
    key1: &DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    on_key0: F0,
    on_key1: F1,
) -> (Result<R0, TreeError>, Result<R1, TreeError>)
where
    F0: FnOnce(Option<&[u8]>) -> R0,
    F1: FnOnce(Option<&[u8]>) -> R1,
{
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, None);
    point_get_pair_with_jump_ctx(ctx, key0, key1, on_key0, on_key1)
}

fn point_get_pair_with_jump_ctx<R0, R1, F0, F1>(
    ctx: &TreeReadCtx<'_>,
    key0: &DbKey,
    key1: &DbKey,
    on_key0: F0,
    on_key1: F1,
) -> (Result<R0, TreeError>, Result<R1, TreeError>)
where
    F0: FnOnce(Option<&[u8]>) -> R0,
    F1: FnOnce(Option<&[u8]>) -> R1,
{
    let mut cur0 = Some(ctx.start_for_key(key0));
    let mut cur1 = Some(ctx.start_for_key(key1));
    let mut out0: Option<Result<R0, TreeError>> = None;
    let mut out1: Option<Result<R1, TreeError>> = None;
    let mut on0 = Some(on_key0);
    let mut on1 = Some(on_key1);
    let upper_guard = ctx.cache.load_upper_pin_snapshot();
    let upper_snap = upper_guard.as_deref();

    #[inline(always)]
    fn probe_cached_pair<R, F: FnOnce(Option<&[u8]>) -> R>(
        ctx: &TreeReadCtx<'_>,
        upper_snap: Option<&UpperTreePinSnapshot>,
        pref: PageRef,
        exp_lvl: Option<u8>,
        key: &DbKey,
        on_leaf: &mut Option<F>,
    ) -> Option<Result<KeyStep<R>, TreeError>> {
        probe_upper_or_cache(
            ctx.cache,
            upper_snap,
            ctx.ckey(pref),
            exp_lvl,
            |page, pb| {
                let mut cb = Some(|view_opt: Option<&KvPageView<'_>>| {
                    let f = on_leaf.take().expect("leaf callback invoked once");
                    match view_opt {
                        Some(v) => v.get_with(key, f),
                        None => f(None),
                    }
                });
                step_key_cached(page, pb, pref, exp_lvl, key, &mut cb)
            },
        )
    }

    #[inline(always)]
    fn apply_cold_pair<R, F: FnOnce(Option<&[u8]>) -> R>(
        ctx: &TreeReadCtx<'_>,
        target: (PageRef, Option<u8>),
        key: &DbKey,
        outcome: PageOutcome,
        on_leaf: &mut Option<F>,
        cur: &mut Option<(PageRef, Option<u8>)>,
        out: &mut Option<Result<R, TreeError>>,
    ) {
        let (pref, exp_lvl) = target;
        let page = match outcome {
            Ok(p) => p,
            Err(e) => {
                *out = Some(Err(TreeError::Io(e)));
                *cur = None;
                return;
            }
        };
        let mut cb = Some(|view_opt: Option<&KvPageView<'_>>| {
            let f = on_leaf.take().expect("leaf callback invoked once");
            match view_opt {
                Some(v) => v.get_with(key, f),
                None => f(None),
            }
        });
        match step_key_cold(&page, pref, exp_lvl, ctx.max_next_id, key, &mut cb) {
            Ok(ColdKeyStep::Branch {
                next_ref,
                next_lvl,
                page_lvl,
            }) => {
                ctx.cache.insert_arc(ctx.ckey(pref), page, page_lvl);
                *cur = Some((next_ref, Some(next_lvl)));
            }
            Ok(ColdKeyStep::EmptyFanOut { page_lvl }) => {
                ctx.cache.insert_arc(ctx.ckey(pref), page, page_lvl);
                let f = on_leaf.take().expect("leaf callback invoked once");
                *out = Some(Ok(f(None)));
                *cur = None;
            }
            Ok(ColdKeyStep::DataLeaf { out: val }) => {
                ctx.cache.insert_arc(ctx.ckey(pref), page, 0);
                *out = Some(Ok(val));
                *cur = None;
            }
            Err(e) => {
                *out = Some(Err(e));
                *cur = None;
            }
        }
    }

    while cur0.is_some() || cur1.is_some() {
        // 1. Drain all cache hits on key0 and key1 without touching disk.
        let mut progressed = true;
        while progressed {
            progressed = false;
            if let Some((p0, e0)) = cur0
                && let Some(res) = probe_cached_pair(ctx, upper_snap, p0, e0, key0, &mut on0)
            {
                progressed = true;
                match res {
                    Ok(KeyStep::Branch(nr, nl)) => cur0 = Some((nr, Some(nl))),
                    Ok(KeyStep::Leaf(v)) => {
                        out0 = Some(Ok(v));
                        cur0 = None;
                    }
                    Err(e) => {
                        out0 = Some(Err(e));
                        cur0 = None;
                    }
                }
            }
            if let Some((p1, e1)) = cur1
                && let Some(res) = probe_cached_pair(ctx, upper_snap, p1, e1, key1, &mut on1)
            {
                progressed = true;
                match res {
                    Ok(KeyStep::Branch(nr, nl)) => cur1 = Some((nr, Some(nl))),
                    Ok(KeyStep::Leaf(v)) => {
                        out1 = Some(Ok(v));
                        cur1 = None;
                    }
                    Err(e) => {
                        out1 = Some(Err(e));
                        cur1 = None;
                    }
                }
            }
        }

        if cur0.is_none() && cur1.is_none() {
            break;
        }

        // 2. Cold miss(es): if one key is at a branch (`lvl != Some(0)`) and the other is at a
        //    leaf (`lvl == Some(0)`), fetch the branch first so both cold leaves can coalesce!
        let fetch0 = match (cur0, cur1) {
            (Some((_, Some(0))), Some((_, l1))) if l1 != Some(0) => false,
            (Some(_), _) => true,
            (None, _) => false,
        };
        let fetch1 = match (cur0, cur1) {
            (Some((_, l0)), Some((_, Some(0)))) if l0 != Some(0) => false,
            (_, Some(_)) => true,
            (_, None) => false,
        };

        let same_page = fetch0 && fetch1 && cur0.unwrap().0 == cur1.unwrap().0;

        if same_page {
            let (pref, e0) = cur0.unwrap();
            let (_, e1) = cur1.unwrap();
            let page_res = ctx
                .store
                .read_pages(&[pref.id])
                .map_err(TreeError::Io)
                .and_then(|mut b| b.outcomes.pop().unwrap().map_err(TreeError::Io));
            match page_res {
                Err(e) => {
                    out0 = Some(Err(clone_tree_error(&e)));
                    out1 = Some(Err(e));
                    cur0 = None;
                    cur1 = None;
                }
                Ok(page) => {
                    let mut admit_lvl: Option<u8> = None;
                    let mut empty0 = false;
                    let mut empty1 = false;
                    let mut cb0 = Some(|view_opt: Option<&KvPageView<'_>>| {
                        let f = on0.take().expect("leaf callback invoked once");
                        match view_opt {
                            Some(v) => v.get_with(key0, f),
                            None => f(None),
                        }
                    });
                    match step_key_cold(&page, pref, e0, ctx.max_next_id, key0, &mut cb0) {
                        Ok(ColdKeyStep::Branch {
                            next_ref,
                            next_lvl,
                            page_lvl,
                        }) => {
                            admit_lvl = Some(page_lvl);
                            cur0 = Some((next_ref, Some(next_lvl)));
                        }
                        Ok(ColdKeyStep::EmptyFanOut { page_lvl }) => {
                            admit_lvl = Some(page_lvl);
                            empty0 = true;
                            cur0 = None;
                        }
                        Ok(ColdKeyStep::DataLeaf { out }) => {
                            admit_lvl = Some(0);
                            out0 = Some(Ok(out));
                            cur0 = None;
                        }
                        Err(e) => {
                            out0 = Some(Err(e));
                            cur0 = None;
                        }
                    }
                    let mut cb1 = Some(|view_opt: Option<&KvPageView<'_>>| {
                        let f = on1.take().expect("leaf callback invoked once");
                        match view_opt {
                            Some(v) => v.get_with(key1, f),
                            None => f(None),
                        }
                    });
                    match step_key_cold(&page, pref, e1, ctx.max_next_id, key1, &mut cb1) {
                        Ok(ColdKeyStep::Branch {
                            next_ref,
                            next_lvl,
                            page_lvl,
                        }) => {
                            admit_lvl.get_or_insert(page_lvl);
                            cur1 = Some((next_ref, Some(next_lvl)));
                        }
                        Ok(ColdKeyStep::EmptyFanOut { page_lvl }) => {
                            admit_lvl.get_or_insert(page_lvl);
                            empty1 = true;
                            cur1 = None;
                        }
                        Ok(ColdKeyStep::DataLeaf { out }) => {
                            admit_lvl.get_or_insert(0);
                            out1 = Some(Ok(out));
                            cur1 = None;
                        }
                        Err(e) => {
                            out1 = Some(Err(e));
                            cur1 = None;
                        }
                    }
                    if let Some(lvl) = admit_lvl {
                        ctx.cache.insert_arc(ctx.ckey(pref), page, lvl);
                    }
                    if empty0 {
                        let f = on0.take().expect("leaf callback invoked once");
                        out0 = Some(Ok(f(None)));
                    }
                    if empty1 {
                        let f = on1.take().expect("leaf callback invoked once");
                        out1 = Some(Ok(f(None)));
                    }
                }
            }
        } else if fetch0 && fetch1 {
            let (p0, e0) = cur0.unwrap();
            let (p1, e1) = cur1.unwrap();
            match read_pair_ascending(ctx.store, p0.id, p1.id) {
                Err(e) => {
                    out0 = Some(Err(TreeError::Io(e.clone_kind())));
                    out1 = Some(Err(TreeError::Io(e)));
                    cur0 = None;
                    cur1 = None;
                }
                Ok((res0, res1)) => {
                    apply_cold_pair(ctx, (p0, e0), key0, res0, &mut on0, &mut cur0, &mut out0);
                    apply_cold_pair(ctx, (p1, e1), key1, res1, &mut on1, &mut cur1, &mut out1);
                }
            }
        } else if fetch0 {
            let (p0, e0) = cur0.unwrap();
            let res0 = ctx
                .store
                .read_pages(&[p0.id])
                .and_then(|mut b| b.outcomes.pop().unwrap());
            apply_cold_pair(ctx, (p0, e0), key0, res0, &mut on0, &mut cur0, &mut out0);
        } else if fetch1 {
            let (p1, e1) = cur1.unwrap();
            let res1 = ctx
                .store
                .read_pages(&[p1.id])
                .and_then(|mut b| b.outcomes.pop().unwrap());
            apply_cold_pair(ctx, (p1, e1), key1, res1, &mut on1, &mut cur1, &mut out1);
        }
    }

    (out0.expect("key0 resolved"), out1.expect("key1 resolved"))
}

/// Level-by-level frontier traversal calling `on_leaf(pos, Result<Option<&[u8]>, TreeError>)`.
///
/// Cache hits borrow directly from the resident 4 KiB page slice without per-row allocation; cold
/// streaming waves verify and admit pages progressively and defer external `on_leaf` invocations
/// until after the streaming wave releases all singleflight leaders (preventing cross-thread
/// callback lock cycles).
#[inline(always)]
pub fn multi_get_with<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    on_leaf: F,
) -> TraversalStats
where
    F: FnMut(usize, Result<Option<&[u8]>, TreeError>),
{
    multi_get_with_jump(
        physical_root,
        max_next_id,
        keys,
        store,
        cache,
        None,
        on_leaf,
    )
}

/// Level-by-level frontier traversal accelerated by an optional [`PrefixJumpTable`].
#[inline(always)]
pub fn multi_get_with_jump<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    on_leaf: F,
) -> TraversalStats
where
    F: FnMut(usize, Result<Option<&[u8]>, TreeError>),
{
    if keys.is_empty() {
        return TraversalStats::default();
    }
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, None);
    frontier_walk_keys_core::<false, false, true, _>(ctx, keys, on_leaf)
}

#[inline(always)]
pub(crate) fn multi_get_with_jump_streaming<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    on_leaf: F,
) -> TraversalStats
where
    F: FnMut(usize, Result<Option<&[u8]>, TreeError>),
{
    if keys.is_empty() {
        return TraversalStats::default();
    }
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, None);
    frontier_walk_keys_core::<false, false, false, _>(ctx, keys, on_leaf)
}

/// Milestone 57 / 58-W1 / 58-C2: L1-cache-hit-first hybrid `.lidx` batched multi-get with
/// single-wave coalesced `.lidx` + fallback missing-branch `io_uring` I/O!
///
/// - When `L1` is RAM-resident (`S3FifoPageCache`), walks `PrefixJumpTable` ->
///   `UpperTreePinSnapshot` -> `L1` FIRST with zero `.lidx` / `RetiredLeafSet` touch.
/// - On `L1` miss (or `cache_bytes == 0`), lazily consults `.lidx` (base + `DeltaLeafOverlay`)
///   for live keys AND collects the first missing `L1`/`L2` `PageRef` for known fallback keys,
///   coalescing authoritative cold `L0`, `.lidx` cold `L0`, and fallback missing `L1`/`L2` into
///   ONE ascending deduplicated `store.read_pages` wave!
///
/// # Locking contract
/// On a cache hit, `on_leaf` runs while holding the `S3FifoPageCache` shard read lock; callers
/// MUST NOT perform nested `S3FifoPageCache` lookups, admissions, or clears inside `on_leaf`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn multi_get_with_jump_and_lidx<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
    on_leaf: F,
) -> TraversalStats
where
    F: FnMut(usize, Result<Option<&[u8]>, TreeError>),
{
    let Some(pld) = lidx.filter(|p| p.bound_physical_root() == physical_root) else {
        return multi_get_with_jump(
            physical_root,
            max_next_id,
            keys,
            store,
            cache,
            jump_table,
            on_leaf,
        );
    };
    let ctx = &TreeReadCtx::new(
        physical_root,
        max_next_id,
        store,
        cache,
        jump_table,
        Some(pld),
    );
    hybrid_lidx_keys_core::<false, true, _>(ctx, pld, keys, on_leaf)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn multi_get_with_jump_and_lidx_streaming<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
    on_leaf: F,
) -> TraversalStats
where
    F: FnMut(usize, Result<Option<&[u8]>, TreeError>),
{
    let Some(pld) = lidx.filter(|p| p.bound_physical_root() == physical_root) else {
        return multi_get_with_jump_streaming(
            physical_root,
            max_next_id,
            keys,
            store,
            cache,
            jump_table,
            on_leaf,
        );
    };
    let ctx = &TreeReadCtx::new(
        physical_root,
        max_next_id,
        store,
        cache,
        jump_table,
        Some(pld),
    );
    hybrid_lidx_keys_core::<false, false, _>(ctx, pld, keys, on_leaf)
}

/// Milestone 31: Same as [`multi_get_with_jump`], with optional `pin_leaf` so Format v6
/// `merkle_root` leaves are admitted into `S3FifoPageCache`'s scan-immune `pinned_upper` tier.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn multi_get_with_jump_pinned<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    pin_leaf: bool,
    on_leaf: F,
) -> TraversalStats
where
    F: FnMut(usize, Result<Option<&[u8]>, TreeError>),
{
    if keys.is_empty() {
        return TraversalStats::default();
    }
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, None);
    if pin_leaf {
        frontier_walk_keys_core::<true, false, true, _>(ctx, keys, on_leaf)
    } else {
        frontier_walk_keys_core::<false, false, true, _>(ctx, keys, on_leaf)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn multi_get_with_jump_pinned_streaming<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    pin_leaf: bool,
    on_leaf: F,
) -> TraversalStats
where
    F: FnMut(usize, Result<Option<&[u8]>, TreeError>),
{
    if keys.is_empty() {
        return TraversalStats::default();
    }
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, None);
    if pin_leaf {
        frontier_walk_keys_core::<true, false, false, _>(ctx, keys, on_leaf)
    } else {
        frontier_walk_keys_core::<false, false, false, _>(ctx, keys, on_leaf)
    }
}

/// Zero-decoding coalesced page prefetcher for pre-BAL speculative tx warming and EIP-7928 BAL.
///
/// Traverses pinned upper branches, deduplicates all target `PageRef`s per level, skips pages
/// already resident in `S3FifoPageCache`, sorts missing `PageId`s ascending to maximize
/// `io_uring` contiguous run coalescing, and admits verified pages straight into `cache`
/// without decoding or allocating return values.
#[inline(always)]
pub fn prefetch_keys(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
) -> TraversalStats {
    prefetch_keys_with_jump(physical_root, max_next_id, keys, store, cache, None)
}

/// Milestone 57b / 58-W1 / 58-C2: L1-cache-hit-first hybrid `.lidx` page prefetcher with
/// single-wave coalesced `.lidx` + authoritative cold `L0` + fallback missing `L1`/`L2` `io_uring`!
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn prefetch_keys_with_jump_and_lidx(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
) -> TraversalStats {
    if keys.is_empty() || cache.capacity_frames() == 0 {
        return TraversalStats::default();
    }
    let Some(pld) = lidx.filter(|p| p.bound_physical_root() == physical_root) else {
        return prefetch_keys_with_jump(physical_root, max_next_id, keys, store, cache, jump_table);
    };
    let ctx = &TreeReadCtx::new(
        physical_root,
        max_next_id,
        store,
        cache,
        jump_table,
        Some(pld),
    );
    hybrid_lidx_keys_core::<true, false, _>(ctx, pld, keys, |_, _| {})
}

/// Zero-decoding coalesced page prefetcher accelerated by an optional [`PrefixJumpTable`].
#[inline(always)]
pub fn prefetch_keys_with_jump(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
) -> TraversalStats {
    prefetch_keys_with_jump_pinned(
        physical_root,
        max_next_id,
        keys,
        store,
        cache,
        jump_table,
        false,
    )
}

/// Zero-decoding coalesced page prefetcher accelerated by an optional [`PrefixJumpTable`],
/// with optional `pin_leaf` so Format v6 `merkle_root` leaves are admitted into the scan-immune
/// pinned leaf tier.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn prefetch_keys_with_jump_pinned(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    pin_leaf: bool,
) -> TraversalStats {
    if keys.is_empty() || cache.capacity_frames() == 0 {
        return TraversalStats::default();
    }
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, None);
    if pin_leaf {
        frontier_walk_keys_core::<true, true, false, _>(ctx, keys, |_, _| {})
    } else {
        frontier_walk_keys_core::<false, true, false, _>(ctx, keys, |_, _| {})
    }
}

/// Evaluate a verified `.lidx` leaf page against a grouped slice of `(PageRef, pos)` candidates
/// for either batched `multi_get` (`PREFETCH_ONLY == false`) or `prefetch_keys` (`PREFETCH_ONLY == true`).
#[inline(always)]
fn eval_lidx_key_group<const PREFETCH_ONLY: bool, F>(
    view: &KvPageView<'_>,
    group: &[(PageRef, usize)],
    keys: &[DbKey],
    fallback_positions: &mut Vec<usize>,
    lidx_hits: &mut u64,
    lidx_fallbacks: &mut u64,
    on_leaf: &mut F,
) where
    F: FnMut(usize, Result<Option<&[u8]>, TreeError>),
{
    if PREFETCH_ONLY {
        if group.len() == 1 {
            let pos = group[0].1;
            let k = &keys[pos];
            if view.cmp_key_at(0, k) != std::cmp::Ordering::Greater
                && view.cmp_key_at(view.len() - 1, k) != std::cmp::Ordering::Less
            {
                *lidx_hits += 1;
            } else {
                fallback_positions.push(pos);
                *lidx_fallbacks += 1;
            }
        } else {
            let first = view.key_at(0);
            let last = view.key_at(view.len() - 1);
            for &(_, pos) in group {
                let k = &keys[pos];
                if first <= *k && *k <= last {
                    *lidx_hits += 1;
                } else {
                    fallback_positions.push(pos);
                    *lidx_fallbacks += 1;
                }
            }
        }
        return;
    }

    let n = view.len();
    let mut bounds: Option<(DbKey, DbKey)> = None;
    for &(_, pos) in group {
        let key = &keys[pos];
        let found = view.get_with(key, |opt| {
            if let Some(bytes) = opt {
                on_leaf(pos, Ok(Some(bytes)));
                true
            } else {
                false
            }
        });
        if found {
            *lidx_hits += 1;
        } else if n >= 2 {
            let (lo, hi) = bounds.get_or_insert_with(|| (view.key_at(0), view.key_at(n - 1)));
            if *lo < *key && *key < *hi {
                on_leaf(pos, Ok(None));
                *lidx_hits += 1;
            } else {
                fallback_positions.push(pos);
                *lidx_fallbacks += 1;
            }
        } else {
            fallback_positions.push(pos);
            *lidx_fallbacks += 1;
        }
    }
}

/// Unified M58-W1 + M58-C2 L1-cache-hit-first hybrid `.lidx` batched key engine shared by
/// `multi_get_with_jump_and_lidx` (`PREFETCH_ONLY = false`) and `prefetch_keys_with_jump_and_lidx`
/// (`PREFETCH_ONLY = true`).
fn hybrid_lidx_keys_core<const PREFETCH_ONLY: bool, const DEFER_CALLBACKS: bool, F>(
    ctx: &TreeReadCtx<'_>,
    pld: &PublishedLeafDir,
    keys: &[DbKey],
    mut on_leaf: F,
) -> TraversalStats
where
    F: FnMut(usize, Result<Option<&[u8]>, TreeError>),
{
    const LIDX_WAVE_CHUNK_PAGES: usize = 1_024;

    let TreeReadCtx {
        physical_root,
        max_next_id,
        instance_id,
        store,
        cache,
        jump_table,
        ..
    } = *ctx;
    let cache_enabled = cache.capacity_frames() > 0;
    if keys.is_empty() || (PREFETCH_ONLY && !cache_enabled) {
        return TraversalStats::default();
    }

    let snapshot_gen = pld.bound_disk_gen();
    let upper_guard = if cache_enabled {
        Some(cache.load_upper_pin_snapshot())
    } else {
        None
    };
    let upper_snap = upper_guard.as_ref().and_then(|g| g.as_deref());

    let mut stats = TraversalStats::default();
    let mut ram_stats = RamDescentStats::default();
    let mut auth_candidates: Vec<(PageRef, usize)> = Vec::new();
    let mut auth_cold_leaves: Vec<PageRef> = Vec::new();
    let mut lidx_candidates: Vec<(PageRef, usize)> = Vec::new();
    let mut fallback_positions: Vec<usize> = Vec::new();
    let mut fallback_branches: Vec<(PageRef, Option<u8>)> = Vec::new();
    let mut lidx_fallbacks = 0u64;

    for (pos, key) in keys.iter().enumerate() {
        if cache_enabled {
            match descend_ram_until_leaf_or_miss_with_stats(
                physical_root,
                key,
                instance_id,
                cache,
                jump_table,
                upper_snap,
                Some(&mut ram_stats),
            ) {
                RamDescentOutcome::Leaf(None) => {
                    if !PREFETCH_ONLY {
                        on_leaf(pos, Ok(None));
                    }
                    continue;
                }
                RamDescentOutcome::Leaf(Some(lref)) => {
                    if PREFETCH_ONLY {
                        if cache.contains(cache_key(instance_id, lref)) {
                            stats.cache_hits += 1;
                            stats.level_hits[0] += 1;
                            stats.tree_height_observed = stats.tree_height_observed.max(1);
                        } else {
                            auth_cold_leaves.push(lref);
                        }
                    } else {
                        auth_candidates.push((lref, pos));
                    }
                    continue;
                }
                RamDescentOutcome::Error(err) => {
                    if !PREFETCH_ONLY {
                        on_leaf(pos, Err(err));
                    }
                    continue;
                }
                RamDescentOutcome::MissedBranch {
                    missing_ref,
                    expected_level,
                } => {
                    if let Some(pref) = pld.lookup_live_key(key).filter(|r| r.id < max_next_id) {
                        lidx_candidates.push((pref, pos));
                    } else {
                        fallback_positions.push(pos);
                        lidx_fallbacks += 1;
                        if missing_ref.id < max_next_id {
                            fallback_branches.push((missing_ref, expected_level));
                        }
                    }
                    continue;
                }
            }
        }
        if let Some(pref) = pld.lookup_live_key(key).filter(|r| r.id < max_next_id) {
            lidx_candidates.push((pref, pos));
        } else {
            fallback_positions.push(pos);
            lidx_fallbacks += 1;
        }
    }

    stats.cache_hits += ram_stats.cache_hits;
    for (dst, &src) in stats.level_hits.iter_mut().zip(&ram_stats.level_hits) {
        *dst = dst.saturating_add(src);
    }
    stats.tree_height_observed = stats
        .tree_height_observed
        .max(ram_stats.tree_height_observed);

    enum WaveKind {
        AuthLeaf(usize, usize),
        LidxLeaf(usize, usize),
        FallbackBranch(Option<u8>),
    }
    struct WaveItem {
        page_ref: PageRef,
        kind: WaveKind,
    }

    let mut wave_items: Vec<WaveItem> = Vec::new();
    let mut lidx_hits = 0u64;

    if PREFETCH_ONLY {
        if !auth_cold_leaves.is_empty() {
            auth_cold_leaves.sort_unstable_by_key(|r| (r.id, r.birth_generation));
            auth_cold_leaves.dedup();
            for lref in auth_cold_leaves {
                wave_items.push(WaveItem {
                    page_ref: lref,
                    kind: WaveKind::AuthLeaf(0, 0),
                });
            }
        }
    } else if !auth_candidates.is_empty() {
        auth_candidates.sort_unstable_by_key(|&(r, _)| (r.id, r.birth_generation));
        let mut i = 0usize;
        while i < auth_candidates.len() {
            let lref = auth_candidates[i].0;
            let g_start = i;
            while i < auth_candidates.len() && auth_candidates[i].0 == lref {
                i += 1;
            }
            let g_end = i;
            let hit = cache.get_with(cache_key(instance_id, lref), |page| {
                let view = match KvPageView::from_verified_cached_checked(page, lref) {
                    Ok(v) => v,
                    Err(pe) => {
                        let err = TreeError::Page(pe);
                        for &(_, pos) in &auth_candidates[g_start..g_end] {
                            on_leaf(pos, Err(clone_tree_error(&err)));
                        }
                        return;
                    }
                };
                if !view.is_leaf() {
                    let err = TreeError::Page(PageError::UnexpectedKind {
                        expected: PageKind::Data,
                        actual: view.header.kind,
                    });
                    for &(_, pos) in &auth_candidates[g_start..g_end] {
                        on_leaf(pos, Err(clone_tree_error(&err)));
                    }
                    return;
                }
                for &(_, pos) in &auth_candidates[g_start..g_end] {
                    view.get_with(&keys[pos], |opt| on_leaf(pos, Ok(opt)));
                }
            });
            if hit.is_some() {
                stats.cache_hits += 1;
                stats.level_hits[0] += 1;
                stats.tree_height_observed = stats.tree_height_observed.max(1);
            } else {
                wave_items.push(WaveItem {
                    page_ref: lref,
                    kind: WaveKind::AuthLeaf(g_start, g_end),
                });
            }
        }
    }

    if !lidx_candidates.is_empty() {
        lidx_candidates.sort_unstable_by_key(|&(r, _)| (r.id, r.birth_generation));
        let mut i = 0usize;
        while i < lidx_candidates.len() {
            let expected_ref = lidx_candidates[i].0;
            let g_start = i;
            while i < lidx_candidates.len() && lidx_candidates[i].0 == expected_ref {
                i += 1;
            }
            let g_end = i;
            let hit = cache.get_with(cache_key(instance_id, expected_ref), |page| {
                let Ok(view) = KvPageView::from_verified_cached_checked(page, expected_ref) else {
                    for &(_, pos) in &lidx_candidates[g_start..g_end] {
                        fallback_positions.push(pos);
                        lidx_fallbacks += 1;
                    }
                    return;
                };
                if !is_valid_lidx_leaf_view(&view, expected_ref, snapshot_gen, 1) {
                    for &(_, pos) in &lidx_candidates[g_start..g_end] {
                        fallback_positions.push(pos);
                        lidx_fallbacks += 1;
                    }
                    return;
                }
                eval_lidx_key_group::<PREFETCH_ONLY, _>(
                    &view,
                    &lidx_candidates[g_start..g_end],
                    keys,
                    &mut fallback_positions,
                    &mut lidx_hits,
                    &mut lidx_fallbacks,
                    &mut on_leaf,
                );
            });
            if hit.is_some() {
                stats.cache_hits += 1;
                stats.level_hits[0] += 1;
                stats.tree_height_observed = stats.tree_height_observed.max(1);
            } else {
                wave_items.push(WaveItem {
                    page_ref: expected_ref,
                    kind: WaveKind::LidxLeaf(g_start, g_end),
                });
            }
        }
    }

    if cache_enabled && !fallback_branches.is_empty() {
        fallback_branches.sort_unstable_by_key(|&(r, lvl)| (r.id, r.birth_generation, lvl));
        let mut i = 0usize;
        while i < fallback_branches.len() {
            let bref = fallback_branches[i].0;
            let mut expected_lvl = fallback_branches[i].1;
            i += 1;
            while i < fallback_branches.len() && fallback_branches[i].0 == bref {
                if expected_lvl.is_none() {
                    expected_lvl = fallback_branches[i].1;
                }
                i += 1;
            }
            if !ctx.cache.contains(ctx.ckey(bref)) {
                wave_items.push(WaveItem {
                    page_ref: bref,
                    kind: WaveKind::FallbackBranch(expected_lvl),
                });
            }
        }
    }

    if !wave_items.is_empty() {
        wave_items.sort_unstable_by_key(|w| (w.page_ref.id, w.page_ref.birth_generation));
        let mut unique_pids: Vec<PageId> = Vec::with_capacity(wave_items.len());
        let mut item_pid_idx: Vec<usize> = Vec::with_capacity(wave_items.len());
        for w in &wave_items {
            if unique_pids.last().copied() != Some(w.page_ref.id) {
                unique_pids.push(w.page_ref.id);
            }
            item_pid_idx.push(unique_pids.len() - 1);
        }

        let push_speculative_fallback = |kind: &WaveKind,
                                         lidx_cands: &[(PageRef, usize)],
                                         fb_pos: &mut Vec<usize>,
                                         fb_cnt: &mut u64| {
            if let WaveKind::LidxLeaf(g_start, g_end) = *kind {
                for &(_, pos) in &lidx_cands[g_start..g_end] {
                    fb_pos.push(pos);
                    *fb_cnt += 1;
                }
            }
        };

        let mut wi = 0usize;
        let mut pid_base = 0usize;
        while pid_base < unique_pids.len() {
            let pid_end = (pid_base + LIDX_WAVE_CHUNK_PAGES).min(unique_pids.len());
            let wi_start = wi;
            while wi < wave_items.len() && item_pid_idx[wi] < pid_end {
                wi += 1;
            }
            let pid_chunk = &unique_pids[pid_base..pid_end];
            let lidx_reads_in_chunk = wave_items[wi_start..wi]
                .iter()
                .filter(|w| matches!(w.kind, WaveKind::LidxLeaf(..)))
                .count() as u64;
            stats.dependent_rounds += 1;
            stats.pages_fetched += pid_chunk.len() as u64;
            stats.cache_misses += pid_chunk.len() as u64;
            if lidx_reads_in_chunk > 0 {
                pld.dir.record_disk_reads(lidx_reads_in_chunk);
            }

            let mut pid_lvl: Vec<Option<u8>> = vec![None; pid_chunk.len()];
            let mut rel_ranges: Vec<(usize, usize)> = vec![(0, 0); pid_chunk.len()];
            let mut scan = wi_start;
            while scan < wi {
                let rel = item_pid_idx[scan] - pid_base;
                let r_start = scan;
                while scan < wi && item_pid_idx[scan] - pid_base == rel {
                    scan += 1;
                }
                rel_ranges[rel] = (r_start, scan);
            }
            let mut delivered: Vec<bool> = vec![false; pid_chunk.len()];
            type DeferredLeafOutcome = (usize, Result<Option<Vec<u8>>, TreeError>);
            let mut deferred_leaves: Vec<DeferredLeafOutcome> = Vec::new();
            let mut deferred_admits = DeferredCacheAdmits::new();

            let stream_res = store.read_pages_streaming(pid_chunk, &mut |rel, outcome| {
                if rel >= pid_chunk.len() || delivered[rel] {
                    return;
                }
                delivered[rel] = true;
                let (r_start, r_end) = rel_ranges[rel];
                let slice = &wave_items[r_start..r_end];
                if slice.is_empty() {
                    return;
                }
                let mut emit_leaf = |pos: usize, res: Result<Option<&[u8]>, TreeError>| {
                    if DEFER_CALLBACKS {
                        deferred_leaves.push((pos, res.map(|opt| opt.map(|b| b.to_vec()))));
                    } else {
                        on_leaf(pos, res);
                    }
                };
                let page = match outcome {
                    Ok(p) => p,
                    Err(io_err) => {
                        for w in slice {
                            match w.kind {
                                WaveKind::AuthLeaf(g_start, g_end) => {
                                    pid_lvl[rel].get_or_insert(0);
                                    if !PREFETCH_ONLY {
                                        for &(_, pos) in &auth_candidates[g_start..g_end] {
                                            emit_leaf(pos, Err(TreeError::Io(io_err.clone_kind())));
                                        }
                                    }
                                }
                                WaveKind::LidxLeaf(..) => {
                                    pid_lvl[rel].get_or_insert(0);
                                    push_speculative_fallback(
                                        &w.kind,
                                        &lidx_candidates,
                                        &mut fallback_positions,
                                        &mut lidx_fallbacks,
                                    );
                                }
                                WaveKind::FallbackBranch(expected_lvl) => {
                                    if let Some(lvl) = expected_lvl {
                                        pid_lvl[rel] =
                                            Some(pid_lvl[rel].map_or(lvl, |p| p.max(lvl)));
                                    }
                                }
                            }
                        }
                        return;
                    }
                };
                let last_idx = slice.len() - 1;
                let mut page_opt = Some(page);
                for (sub_idx, w) in slice.iter().enumerate() {
                    let page = if sub_idx == last_idx {
                        page_opt.take().unwrap()
                    } else {
                        Arc::clone(page_opt.as_ref().unwrap())
                    };
                    match w.kind {
                        WaveKind::AuthLeaf(g_start, g_end) => {
                            pid_lvl[rel].get_or_insert(0);
                            let expected_ref = w.page_ref;
                            let view = match KvPageView::decode(
                                &page,
                                Some(expected_ref),
                                None,
                                Some(ctx.max_next_id),
                            ) {
                                Ok(v) => v,
                                Err(pe) => {
                                    if !PREFETCH_ONLY {
                                        let err = TreeError::Page(pe);
                                        for &(_, pos) in &auth_candidates[g_start..g_end] {
                                            emit_leaf(pos, Err(clone_tree_error(&err)));
                                        }
                                    }
                                    continue;
                                }
                            };
                            if !view.is_leaf() {
                                if !PREFETCH_ONLY {
                                    let err = TreeError::Page(PageError::UnexpectedKind {
                                        expected: PageKind::Data,
                                        actual: view.header.kind,
                                    });
                                    for &(_, pos) in &auth_candidates[g_start..g_end] {
                                        emit_leaf(pos, Err(clone_tree_error(&err)));
                                    }
                                }
                                continue;
                            }
                            if !PREFETCH_ONLY {
                                for &(_, pos) in &auth_candidates[g_start..g_end] {
                                    view.get_with(&keys[pos], |opt| emit_leaf(pos, Ok(opt)));
                                }
                            }
                            if cache_enabled {
                                deferred_admits.admit(
                                    ctx.cache,
                                    ctx.ckey(expected_ref),
                                    page,
                                    0,
                                    false,
                                );
                            }
                        }
                        WaveKind::LidxLeaf(g_start, g_end) => {
                            pid_lvl[rel].get_or_insert(0);
                            let expected_ref = w.page_ref;
                            let Ok(view) = KvPageView::decode(
                                &page,
                                Some(expected_ref),
                                None,
                                Some(ctx.max_next_id),
                            ) else {
                                push_speculative_fallback(
                                    &w.kind,
                                    &lidx_candidates,
                                    &mut fallback_positions,
                                    &mut lidx_fallbacks,
                                );
                                continue;
                            };
                            if is_valid_lidx_leaf_view(&view, expected_ref, snapshot_gen, 1) {
                                eval_lidx_key_group::<PREFETCH_ONLY, _>(
                                    &view,
                                    &lidx_candidates[g_start..g_end],
                                    keys,
                                    &mut fallback_positions,
                                    &mut lidx_hits,
                                    &mut lidx_fallbacks,
                                    &mut emit_leaf,
                                );
                                if cache_enabled {
                                    deferred_admits.admit(
                                        ctx.cache,
                                        ctx.ckey(expected_ref),
                                        page,
                                        0,
                                        false,
                                    );
                                }
                            } else {
                                push_speculative_fallback(
                                    &w.kind,
                                    &lidx_candidates,
                                    &mut fallback_positions,
                                    &mut lidx_fallbacks,
                                );
                            }
                        }
                        WaveKind::FallbackBranch(expected_lvl) => {
                            if let Some(lvl) = admit_speculative_branch_page_with_level_nonblocking(
                                w.page_ref,
                                ctx.max_next_id,
                                ctx.instance_id,
                                page,
                                ctx.cache,
                                Some(&mut deferred_admits),
                            ) {
                                pid_lvl[rel] = Some(pid_lvl[rel].map_or(lvl, |p| p.max(lvl)));
                            } else if let Some(lvl) = expected_lvl {
                                pid_lvl[rel] = Some(pid_lvl[rel].map_or(lvl, |p| p.max(lvl)));
                            }
                        }
                    }
                }
            });
            deferred_admits.flush(ctx.cache);

            if DEFER_CALLBACKS {
                for (pos, res) in deferred_leaves.drain(..) {
                    match res {
                        Ok(Some(bytes)) => on_leaf(pos, Ok(Some(&bytes))),
                        Ok(None) => on_leaf(pos, Ok(None)),
                        Err(err) => on_leaf(pos, Err(err)),
                    }
                }
            }

            // Fail closed for any undelivered indices (batch-level I/O error or short custom store).
            let missing_err_opt = stream_res.err();
            for (rel, &was_delivered) in delivered.iter().enumerate() {
                if was_delivered {
                    continue;
                }
                let (r_start, r_end) = rel_ranges[rel];
                for w in &wave_items[r_start..r_end] {
                    match w.kind {
                        WaveKind::AuthLeaf(g_start, g_end) => {
                            pid_lvl[rel].get_or_insert(0);
                            if !PREFETCH_ONLY {
                                for &(_, pos) in &auth_candidates[g_start..g_end] {
                                    let io_err = match &missing_err_opt {
                                        Some(e) => e.clone_kind(),
                                        None => IoError::UnexpectedEof {
                                            page_id: w.page_ref.id,
                                            got: 0,
                                        },
                                    };
                                    on_leaf(pos, Err(TreeError::Io(io_err)));
                                }
                            }
                        }
                        WaveKind::LidxLeaf(..) => {
                            pid_lvl[rel].get_or_insert(0);
                            push_speculative_fallback(
                                &w.kind,
                                &lidx_candidates,
                                &mut fallback_positions,
                                &mut lidx_fallbacks,
                            );
                        }
                        WaveKind::FallbackBranch(expected_lvl) => {
                            if let Some(lvl) = expected_lvl {
                                pid_lvl[rel] = Some(pid_lvl[rel].map_or(lvl, |p| p.max(lvl)));
                            }
                        }
                    }
                }
            }
            for lvl in pid_lvl.into_iter().flatten() {
                stats.level_misses[(lvl as usize).min(7)] =
                    stats.level_misses[(lvl as usize).min(7)].saturating_add(1);
                stats.tree_height_observed = stats.tree_height_observed.max(lvl.saturating_add(1));
            }
            pid_base = pid_end;
        }
    }

    pld.dir.record_hits(lidx_hits);
    pld.dir.record_fallbacks(lidx_fallbacks);

    if !fallback_positions.is_empty() {
        let fb_keys: Vec<DbKey> = fallback_positions.iter().map(|&p| keys[p]).collect();
        let fb_stats = frontier_walk_keys_core::<false, PREFETCH_ONLY, DEFER_CALLBACKS, _>(
            ctx,
            &fb_keys,
            |fb_idx, res| {
                if !PREFETCH_ONLY {
                    on_leaf(fallback_positions[fb_idx], res);
                }
            },
        );
        stats.merge_from(&fb_stats);
    }

    stats
}

/// Unified zero-HashMap level-by-level frontier walker shared by `multi_get_with*`
/// (`PREFETCH_ONLY = false`, `PIN_LEAVES = false | true`) and `prefetch_keys_with_jump`
/// (`PREFETCH_ONLY = true`, `PIN_LEAVES = false`).
fn frontier_walk_keys_core<
    const PIN_LEAVES: bool,
    const PREFETCH_ONLY: bool,
    const DEFER_CALLBACKS: bool,
    F,
>(
    ctx: &TreeReadCtx<'_>,
    keys: &[DbKey],
    mut on_leaf: F,
) -> TraversalStats
where
    F: FnMut(usize, Result<Option<&[u8]>, TreeError>),
{
    let TreeReadCtx {
        physical_root,
        max_next_id,
        instance_id,
        store,
        cache,
        jump_table,
        ..
    } = *ctx;
    let mut stats = TraversalStats::default();
    if keys.is_empty() || (PREFETCH_ONLY && cache.capacity_frames() == 0) {
        return stats;
    }

    // Flat frontier storage: zero HashMaps and zero per-page Vec<usize> heap allocations!
    let mut frontier_pages: Vec<(PageRef, Option<u8>, usize, usize)> =
        Vec::with_capacity(keys.len().min(256));
    let mut frontier_positions: Vec<usize> = Vec::with_capacity(keys.len());
    let mut next_routes: Vec<(PageRef, u8, usize)> = Vec::with_capacity(keys.len());

    if let Some(jt) = jump_table {
        let mut init_routes: Vec<(PageRef, Option<u8>, usize)> = Vec::with_capacity(keys.len());
        for (pos, key) in keys.iter().enumerate() {
            match jt.lookup(key) {
                Some((r, lvl)) => init_routes.push((r, Some(lvl), pos)),
                None => init_routes.push((physical_root, None, pos)),
            }
        }
        init_routes.sort_unstable_by(|a, b| cmp_page_ref_lvl(a.0, a.1, b.0, b.1));
        let mut i = 0;
        while i < init_routes.len() {
            let (pref, lvl, _) = init_routes[i];
            let start = frontier_positions.len();
            while i < init_routes.len() && init_routes[i].0 == pref && init_routes[i].1 == lvl {
                frontier_positions.push(init_routes[i].2);
                i += 1;
            }
            frontier_pages.push((pref, lvl, start, frontier_positions.len()));
        }
    } else {
        frontier_positions.extend(0..keys.len());
        frontier_pages.push((physical_root, None, 0, keys.len()));
    }

    let mut cold_work: Vec<(PageRef, Option<u8>, usize, usize)> = Vec::new();
    let mut page_ids: Vec<PageId> = Vec::new();
    let mut pid_ranges: Vec<(usize, usize)> = Vec::new();
    let mut delivered: Vec<bool> = Vec::new();
    let upper_guard = cache.load_upper_pin_snapshot();
    let upper_snap = upper_guard.as_deref();

    #[inline(always)]
    fn route_fanout_frontier<const PREFETCH_ONLY: bool, F>(
        fview: &FanOutPageView<'_>,
        page_lvl: u8,
        positions: &[usize],
        keys: &[DbKey],
        next_routes: &mut Vec<(PageRef, u8, usize)>,
        on_leaf: &mut F,
    ) -> Result<Option<u8>, TreeError>
    where
        F: FnMut(usize, Result<Option<&[u8]>, TreeError>),
    {
        for &pos in positions {
            if let Some(b) = fanout_bucket_for_key(&keys[pos])
                && let Some((child_ref, child_lvl)) = fview.child(b)
            {
                next_routes.push((child_ref, child_lvl, pos));
            } else if !PREFETCH_ONLY {
                on_leaf(pos, Ok(None));
            }
        }
        Ok(Some(page_lvl))
    }

    #[inline(always)]
    fn route_kv_frontier<const PREFETCH_ONLY: bool, F>(
        view: &KvPageView<'_>,
        page_lvl: u8,
        positions: &[usize],
        keys: &[DbKey],
        next_routes: &mut Vec<(PageRef, u8, usize)>,
        on_leaf: &mut F,
    ) -> Result<Option<u8>, TreeError>
    where
        F: FnMut(usize, Result<Option<&[u8]>, TreeError>),
    {
        match view.header.kind {
            PageKind::Branch | PageKind::BranchV3 => {
                let child_lvl = page_lvl - 1;
                for &pos in positions {
                    next_routes.push((view.child_for(&keys[pos]), child_lvl, pos));
                }
                Ok(Some(page_lvl))
            }
            PageKind::Data | PageKind::DataV5 => {
                if !PREFETCH_ONLY {
                    for &pos in positions {
                        view.get_with(&keys[pos], |v| on_leaf(pos, Ok(v)));
                    }
                }
                Ok(None)
            }
            actual => Err(TreeError::Page(PageError::UnexpectedKind {
                expected: PageKind::Data,
                actual,
            })),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn route_cached_frontier<const PREFETCH_ONLY: bool, F>(
        page: &AlignedPage,
        parsed_branch: Option<&ParsedBranch>,
        page_ref: PageRef,
        expected_level: Option<u8>,
        positions: &[usize],
        keys: &[DbKey],
        next_routes: &mut Vec<(PageRef, u8, usize)>,
        on_leaf: &mut F,
    ) -> Result<Option<u8>, TreeError>
    where
        F: FnMut(usize, Result<Option<&[u8]>, TreeError>),
    {
        if let Some(branch) = parsed_branch {
            check_parsed_branch(branch, page_ref, expected_level)?;
            let level = branch.tree_level;
            let child_lvl = level - 1;
            for &pos in positions {
                next_routes.push((branch.child_for(page, &keys[pos]), child_lvl, pos));
            }
            return Ok(Some(level));
        }
        with_decoded_page::<true, _, _, _, _>(
            page,
            page_ref,
            expected_level,
            0,
            (next_routes, on_leaf),
            |fview, page_lvl, (next_routes, on_leaf)| {
                route_fanout_frontier::<PREFETCH_ONLY, _>(
                    fview,
                    page_lvl,
                    positions,
                    keys,
                    next_routes,
                    on_leaf,
                )
            },
            |view, page_lvl, (next_routes, on_leaf)| {
                route_kv_frontier::<PREFETCH_ONLY, _>(
                    view,
                    page_lvl,
                    positions,
                    keys,
                    next_routes,
                    on_leaf,
                )
            },
        )
        .map(|(r, _)| r)
    }

    while !frontier_pages.is_empty() {
        next_routes.clear();
        cold_work.clear();

        // If `PrefixJumpTable` seeded a mixed-level frontier (some keys jumped straight to leaf
        // `level == 0`, while boundary keys started at `level >= 1`), expand the higher-level
        // branches first so ALL cold leaves coalesce into ONE single `io_uring_enter` round!
        let has_branch_in_frontier = frontier_pages
            .iter()
            .any(|&(_, lvl, _, _)| lvl.is_none_or(|l| l > 0));

        // 1. Probe lock-free `UpperTreePinSnapshot` (for `level >= 2`) then S3-FIFO cache.
        for &(page_ref, expected_level, pos_start, pos_end) in &frontier_pages {
            let positions = &frontier_positions[pos_start..pos_end];
            if has_branch_in_frontier && expected_level == Some(0) {
                for &pos in positions {
                    next_routes.push((page_ref, 0, pos));
                }
                continue;
            }
            let ckey = cache_key(instance_id, page_ref);

            // Fast skip for already-cached leaf pages during prefetch (zero value decode!).
            if PREFETCH_ONLY && expected_level == Some(0) {
                if cache.contains(ckey) {
                    stats.cache_hits += 1;
                    stats.level_hits[0] += 1;
                    stats.tree_height_observed = stats.tree_height_observed.max(1);
                    continue;
                }
                stats.cache_misses += 1;
                cold_work.push((page_ref, Some(0), pos_start, pos_end));
                continue;
            }

            let hit = probe_upper_or_cache(
                cache,
                upper_snap,
                ckey,
                expected_level,
                |page, parsed_branch| {
                    route_cached_frontier::<PREFETCH_ONLY, _>(
                        page,
                        parsed_branch,
                        page_ref,
                        expected_level,
                        positions,
                        keys,
                        &mut next_routes,
                        &mut on_leaf,
                    )
                },
            );

            match hit {
                Some(Ok(Some(level))) => {
                    stats.cache_hits += 1;
                    stats.level_hits[(level as usize).min(7)] += 1;
                    stats.tree_height_observed =
                        stats.tree_height_observed.max(level.saturating_add(1));
                }
                Some(Ok(None)) => {
                    stats.cache_hits += 1;
                    stats.level_hits[0] += 1;
                    if stats.tree_height_observed == 0 {
                        stats.tree_height_observed = 1;
                    }
                }
                Some(Err(err)) => {
                    stats.cache_hits += 1;
                    if let Some(lvl) = expected_level {
                        stats.level_hits[(lvl as usize).min(7)] =
                            stats.level_hits[(lvl as usize).min(7)].saturating_add(1);
                        stats.tree_height_observed =
                            stats.tree_height_observed.max(lvl.saturating_add(1));
                    }
                    if !PREFETCH_ONLY {
                        for &pos in positions {
                            on_leaf(pos, Err(clone_tree_error(&err)));
                        }
                    }
                }
                None => {
                    stats.cache_misses += 1;
                    cold_work.push((page_ref, expected_level, pos_start, pos_end));
                }
            }
        }

        // 2. Issue ONE batched streaming `read_pages_streaming` wave for all cold misses at this
        // level (deduplicating adjacent identical physical `PageId`s so mixed `(root, None)` /
        // `(root, Some(lvl))` groups still issue only one disk read while validating each
        // `expected_level` independently) and progressively overlap CRC32C/decode/routing/admission
        // with in-flight NVMe tail latency!
        if !cold_work.is_empty() {
            stats.dependent_rounds += 1;
            page_ids.clear();
            pid_ranges.clear();
            let mut cw_scan = 0usize;
            while cw_scan < cold_work.len() {
                let pid = cold_work[cw_scan].0.id;
                let cw_start = cw_scan;
                while cw_scan < cold_work.len() && cold_work[cw_scan].0.id == pid {
                    cw_scan += 1;
                }
                page_ids.push(pid);
                pid_ranges.push((cw_start, cw_scan));
            }
            stats.pages_fetched += page_ids.len() as u64;
            delivered.clear();
            delivered.resize(page_ids.len(), false);

            type DeferredLeafOutcome = (usize, Result<Option<Vec<u8>>, TreeError>);
            let mut deferred_leaves: Vec<DeferredLeafOutcome> = Vec::new();
            let mut deferred_admits = DeferredCacheAdmits::new();
            let stream_res = store.read_pages_streaming(&page_ids, &mut |pid_idx, outcome| {
                if pid_idx >= page_ids.len() || delivered[pid_idx] {
                    return;
                }
                delivered[pid_idx] = true;
                let (cw_start, cw_end) = pid_ranges[pid_idx];
                let slice = &cold_work[cw_start..cw_end];
                let mut emit_leaf = |pos: usize, res: Result<Option<&[u8]>, TreeError>| {
                    if DEFER_CALLBACKS {
                        deferred_leaves.push((pos, res.map(|opt| opt.map(|b| b.to_vec()))));
                    } else {
                        on_leaf(pos, res);
                    }
                };
                let page = match outcome {
                    Ok(p) => p,
                    Err(io_err) => {
                        if let Some(lvl) = slice.iter().find_map(|c| c.1) {
                            stats.level_misses[(lvl as usize).min(7)] =
                                stats.level_misses[(lvl as usize).min(7)].saturating_add(1);
                            stats.tree_height_observed =
                                stats.tree_height_observed.max(lvl.saturating_add(1));
                        }
                        if !PREFETCH_ONLY {
                            for &(_, _, pos_start, pos_end) in slice {
                                for &pos in &frontier_positions[pos_start..pos_end] {
                                    emit_leaf(pos, Err(TreeError::Io(io_err.clone_kind())));
                                }
                            }
                        }
                        return;
                    }
                };
                let last_idx = slice.len() - 1;
                let mut page_opt = Some(page);
                let mut pid_obs_lvl: Option<u8> = None;
                for (rel_idx, &(page_ref, expected_level, pos_start, pos_end)) in
                    slice.iter().enumerate()
                {
                    let positions = &frontier_positions[pos_start..pos_end];
                    let page = if rel_idx == last_idx {
                        page_opt.take().unwrap()
                    } else {
                        Arc::clone(page_opt.as_ref().unwrap())
                    };
                    let routed = with_decoded_page::<false, _, _, _, _>(
                        &page,
                        page_ref,
                        expected_level,
                        max_next_id,
                        (&mut next_routes, &mut emit_leaf),
                        |fview, page_lvl, (next_routes, emit_leaf)| {
                            route_fanout_frontier::<PREFETCH_ONLY, _>(
                                fview,
                                page_lvl,
                                positions,
                                keys,
                                next_routes,
                                emit_leaf,
                            )
                        },
                        |view, page_lvl, (next_routes, emit_leaf)| {
                            route_kv_frontier::<PREFETCH_ONLY, _>(
                                view,
                                page_lvl,
                                positions,
                                keys,
                                next_routes,
                                emit_leaf,
                            )
                        },
                    )
                    .map(|(r, _)| r);
                    match routed {
                        Ok(Some(level)) => {
                            pid_obs_lvl = Some(pid_obs_lvl.map_or(level, |p| p.max(level)));
                            deferred_admits.admit(
                                cache,
                                cache_key(instance_id, page_ref),
                                page,
                                level,
                                false,
                            );
                        }
                        Ok(None) => {
                            pid_obs_lvl.get_or_insert(0);
                            deferred_admits.admit(
                                cache,
                                cache_key(instance_id, page_ref),
                                page,
                                0,
                                PIN_LEAVES,
                            );
                        }
                        Err(err) => {
                            if let Some(lvl) = expected_level {
                                pid_obs_lvl = Some(pid_obs_lvl.map_or(lvl, |p| p.max(lvl)));
                            }
                            if !PREFETCH_ONLY {
                                for &pos in positions {
                                    emit_leaf(pos, Err(clone_tree_error(&err)));
                                }
                            }
                        }
                    }
                }
                if let Some(lvl) = pid_obs_lvl {
                    stats.level_misses[(lvl as usize).min(7)] =
                        stats.level_misses[(lvl as usize).min(7)].saturating_add(1);
                    stats.tree_height_observed =
                        stats.tree_height_observed.max(lvl.saturating_add(1));
                }
            });
            deferred_admits.flush(cache);

            if DEFER_CALLBACKS {
                for (pos, res) in deferred_leaves.drain(..) {
                    match res {
                        Ok(Some(bytes)) => on_leaf(pos, Ok(Some(&bytes))),
                        Ok(None) => on_leaf(pos, Ok(None)),
                        Err(err) => on_leaf(pos, Err(err)),
                    }
                }
            }

            // Fail closed for any undelivered indices (batch-level I/O error or short custom store).
            let batch_err = stream_res.err();
            for (pid_idx, &was_delivered) in delivered.iter().enumerate() {
                if was_delivered {
                    continue;
                }
                let (cw_start, cw_end) = pid_ranges[pid_idx];
                let slice = &cold_work[cw_start..cw_end];
                if let Some(lvl) = slice.iter().find_map(|c| c.1) {
                    stats.level_misses[(lvl as usize).min(7)] =
                        stats.level_misses[(lvl as usize).min(7)].saturating_add(1);
                    stats.tree_height_observed =
                        stats.tree_height_observed.max(lvl.saturating_add(1));
                }
                if !PREFETCH_ONLY {
                    for &(page_ref, _, pos_start, pos_end) in slice {
                        for &pos in &frontier_positions[pos_start..pos_end] {
                            let io_err = match &batch_err {
                                Some(e) => e.clone_kind(),
                                None => IoError::UnexpectedEof {
                                    page_id: page_ref.id,
                                    got: 0,
                                },
                            };
                            on_leaf(pos, Err(TreeError::Io(io_err)));
                        }
                    }
                }
            }
        }

        // 3. Build next level frontier in-place sorted by PageId for sequential I/O coalescing.
        frontier_pages.clear();
        frontier_positions.clear();
        if !next_routes.is_empty() {
            next_routes.sort_unstable_by(|a, b| cmp_page_ref_lvl(a.0, a.1, b.0, b.1));
            let mut idx = 0usize;
            while idx < next_routes.len() {
                let (cur_ref, cur_lvl, _) = next_routes[idx];
                let start = frontier_positions.len();
                while idx < next_routes.len()
                    && next_routes[idx].0 == cur_ref
                    && next_routes[idx].1 == cur_lvl
                {
                    frontier_positions.push(next_routes[idx].2);
                    idx += 1;
                }
                frontier_pages.push((cur_ref, Some(cur_lvl), start, frontier_positions.len()));
            }
        }
    }

    stats
}

fn clone_tree_error(e: &TreeError) -> TreeError {
    match e {
        TreeError::Io(io) => TreeError::Io(io.clone_kind()),
        TreeError::Page(p) => TreeError::Page(p.clone()),
        TreeError::ValueTooLarge(n) => TreeError::ValueTooLarge(*n),
        TreeError::LevelMismatch { expected, actual } => TreeError::LevelMismatch {
            expected: *expected,
            actual: *actual,
        },
    }
}

// ============================================================================
// CoW B+ Tree Mutation Engine (ARCHITECTURE.md §3)
// ============================================================================

const UNDERFLOW_THRESHOLD: usize = PAGE_SIZE / 3; // 1365 bytes

type ScratchId = usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeHandle {
    Committed(PageRef),
    Dirty(ScratchId),
}

#[derive(Clone, Debug)]
enum MutableNode {
    Data {
        entries: Vec<(DbKey, Vec<u8>)>,
    },
    Branch {
        level: u8,
        leftmost: NodeHandle,
        entries: Vec<(DbKey, NodeHandle)>,
    },
}

impl MutableNode {
    fn encoded_bytes(&self, compact_v3: bool, compact_v5: bool, columnar_v6: bool) -> usize {
        match self {
            MutableNode::Data { entries } => {
                encoded_data_page_bytes_with_flags(compact_v5, columnar_v6, entries.len(), |i| {
                    (entries[i].0, entries[i].1.as_slice())
                })
            }
            MutableNode::Branch { entries, .. } => {
                encoded_branch_page_bytes_for_format(compact_v3, entries.len(), |i| entries[i].0)
            }
        }
    }

    fn is_underfull(&self, compact_v3: bool, compact_v5: bool, columnar_v6: bool) -> bool {
        self.encoded_bytes(compact_v3, compact_v5, columnar_v6) < UNDERFLOW_THRESHOLD
    }
}

struct CowTx<'a> {
    store: &'a dyn PageStore,
    cache: &'a S3FifoPageCache,
    max_next_id: PageId,
    compact_v3: bool,
    compact_v5: bool,
    columnar_v6: bool,
    pin_leaves: bool,
    /// True ONLY for crate-internal trusted `Database` checkpoints where `FlatAccount` and
    /// co-located `StateMerkleAnchor` updates are guaranteed synchronized and verified.
    /// Public raw tree mutation APIs keep `allow_staging = false` (canonical expansion & strict
    /// rejection of internal `ctag = 6` staging bytes).
    allow_staging: bool,
    /// Pre-batch committed subtree root & sorted ops slice for resolving rare off-page Format v6
    /// staging `ctag = 6` (`HashedSingleLeaf`) references after a page split or redistribution.
    staging_fallback_root: PageRef,
    staging_ops: &'a [(DbKey, &'a TreeOp)],
    has_staging_anchors: bool,
    scratch: Vec<Option<MutableNode>>,
    retired_pages: Vec<PageId>,
    metrics: MutationMetrics,
}

type BatchApplyOutput = (NodeHandle, Vec<(DbKey, NodeHandle)>, bool);

struct ChildBatchResult {
    child_idx: usize,
    new_child: NodeHandle,
    extra: Vec<(DbKey, NodeHandle)>,
    any_deleted: bool,
}

impl<'a> CowTx<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        store: &'a dyn PageStore,
        cache: &'a S3FifoPageCache,
        max_next_id: PageId,
        compact_v3: bool,
        compact_v5: bool,
        columnar_v6: bool,
        pin_leaves: bool,
        allow_staging: bool,
    ) -> Self {
        Self {
            store,
            cache,
            max_next_id,
            compact_v3,
            compact_v5,
            columnar_v6,
            pin_leaves,
            allow_staging,
            staging_fallback_root: PageRef::NULL,
            staging_ops: &[],
            has_staging_anchors: false,
            scratch: Vec::new(),
            retired_pages: Vec::new(),
            metrics: MutationMetrics::default(),
        }
    }

    /// Resolve a `FlatAccount` row for an off-page Format v6 staging `ctag = 6` singleton ref
    /// (checks sorted `staging_ops` first with last-op-wins, falling back to `staging_fallback_root`).
    fn resolve_staging_account(&self, key_bytes: &[u8; 32]) -> Result<Option<Vec<u8>>, TreeError> {
        let target = DbKey::flat_account(AccountHash(H256(*key_bytes)));
        if let Ok(mut idx) = self.staging_ops.binary_search_by_key(&target, |(k, _)| *k) {
            while idx + 1 < self.staging_ops.len() && self.staging_ops[idx + 1].0 == target {
                idx += 1;
            }
            return Ok(match self.staging_ops[idx].1 {
                TreeOp::Put(bytes) => Some(bytes.clone()),
                TreeOp::Delete => None,
            });
        }
        if self.staging_fallback_root.is_null() {
            return Ok(None);
        }
        point_get_with_jump_pinned(
            self.staging_fallback_root,
            self.max_next_id,
            &target,
            self.store,
            self.cache,
            None,
            false,
            |opt| opt.map(|b| b.to_vec()),
        )
    }

    /// Materialize ONLY off-page Format v6 staging `ctag = 6` singleton refs inside `entries` to
    /// canonical `ctag = 3`, keeping all on-page `ctag = 6` refs untouched so `encode_data_v5_page`
    /// emits 35-byte `ctag = 5` refs with ZERO Keccak-256!
    fn materialize_offpage_staging_anchors(
        &self,
        entries: &mut [(DbKey, Vec<u8>)],
    ) -> Result<bool, TreeError> {
        if !self.compact_v5 || !self.has_staging_anchors {
            return Ok(false);
        }
        let mut changed = false;
        let n = entries.len();
        for i in 0..n {
            if entries[i].0.tag != KeyTag::StateMerkleAnchor {
                continue;
            }
            if !anchor_has_staging_refs(&entries[i].1) {
                continue;
            }
            let rewritten = {
                let (left_and_cur, right) = entries.split_at(i + 1);
                let raw = left_and_cur[i].1.as_slice();
                materialize_offpage_staging_anchor(
                    raw,
                    |key_bytes| {
                        let target = DbKey::flat_account(AccountHash(H256(*key_bytes)));
                        right.binary_search_by_key(&target, |(k, _)| *k).is_ok()
                    },
                    |key_bytes| self.resolve_staging_account(key_bytes),
                )?
            };
            if let Some(new_val) = rewritten {
                entries[i].1 = new_val;
                changed = true;
            }
        }
        Ok(changed)
    }

    fn alloc_scratch(&mut self, node: MutableNode) -> ScratchId {
        let id = self.scratch.len();
        self.scratch.push(Some(node));
        id
    }

    fn free_scratch(&mut self, id: ScratchId) {
        self.scratch[id] = None;
    }

    fn read_committed_with<R, F>(&self, page_ref: PageRef, f: F) -> Result<R, TreeError>
    where
        F: FnOnce(&AlignedPage) -> Result<R, TreeError>,
    {
        let ckey = CacheKey {
            instance_id: self.store.instance_id(),
            page_id: page_ref.id,
            birth_generation: page_ref.birth_generation,
        };
        let mut f_opt = Some(f);
        if let Some(res) = self
            .cache
            .get_with(ckey, |page| (f_opt.take().unwrap())(page))
        {
            return res;
        }
        let batch = self.store.read_pages(&[page_ref.id])?;
        let page = take_single_outcome(batch, page_ref.id)?;
        let view = KvPageView::decode(&page, Some(page_ref), None, Some(self.max_next_id))?;
        let level = view.header.tree_level;
        match (f_opt.take().unwrap())(&page) {
            Ok(val) => {
                if level == 0 && self.pin_leaves {
                    self.cache.insert_arc_pinned_leaf(ckey, page);
                } else {
                    self.cache.insert_arc(ckey, page, level);
                }
                Ok(val)
            }
            Err(err) => {
                self.cache.frame_pool().push(page);
                Err(err)
            }
        }
    }

    fn read_committed(&self, page_ref: PageRef) -> Result<Arc<AlignedPage>, TreeError> {
        let ckey = CacheKey {
            instance_id: self.store.instance_id(),
            page_id: page_ref.id,
            birth_generation: page_ref.birth_generation,
        };
        if let Some(page) = self.cache.get(ckey) {
            return Ok(page);
        }
        let batch = self.store.read_pages(&[page_ref.id])?;
        let page = take_single_outcome(batch, page_ref.id)?;
        let view = KvPageView::decode(&page, Some(page_ref), None, Some(self.max_next_id))?;
        let level = view.header.tree_level;
        if level == 0 && self.pin_leaves {
            self.cache.insert_arc_pinned_leaf(ckey, Arc::clone(&page));
        } else {
            self.cache.insert_arc(ckey, Arc::clone(&page), level);
        }
        Ok(page)
    }

    /// Copy-on-write: convert a `Committed(PageRef)` to a writer-private `Dirty(ScratchId)`
    /// once, retiring the old `PageId` once. Already-dirty handles are reused in place.
    fn ensure_dirty(&mut self, handle: NodeHandle) -> Result<ScratchId, TreeError> {
        match handle {
            NodeHandle::Dirty(sid) => Ok(sid),
            NodeHandle::Committed(page_ref) => {
                let allow_staging = self.allow_staging
                    && self.compact_v5
                    && !self.staging_fallback_root.is_null();
                let max_next_id = self.max_next_id;
                let (node, has_staged) = self.read_committed_with(page_ref, |page| {
                    let view = KvPageView::from_verified_cached_checked(page, page_ref)?;
                    match view.header.kind {
                        PageKind::Data | PageKind::DataV5 => {
                            if view.header.kind == PageKind::DataV5 {
                                view.verify_local_singleton_hashes()?;
                            }
                            let (entries, has_staged) = if allow_staging {
                                view.to_data_entries_cow()
                            } else {
                                (view.to_data_entries(), false)
                            };
                            Ok((MutableNode::Data { entries }, has_staged))
                        }
                        PageKind::Branch | PageKind::BranchV3 => {
                            if view.header.aux_ref.id >= max_next_id {
                                return Err(TreeError::Page(PageError::PageRefOutOfBounds {
                                    page_ref: view.header.aux_ref,
                                    next_id: max_next_id,
                                }));
                            }
                            let mut branch_entries = Vec::with_capacity(view.len());
                            for (k, r) in view.to_branch_entries() {
                                if r.id >= max_next_id {
                                    return Err(TreeError::Page(PageError::PageRefOutOfBounds {
                                        page_ref: r,
                                        next_id: max_next_id,
                                    }));
                                }
                                branch_entries.push((k, NodeHandle::Committed(r)));
                            }
                            Ok((
                                MutableNode::Branch {
                                    level: view.header.tree_level,
                                    leftmost: NodeHandle::Committed(view.header.aux_ref),
                                    entries: branch_entries,
                                },
                                false,
                            ))
                        }
                        other => Err(TreeError::Page(PageError::UnexpectedKind {
                            expected: PageKind::Data,
                            actual: other,
                        })),
                    }
                })?;
                if has_staged {
                    self.has_staging_anchors = true;
                }
                self.retired_pages.push(page_ref.id);
                Ok(self.alloc_scratch(node))
            }
        }
    }

    /// Retire every committed page in a dropped subtree so zero pages leak.
    fn retire_subtree(&mut self, handle: NodeHandle) -> Result<(), TreeError> {
        match handle {
            NodeHandle::Dirty(sid) => {
                if let Some(node) = self.scratch[sid].take()
                    && let MutableNode::Branch {
                        leftmost, entries, ..
                    } = node
                {
                    self.retire_subtree(leftmost)?;
                    for (_, child) in entries {
                        self.retire_subtree(child)?;
                    }
                }
                Ok(())
            }
            NodeHandle::Committed(page_ref) => {
                let children = self.read_committed_with(page_ref, |page| {
                    let view = KvPageView::from_verified_cached_checked(page, page_ref)?;
                    if view.is_branch() {
                        let mut kids = Vec::with_capacity(view.len() + 1);
                        kids.push(view.header.aux_ref);
                        for i in 0..view.len() {
                            kids.push(view.child_ref_at(i));
                        }
                        Ok(kids)
                    } else {
                        Ok(Vec::new())
                    }
                })?;
                self.retired_pages.push(page_ref.id);
                for kid in children {
                    self.retire_subtree(NodeHandle::Committed(kid))?;
                }
                Ok(())
            }
        }
    }

    /// Apply a single put or delete, returning the resulting handle(s) for this subtree.
    /// More than one handle means this node split and produced `(fence, right_handle)` pairs.
    fn apply_op(
        &mut self,
        handle: NodeHandle,
        key: &DbKey,
        op: &TreeOp,
    ) -> Result<(NodeHandle, Vec<(DbKey, NodeHandle)>), TreeError> {
        let is_branch = match handle {
            NodeHandle::Dirty(sid) => matches!(self.scratch[sid], Some(MutableNode::Branch { .. })),
            NodeHandle::Committed(r) => self.read_committed_with(r, |page| {
                Ok(KvPageView::from_verified_cached_checked(page, r)?.is_branch())
            })?,
        };

        if !is_branch {
            // Leaf (DataPage) case
            match op {
                TreeOp::Delete => {
                    // Check if key actually exists before dirtying a committed leaf!
                    if let NodeHandle::Committed(r) = handle {
                        let missing = self.read_committed_with(r, |page| {
                            let view = KvPageView::from_verified_cached_checked(page, r)?;
                            if !view.is_data() {
                                return Err(TreeError::Page(PageError::UnexpectedKind {
                                    expected: PageKind::Data,
                                    actual: view.header.kind,
                                }));
                            }
                            Ok(view.get_with(key, |v| v.is_none()))
                        })?;
                        if missing {
                            return Ok((handle, Vec::new()));
                        }
                    }
                    let sid = self.ensure_dirty(handle)?;
                    if let Some(MutableNode::Data { entries }) = self.scratch[sid].as_mut()
                        && let Ok(idx) = entries.binary_search_by(|(k, _)| k.cmp(key))
                    {
                        entries.remove(idx);
                    }
                    Ok((NodeHandle::Dirty(sid), Vec::new()))
                }
                TreeOp::Put(val) => {
                    let single_size = encoded_data_page_bytes_with_flags(
                        self.compact_v5,
                        self.columnar_v6,
                        1,
                        |_| (*key, val.as_slice()),
                    );
                    if single_size > PAGE_SIZE {
                        return Err(TreeError::ValueTooLarge(val.len()));
                    }
                    let sid = self.ensure_dirty(handle)?;
                    let compact_v5 = self.compact_v5;
                    let columnar_v6 = self.columnar_v6;
                    let needs_split = {
                        let Some(MutableNode::Data { entries }) = self.scratch[sid].as_mut() else {
                            unreachable!();
                        };
                        match entries.binary_search_by(|(k, _)| k.cmp(key)) {
                            Ok(idx) => entries[idx].1 = val.clone(),
                            Err(idx) => entries.insert(idx, (*key, val.clone())),
                        }
                        encoded_data_page_bytes_with_flags(
                            compact_v5,
                            columnar_v6,
                            entries.len(),
                            |i| (entries[i].0, entries[i].1.as_slice()),
                        ) > PAGE_SIZE
                    };
                    if !needs_split {
                        return Ok((NodeHandle::Dirty(sid), Vec::new()));
                    }
                    let Some(MutableNode::Data { entries }) = self.scratch[sid].take() else {
                        unreachable!();
                    };
                    let chunks = split_data_entries_to_fit(entries, compact_v5, columnar_v6)?;
                    let split_count = chunks.len() - 1;
                    self.metrics.data_splits += split_count as u64;

                    let mut iter = chunks.into_iter();
                    let first = iter.next().unwrap();
                    let mut prev_last = first.last().unwrap().0;
                    self.scratch[sid] = Some(MutableNode::Data { entries: first });
                    let mut promoted = Vec::with_capacity(split_count);
                    for chunk in iter {
                        let fence = DbKey::shortest_fence(&prev_last, &chunk[0].0);
                        prev_last = chunk.last().unwrap().0;
                        let right_sid = self.alloc_scratch(MutableNode::Data { entries: chunk });
                        promoted.push((fence, NodeHandle::Dirty(right_sid)));
                    }
                    Ok((NodeHandle::Dirty(sid), promoted))
                }
            }
        } else {
            // Branch case: find target child without dirtying branch yet.
            let (child_idx, child_handle) = self.find_branch_child(handle, key)?;
            let (new_child, extra_children) = self.apply_op(child_handle, key, op)?;

            // If a committed child was completely untouched and didn't split, keep branch clean!
            // (An already-Dirty child may have been mutated in place by Delete and now need rebalancing.)
            if new_child == child_handle
                && extra_children.is_empty()
                && matches!(child_handle, NodeHandle::Committed(_))
            {
                return Ok((handle, Vec::new()));
            }

            let sid = self.ensure_dirty(handle)?;
            // Update child handle and insert any split promotions.
            {
                let Some(MutableNode::Branch {
                    leftmost, entries, ..
                }) = self.scratch[sid].as_mut()
                else {
                    unreachable!();
                };
                if child_idx == 0 {
                    *leftmost = new_child;
                } else {
                    entries[child_idx - 1].1 = new_child;
                }
                if !extra_children.is_empty() {
                    let insert_pos = child_idx;
                    for (offset, item) in extra_children.into_iter().enumerate() {
                        entries.insert(insert_pos + offset, item);
                    }
                }
            }

            // On delete, rebalance underfull child with adjacent sibling (preferring right).
            if matches!(op, TreeOp::Delete) {
                self.rebalance_child(sid, child_idx)?;
            }

            // Check if this branch now overflows and needs splitting.
            let overflows = self.scratch[sid].as_ref().unwrap().encoded_bytes(
                self.compact_v3,
                self.compact_v5,
                self.columnar_v6,
            ) > PAGE_SIZE;
            if !overflows {
                return Ok((NodeHandle::Dirty(sid), Vec::new()));
            }

            let Some(MutableNode::Branch {
                level,
                leftmost,
                entries,
            }) = self.scratch[sid].take()
            else {
                unreachable!();
            };
            let parts = split_branch_to_fit(leftmost, entries, self.compact_v3);
            self.metrics.branch_splits += (parts.len() - 1) as u64;

            let mut iter = parts.into_iter();
            let (_, first_left, first_entries) = iter.next().unwrap();
            self.scratch[sid] = Some(MutableNode::Branch {
                level,
                leftmost: first_left,
                entries: first_entries,
            });
            let mut promoted = Vec::new();
            for (prom_fence, r_left, r_entries) in iter {
                let r_sid = self.alloc_scratch(MutableNode::Branch {
                    level,
                    leftmost: r_left,
                    entries: r_entries,
                });
                promoted.push((prom_fence.unwrap(), NodeHandle::Dirty(r_sid)));
            }
            Ok((NodeHandle::Dirty(sid), promoted))
        }
    }

    /// Milestone 30: Range-partitioned sorted-batch CoW mutation descent.
    ///
    /// Visits every touched branch and leaf AT MOST ONCE per checkpoint, merges sorted `ops` into
    /// each touched leaf in ONE linear `O(N + M)` pass (eliminating `O(N * M)` `Vec::insert`
    /// memmoves and per-key `encoded_bytes` scans), and checks splits/rebalances ONCE per page!
    ///
    /// Precondition: `ops` is sorted in non-decreasing `DbKey` order (consecutive duplicate keys
    /// apply last-write-wins). Returns `(updated_handle, promoted_right_siblings, any_deleted)`.
    fn apply_ops_batch(
        &mut self,
        handle: NodeHandle,
        ops: &[(DbKey, &TreeOp)],
    ) -> Result<BatchApplyOutput, TreeError> {
        if ops.is_empty() {
            return Ok((handle, Vec::new(), false));
        }

        let is_branch = match handle {
            NodeHandle::Dirty(sid) => matches!(self.scratch[sid], Some(MutableNode::Branch { .. })),
            NodeHandle::Committed(r) => self.read_committed_with(r, |page| {
                Ok(KvPageView::from_verified_cached_checked(page, r)?.is_branch())
            })?,
        };

        if !is_branch {
            let compact_v5 = self.compact_v5;
            let columnar_v6 = self.columnar_v6;
            let mut all_deletes = true;
            for &(k, op) in ops {
                if let TreeOp::Put(val) = op {
                    all_deletes = false;
                    let single_size =
                        encoded_data_page_bytes_with_flags(compact_v5, columnar_v6, 1, |_| {
                            (k, val.as_slice())
                        });
                    if single_size > PAGE_SIZE {
                        return Err(TreeError::ValueTooLarge(val.len()));
                    }
                }
            }

            // Fast no-dirty check when every op in the batch is a Delete on a Committed leaf.
            if all_deletes && let NodeHandle::Committed(r) = handle {
                let any_exists = self.read_committed_with(r, |page| {
                    let view = KvPageView::from_verified_cached_checked(page, r)?;
                    if !view.is_data() {
                        return Err(TreeError::Page(PageError::UnexpectedKind {
                            expected: PageKind::Data,
                            actual: view.header.kind,
                        }));
                    }
                    let mut exists = false;
                    for &(k, _) in ops {
                        if view.get_with(&k, |v| v.is_some()) {
                            exists = true;
                            break;
                        }
                    }
                    Ok(exists)
                })?;
                if !any_exists {
                    return Ok((handle, Vec::new(), false));
                }
            }

            let sid = self.ensure_dirty(handle)?;
            let Some(MutableNode::Data {
                entries: old_entries,
            }) = self.scratch[sid].take()
            else {
                unreachable!();
            };

            // Linear O(N + M) sorted merge of `old_entries` and `ops` (last-op-wins on duplicates).
            let mut merged: Vec<(DbKey, Vec<u8>)> =
                Vec::with_capacity(old_entries.len().saturating_add(ops.len()));
            let mut old_iter = old_entries.into_iter().peekable();
            let mut op_idx = 0usize;
            let mut any_deleted = false;

            while op_idx < ops.len() {
                let k = ops[op_idx].0;
                // Advance to the last consecutive op for identical key `k`.
                let mut last_op = ops[op_idx].1;
                op_idx += 1;
                while op_idx < ops.len() && ops[op_idx].0 == k {
                    last_op = ops[op_idx].1;
                    op_idx += 1;
                }
                while let Some((ok, _)) = old_iter.peek() {
                    if *ok < k {
                        merged.push(old_iter.next().unwrap());
                    } else {
                        break;
                    }
                }
                let existed = if let Some((ok, _)) = old_iter.peek()
                    && *ok == k
                {
                    let _ = old_iter.next();
                    true
                } else {
                    false
                };
                match last_op {
                    TreeOp::Put(val) => merged.push((k, val.clone())),
                    TreeOp::Delete => {
                        if existed {
                            any_deleted = true;
                        }
                    }
                }
            }
            merged.extend(old_iter);
            self.materialize_offpage_staging_anchors(&mut merged)?;

            let needs_split =
                encoded_data_page_bytes_with_flags(compact_v5, columnar_v6, merged.len(), |i| {
                    (merged[i].0, merged[i].1.as_slice())
                }) > PAGE_SIZE;

            if !needs_split {
                self.scratch[sid] = Some(MutableNode::Data { entries: merged });
                return Ok((NodeHandle::Dirty(sid), Vec::new(), any_deleted));
            }

            let mut chunks: Vec<Vec<(DbKey, Vec<u8>)>> = Vec::new();
            let mut work = split_data_entries_to_fit(merged, compact_v5, columnar_v6)?;
            let mut w_idx = 0usize;
            while w_idx < work.len() {
                let mut chunk = std::mem::take(&mut work[w_idx]);
                w_idx += 1;
                let materialized = self.materialize_offpage_staging_anchors(&mut chunk)?;
                if materialized
                    && encoded_data_page_bytes_with_flags(
                        compact_v5,
                        columnar_v6,
                        chunk.len(),
                        |i| (chunk[i].0, chunk[i].1.as_slice()),
                    ) > PAGE_SIZE
                {
                    let sub = split_data_entries_to_fit(chunk, compact_v5, columnar_v6)?;
                    work.splice(w_idx..w_idx, sub);
                } else {
                    chunks.push(chunk);
                }
            }
            let split_count = chunks.len() - 1;
            self.metrics.data_splits += split_count as u64;

            let mut iter = chunks.into_iter();
            let first = iter.next().unwrap();
            let mut prev_last = first.last().unwrap().0;
            self.scratch[sid] = Some(MutableNode::Data { entries: first });
            let mut promoted = Vec::with_capacity(split_count);
            for chunk in iter {
                let fence = DbKey::shortest_fence(&prev_last, &chunk[0].0);
                prev_last = chunk.last().unwrap().0;
                let right_sid = self.alloc_scratch(MutableNode::Data { entries: chunk });
                promoted.push((fence, NodeHandle::Dirty(right_sid)));
            }
            return Ok((NodeHandle::Dirty(sid), promoted, any_deleted));
        }

        // Branch case: partition sorted `ops` across touched children in ONE pass WITHOUT dirtying
        // the branch yet (zero `to_branch_entries` allocation on committed clean reads!).
        let mut child_slices: Vec<(usize, NodeHandle, usize, usize)> = Vec::new();
        match handle {
            NodeHandle::Dirty(sid) => {
                let Some(MutableNode::Branch {
                    leftmost, entries, ..
                }) = self.scratch[sid].as_ref()
                else {
                    unreachable!();
                };
                let n = entries.len();
                let mut pos = 0usize;
                while pos < ops.len() {
                    let c_idx = entries.partition_point(|(k, _)| k <= &ops[pos].0);
                    let child = if c_idx == 0 {
                        *leftmost
                    } else {
                        entries[c_idx - 1].1
                    };
                    let end = if c_idx < n {
                        let fence = entries[c_idx].0;
                        pos + ops[pos..].partition_point(|(k, _)| *k < fence)
                    } else {
                        ops.len()
                    };
                    child_slices.push((c_idx, child, pos, end));
                    pos = end;
                }
            }
            NodeHandle::Committed(r) => {
                let max_next_id = self.max_next_id;
                self.read_committed_with(r, |page| {
                    let view = KvPageView::from_verified_cached_checked(page, r)?;
                    if !view.is_branch() {
                        return Err(TreeError::Page(PageError::UnexpectedKind {
                            expected: PageKind::Branch,
                            actual: view.header.kind,
                        }));
                    }
                    let n = view.len();
                    let mut pos = 0usize;
                    while pos < ops.len() {
                        let (c_idx, child_ref) = view.child_index_and_ref_for(&ops[pos].0);
                        if child_ref.id >= max_next_id {
                            return Err(TreeError::Page(PageError::PageRefOutOfBounds {
                                page_ref: child_ref,
                                next_id: max_next_id,
                            }));
                        }
                        let end = if c_idx < n {
                            let fence = view.key_at(c_idx);
                            pos + ops[pos..].partition_point(|(k, _)| *k < fence)
                        } else {
                            ops.len()
                        };
                        child_slices.push((c_idx, NodeHandle::Committed(child_ref), pos, end));
                        pos = end;
                    }
                    Ok(())
                })?;
            }
        }

        // Recurse into each touched child ONCE in strictly ascending `c_idx` order.
        let mut results: Vec<ChildBatchResult> = Vec::with_capacity(child_slices.len());
        let mut any_changed = false;
        let mut branch_any_deleted = false;
        let mut total_promoted = 0usize;
        for (c_idx, orig_child, start, end) in child_slices {
            let (new_child, extra, child_del) =
                self.apply_ops_batch(orig_child, &ops[start..end])?;
            if child_del {
                branch_any_deleted = true;
            }
            if new_child != orig_child
                || !extra.is_empty()
                || !matches!(orig_child, NodeHandle::Committed(_))
            {
                any_changed = true;
            }
            total_promoted += extra.len();
            results.push(ChildBatchResult {
                child_idx: c_idx,
                new_child,
                extra,
                any_deleted: child_del,
            });
        }

        if !any_changed {
            return Ok((handle, Vec::new(), false));
        }

        let sid = self.ensure_dirty(handle)?;
        // Single-pass branch rebuild applying ALL child updates & split promotions cleanly.
        let mut rebalance_indices: Vec<usize> = Vec::new();
        {
            let Some(MutableNode::Branch {
                leftmost, entries, ..
            }) = self.scratch[sid].as_mut()
            else {
                unreachable!();
            };
            let old_entries = std::mem::take(entries);
            let mut new_entries = Vec::with_capacity(old_entries.len() + total_promoted);
            let mut res_iter = results.into_iter().peekable();

            // Child 0 (`leftmost`).
            if res_iter.peek().is_some_and(|r| r.child_idx == 0) {
                let r = res_iter.next().unwrap();
                *leftmost = r.new_child;
                let extra_len = r.extra.len();
                new_entries.extend(r.extra);
                if r.any_deleted {
                    for idx in 0..=extra_len {
                        rebalance_indices.push(idx);
                    }
                }
            }
            // Children 1..=old_entries.len().
            for (i, (fence, orig_child)) in old_entries.into_iter().enumerate() {
                let c_idx = i + 1;
                if res_iter.peek().is_some_and(|r| r.child_idx == c_idx) {
                    let r = res_iter.next().unwrap();
                    let new_child_idx = new_entries.len() + 1;
                    new_entries.push((fence, r.new_child));
                    let extra_len = r.extra.len();
                    new_entries.extend(r.extra);
                    if r.any_deleted {
                        for off in 0..=extra_len {
                            rebalance_indices.push(new_child_idx + off);
                        }
                    }
                } else {
                    new_entries.push((fence, orig_child));
                }
            }
            *entries = new_entries;
        }

        // Rebalance any children that experienced deletes, strictly right-to-left so merges/borrows
        // never invalidate earlier child indices.
        for r_idx in rebalance_indices.into_iter().rev() {
            if self.branch_entry_count(sid) == 0 {
                break;
            }
            let cur = r_idx.min(self.branch_entry_count(sid));
            self.rebalance_child(sid, cur)?;
        }

        // Check branch overflow ONCE after all child updates & rebalances.
        let overflows = self.scratch[sid].as_ref().unwrap().encoded_bytes(
            self.compact_v3,
            self.compact_v5,
            self.columnar_v6,
        ) > PAGE_SIZE;
        if !overflows {
            return Ok((NodeHandle::Dirty(sid), Vec::new(), branch_any_deleted));
        }

        let Some(MutableNode::Branch {
            level,
            leftmost,
            entries,
        }) = self.scratch[sid].take()
        else {
            unreachable!();
        };
        let parts = split_branch_to_fit(leftmost, entries, self.compact_v3);
        self.metrics.branch_splits += (parts.len() - 1) as u64;

        let mut iter = parts.into_iter();
        let (_, first_left, first_entries) = iter.next().unwrap();
        self.scratch[sid] = Some(MutableNode::Branch {
            level,
            leftmost: first_left,
            entries: first_entries,
        });
        let mut promoted = Vec::new();
        for (prom_fence, r_left, r_entries) in iter {
            let r_sid = self.alloc_scratch(MutableNode::Branch {
                level,
                leftmost: r_left,
                entries: r_entries,
            });
            promoted.push((prom_fence.unwrap(), NodeHandle::Dirty(r_sid)));
        }
        Ok((NodeHandle::Dirty(sid), promoted, branch_any_deleted))
    }

    /// Apply a sorted batch of operations to a subtree root, growing as many parent branch levels
    /// as needed (handling arbitrarily large batches!) and collapsing any degenerate root.
    fn apply_ops_batch_root(
        &mut self,
        root: NodeHandle,
        ops: &[(DbKey, &TreeOp)],
    ) -> Result<NodeHandle, TreeError> {
        let (mut cur, mut promoted, _) = self.apply_ops_batch(root, ops)?;
        while !promoted.is_empty() {
            let child_level = match cur {
                NodeHandle::Dirty(sid) => match self.scratch[sid].as_ref().unwrap() {
                    MutableNode::Data { .. } => 0,
                    MutableNode::Branch { level, .. } => *level,
                },
                NodeHandle::Committed(r) => self.read_committed_with(r, |page| {
                    Ok(KvPageView::from_verified_cached_checked(page, r)?
                        .header
                        .tree_level)
                })?,
            };
            let new_branch = MutableNode::Branch {
                level: child_level + 1,
                leftmost: cur,
                entries: promoted,
            };
            if new_branch.encoded_bytes(self.compact_v3, self.compact_v5, self.columnar_v6)
                <= PAGE_SIZE
            {
                let new_sid = self.alloc_scratch(new_branch);
                cur = NodeHandle::Dirty(new_sid);
                promoted = Vec::new();
            } else {
                let MutableNode::Branch {
                    level,
                    leftmost,
                    entries,
                } = new_branch
                else {
                    unreachable!();
                };
                let parts = split_branch_to_fit(leftmost, entries, self.compact_v3);
                self.metrics.branch_splits += (parts.len() - 1) as u64;
                let mut iter = parts.into_iter();
                let (_, first_left, first_entries) = iter.next().unwrap();
                let left_sid = self.alloc_scratch(MutableNode::Branch {
                    level,
                    leftmost: first_left,
                    entries: first_entries,
                });
                cur = NodeHandle::Dirty(left_sid);
                let mut next_promoted = Vec::new();
                for (prom_fence, r_left, r_entries) in iter {
                    let r_sid = self.alloc_scratch(MutableNode::Branch {
                        level,
                        leftmost: r_left,
                        entries: r_entries,
                    });
                    next_promoted.push((prom_fence.unwrap(), NodeHandle::Dirty(r_sid)));
                }
                promoted = next_promoted;
            }
        }
        self.collapse_root(cur)
    }

    /// Delete all keys in inclusive range `[lo, hi]`.
    fn apply_range_delete(
        &mut self,
        handle: NodeHandle,
        lo: &DbKey,
        hi: &DbKey,
    ) -> Result<NodeHandle, TreeError> {
        let is_branch = match handle {
            NodeHandle::Dirty(sid) => matches!(self.scratch[sid], Some(MutableNode::Branch { .. })),
            NodeHandle::Committed(r) => self.read_committed_with(r, |page| {
                Ok(KvPageView::from_verified_cached_checked(page, r)?.is_branch())
            })?,
        };

        if !is_branch {
            // Check if leaf has any key in [lo, hi] before dirtying!
            let has_hit = match handle {
                NodeHandle::Committed(r) => self.read_committed_with(r, |page| {
                    let view = KvPageView::from_verified_cached_checked(page, r)?;
                    if !view.is_data() {
                        return Err(TreeError::Page(PageError::UnexpectedKind {
                            expected: PageKind::Data,
                            actual: view.header.kind,
                        }));
                    }
                    if view.is_empty() {
                        Ok(false)
                    } else {
                        let first = view.key_at(0);
                        let last = view.key_at(view.len() - 1);
                        Ok(last >= *lo && first <= *hi)
                    }
                })?,
                NodeHandle::Dirty(sid) => {
                    let Some(MutableNode::Data { entries }) = self.scratch[sid].as_ref() else {
                        unreachable!();
                    };
                    entries.iter().any(|(k, _)| k >= lo && k <= hi)
                }
            };
            if !has_hit {
                return Ok(handle);
            }
            let sid = self.ensure_dirty(handle)?;
            if let Some(MutableNode::Data { entries }) = self.scratch[sid].as_mut() {
                entries.retain(|(k, _)| k < lo || k > hi);
            }
            return Ok(NodeHandle::Dirty(sid));
        }

        // Branch: determine which children overlap [lo, hi].
        let (_leftmost, entries) = self.read_branch_layout(handle)?;
        let num_children = 1 + entries.len();
        let mut overlapping: Vec<(usize, bool)> = Vec::new();
        for c in 0..num_children {
            let child_min = if c == 0 { None } else { Some(entries[c - 1].0) };
            let child_max_excl = if c < entries.len() {
                Some(entries[c].0)
            } else {
                None
            };
            // Overlap check: child range is [child_min, child_max_excl)
            let overlaps_lo = match child_max_excl {
                Some(mx) => mx > *lo,
                None => true,
            };
            let overlaps_hi = match child_min {
                Some(mn) => mn <= *hi,
                None => true,
            };
            if overlaps_lo && overlaps_hi {
                // Strictly contained inside [lo, hi] iff child_min >= lo AND child_max_excl <= hi?
                // Careful: child_max_excl <= hi means every key < child_max_excl is < hi <= hi!
                let fully_inside = matches!((child_min, child_max_excl), (Some(mn), Some(mx)) if mn >= *lo && mx <= *hi);
                overlapping.push((c, fully_inside));
            }
        }
        if overlapping.is_empty() {
            return Ok(handle);
        }

        let sid = self.ensure_dirty(handle)?;
        // Pass 1 (right-to-left): drop fully-contained subtrees or recurse into partial children
        // without merging siblings yet so `fully_inside` bounds remain exact.
        let min_c = overlapping.first().map(|(c, _)| *c).unwrap_or(0);
        let max_c = overlapping.last().map(|(c, _)| *c).unwrap_or(0);
        for (c, fully_inside) in overlapping.into_iter().rev() {
            let child_handle = self.get_branch_child(sid, c);
            if fully_inside && self.branch_entry_count(sid) > 0 {
                self.retire_subtree(child_handle)?;
                self.remove_branch_child(sid, c);
            } else {
                let updated = self.apply_range_delete(child_handle, lo, hi)?;
                self.set_branch_child(sid, c, updated);
            }
        }
        // Pass 2 (right-to-left): rebalance any empty or underfull surviving children in the touched span.
        let mut idx = max_c.min(self.branch_entry_count(sid));
        loop {
            if self.branch_entry_count(sid) == 0 {
                break;
            }
            let cur = idx.min(self.branch_entry_count(sid));
            self.rebalance_child(sid, cur)?;
            if cur <= min_c || cur == 0 {
                break;
            }
            idx = cur - 1;
        }
        Ok(NodeHandle::Dirty(sid))
    }

    fn find_branch_child(
        &self,
        handle: NodeHandle,
        key: &DbKey,
    ) -> Result<(usize, NodeHandle), TreeError> {
        match handle {
            NodeHandle::Dirty(sid) => {
                let Some(MutableNode::Branch {
                    leftmost, entries, ..
                }) = self.scratch[sid].as_ref()
                else {
                    unreachable!();
                };
                let idx = entries.partition_point(|(k, _)| k <= key);
                if idx == 0 {
                    Ok((0, *leftmost))
                } else {
                    Ok((idx, entries[idx - 1].1))
                }
            }
            NodeHandle::Committed(r) => self.read_committed_with(r, |page| {
                let view = KvPageView::from_verified_cached_checked(page, r)?;
                if !view.is_branch() {
                    return Err(TreeError::Page(PageError::UnexpectedKind {
                        expected: PageKind::Branch,
                        actual: view.header.kind,
                    }));
                }
                let (idx, child_ref) = view.child_index_and_ref_for(key);
                Ok((idx, NodeHandle::Committed(child_ref)))
            }),
        }
    }

    fn read_branch_layout(
        &self,
        handle: NodeHandle,
    ) -> Result<(NodeHandle, Vec<(DbKey, NodeHandle)>), TreeError> {
        match handle {
            NodeHandle::Dirty(sid) => {
                let Some(MutableNode::Branch {
                    leftmost, entries, ..
                }) = self.scratch[sid].as_ref()
                else {
                    unreachable!();
                };
                Ok((*leftmost, entries.clone()))
            }
            NodeHandle::Committed(r) => self.read_committed_with(r, |page| {
                let view = KvPageView::from_verified_cached_checked(page, r)?;
                if !view.is_branch() {
                    return Err(TreeError::Page(PageError::UnexpectedKind {
                        expected: PageKind::Branch,
                        actual: view.header.kind,
                    }));
                }
                Ok((
                    NodeHandle::Committed(view.header.aux_ref),
                    view.to_branch_entries()
                        .into_iter()
                        .map(|(k, cr)| (k, NodeHandle::Committed(cr)))
                        .collect(),
                ))
            }),
        }
    }

    fn branch_entry_count(&self, sid: ScratchId) -> usize {
        let Some(MutableNode::Branch { entries, .. }) = self.scratch[sid].as_ref() else {
            unreachable!();
        };
        entries.len()
    }

    fn get_branch_child(&self, sid: ScratchId, child_idx: usize) -> NodeHandle {
        let Some(MutableNode::Branch {
            leftmost, entries, ..
        }) = self.scratch[sid].as_ref()
        else {
            unreachable!();
        };
        if child_idx == 0 {
            *leftmost
        } else {
            entries[child_idx - 1].1
        }
    }

    fn set_branch_child(&mut self, sid: ScratchId, child_idx: usize, h: NodeHandle) {
        let Some(MutableNode::Branch {
            leftmost, entries, ..
        }) = self.scratch[sid].as_mut()
        else {
            unreachable!();
        };
        if child_idx == 0 {
            *leftmost = h;
        } else {
            entries[child_idx - 1].1 = h;
        }
    }

    fn remove_branch_child(&mut self, sid: ScratchId, child_idx: usize) {
        let Some(MutableNode::Branch {
            leftmost, entries, ..
        }) = self.scratch[sid].as_mut()
        else {
            unreachable!();
        };
        if child_idx == 0 {
            let (_, new_left) = entries.remove(0);
            *leftmost = new_left;
        } else {
            entries.remove(child_idx - 1);
        }
    }

    fn node_is_empty(&self, handle: NodeHandle) -> Result<bool, TreeError> {
        match handle {
            NodeHandle::Dirty(sid) => Ok(match self.scratch[sid].as_ref().unwrap() {
                MutableNode::Data { entries } => entries.is_empty(),
                MutableNode::Branch { .. } => false,
            }),
            NodeHandle::Committed(r) => self.read_committed_with(r, |page| {
                let view = KvPageView::from_verified_cached_checked(page, r)?;
                Ok(view.is_data() && view.is_empty())
            }),
        }
    }

    fn node_is_underfull(&self, handle: NodeHandle) -> Result<bool, TreeError> {
        match handle {
            NodeHandle::Dirty(sid) => Ok(self.scratch[sid]
                .as_ref()
                .unwrap()
                .is_underfull(self.compact_v3, self.compact_v5, self.columnar_v6)),
            NodeHandle::Committed(r) => self.read_committed_with(r, |page| {
                let view = KvPageView::from_verified_cached_checked(page, r)?;
                Ok(view.occupied_bytes() < UNDERFLOW_THRESHOLD)
            }),
        }
    }

    /// Rebalance an underfull or empty child at `child_idx` inside branch `parent_sid`,
    /// preferring the right sibling, merging if combined fits or redistributing otherwise.
    fn rebalance_child(
        &mut self,
        parent_sid: ScratchId,
        child_idx: usize,
    ) -> Result<(), TreeError> {
        let num_entries = self.branch_entry_count(parent_sid);
        if num_entries == 0 {
            return Ok(());
        }
        let child = self.get_branch_child(parent_sid, child_idx);

        // Drop empty data child immediately if parent has other children.
        if self.node_is_empty(child)? {
            self.retire_subtree(child)?;
            self.remove_branch_child(parent_sid, child_idx);
            self.metrics.merges += 1;
            return Ok(());
        }

        if !self.node_is_underfull(child)? {
            return Ok(());
        }

        // Choose adjacent sibling: prefer right, fallback to left.
        let (left_idx, right_idx, sep_idx) = if child_idx < num_entries {
            (child_idx, child_idx + 1, child_idx)
        } else {
            (child_idx - 1, child_idx, child_idx - 1)
        };

        let left_h = self.get_branch_child(parent_sid, left_idx);
        let right_h = self.get_branch_child(parent_sid, right_idx);
        let left_sid = self.ensure_dirty(left_h)?;
        let right_sid = self.ensure_dirty(right_h)?;
        self.set_branch_child(parent_sid, left_idx, NodeHandle::Dirty(left_sid));
        self.set_branch_child(parent_sid, right_idx, NodeHandle::Dirty(right_sid));

        let is_data = matches!(self.scratch[left_sid], Some(MutableNode::Data { .. }));
        if is_data {
            let Some(MutableNode::Data { entries: mut l_ent }) = self.scratch[left_sid].take()
            else {
                unreachable!();
            };
            let Some(MutableNode::Data { entries: r_ent }) = self.scratch[right_sid].take() else {
                unreachable!();
            };
            let orig_left_len = l_ent.len();
            l_ent.extend(r_ent);

            let combined_size = encoded_data_page_bytes_with_flags(
                self.compact_v5,
                self.columnar_v6,
                l_ent.len(),
                |i| (l_ent[i].0, l_ent[i].1.as_slice()),
            );
            if combined_size <= PAGE_SIZE {
                // Merge into left, discard right, drop separator in parent.
                self.scratch[left_sid] = Some(MutableNode::Data { entries: l_ent });
                self.free_scratch(right_sid);
                self.remove_branch_child(parent_sid, right_idx);
                self.metrics.merges += 1;
            } else if let Some(split_at) =
                find_best_data_split(&l_ent, self.compact_v5, self.columnar_v6)
            {
                let mut right_entries = l_ent.split_off(split_at);
                self.materialize_offpage_staging_anchors(&mut l_ent)?;
                self.materialize_offpage_staging_anchors(&mut right_entries)?;
                let new_fence =
                    DbKey::shortest_fence(&l_ent.last().unwrap().0, &right_entries[0].0);
                self.scratch[left_sid] = Some(MutableNode::Data { entries: l_ent });
                self.scratch[right_sid] = Some(MutableNode::Data {
                    entries: right_entries,
                });
                if let Some(MutableNode::Branch { entries, .. }) = self.scratch[parent_sid].as_mut()
                {
                    entries[sep_idx].0 = new_fence;
                }
                self.metrics.redistributions += 1;
            } else {
                // Restore original valid split if no better 2-page redistribution exists.
                let mut right_entries = l_ent.split_off(orig_left_len);
                self.materialize_offpage_staging_anchors(&mut l_ent)?;
                self.materialize_offpage_staging_anchors(&mut right_entries)?;
                let new_fence =
                    DbKey::shortest_fence(&l_ent.last().unwrap().0, &right_entries[0].0);
                self.scratch[left_sid] = Some(MutableNode::Data { entries: l_ent });
                self.scratch[right_sid] = Some(MutableNode::Data {
                    entries: right_entries,
                });
                if let Some(MutableNode::Branch { entries, .. }) = self.scratch[parent_sid].as_mut()
                {
                    entries[sep_idx].0 = new_fence;
                }
            }
        } else {
            // Branch merge / redistribution: reinsert intervening parent fence!
            let sep_fence = {
                let Some(MutableNode::Branch { entries, .. }) = self.scratch[parent_sid].as_ref()
                else {
                    unreachable!();
                };
                entries[sep_idx].0
            };
            let Some(MutableNode::Branch {
                level,
                leftmost: l_left,
                entries: mut l_ent,
            }) = self.scratch[left_sid].take()
            else {
                unreachable!();
            };
            let Some(MutableNode::Branch {
                leftmost: r_left,
                entries: r_ent,
                ..
            }) = self.scratch[right_sid].take()
            else {
                unreachable!();
            };

            let merge_seam_idx = l_ent.len() + 1;
            l_ent.push((sep_fence, r_left));
            l_ent.extend(r_ent);
            let combined_size =
                encoded_branch_page_bytes_for_format(self.compact_v3, l_ent.len(), |i| l_ent[i].0);
            if combined_size <= PAGE_SIZE {
                self.scratch[left_sid] = Some(MutableNode::Branch {
                    level,
                    leftmost: l_left,
                    entries: l_ent,
                });
                self.free_scratch(right_sid);
                self.remove_branch_child(parent_sid, right_idx);
                self.metrics.merges += 1;
                // Codex Astra P1 fix: when two branches that each retained an empty/underfull
                // leaf merge into `left_sid`, rebalance at the seam so multi-level delete-all
                // collapses all empty leaves down to a single empty leaf (and FanOut NULL)!
                if self.branch_entry_count(left_sid) > 0 {
                    let seam = merge_seam_idx.min(self.branch_entry_count(left_sid));
                    self.rebalance_child(left_sid, seam)?;
                }
            } else if let Some(pivot) = find_best_branch_split(&l_ent, self.compact_v3) {
                let mut right_entries = l_ent.split_off(pivot);
                let (prom_fence, new_r_left) = right_entries.remove(0);
                self.scratch[left_sid] = Some(MutableNode::Branch {
                    level,
                    leftmost: l_left,
                    entries: l_ent,
                });
                self.scratch[right_sid] = Some(MutableNode::Branch {
                    level,
                    leftmost: new_r_left,
                    entries: right_entries,
                });
                if let Some(MutableNode::Branch { entries, .. }) = self.scratch[parent_sid].as_mut()
                {
                    entries[sep_idx].0 = prom_fence;
                }
                self.metrics.redistributions += 1;
            } else {
                // Cannot split further cleanly; leave split around midpoint.
                let mid = (l_ent.len() / 2).max(1);
                let mut right_entries = l_ent.split_off(mid);
                let (prom_fence, new_r_left) = right_entries.remove(0);
                self.scratch[left_sid] = Some(MutableNode::Branch {
                    level,
                    leftmost: l_left,
                    entries: l_ent,
                });
                self.scratch[right_sid] = Some(MutableNode::Branch {
                    level,
                    leftmost: new_r_left,
                    entries: right_entries,
                });
                if let Some(MutableNode::Branch { entries, .. }) = self.scratch[parent_sid].as_mut()
                {
                    entries[sep_idx].0 = prom_fence;
                }
            }
        }
        Ok(())
    }

    /// Collapse any one-child branch root until root is either a leaf or has >= 2 children.
    fn collapse_root(&mut self, mut root: NodeHandle) -> Result<NodeHandle, TreeError> {
        while let NodeHandle::Dirty(sid) = root {
            let collapse_to = match self.scratch[sid].as_ref().unwrap() {
                MutableNode::Branch {
                    leftmost, entries, ..
                } if entries.is_empty() => Some(*leftmost),
                _ => None,
            };
            if let Some(child) = collapse_to {
                self.free_scratch(sid);
                self.metrics.root_collapses += 1;
                root = child;
            } else {
                break;
            }
        }
        Ok(root)
    }

    /// Plan bottom-up PageId allocation for every reachable dirty node without encoding yet.
    ///
    /// When `lifetime_partition` is `true` (normal CoW checkpoints), applies PVLDB '26 hot/cold
    /// physical LBA grouping by deathtime: `BranchPage`s and anchor/trie-bearing `DataPage`s draw
    /// from `PageLifetime::Hot`, while pure `FlatAccount`/`FlatStorage` leaves draw from
    /// `PageLifetime::Cold`. Online compaction sets `lifetime_partition = false` to maximize
    /// low-hole tail packing and physical file truncation.
    fn plan_finalize(
        &mut self,
        handle: NodeHandle,
        allocator: &mut EpochAllocator,
        new_gen: u64,
        safe_floor: u64,
        pending: &mut Vec<PendingEncode>,
        lifetime_partition: bool,
    ) -> PageRef {
        match handle {
            NodeHandle::Committed(r) => r,
            NodeHandle::Dirty(sid) => {
                let node = self.scratch[sid].take().expect("dirty scratch present");
                match node {
                    MutableNode::Data { entries } => {
                        let pid = if lifetime_partition {
                            let is_hot = entries.iter().any(|(k, _)| {
                                matches!(
                                    k.tag,
                                    KeyTag::StateMerkleAnchor
                                        | KeyTag::StorageMerkleAnchor
                                        | KeyTag::StateNode
                                        | KeyTag::StorageNode
                                )
                            });
                            let lt = if is_hot {
                                PageLifetime::Hot
                            } else {
                                PageLifetime::Cold
                            };
                            allocator.alloc_one_with_lifetime(safe_floor, lt)
                        } else {
                            allocator.alloc_one(safe_floor)
                        };
                        let own_ref = PageRef::new(pid, new_gen);
                        pending.push(PendingEncode::Data { own_ref, entries });
                        own_ref
                    }
                    MutableNode::Branch {
                        level,
                        leftmost,
                        entries,
                    } => {
                        let new_leftmost = self.plan_finalize(
                            leftmost,
                            allocator,
                            new_gen,
                            safe_floor,
                            pending,
                            lifetime_partition,
                        );
                        let mut new_entries = Vec::with_capacity(entries.len());
                        for (k, child) in entries {
                            let cr = self.plan_finalize(
                                child,
                                allocator,
                                new_gen,
                                safe_floor,
                                pending,
                                lifetime_partition,
                            );
                            new_entries.push((k, cr));
                        }
                        let pid = if lifetime_partition {
                            allocator.alloc_one_with_lifetime(safe_floor, PageLifetime::Hot)
                        } else {
                            allocator.alloc_one(safe_floor)
                        };
                        let own_ref = PageRef::new(pid, new_gen);
                        pending.push(PendingEncode::Branch {
                            level,
                            own_ref,
                            leftmost: new_leftmost,
                            entries: new_entries,
                        });
                        own_ref
                    }
                }
            }
        }
    }

    /// Finalize every reachable dirty node bottom-up, allocating PageIds deterministically and
    /// encoding 4 KiB pages + CRC32C checksums in parallel for large checkpoints.
    #[allow(clippy::too_many_arguments)]
    fn finalize(
        &mut self,
        handle: NodeHandle,
        allocator: &mut EpochAllocator,
        new_gen: u64,
        safe_floor: u64,
        dirty_pages: &mut Vec<(PageId, AlignedPage)>,
        new_leaf_spans: &mut Vec<DeltaLeafSpan>,
        lifetime_partition: bool,
    ) -> Result<PageRef, TreeError> {
        let mut pending = Vec::new();
        let root_ref = self.plan_finalize(
            handle,
            allocator,
            new_gen,
            safe_floor,
            &mut pending,
            lifetime_partition,
        );
        if pending.is_empty() {
            return Ok(root_ref);
        }

        if !self.pin_leaves {
            for item in &pending {
                if new_leaf_spans.len() >= crate::leaf_dir::MAX_DELTA_LEAF_SPANS {
                    break;
                }
                if let PendingEncode::Data { own_ref, entries } = item
                    && let (Some((first_key, _)), Some((last_key, _))) =
                        (entries.first(), entries.last())
                {
                    new_leaf_spans.push(DeltaLeafSpan {
                        first_key: *first_key,
                        last_key: *last_key,
                        page_ref: *own_ref,
                    });
                }
            }
        }

        let compact_v3 = self.compact_v3;
        let compact_v5 = self.compact_v5;
        let columnar_v6 = self.columnar_v6;
        let allow_staging = self.allow_staging;
        const PARALLEL_ENCODE_THRESHOLD: usize = 64;
        let encode_one = |item: &PendingEncode| -> Result<(PageId, AlignedPage), TreeError> {
            match item {
                PendingEncode::Data { own_ref, entries } => {
                    let slice_entries: Vec<(DbKey, &[u8])> =
                        entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
                    let page = if allow_staging {
                        encode_data_page_for_format_cow(
                            compact_v5,
                            columnar_v6,
                            *own_ref,
                            &slice_entries,
                        )?
                    } else {
                        encode_data_page_with_flags(
                            compact_v5,
                            columnar_v6,
                            false,
                            *own_ref,
                            &slice_entries,
                        )?
                    };
                    Ok((own_ref.id, page))
                }
                PendingEncode::Branch {
                    level,
                    own_ref,
                    leftmost,
                    entries,
                } => {
                    let page = encode_branch_page_for_format(
                        compact_v3, *level, *own_ref, *leftmost, entries,
                    )?;
                    Ok((own_ref.id, page))
                }
            }
        };

        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8);

        if pending.len() >= PARALLEL_ENCODE_THRESHOLD && threads > 1 {
            let chunk_size = pending.len().div_ceil(threads);
            let chunk_results: Vec<Result<Vec<(PageId, AlignedPage)>, TreeError>> =
                std::thread::scope(|s| {
                    let handles: Vec<_> = pending
                        .chunks(chunk_size)
                        .map(|chunk| {
                            s.spawn(move || {
                                let mut out = Vec::with_capacity(chunk.len());
                                for item in chunk {
                                    out.push(encode_one(item)?);
                                }
                                Ok(out)
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
            dirty_pages.reserve(pending.len());
            for chunk_res in chunk_results {
                dirty_pages.extend(chunk_res?);
            }
        } else {
            dirty_pages.reserve(pending.len());
            for item in &pending {
                dirty_pages.push(encode_one(item)?);
            }
        }

        // Sort dirty pages ascending by PageId to maximize `io_uring` 64 KiB WriteFixed coalescing.
        dirty_pages.sort_unstable_by_key(|(pid, _)| *pid);
        Ok(root_ref)
    }
}

enum PendingEncode {
    Data {
        own_ref: PageRef,
        entries: Vec<(DbKey, Vec<u8>)>,
    },
    Branch {
        level: u8,
        own_ref: PageRef,
        leftmost: PageRef,
        entries: Vec<(DbKey, PageRef)>,
    },
}

/// Build an initial generation-0 Format v1/v2 tree from sorted `(DbKey, Vec<u8>)` entries without
/// retiring any prior pages (used by `Database::create` / `Database::create_v2`).
pub fn build_initial_tree(
    ops: &[(DbKey, TreeOp)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    generation: u64,
) -> Result<TreeCommitOutput, TreeError> {
    let mut tx = CowTx::new(
        store,
        cache,
        allocator.next_id(),
        false,
        false,
        false,
        false,
        false,
    );
    let root_sid = tx.alloc_scratch(MutableNode::Data {
        entries: Vec::new(),
    });
    let mut cur_root = NodeHandle::Dirty(root_sid);

    for (key, op) in ops {
        let (updated, promoted) = tx.apply_op(cur_root, key, op)?;
        if promoted.is_empty() {
            cur_root = updated;
        } else {
            let child_level = match updated {
                NodeHandle::Dirty(sid) => match tx.scratch[sid].as_ref().unwrap() {
                    MutableNode::Data { .. } => 0,
                    MutableNode::Branch { level, .. } => *level,
                },
                NodeHandle::Committed(_) => unreachable!(),
            };
            let new_sid = tx.alloc_scratch(MutableNode::Branch {
                level: child_level + 1,
                leftmost: updated,
                entries: promoted,
            });
            cur_root = NodeHandle::Dirty(new_sid);
        }
        cur_root = tx.collapse_root(cur_root)?;
    }

    let mut dirty_pages = Vec::new();
    let mut new_leaf_spans = Vec::new();
    let new_root = tx.finalize(
        cur_root,
        allocator,
        generation,
        0,
        &mut dirty_pages,
        &mut new_leaf_spans,
        true,
    )?;
    tx.metrics.dirty_pages = dirty_pages.len() as u64;
    Ok(TreeCommitOutput {
        new_root,
        dirty_pages,
        retired_pages: Vec::new(),
        new_leaf_spans,
        metrics: tx.metrics,
    })
}

/// Build an initial generation-0 Format v3 tree (`PageKind::FanOut` root + compact `BranchV3`
/// subtrees) without retiring any prior pages (used by `Database::create_v3`).
pub fn build_initial_fanout_tree(
    allocator: &mut EpochAllocator,
    generation: u64,
) -> Result<TreeCommitOutput, TreeError> {
    let pid = allocator.alloc_one_with_lifetime(0, PageLifetime::Hot);
    let own_ref = PageRef::new(pid, generation);
    let fanout = FanOutPage::empty(own_ref);
    let encoded = fanout.encode()?;
    let metrics = MutationMetrics {
        dirty_pages: 1,
        ..Default::default()
    };
    Ok(TreeCommitOutput {
        new_root: own_ref,
        dirty_pages: vec![(pid, encoded)],
        retired_pages: Vec::new(),
        new_leaf_spans: Vec::new(),
        metrics,
    })
}

/// Apply storage wipes followed by sorted `(DbKey, TreeOp)` mutations to `root` in a single
/// CoW checkpoint transaction (transparently supporting Format v1/v2 `Branch`/`Data` roots AND
/// Format v3/v4 Paprika 256-way `FanOutPage` + compact `BranchV3` roots!).
#[allow(clippy::too_many_arguments)]
pub fn apply_mutations(
    root: PageRef,
    max_next_id: PageId,
    wiped_owners: &[AccountHash],
    ops: &[(DbKey, TreeOp)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    new_gen: u64,
    safe_floor: u64,
) -> Result<TreeCommitOutput, TreeError> {
    apply_mutations_for_format(
        root,
        max_next_id,
        wiped_owners,
        ops,
        store,
        cache,
        allocator,
        new_gen,
        safe_floor,
        false,
    )
}

/// Format-aware CoW mutation transaction: identical to [`apply_mutations`] except `compact_v5`
/// selects Format v5 (`PageKind::DataV5`) per-page key prefix & row compression for newly
/// written leaf pages (used by `FORMAT_MAJOR_V5 = 5`).
#[allow(clippy::too_many_arguments)]
pub fn apply_mutations_for_format(
    root: PageRef,
    max_next_id: PageId,
    wiped_owners: &[AccountHash],
    ops: &[(DbKey, TreeOp)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    new_gen: u64,
    safe_floor: u64,
    compact_v5: bool,
) -> Result<TreeCommitOutput, TreeError> {
    apply_mutations_for_format_pinned(
        root,
        max_next_id,
        wiped_owners,
        ops,
        store,
        cache,
        allocator,
        new_gen,
        safe_floor,
        compact_v5,
        false,
    )
}

/// Milestone 31: Same as [`apply_mutations_for_format`], with `pin_leaves` so Format v6
/// `merkle_root` CoW leaf reads are admitted into `S3FifoPageCache`'s `pinned_leaves` tier.
///
/// Public mutation entry points NEVER accept internal `ctag = 6` staging refs and always use
/// canonical expansion for untouched co-located anchors.
#[allow(clippy::too_many_arguments)]
pub fn apply_mutations_for_format_pinned(
    root: PageRef,
    max_next_id: PageId,
    wiped_owners: &[AccountHash],
    ops: &[(DbKey, TreeOp)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    new_gen: u64,
    safe_floor: u64,
    compact_v5: bool,
    pin_leaves: bool,
) -> Result<TreeCommitOutput, TreeError> {
    apply_mutations_for_format_inner(
        root,
        max_next_id,
        wiped_owners,
        ops,
        store,
        cache,
        allocator,
        new_gen,
        safe_floor,
        compact_v5,
        false,
        pin_leaves,
        false,
    )
}

/// Checkpoint-oriented mutation output that retains per-worker encoded 4 KiB page batches
/// without flattening or sorting inline `AlignedPage` structs.
pub(crate) struct CheckpointTreeOutput {
    pub new_root: PageRef,
    pub page_batches: Vec<Vec<(PageId, AlignedPage)>>,
    pub retired_pages: Vec<PageId>,
    pub new_leaf_spans: Vec<DeltaLeafSpan>,
    pub metrics: MutationMetrics,
    pub mutate_only_us: u64,
    pub encode_us: u64,
    pub drop_us: u64,
}

impl CheckpointTreeOutput {
    pub(crate) fn empty(root: PageRef) -> Self {
        Self {
            new_root: root,
            page_batches: Vec::new(),
            retired_pages: Vec::new(),
            new_leaf_spans: Vec::new(),
            metrics: MutationMetrics::default(),
            mutate_only_us: 0,
            encode_us: 0,
            drop_us: 0,
        }
    }

    #[inline]
    pub(crate) fn page_count(&self) -> usize {
        self.page_batches.iter().map(Vec::len).sum()
    }

    pub(crate) fn into_flat(self) -> TreeCommitOutput {
        let total = self.page_count();
        let mut dirty_pages = Vec::with_capacity(total);
        for batch in self.page_batches {
            dirty_pages.extend(batch);
        }
        dirty_pages.sort_unstable_by_key(|(pid, _)| *pid);
        TreeCommitOutput {
            new_root: self.new_root,
            dirty_pages,
            retired_pages: self.retired_pages,
            new_leaf_spans: self.new_leaf_spans,
            metrics: self.metrics,
        }
    }
}

/// Crate-internal trusted `Database` checkpoint mutation entry point returning unflattened
/// per-worker page batches so callers can sort lightweight `WritePage` descriptors instead of
/// copying and sorting inline 4 KiB `AlignedPage` values.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_mutations_for_checkpoint_batched(
    root: PageRef,
    max_next_id: PageId,
    wiped_owners: &[AccountHash],
    ops: &[(DbKey, TreeOp)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    new_gen: u64,
    safe_floor: u64,
    compact_v5: bool,
    columnar_v6: bool,
    pin_leaves: bool,
    allow_staging: bool,
) -> Result<CheckpointTreeOutput, TreeError> {
    apply_mutations_for_format_batched(
        root,
        max_next_id,
        wiped_owners,
        ops,
        store,
        cache,
        allocator,
        new_gen,
        safe_floor,
        compact_v5,
        columnar_v6,
        pin_leaves,
        allow_staging,
    )
}

/// Crate-internal trusted `Database` checkpoint mutation entry point: allows verified internal
/// Format v6 staging `ctag = 6` refs (`allow_staging = true`) and Format v6 columnar single-owner
/// storage leaves (`columnar_v6 = true`) where `Database` guarantees synchronized `FlatAccount` +
/// co-located `StateMerkleAnchor` updates and Format v6 `required_features`.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub(crate) fn apply_mutations_for_checkpoint(
    root: PageRef,
    max_next_id: PageId,
    wiped_owners: &[AccountHash],
    ops: &[(DbKey, TreeOp)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    new_gen: u64,
    safe_floor: u64,
    compact_v5: bool,
    columnar_v6: bool,
    pin_leaves: bool,
    allow_staging: bool,
) -> Result<TreeCommitOutput, TreeError> {
    apply_mutations_for_format_inner(
        root,
        max_next_id,
        wiped_owners,
        ops,
        store,
        cache,
        allocator,
        new_gen,
        safe_floor,
        compact_v5,
        columnar_v6,
        pin_leaves,
        allow_staging,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_mutations_for_format_inner(
    root: PageRef,
    max_next_id: PageId,
    wiped_owners: &[AccountHash],
    ops: &[(DbKey, TreeOp)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    new_gen: u64,
    safe_floor: u64,
    compact_v5: bool,
    columnar_v6: bool,
    pin_leaves: bool,
    allow_staging: bool,
) -> Result<TreeCommitOutput, TreeError> {
    Ok(apply_mutations_for_format_batched(
        root,
        max_next_id,
        wiped_owners,
        ops,
        store,
        cache,
        allocator,
        new_gen,
        safe_floor,
        compact_v5,
        columnar_v6,
        pin_leaves,
        allow_staging,
    )?
    .into_flat())
}

#[allow(clippy::too_many_arguments)]
fn apply_mutations_for_format_batched(
    root: PageRef,
    max_next_id: PageId,
    wiped_owners: &[AccountHash],
    ops: &[(DbKey, TreeOp)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    new_gen: u64,
    safe_floor: u64,
    compact_v5: bool,
    columnar_v6: bool,
    pin_leaves: bool,
    allow_staging: bool,
) -> Result<CheckpointTreeOutput, TreeError> {
    // Peek root page kind to detect Format v3/v4/v5 `FanOutPage`.
    let root_ckey = CacheKey {
        instance_id: store.instance_id(),
        page_id: root.id,
        birth_generation: root.birth_generation,
    };
    let cached_root = cache.get(root_ckey);
    let root_page = if let Some(p) = cached_root {
        p
    } else {
        let mut batch = store.read_pages(&[root.id])?;
        batch.outcomes.pop().unwrap()?
    };
    if page_kind_fast(&root_page) == Some(PageKind::FanOut) {
        let fview = FanOutPageView::decode(&root_page, Some(root), Some(max_next_id))?;
        return apply_mutations_fanout_batched(
            fview.to_owned_fanout(),
            max_next_id,
            wiped_owners,
            ops,
            store,
            cache,
            allocator,
            new_gen,
            safe_floor,
            compact_v5,
            columnar_v6,
            pin_leaves,
            allow_staging,
            true,
        );
    }

    let mut ops_refs: Vec<(DbKey, &TreeOp)> = ops.iter().map(|(k, op)| (*k, op)).collect();
    if !ops_refs.is_sorted_by_key(|(k, _)| *k) {
        ops_refs.sort_by_key(|(k, _)| *k);
    }
    let mut tx = CowTx::new(
        store,
        cache,
        max_next_id,
        false,
        compact_v5,
        columnar_v6,
        pin_leaves,
        allow_staging,
    );
    if allow_staging {
        tx.staging_fallback_root = root;
        tx.staging_ops = &ops_refs;
        tx.has_staging_anchors = compact_v5
            && ops_refs.iter().any(|(k, op)| {
                k.tag == KeyTag::StateMerkleAnchor
                    && matches!(op, TreeOp::Put(v) if anchor_has_staging_refs(v))
            });
    }
    let mut cur_root = NodeHandle::Committed(root);

    // 1. Erase old storage ranges for wiped owners first.
    for &owner in wiped_owners {
        let (lo, hi) = DbKey::storage_range_bounds(owner);
        cur_root = tx.apply_range_delete(cur_root, &lo, &hi)?;
        cur_root = tx.collapse_root(cur_root)?;
    }

    // 2. Apply sorted mutations (puts and deletes) via Milestone 30 range-partitioned batch descent.
    if !ops_refs.is_empty() {
        cur_root = tx.apply_ops_batch_root(cur_root, &ops_refs)?;
    }

    // 3. Finalize surviving dirty pages bottom-up.
    let mut dirty_pages = Vec::new();
    let mut new_leaf_spans = Vec::new();
    let new_root = tx.finalize(
        cur_root,
        allocator,
        new_gen,
        safe_floor,
        &mut dirty_pages,
        &mut new_leaf_spans,
        true,
    )?;
    tx.metrics.dirty_pages = dirty_pages.len() as u64;
    tx.metrics.retired_pages = tx.retired_pages.len() as u64;

    let page_batches = if dirty_pages.is_empty() {
        Vec::new()
    } else {
        vec![dirty_pages]
    };
    Ok(CheckpointTreeOutput {
        new_root,
        page_batches,
        retired_pages: tx.retired_pages,
        new_leaf_spans,
        metrics: tx.metrics,
        mutate_only_us: 0,
        encode_us: 0,
        drop_us: 0,
    })
}

enum FanoutBucketOutcome<'a> {
    Unchanged {
        retired_pages: Vec<PageId>,
        metrics: MutationMetrics,
    },
    CollapsedCommitted {
        new_ref: PageRef,
        new_level: u8,
        retired_pages: Vec<PageId>,
        metrics: MutationMetrics,
    },
    Emptied {
        retired_pages: Vec<PageId>,
        metrics: MutationMetrics,
    },
    Dirty {
        tx: CowTx<'a>,
        root_sid: usize,
        new_level: u8,
    },
}

#[inline]
fn add_mutation_metrics(dst: &mut MutationMetrics, src: MutationMetrics) {
    dst.data_splits += src.data_splits;
    dst.branch_splits += src.branch_splits;
    dst.merges += src.merges;
    dst.redistributions += src.redistributions;
    dst.root_collapses += src.root_collapses;
}

#[allow(clippy::too_many_arguments)]
fn mutate_fanout_bucket<'a>(
    orig_ref: PageRef,
    wipes_b: &[AccountHash],
    ops_b: &'a [(DbKey, &'a TreeOp)],
    store: &'a dyn PageStore,
    cache: &'a S3FifoPageCache,
    max_next_id: PageId,
    compact_v5: bool,
    columnar_v6: bool,
    pin_leaves: bool,
    allow_staging: bool,
) -> Result<FanoutBucketOutcome<'a>, TreeError> {
    let mut tx = CowTx::new(
        store,
        cache,
        max_next_id,
        true,
        compact_v5,
        columnar_v6,
        pin_leaves,
        allow_staging,
    );
    if allow_staging {
        tx.staging_fallback_root = orig_ref;
        tx.staging_ops = ops_b;
        tx.has_staging_anchors = compact_v5
            && ops_b.iter().any(|(k, op)| {
                k.tag == KeyTag::StateMerkleAnchor
                    && matches!(op, TreeOp::Put(v) if anchor_has_staging_refs(v))
            });
    }
    let mut cur_handle: Option<NodeHandle> = if orig_ref.is_null() {
        None
    } else {
        Some(NodeHandle::Committed(orig_ref))
    };

    // 1. Wipes in bucket `b`.
    if let Some(mut h) = cur_handle {
        for &owner in wipes_b {
            let (lo, hi) = DbKey::storage_range_bounds(owner);
            h = tx.apply_range_delete(h, &lo, &hi)?;
            h = tx.collapse_root(h)?;
        }
        cur_handle = Some(h);
    }

    // 2. Sorted ops in bucket `b` via range-partitioned batch descent.
    if !ops_b.is_empty() {
        match cur_handle {
            None => {
                if ops_b.iter().any(|(_, op)| matches!(op, TreeOp::Put(_))) {
                    let sid = tx.alloc_scratch(MutableNode::Data {
                        entries: Vec::new(),
                    });
                    let updated = tx.apply_ops_batch_root(NodeHandle::Dirty(sid), ops_b)?;
                    cur_handle = Some(updated);
                }
            }
            Some(h) => {
                let updated = tx.apply_ops_batch_root(h, ops_b)?;
                cur_handle = Some(updated);
            }
        }
    }

    match cur_handle {
        None => Ok(FanoutBucketOutcome::Unchanged {
            retired_pages: tx.retired_pages,
            metrics: tx.metrics,
        }),
        Some(NodeHandle::Committed(r)) => {
            if r != orig_ref {
                let page = tx.read_committed(r)?;
                let view = KvPageView::from_verified_cached_checked(&page, r)?;
                Ok(FanoutBucketOutcome::CollapsedCommitted {
                    new_ref: r,
                    new_level: view.header.tree_level,
                    retired_pages: tx.retired_pages,
                    metrics: tx.metrics,
                })
            } else {
                Ok(FanoutBucketOutcome::Unchanged {
                    retired_pages: tx.retired_pages,
                    metrics: tx.metrics,
                })
            }
        }
        Some(NodeHandle::Dirty(sid)) => {
            if let Some(MutableNode::Data { entries }) = tx.scratch[sid].as_ref()
                && entries.is_empty()
            {
                tx.free_scratch(sid);
                return Ok(FanoutBucketOutcome::Emptied {
                    retired_pages: tx.retired_pages,
                    metrics: tx.metrics,
                });
            }
            let new_level = match tx.scratch[sid].as_ref().unwrap() {
                MutableNode::Data { .. } => 0,
                MutableNode::Branch { level, .. } => *level,
            };
            Ok(FanoutBucketOutcome::Dirty {
                tx,
                root_sid: sid,
                new_level,
            })
        }
    }
}

/// Format v3 CoW mutation engine for `PageKind::FanOut` roots + compact `BranchV3` subtrees.
///
/// Groups wipes & mutations by `first_byte = 0..=255`, updates ONLY touched `1/256` subtrees,
/// clears emptied buckets back to `PageRef::NULL`, and emits ONE updated `FanOutPage` root.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
fn apply_mutations_fanout(
    fanout: FanOutPage,
    max_next_id: PageId,
    wiped_owners: &[AccountHash],
    ops: &[(DbKey, TreeOp)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    new_gen: u64,
    safe_floor: u64,
    compact_v5: bool,
    columnar_v6: bool,
    pin_leaves: bool,
    allow_staging: bool,
) -> Result<TreeCommitOutput, TreeError> {
    apply_mutations_fanout_inner(
        fanout,
        max_next_id,
        wiped_owners,
        ops,
        store,
        cache,
        allocator,
        new_gen,
        safe_floor,
        compact_v5,
        columnar_v6,
        pin_leaves,
        allow_staging,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
fn apply_mutations_fanout_inner(
    fanout: FanOutPage,
    max_next_id: PageId,
    wiped_owners: &[AccountHash],
    ops: &[(DbKey, TreeOp)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    new_gen: u64,
    safe_floor: u64,
    compact_v5: bool,
    columnar_v6: bool,
    pin_leaves: bool,
    allow_staging: bool,
    allow_parallel_buckets: bool,
) -> Result<TreeCommitOutput, TreeError> {
    Ok(apply_mutations_fanout_batched(
        fanout,
        max_next_id,
        wiped_owners,
        ops,
        store,
        cache,
        allocator,
        new_gen,
        safe_floor,
        compact_v5,
        columnar_v6,
        pin_leaves,
        allow_staging,
        allow_parallel_buckets,
    )?
    .into_flat())
}

#[allow(clippy::too_many_arguments)]
fn apply_mutations_fanout_batched(
    mut fanout: FanOutPage,
    max_next_id: PageId,
    wiped_owners: &[AccountHash],
    ops: &[(DbKey, TreeOp)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    new_gen: u64,
    safe_floor: u64,
    compact_v5: bool,
    columnar_v6: bool,
    pin_leaves: bool,
    allow_staging: bool,
    allow_parallel_buckets: bool,
) -> Result<CheckpointTreeOutput, TreeError> {
    if wiped_owners.is_empty() && ops.is_empty() {
        return Ok(CheckpointTreeOutput::empty(fanout.own_ref));
    }

    let mut bucket_wipes: Vec<Vec<AccountHash>> = vec![Vec::new(); 256];
    let mut bucket_ops: Vec<Vec<(DbKey, &TreeOp)>> = vec![Vec::new(); 256];
    let mut touched = [false; 256];

    for &owner in wiped_owners {
        let b = owner.0.0[0] as usize;
        bucket_wipes[b].push(owner);
        touched[b] = true;
    }
    for (key, op) in ops {
        let Some(b) = fanout_bucket_for_key(key) else {
            return Err(TreeError::Page(PageError::InvalidPrefixLen(
                key.path.len() as u8
            )));
        };
        bucket_ops[b as usize].push((*key, op));
        touched[b as usize] = true;
    }
    let mut touched_buckets: Vec<usize> = Vec::with_capacity(256);
    for (b, ops_b) in bucket_ops.iter_mut().enumerate() {
        if touched[b] {
            touched_buckets.push(b);
            if !ops_b.is_empty() && !ops_b.is_sorted_by_key(|(k, _)| *k) {
                ops_b.sort_by_key(|(k, _)| *k);
            }
        }
    }

    const PARALLEL_MUTATE_BUCKETS_MIN: usize = 8;
    const PARALLEL_MUTATE_WORK_MIN: usize = 64;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);
    let total_work = wiped_owners.len().saturating_add(ops.len());
    let run_parallel = allow_parallel_buckets
        && threads > 1
        && touched_buckets.len() >= PARALLEL_MUTATE_BUCKETS_MIN
        && total_work >= PARALLEL_MUTATE_WORK_MIN;

    let t_mutate_start = std::time::Instant::now();
    let mut outcomes: Vec<Option<FanoutBucketOutcome<'_>>> = (0..256).map(|_| None).collect();
    if run_parallel {
        let worker_count = threads.min(touched_buckets.len());
        let fanout_children = fanout.children;
        let bucket_wipes_ref = &bucket_wipes;
        let bucket_ops_ref = &bucket_ops;
        // Dispatch heaviest buckets first via dynamic work stealing to eliminate straggler stalls
        // when one fanout bucket holds a large contract or dense storage subtree.
        let mut work_order = touched_buckets;
        work_order.sort_unstable_by(|&a, &b| {
            let wa = bucket_ops_ref[a]
                .len()
                .saturating_add(bucket_wipes_ref[a].len().saturating_mul(64));
            let wb = bucket_ops_ref[b]
                .len()
                .saturating_add(bucket_wipes_ref[b].len().saturating_mul(64));
            wb.cmp(&wa).then_with(|| a.cmp(&b))
        });
        let work_order_ref = &work_order;
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let worker_results: Vec<Result<Vec<(usize, FanoutBucketOutcome<'_>)>, TreeError>> =
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..worker_count)
                    .map(|_| {
                        s.spawn(|| {
                            let mut local =
                                Vec::with_capacity(work_order_ref.len().div_ceil(worker_count));
                            loop {
                                let idx =
                                    next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if idx >= work_order_ref.len() {
                                    break;
                                }
                                let b = work_order_ref[idx];
                                let outcome = mutate_fanout_bucket(
                                    fanout_children[b],
                                    &bucket_wipes_ref[b],
                                    &bucket_ops_ref[b],
                                    store,
                                    cache,
                                    max_next_id,
                                    compact_v5,
                                    columnar_v6,
                                    pin_leaves,
                                    allow_staging,
                                )?;
                                local.push((b, outcome));
                            }
                            Ok(local)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
        for worker_res in worker_results {
            for (b, outcome) in worker_res? {
                outcomes[b] = Some(outcome);
            }
        }
    } else {
        for &b in &touched_buckets {
            let outcome = mutate_fanout_bucket(
                fanout.children[b],
                &bucket_wipes[b],
                &bucket_ops[b],
                store,
                cache,
                max_next_id,
                compact_v5,
                columnar_v6,
                pin_leaves,
                allow_staging,
            )?;
            outcomes[b] = Some(outcome);
        }
    }

    // Merge outcomes in exact deterministic `0..256` bucket order so page allocation, retired
    // pages, leaf spans, and mutation metrics are bit-for-bit identical to sequential execution.
    let mut dirty_buckets: Vec<(usize, CowTx<'_>, usize)> = Vec::new();
    let mut retired_pages: Vec<PageId> = Vec::new();
    let mut metrics = MutationMetrics::default();
    let mut any_changed = false;

    for (b, slot) in outcomes.into_iter().enumerate() {
        let Some(outcome) = slot else {
            continue;
        };
        match outcome {
            FanoutBucketOutcome::Unchanged {
                retired_pages: r,
                metrics: m,
            } => {
                retired_pages.extend(r);
                add_mutation_metrics(&mut metrics, m);
            }
            FanoutBucketOutcome::CollapsedCommitted {
                new_ref,
                new_level,
                retired_pages: r,
                metrics: m,
            } => {
                any_changed = true;
                fanout.children[b] = new_ref;
                fanout.child_levels[b] = new_level;
                retired_pages.extend(r);
                add_mutation_metrics(&mut metrics, m);
            }
            FanoutBucketOutcome::Emptied {
                retired_pages: r,
                metrics: m,
            } => {
                any_changed = true;
                fanout.children[b] = PageRef::NULL;
                fanout.child_levels[b] = 0;
                retired_pages.extend(r);
                add_mutation_metrics(&mut metrics, m);
            }
            FanoutBucketOutcome::Dirty {
                tx: tx_b,
                root_sid,
                new_level,
            } => {
                any_changed = true;
                fanout.child_levels[b] = new_level;
                retired_pages.extend(tx_b.retired_pages.iter().copied());
                add_mutation_metrics(&mut metrics, tx_b.metrics);
                dirty_buckets.push((b, tx_b, root_sid));
            }
        }
    }

    if !any_changed {
        return Ok(CheckpointTreeOutput::empty(fanout.own_ref));
    }

    // Finalize all dirty subtrees in exact bucket order + emit new FanOutPage root (PageLifetime::Hot)!
    let mut pending = Vec::new();
    for (b, mut tx_b, root_sid) in dirty_buckets {
        let new_sub_ref = tx_b.plan_finalize(
            NodeHandle::Dirty(root_sid),
            allocator,
            new_gen,
            safe_floor,
            &mut pending,
            true,
        );
        fanout.children[b] = new_sub_ref;
    }

    let old_fanout_id = fanout.own_ref.id;
    retired_pages.push(old_fanout_id);
    let new_fanout_pid = allocator.alloc_one_with_lifetime(safe_floor, PageLifetime::Hot);
    let new_fanout_ref = PageRef::new(new_fanout_pid, new_gen);
    fanout.own_ref = new_fanout_ref;
    let encoded_fanout = fanout.encode()?;

    let mut new_leaf_spans = Vec::new();
    if !pin_leaves {
        for item in &pending {
            if new_leaf_spans.len() >= crate::leaf_dir::MAX_DELTA_LEAF_SPANS {
                break;
            }
            if let PendingEncode::Data { own_ref, entries } = item
                && let (Some((first_key, _)), Some((last_key, _))) =
                    (entries.first(), entries.last())
            {
                new_leaf_spans.push(DeltaLeafSpan {
                    first_key: *first_key,
                    last_key: *last_key,
                    page_ref: *own_ref,
                });
            }
        }
    }

    fn encode_pending<'a>(
        item: &'a PendingEncode,
        slice_buf: &mut Vec<(DbKey, &'a [u8])>,
        scratch: &mut EncodeDataV5Scratch,
        allow_staging: bool,
        compact_v5: bool,
        columnar_v6: bool,
    ) -> Result<(PageId, AlignedPage), TreeError> {
        match item {
            PendingEncode::Data { own_ref, entries } => {
                slice_buf.clear();
                slice_buf.extend(entries.iter().map(|(k, v)| (*k, v.as_slice())));
                let page = if allow_staging {
                    encode_data_page_for_format_cow_scratch(
                        compact_v5,
                        columnar_v6,
                        *own_ref,
                        slice_buf,
                        scratch,
                    )?
                } else {
                    encode_data_page_with_flags_scratch(
                        compact_v5,
                        columnar_v6,
                        false,
                        *own_ref,
                        slice_buf,
                        scratch,
                    )?
                };
                Ok((own_ref.id, page))
            }
            PendingEncode::Branch {
                level,
                own_ref,
                leftmost,
                entries,
            } => {
                let page =
                    encode_branch_page_for_format(true, *level, *own_ref, *leftmost, entries)?;
                Ok((own_ref.id, page))
            }
        }
    }
    let mutate_only_us = t_mutate_start.elapsed().as_micros() as u64;
    let t_encode_start = std::time::Instant::now();
    const PARALLEL_ENCODE_THRESHOLD: usize = 64;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);
    let mut page_batches: Vec<Vec<(PageId, AlignedPage)>>;
    let drop_us: u64;
    if pending.len() >= PARALLEL_ENCODE_THRESHOLD && threads > 1 {
        let chunk_size = pending.len().div_ceil(threads);
        let mut owned_chunks: Vec<Vec<PendingEncode>> = Vec::with_capacity(threads);
        while !pending.is_empty() {
            let split_at = pending.len().saturating_sub(chunk_size);
            owned_chunks.push(pending.split_off(split_at));
        }
        owned_chunks.reverse();
        let drop_us_acc = std::sync::atomic::AtomicU64::new(0);
        let chunk_results: Vec<Result<Vec<(PageId, AlignedPage)>, TreeError>> =
            std::thread::scope(|s| {
                let handles: Vec<_> = owned_chunks
                    .into_iter()
                    .map(|chunk| {
                        let drop_us_acc = &drop_us_acc;
                        s.spawn(move || {
                            let mut out = Vec::with_capacity(chunk.len());
                            let mut slice_buf = Vec::new();
                            let mut scratch = EncodeDataV5Scratch::default();
                            for item in &chunk {
                                out.push(encode_pending(
                                    item,
                                    &mut slice_buf,
                                    &mut scratch,
                                    allow_staging,
                                    compact_v5,
                                    columnar_v6,
                                )?);
                            }
                            drop(slice_buf);
                            let t_chunk_drop = std::time::Instant::now();
                            drop(chunk);
                            drop_us_acc.fetch_max(
                                t_chunk_drop.elapsed().as_micros() as u64,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            Ok(out)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
        let t_drop = std::time::Instant::now();
        drop(pending);
        drop_us = drop_us_acc
            .load(std::sync::atomic::Ordering::Relaxed)
            .saturating_add(t_drop.elapsed().as_micros() as u64);
        page_batches = Vec::with_capacity(chunk_results.len() + 1);
        for chunk_res in chunk_results {
            page_batches.push(chunk_res?);
        }
        page_batches.push(vec![(new_fanout_pid, encoded_fanout)]);
    } else {
        let mut batch = Vec::with_capacity(pending.len() + 1);
        let mut slice_buf = Vec::new();
        let mut scratch = EncodeDataV5Scratch::default();
        for item in &pending {
            batch.push(encode_pending(
                item,
                &mut slice_buf,
                &mut scratch,
                allow_staging,
                compact_v5,
                columnar_v6,
            )?);
        }
        drop(slice_buf);
        let t_drop = std::time::Instant::now();
        drop(pending);
        drop_us = t_drop.elapsed().as_micros() as u64;
        batch.push((new_fanout_pid, encoded_fanout));
        page_batches = vec![batch];
    }
    let encode_us = t_encode_start.elapsed().as_micros() as u64;

    let total_pages: usize = page_batches.iter().map(Vec::len).sum();
    metrics.dirty_pages = total_pages as u64;
    metrics.retired_pages = retired_pages.len() as u64;

    Ok(CheckpointTreeOutput {
        new_root: new_fanout_ref,
        page_batches,
        retired_pages,
        new_leaf_spans,
        metrics,
        mutate_only_us,
        encode_us,
        drop_us,
    })
}

/// Evaluate feasible nonempty data-page split points, minimizing `max(left_bytes, right_bytes)`
/// and breaking ties at the smaller index (ARCHITECTURE.md §3).
///
/// For `DataV5` (`compact_v5 == true`) with `> 12` entries, uses `O(log n)` binary search to
/// locate the `l_sz >= r_sz` crossover point + a local refinement window (`~10×` faster leaf
/// splits on 90-entry `DataV5` pages while finding the exact optimal balanced split!).
fn find_best_data_split(
    entries: &[(DbKey, Vec<u8>)],
    compact_v5: bool,
    columnar_v6: bool,
) -> Option<usize> {
    let n = entries.len();
    if n < 2 {
        return None;
    }
    // Hard mathematical upper bound:
    // - Standard Data/DataV5: every entry takes >= 4 B slot dir + 64 B header -> <= 1010 entries.
    // - Columnar v6 Mode 0 (`FixedVal`): `key_stride == 1` caps at 256 distinct keys, while
    //   `key_stride >= 2` + `val_stride >= 1` takes >= 3 B/entry after `>= 98 B` header/prefix ->
    //   at most `(4096 - 98) / 3 = 1332` entries per 4 KiB page!
    let all_columnar = compact_v5 && columnar_v6 && is_columnar_storage_eligible(entries);
    let max_page_entries: usize = if columnar_v6 {
        (PAGE_SIZE - 98) / 3
    } else {
        (PAGE_SIZE - 56) / 4
    };
    if n > 2 * max_page_entries {
        return None;
    }
    let eval_split = |split: usize| -> (usize, usize) {
        let l_sz = encoded_data_page_bytes_with_flags(compact_v5, columnar_v6, split, |i| {
            (entries[i].0, entries[i].1.as_slice())
        });
        let r_sz = encoded_data_page_bytes_with_flags(compact_v5, columnar_v6, n - split, |i| {
            (entries[split + i].0, entries[split + i].1.as_slice())
        });
        (l_sz, r_sz)
    };

    let breaks_owner_anchor_pair = |pos: usize| -> bool {
        pos > 0
            && pos < n
            && entries[pos].0.tag == KeyTag::StorageMerkleAnchor
            && entries[pos].0.path.len() == 64
            && entries[pos - 1].0.tag == KeyTag::FlatAccount
            && entries[pos - 1].0.path == entries[pos].0.path
    };

    let has_state_anchor = compact_v5
        && entries
            .iter()
            .any(|(k, _)| k.tag == KeyTag::StateMerkleAnchor);

    if compact_v5 && n > 12 {
        let mut lo = 1usize;
        let mut hi = n - 1;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (l_sz, r_sz) = eval_split(mid);
            if l_sz < r_sz {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let win_lo = lo.saturating_sub(3).max(1);
        let win_hi = (lo + 3).min(n - 1);
        let mut best_safe: Option<(usize, usize)> = None;
        let mut best_any: Option<(usize, usize)> = None;
        let mut lo_l_sz = 0usize;
        let mut prev_r_sz = 0usize;
        for split in win_lo..=win_hi {
            let (l_sz, r_sz) = eval_split(split);
            if split == lo {
                lo_l_sz = l_sz;
            }
            if split + 1 == lo {
                prev_r_sz = r_sz;
            }
            if l_sz <= PAGE_SIZE && r_sz <= PAGE_SIZE {
                let max_sz = l_sz.max(r_sz);
                if best_any.is_none_or(|(b_sz, _)| max_sz < b_sz) {
                    best_any = Some((max_sz, split));
                }
                if !breaks_owner_anchor_pair(split)
                    && best_safe.is_none_or(|(b_sz, _)| max_sz < b_sz)
                {
                    best_safe = Some((max_sz, split));
                }
            }
        }
        if let Some((_, idx)) = best_safe.or(best_any) {
            // Format v6 nibble-boundary-aware split: when this `DataV5` leaf page carries
            // co-located leaf-split Merkle anchors (`Tag 4` / `Tag 5`), prefer cutting right
            // BEFORE an anchor boundary (keeping each anchor + its flat rows together on the same
            // 4 KiB page!) as long as both halves fit cleanly and stay >= 30% full.
            let mut best_aligned: Option<(usize, usize)> = None; // (dist_from_idx, split)
            for (pos, (k, _)) in entries.iter().enumerate().skip(1) {
                let is_anchor_start = matches!(
                    k.tag,
                    KeyTag::StateMerkleAnchor | KeyTag::StorageMerkleAnchor
                ) || (k.tag == KeyTag::FlatAccount
                    && pos + 1 < n
                    && entries[pos + 1].0.tag == KeyTag::StorageMerkleAnchor
                    && entries[pos + 1].0.path.len() == 64
                    && entries[pos + 1].0.path == k.path);
                if !is_anchor_start || breaks_owner_anchor_pair(pos) {
                    continue;
                }
                let dist = pos.abs_diff(idx);
                if best_aligned.is_some_and(|(b_dist, _)| dist >= b_dist) {
                    continue;
                }
                let (l_sz, r_sz) = eval_split(pos);
                if l_sz <= PAGE_SIZE && r_sz <= PAGE_SIZE && l_sz.min(r_sz) >= 1200 {
                    best_aligned = Some((dist, pos));
                }
            }
            if let Some((_, aligned_idx)) = best_aligned {
                return Some(aligned_idx);
            }
            return Some(idx);
        }
        // On homogeneous columnar storage sequences, `l_sz(s)` is strictly increasing for `s >= 2`
        // and `r_sz(s)` is strictly decreasing for `s <= n - 2` (zero owner-dict / anchor
        // non-monotonicity!). Thus if `lo >= 2` and BOTH `l_sz(lo) > PAGE_SIZE` and
        // `r_sz(lo - 1) > PAGE_SIZE`, mathematically NO feasible 2-page split exists anywhere in
        // `1..n` -> reject immediately in O(n log n) without an exhaustive fallback scan!
        if all_columnar && lo >= 2 && lo_l_sz > PAGE_SIZE && prev_r_sz > PAGE_SIZE {
            return None;
        }
    }
    let start_split = 1usize.max(n.saturating_sub(max_page_entries));
    let end_split = n.min(max_page_entries + 1);
    let whole_prefix_allows_dict =
        compact_v5 && entries[0].0.path.common_prefix_len(&entries[n - 1].0.path) <= 60;
    // Each unresolved staging `ctag = 6` child occupies 65 B in the raw anchor buffer but
    // contributes 148 B to `encoded_data_page_bytes_for_format` (+83 B pad) before resolving
    // to 35 B locally. Accounting for `16 * 83 = 1328 B` per anchor keeps the early-break upper
    // bound mathematically sound for both canonical AND staged anchors!
    const MAX_ANCHOR_STAGING_PAD: usize = 16 * (148 - 65);
    let mut left_anchor_max_shrink: usize = if has_state_anchor {
        entries[..start_split]
            .iter()
            .filter(|(k, _)| k.tag == KeyTag::StateMerkleAnchor)
            .map(|(_, v)| v.len() + MAX_ANCHOR_STAGING_PAD)
            .sum()
    } else {
        0
    };
    let mut right_flat_accounts: usize = if has_state_anchor {
        entries[start_split..]
            .iter()
            .filter(|(k, _)| k.tag == KeyTag::FlatAccount)
            .count()
    } else {
        0
    };
    let mut best_safe: Option<(usize, usize)> = None; // (max_size, split_idx)
    let mut best_any: Option<(usize, usize)> = None;
    for split in start_split..end_split {
        let l_sz = encoded_data_page_bytes_with_flags(compact_v5, columnar_v6, split, |i| {
            (entries[i].0, entries[i].1.as_slice())
        });
        if l_sz > PAGE_SIZE {
            // Appending a co-located FlatAccount can shrink a StateMerkleAnchor via 35B ctag=5,
            // and under `compact_v5`, dropping the left page's common prefix from `> 60` to `<= 60`
            // nibbles can activate the 32B owner dictionary and shrink `l_sz`. Only break once
            // neither non-monotonic shrinkage mechanism can fire for any future `split' > split`.
            let can_activate_owner_dict_later = whole_prefix_allows_dict
                && entries[0]
                    .0
                    .path
                    .common_prefix_len(&entries[split - 1].0.path)
                    > 60;
            if !can_activate_owner_dict_later
                && (!has_state_anchor
                    || right_flat_accounts == 0
                    || l_sz > PAGE_SIZE + left_anchor_max_shrink)
            {
                break;
            }
            if has_state_anchor {
                if entries[split].0.tag == KeyTag::StateMerkleAnchor {
                    left_anchor_max_shrink += entries[split].1.len() + MAX_ANCHOR_STAGING_PAD;
                } else if entries[split].0.tag == KeyTag::FlatAccount {
                    right_flat_accounts -= 1;
                }
            }
            continue;
        }
        let r_sz = encoded_data_page_bytes_with_flags(compact_v5, columnar_v6, n - split, |i| {
            (entries[split + i].0, entries[split + i].1.as_slice())
        });
        if r_sz <= PAGE_SIZE {
            let max_sz = l_sz.max(r_sz);
            if best_any.is_none_or(|(b_sz, _)| max_sz < b_sz) {
                best_any = Some((max_sz, split));
            }
            if !breaks_owner_anchor_pair(split) && best_safe.is_none_or(|(b_sz, _)| max_sz < b_sz) {
                best_safe = Some((max_sz, split));
            }
        }
        if has_state_anchor && split < n {
            if entries[split].0.tag == KeyTag::StateMerkleAnchor {
                left_anchor_max_shrink += entries[split].1.len() + MAX_ANCHOR_STAGING_PAD;
            } else if entries[split].0.tag == KeyTag::FlatAccount {
                right_flat_accounts -= 1;
            }
        }
    }
    best_safe.or(best_any).map(|(_, idx)| idx)
}

type DataEntryChunk = Vec<(DbKey, Vec<u8>)>;

/// Recursively partition an overflowing data entry slice until every piece fits in 4 KiB.
/// Fails closed with [`TreeError::ValueTooLarge`] if a single entry exceeds `PAGE_SIZE`.
fn split_data_entries_to_fit(
    entries: DataEntryChunk,
    compact_v5: bool,
    columnar_v6: bool,
) -> Result<Vec<DataEntryChunk>, TreeError> {
    let sz = encoded_data_page_bytes_with_flags(compact_v5, columnar_v6, entries.len(), |i| {
        (entries[i].0, entries[i].1.as_slice())
    });
    if sz <= PAGE_SIZE {
        return Ok(vec![entries]);
    }
    if entries.len() <= 1 {
        return Err(TreeError::ValueTooLarge(sz));
    }
    if let Some(split) = find_best_data_split(&entries, compact_v5, columnar_v6) {
        let mut left = entries;
        let right = left.split_off(split);
        return Ok(vec![left, right]);
    }
    // Bulk overflow (>2x): split cleanly at midpoint while preserving Format v6 indivisible
    // `(FlatAccount, D=0 StorageMerkleAnchor)` co-location and shrinking excess left capacity!
    let mut mid = entries.len() / 2;
    if compact_v5
        && mid > 0
        && mid < entries.len()
        && entries[mid - 1].0.tag == KeyTag::FlatAccount
        && entries[mid].0.tag == KeyTag::StorageMerkleAnchor
        && entries[mid].0.path.len() == 64
        && entries[mid].0.path == entries[mid - 1].0.path
    {
        if mid + 1 < entries.len() {
            mid += 1;
        } else if mid > 1 {
            mid -= 1;
        }
    }
    let mut left = entries;
    let right = left.split_off(mid);
    left.shrink_to_fit();
    let mut out = split_data_entries_to_fit(left, compact_v5, columnar_v6)?;
    out.extend(split_data_entries_to_fit(right, compact_v5, columnar_v6)?);
    Ok(out)
}

/// Evaluate feasible branch pivots `j` where left has `>= 2` children (`entries[..j]`, so `j >= 1`)
/// and right has `>= 2` children (`entries[j+1..]`, so `entries.len() - 1 - j >= 1`),
/// minimizing `max(left_bytes, right_bytes)` (ARCHITECTURE.md §3).
fn find_best_branch_split(entries: &[(DbKey, NodeHandle)], compact_v3: bool) -> Option<usize> {
    if entries.len() < 3 {
        return None;
    }
    let mut best: Option<(usize, usize)> = None;
    for pivot in 1..entries.len() - 1 {
        let l_sz = encoded_branch_page_bytes_for_format(compact_v3, pivot, |i| entries[i].0);
        if l_sz > PAGE_SIZE {
            break;
        }
        let r_len = entries.len() - pivot - 1;
        let r_sz =
            encoded_branch_page_bytes_for_format(compact_v3, r_len, |i| entries[pivot + 1 + i].0);
        if r_sz <= PAGE_SIZE {
            let max_sz = l_sz.max(r_sz);
            if best.is_none_or(|(b_sz, _)| max_sz < b_sz) {
                best = Some((max_sz, pivot));
            }
        }
    }
    best.map(|(_, idx)| idx)
}

type BranchSplitPart = (Option<DbKey>, NodeHandle, Vec<(DbKey, NodeHandle)>);

fn split_branch_to_fit(
    leftmost: NodeHandle,
    entries: Vec<(DbKey, NodeHandle)>,
    compact_v3: bool,
) -> Vec<BranchSplitPart> {
    let sz = encoded_branch_page_bytes_for_format(compact_v3, entries.len(), |i| entries[i].0);
    if sz <= PAGE_SIZE {
        return vec![(None, leftmost, entries)];
    }
    if let Some(pivot) = find_best_branch_split(&entries, compact_v3) {
        let mut left = entries;
        let mut right = left.split_off(pivot);
        let (prom_fence, r_left) = right.remove(0);
        return vec![(None, leftmost, left), (Some(prom_fence), r_left, right)];
    }
    let mid = entries.len() / 2;
    let mut left = entries;
    let mut right = left.split_off(mid);
    let (prom_fence, r_left) = right.remove(0);
    let mut out = split_branch_to_fit(leftmost, left, compact_v3);
    let mut r_parts = split_branch_to_fit(r_left, right, compact_v3);
    r_parts[0].0 = Some(prom_fence);
    out.extend(r_parts);
    out
}

/// Walk the full tree and compute structural statistics (height, page counts, fill factor).
///
/// Milestone 21: Parallelized across all root subtrees (`256` `FanOutPage` subtrees on Format
/// v3/v4/v5) using scoped work-stealing workers and 256-page (`1 MiB`) ascending-sorted
/// `read_pages` batches!
pub fn collect_tree_stats(
    physical_root: PageRef,
    max_next_id: PageId,
    store: &dyn PageStore,
) -> Result<TreeStats, TreeError> {
    let mut stats = TreeStats::default();
    let mut total_occupied = 0u64;

    let root_page = store
        .read_pages(&[physical_root.id])?
        .outcomes
        .into_iter()
        .next()
        .unwrap()?;

    let mut work_items: Vec<(PageRef, u8)> = Vec::new();
    if page_kind_fast(&root_page) == Some(PageKind::FanOut) {
        let fview = FanOutPageView::decode(&root_page, Some(physical_root), Some(max_next_id))?;
        stats.height = fview.header.tree_level + 1;
        total_occupied += fview.header.hi as u64;
        stats.physical_bytes += PAGE_SIZE as u64;
        stats.branch_pages += 1;
        for (_, child_ref, child_lvl) in fview.iter_non_null() {
            work_items.push((child_ref, child_lvl));
        }
    } else {
        let view = KvPageView::decode(&root_page, Some(physical_root), None, Some(max_next_id))?;
        stats.height = view.header.tree_level + 1;
        total_occupied += view.occupied_bytes() as u64;
        stats.physical_bytes += PAGE_SIZE as u64;
        match view.header.kind {
            PageKind::Data | PageKind::DataV5 => {
                stats.leaf_pages += 1;
                stats.total_entries += view.len() as u64;
                for i in 0..view.len() {
                    let k = view.key_at(i);
                    view.with_value_at(i, |v| {
                        stats.logical_bytes += (k.path.packed_len() + 1 + v.len()) as u64;
                    });
                }
            }
            PageKind::Branch | PageKind::BranchV3 => {
                stats.branch_pages += 1;
                let child_lvl = view.header.tree_level - 1;
                work_items.push((view.header.aux_ref, child_lvl));
                for i in 0..view.len() {
                    work_items.push((view.child_ref_at(i), child_lvl));
                }
            }
            _ => {}
        }
    }

    if !work_items.is_empty() {
        const LEAF_BATCH: usize = 256;
        const BRANCH_BATCH: usize = 64;

        let num_workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .clamp(1, 12)
            .min(work_items.len());
        let cursor = AtomicUsize::new(0);
        let abort = AtomicBool::new(false);
        let first_err: Mutex<Option<TreeError>> = Mutex::new(None);
        let partials: Mutex<Vec<(TreeStats, u64)>> = Mutex::new(Vec::with_capacity(num_workers));

        std::thread::scope(|s| {
            for _ in 0..num_workers {
                s.spawn(|| {
                    let mut local = TreeStats::default();
                    let mut local_occ = 0u64;
                    let mut leaf_batch: Vec<PageRef> = Vec::with_capacity(LEAF_BATCH);
                    let mut branch_stack: Vec<(PageRef, u8)> = Vec::with_capacity(256);
                    let mut branch_batch: Vec<(PageRef, u8)> = Vec::with_capacity(BRANCH_BATCH);
                    let mut pids: Vec<PageId> = Vec::with_capacity(LEAF_BATCH);

                    let flush_leaves = |leaf_batch: &mut Vec<PageRef>,
                                        pids: &mut Vec<PageId>,
                                        local: &mut TreeStats,
                                        local_occ: &mut u64|
                     -> Result<(), TreeError> {
                        if leaf_batch.is_empty() {
                            return Ok(());
                        }
                        leaf_batch.sort_unstable_by_key(|r| r.id);
                        pids.clear();
                        pids.extend(leaf_batch.iter().map(|r| r.id));
                        let batch = store.read_pages(pids)?;
                        for (lref, outcome) in leaf_batch.drain(..).zip(batch.outcomes) {
                            let page = outcome?;
                            let view =
                                KvPageView::decode(&page, Some(lref), None, Some(max_next_id))?;
                            *local_occ += view.occupied_bytes() as u64;
                            local.physical_bytes += PAGE_SIZE as u64;
                            local.leaf_pages += 1;
                            local.total_entries += view.len() as u64;
                            for i in 0..view.len() {
                                let k = view.key_at(i);
                                view.with_value_at(i, |v| {
                                    local.logical_bytes +=
                                        (k.path.packed_len() + 1 + v.len()) as u64;
                                });
                            }
                        }
                        Ok(())
                    };

                    let mut run = || -> Result<(), TreeError> {
                        while !abort.load(Ordering::Relaxed) {
                            let idx = cursor.fetch_add(1, Ordering::Relaxed);
                            if idx >= work_items.len() {
                                break;
                            }
                            let (sub_ref, sub_lvl) = work_items[idx];
                            if sub_lvl == 0 {
                                leaf_batch.push(sub_ref);
                                if leaf_batch.len() >= LEAF_BATCH {
                                    flush_leaves(
                                        &mut leaf_batch,
                                        &mut pids,
                                        &mut local,
                                        &mut local_occ,
                                    )?;
                                }
                                continue;
                            }
                            branch_stack.push((sub_ref, sub_lvl));
                            while !branch_stack.is_empty() && !abort.load(Ordering::Relaxed) {
                                branch_batch.clear();
                                while branch_batch.len() < BRANCH_BATCH {
                                    let Some(item) = branch_stack.pop() else {
                                        break;
                                    };
                                    branch_batch.push(item);
                                }
                                branch_batch.sort_unstable_by_key(|(r, _)| r.id);
                                pids.clear();
                                pids.extend(branch_batch.iter().map(|(r, _)| r.id));
                                let batch = store.read_pages(&pids)?;
                                for ((bref, _), outcome) in
                                    branch_batch.drain(..).zip(batch.outcomes)
                                {
                                    let page = outcome?;
                                    if page_kind_fast(&page) == Some(PageKind::FanOut) {
                                        let fview = FanOutPageView::decode(
                                            &page,
                                            Some(bref),
                                            Some(max_next_id),
                                        )?;
                                        local_occ += fview.header.hi as u64;
                                        local.physical_bytes += PAGE_SIZE as u64;
                                        local.branch_pages += 1;
                                        for (_, cref, clvl) in fview.iter_non_null() {
                                            if clvl == 0 {
                                                leaf_batch.push(cref);
                                                if leaf_batch.len() >= LEAF_BATCH {
                                                    flush_leaves(
                                                        &mut leaf_batch,
                                                        &mut pids,
                                                        &mut local,
                                                        &mut local_occ,
                                                    )?;
                                                }
                                            } else {
                                                branch_stack.push((cref, clvl));
                                            }
                                        }
                                        continue;
                                    }
                                    let view = KvPageView::decode(
                                        &page,
                                        Some(bref),
                                        None,
                                        Some(max_next_id),
                                    )?;
                                    local_occ += view.occupied_bytes() as u64;
                                    local.physical_bytes += PAGE_SIZE as u64;
                                    match view.header.kind {
                                        PageKind::Branch | PageKind::BranchV3 => {
                                            local.branch_pages += 1;
                                            let clvl = view.header.tree_level - 1;
                                            if clvl == 0 {
                                                leaf_batch.push(view.header.aux_ref);
                                                for i in 0..view.len() {
                                                    leaf_batch.push(view.child_ref_at(i));
                                                    if leaf_batch.len() >= LEAF_BATCH {
                                                        flush_leaves(
                                                            &mut leaf_batch,
                                                            &mut pids,
                                                            &mut local,
                                                            &mut local_occ,
                                                        )?;
                                                    }
                                                }
                                            } else {
                                                branch_stack.push((view.header.aux_ref, clvl));
                                                for i in 0..view.len() {
                                                    branch_stack.push((view.child_ref_at(i), clvl));
                                                }
                                            }
                                        }
                                        PageKind::Data | PageKind::DataV5 => {
                                            local.leaf_pages += 1;
                                            local.total_entries += view.len() as u64;
                                            for i in 0..view.len() {
                                                let k = view.key_at(i);
                                                view.with_value_at(i, |v| {
                                                    local.logical_bytes +=
                                                        (k.path.packed_len() + 1 + v.len()) as u64;
                                                });
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        flush_leaves(&mut leaf_batch, &mut pids, &mut local, &mut local_occ)?;
                        Ok(())
                    };

                    match run() {
                        Ok(()) => partials.lock().unwrap().push((local, local_occ)),
                        Err(e) => {
                            abort.store(true, Ordering::Relaxed);
                            let mut g = first_err.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                        }
                    }
                });
            }
        });

        if let Some(err) = first_err.into_inner().unwrap() {
            return Err(err);
        }
        for (p, occ) in partials.into_inner().unwrap() {
            stats.leaf_pages += p.leaf_pages;
            stats.branch_pages += p.branch_pages;
            stats.total_entries += p.total_entries;
            stats.physical_bytes += p.physical_bytes;
            stats.logical_bytes += p.logical_bytes;
            total_occupied += occ;
        }
    }

    if stats.physical_bytes > 0 {
        stats.avg_fill_factor = total_occupied as f64 / stats.physical_bytes as f64;
    }
    Ok(stats)
}

/// Summary of an online sibling compaction / defragmentation pass.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompactionReport {
    pub pages_scanned: u64,
    pub pages_merged: u64,
    pub pages_freed: u64,
    pub tail_pages_reclaimed: u64,
    pub fill_before: f64,
    pub fill_after: f64,
}

/// Online sibling compaction pass: scans up to `max_merges` adjacent underfilled leaf siblings
/// (`occupied_bytes < 60%` of 4 KiB) and merges them into dense CoW pages up to `target_fill_pct`
/// (`50..=95`), preserving strict B+ tree balance, key order, and format v1 invariants.
///
/// Returns `(Some(TreeCommitOutput), pages_scanned, pages_merged)` when at least one merge
/// occurred, or `(None, pages_scanned, 0)` when the tree is already dense (zero disk writes).
#[allow(clippy::too_many_arguments)]
pub fn compact_underfilled(
    root: PageRef,
    max_next_id: PageId,
    target_fill_pct: u8,
    max_merges: usize,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    new_gen: u64,
    safe_floor: u64,
) -> Result<(Option<TreeCommitOutput>, u64, u64), TreeError> {
    compact_underfilled_for_format(
        root,
        max_next_id,
        target_fill_pct,
        max_merges,
        store,
        cache,
        allocator,
        new_gen,
        safe_floor,
        false,
    )
}

/// Format-aware online sibling compaction: identical to [`compact_underfilled`] except `compact_v5`
/// encodes compacted leaves as `PageKind::DataV5` for Format v5 databases.
#[allow(clippy::too_many_arguments)]
pub fn compact_underfilled_for_format(
    root: PageRef,
    max_next_id: PageId,
    target_fill_pct: u8,
    max_merges: usize,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    new_gen: u64,
    safe_floor: u64,
    compact_v5: bool,
) -> Result<(Option<TreeCommitOutput>, u64, u64), TreeError> {
    compact_underfilled_for_format_v6(
        root,
        max_next_id,
        target_fill_pct,
        max_merges,
        store,
        cache,
        allocator,
        new_gen,
        safe_floor,
        compact_v5,
        false,
    )
}

/// Crate-internal Format v6 online sibling compaction supporting columnar single-owner storage leaves.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compact_underfilled_for_format_v6(
    root: PageRef,
    max_next_id: PageId,
    target_fill_pct: u8,
    max_merges: usize,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    new_gen: u64,
    safe_floor: u64,
    compact_v5: bool,
    columnar_v6: bool,
) -> Result<(Option<TreeCommitOutput>, u64, u64), TreeError> {
    if max_merges == 0 {
        return Ok((None, 0, 0));
    }
    let target_max_bytes = (PAGE_SIZE * target_fill_pct.clamp(50, 95) as usize) / 100;
    let underfill_bytes = (PAGE_SIZE * 60) / 100;

    // Detect Format v3/v4/v5 `FanOutPage` root and compact non-null subtrees seamlessly!
    let root_ckey = CacheKey {
        instance_id: store.instance_id(),
        page_id: root.id,
        birth_generation: root.birth_generation,
    };
    let root_page = if let Some(p) = cache.get(root_ckey) {
        p
    } else {
        let mut batch = store.read_pages(&[root.id])?;
        batch.outcomes.pop().unwrap()?
    };
    if page_kind_fast(&root_page) == Some(PageKind::FanOut) {
        let fview = FanOutPageView::decode(&root_page, Some(root), Some(max_next_id))?;
        let mut fanout = fview.to_owned_fanout();
        let mut tx = CowTx::new(
            store,
            cache,
            max_next_id,
            true,
            compact_v5,
            columnar_v6,
            false,
            false,
        );
        let mut pages_scanned = 1u64;
        let mut pages_merged = 0u64;
        let relocate_above = allocator.lowest_eligible_free_id(safe_floor);
        let mut dirty_roots: Vec<(usize, NodeHandle)> = Vec::new();

        for b in 0..256usize {
            if (pages_merged as usize) >= max_merges {
                break;
            }
            let cref = fanout.children[b];
            if cref.is_null() {
                continue;
            }
            let (new_h, changed) = compact_recursive(
                &mut tx,
                cref,
                true,
                target_max_bytes,
                underfill_bytes,
                relocate_above,
                max_merges,
                &mut pages_scanned,
                &mut pages_merged,
            )?;
            if changed {
                let collapsed = tx.collapse_root(new_h)?;
                let new_lvl = match collapsed {
                    NodeHandle::Dirty(sid) => match tx.scratch[sid].as_ref().unwrap() {
                        MutableNode::Data { .. } => 0,
                        MutableNode::Branch { level, .. } => *level,
                    },
                    NodeHandle::Committed(_) => fanout.child_levels[b],
                };
                fanout.child_levels[b] = new_lvl;
                dirty_roots.push((b, collapsed));
            }
        }

        if dirty_roots.is_empty() || pages_merged == 0 {
            return Ok((None, pages_scanned, 0));
        }

        let mut pending = Vec::new();
        for (b, h) in dirty_roots {
            let new_sub_ref =
                tx.plan_finalize(h, allocator, new_gen, safe_floor, &mut pending, false);
            fanout.children[b] = new_sub_ref;
        }
        tx.retired_pages.push(fanout.own_ref.id);
        let new_fanout_pid = allocator.alloc_one(safe_floor);
        let new_fanout_ref = PageRef::new(new_fanout_pid, new_gen);
        fanout.own_ref = new_fanout_ref;
        let encoded_fanout = fanout.encode()?;

        let mut dirty_pages = Vec::with_capacity(pending.len() + 1);
        for item in &pending {
            match item {
                PendingEncode::Data { own_ref, entries } => {
                    let slice_entries: Vec<(DbKey, &[u8])> =
                        entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
                    dirty_pages.push((
                        own_ref.id,
                        encode_data_page_with_flags(
                            compact_v5,
                            columnar_v6,
                            false,
                            *own_ref,
                            &slice_entries,
                        )?,
                    ));
                }
                PendingEncode::Branch {
                    level,
                    own_ref,
                    leftmost,
                    entries,
                } => {
                    dirty_pages.push((
                        own_ref.id,
                        encode_branch_page_for_format(true, *level, *own_ref, *leftmost, entries)?,
                    ));
                }
            }
        }
        dirty_pages.push((new_fanout_pid, encoded_fanout));
        dirty_pages.sort_unstable_by_key(|(pid, _)| *pid);

        tx.metrics.dirty_pages = dirty_pages.len() as u64;
        tx.metrics.retired_pages = tx.retired_pages.len() as u64;
        tx.metrics.merges += pages_merged;
        return Ok((
            Some(TreeCommitOutput {
                new_root: new_fanout_ref,
                dirty_pages,
                retired_pages: tx.retired_pages,
                new_leaf_spans: Vec::new(),
                metrics: tx.metrics,
            }),
            pages_scanned,
            pages_merged,
        ));
    }

    let mut tx = CowTx::new(
        store,
        cache,
        max_next_id,
        false,
        compact_v5,
        columnar_v6,
        false,
        false,
    );
    let mut pages_scanned = 0u64;
    let mut pages_merged = 0u64;
    let relocate_above = allocator.lowest_eligible_free_id(safe_floor);

    let (new_handle, changed) = compact_recursive(
        &mut tx,
        root,
        true,
        target_max_bytes,
        underfill_bytes,
        relocate_above,
        max_merges,
        &mut pages_scanned,
        &mut pages_merged,
    )?;

    if !changed || pages_merged == 0 {
        return Ok((None, pages_scanned, 0));
    }

    let collapsed = tx.collapse_root(new_handle)?;
    let mut dirty_pages = Vec::new();
    let mut new_leaf_spans = Vec::new();
    let new_root = tx.finalize(
        collapsed,
        allocator,
        new_gen,
        safe_floor,
        &mut dirty_pages,
        &mut new_leaf_spans,
        false,
    )?;
    tx.metrics.dirty_pages = dirty_pages.len() as u64;
    tx.metrics.retired_pages = tx.retired_pages.len() as u64;
    tx.metrics.merges += pages_merged;

    Ok((
        Some(TreeCommitOutput {
            new_root,
            dirty_pages,
            retired_pages: tx.retired_pages,
            new_leaf_spans,
            metrics: tx.metrics,
        }),
        pages_scanned,
        pages_merged,
    ))
}

#[allow(clippy::too_many_arguments)]
fn compact_recursive(
    tx: &mut CowTx<'_>,
    page_ref: PageRef,
    is_root: bool,
    target_max_bytes: usize,
    underfill_bytes: usize,
    relocate_above: Option<PageId>,
    max_merges: usize,
    pages_scanned: &mut u64,
    pages_merged: &mut u64,
) -> Result<(NodeHandle, bool), TreeError> {
    if (*pages_merged as usize) >= max_merges {
        return Ok((NodeHandle::Committed(page_ref), false));
    }
    let page = tx.read_committed(page_ref)?;
    let view = KvPageView::from_verified_cached_checked(&page, page_ref)?;
    if !view.is_branch() {
        *pages_scanned += 1;
        // Relocate a single-leaf root if it sits stranded above low free holes!
        if let Some(lo) = relocate_above
            && page_ref.id > lo
            && (*pages_merged as usize) < max_merges
        {
            view.verify_local_singleton_hashes()?;
            tx.retired_pages.push(page_ref.id);
            let sid = tx.alloc_scratch(MutableNode::Data {
                entries: view.to_data_entries(),
            });
            *pages_merged += 1;
            return Ok((NodeHandle::Dirty(sid), true));
        }
        return Ok((NodeHandle::Committed(page_ref), false));
    }

    let level = view.header.tree_level;
    let leftmost_ref = view.header.aux_ref;
    let branch_entries = view.to_branch_entries();

    if level == 1 {
        // Level-1 branch: children are leaf DataPages.
        let mut child_refs = Vec::with_capacity(branch_entries.len() + 1);
        child_refs.push(leftmost_ref);
        let mut fences = Vec::with_capacity(branch_entries.len());
        for (fence, cref) in branch_entries {
            fences.push(fence);
            child_refs.push(cref);
        }
        *pages_scanned += child_refs.len() as u64;

        // Read each child leaf's occupied bytes.
        let mut leaf_pages = Vec::with_capacity(child_refs.len());
        let mut leaf_occupied = Vec::with_capacity(child_refs.len());
        for &cref in &child_refs {
            let lp = tx.read_committed(cref)?;
            let lv = KvPageView::from_verified_cached_checked(&lp, cref)?;
            leaf_occupied.push(lv.occupied_bytes());
            leaf_pages.push(lp);
        }

        // Non-root branches must retain at least 2 children so tree height stays uniform.
        let min_children = if is_root { 1 } else { 2 };
        let mut new_children: Vec<NodeHandle> = Vec::with_capacity(child_refs.len());
        let mut new_fences: Vec<DbKey> = Vec::with_capacity(fences.len());
        let mut any_merged = false;

        let mut i = 0usize;
        while i < child_refs.len() {
            let remaining_after = child_refs.len() - i - 1;
            let current_total_if_merge = new_children.len() + 1 + remaining_after.saturating_sub(1);

            if (*pages_merged as usize) < max_merges
                && i + 1 < child_refs.len()
                && current_total_if_merge >= min_children
                && (leaf_occupied[i] < underfill_bytes || leaf_occupied[i + 1] < underfill_bytes)
            {
                let lv0 = KvPageView::from_verified_cached_checked(&leaf_pages[i], child_refs[i])?;
                lv0.verify_local_singleton_hashes()?;
                let mut combined = lv0.to_data_entries();
                let mut merged_here = 0usize;
                let mut j = i + 1;

                while j < child_refs.len() && (*pages_merged as usize) + merged_here < max_merges {
                    let rem_after_j = child_refs.len() - j - 1;
                    if new_children.len() + 1 + rem_after_j < min_children {
                        break;
                    }
                    let lv_next =
                        KvPageView::from_verified_cached_checked(&leaf_pages[j], child_refs[j])?;
                    lv_next.verify_local_singleton_hashes()?;
                    let next_entries = lv_next.to_data_entries();
                    let cand_len = combined.len() + next_entries.len();
                    let est_bytes = encoded_data_page_bytes_with_flags(
                        tx.compact_v5,
                        tx.columnar_v6,
                        cand_len,
                        |idx| {
                            if idx < combined.len() {
                                (combined[idx].0, combined[idx].1.as_slice())
                            } else {
                                let e = &next_entries[idx - combined.len()];
                                (e.0, e.1.as_slice())
                            }
                        },
                    );
                    if est_bytes <= target_max_bytes {
                        combined.extend(next_entries);
                        merged_here += 1;
                        j += 1;
                    } else {
                        break;
                    }
                }

                if merged_here > 0 {
                    // Retire all old leaves `[i..j]` and allocate one dirty merged leaf.
                    for &old_ref in &child_refs[i..j] {
                        tx.retired_pages.push(old_ref.id);
                    }
                    if !new_children.is_empty() {
                        new_fences.push(fences[i - 1]);
                    }
                    let sid = tx.alloc_scratch(MutableNode::Data { entries: combined });
                    new_children.push(NodeHandle::Dirty(sid));
                    *pages_merged += merged_here as u64;
                    any_merged = true;
                    i = j;
                    continue;
                }
            }

            if !new_children.is_empty() {
                new_fences.push(fences[i - 1]);
            }
            // Tail relocation: if this surviving leaf is stranded at a high PageId while lower
            // eligible free holes exist, relocate it into a low PageId so the file tail shrinks!
            if let Some(lo) = relocate_above
                && child_refs[i].id > lo
                && (*pages_merged as usize) < max_merges
            {
                let lv = KvPageView::from_verified_cached_checked(&leaf_pages[i], child_refs[i])?;
                lv.verify_local_singleton_hashes()?;
                tx.retired_pages.push(child_refs[i].id);
                let sid = tx.alloc_scratch(MutableNode::Data {
                    entries: lv.to_data_entries(),
                });
                new_children.push(NodeHandle::Dirty(sid));
                *pages_merged += 1;
                any_merged = true;
            } else {
                new_children.push(NodeHandle::Committed(child_refs[i]));
            }
            i += 1;
        }

        // Also relocate this level-1 branch itself if it sits above low free holes.
        if !any_merged {
            if let Some(lo) = relocate_above
                && page_ref.id > lo
                && (*pages_merged as usize) < max_merges
            {
                *pages_merged += 1;
            } else {
                return Ok((NodeHandle::Committed(page_ref), false));
            }
        }

        tx.retired_pages.push(page_ref.id);
        let mut iter = new_children.into_iter();
        let new_leftmost = iter.next().expect("at least one child");
        let new_entries: Vec<(DbKey, NodeHandle)> = new_fences.into_iter().zip(iter).collect();
        let sid = tx.alloc_scratch(MutableNode::Branch {
            level: 1,
            leftmost: new_leftmost,
            entries: new_entries,
        });
        return Ok((NodeHandle::Dirty(sid), true));
    }

    // Higher branch (`level >= 2`): recurse into children.
    let (new_leftmost, mut any_changed) = compact_recursive(
        tx,
        leftmost_ref,
        false,
        target_max_bytes,
        underfill_bytes,
        relocate_above,
        max_merges,
        pages_scanned,
        pages_merged,
    )?;
    let mut new_entries = Vec::with_capacity(branch_entries.len());
    for (fence, cref) in branch_entries {
        let (updated, ch) = compact_recursive(
            tx,
            cref,
            false,
            target_max_bytes,
            underfill_bytes,
            relocate_above,
            max_merges,
            pages_scanned,
            pages_merged,
        )?;
        any_changed |= ch;
        new_entries.push((fence, updated));
    }

    if !any_changed {
        if let Some(lo) = relocate_above
            && page_ref.id > lo
            && (*pages_merged as usize) < max_merges
        {
            *pages_merged += 1;
        } else {
            return Ok((NodeHandle::Committed(page_ref), false));
        }
    }

    tx.retired_pages.push(page_ref.id);
    let sid = tx.alloc_scratch(MutableNode::Branch {
        level,
        leftmost: new_leftmost,
        entries: new_entries,
    });
    Ok((NodeHandle::Dirty(sid), true))
}

/// Range-scan all `(DbKey, &[u8])` entries in inclusive bounds `[lo, hi]` in strict sorted order,
/// using `S3FifoPageCache` (and admitting cold pages into `cache`) with batched level-0 reads.
#[inline(always)]
pub fn scan_range<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    lo: DbKey,
    hi: DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    on_entry: F,
) -> Result<(), TreeError>
where
    F: FnMut(DbKey, &[u8]),
{
    scan_range_with_jump(
        physical_root,
        max_next_id,
        lo,
        hi,
        store,
        cache,
        None,
        on_entry,
    )
}

/// Ordered inclusive range scan `[lo, hi]` accelerated by an optional [`PrefixJumpTable`],
/// lock-free [`UpperTreePinSnapshot`], zero-allocation single-child fast descent,
/// O(log n) `ParsedBranch` routing, and `KvPageView::lower_bound` leaf seek!
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn scan_range_with_jump<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    lo: DbKey,
    hi: DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    on_entry: F,
) -> Result<(), TreeError>
where
    F: FnMut(DbKey, &[u8]),
{
    scan_range_with_jump_and_lidx(
        physical_root,
        max_next_id,
        lo,
        hi,
        store,
        cache,
        jump_table,
        None,
        on_entry,
    )
}

/// Milestone 57b: 1-hop `.lidx`-accelerated inclusive range scan `[lo, hi]` with single-leaf
/// strict-interior verification (`first_key < lo && hi < last_key`) and sound B+ tree fallback.
#[allow(clippy::too_many_arguments)]
pub fn scan_range_with_jump_and_lidx<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    lo: DbKey,
    hi: DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
    mut on_entry: F,
) -> Result<(), TreeError>
where
    F: FnMut(DbKey, &[u8]),
{
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, lidx);
    scan_range_leaf_views_core::<false, false, _>(ctx, lo, hi, usize::MAX, None, |view| {
        visit_leaf_view_range::<false, _>(view, &lo, &hi, &mut on_entry)
    })
    .map(|_| ())
}

/// Milestone 47 + 57b: Ordered inclusive leaf-view range scan `[lo, hi]` passing each verified
/// leaf [`KvPageView`] directly to `on_leaf`, accelerated by `.lidx` single-leaf strict-interior
/// verification (`first_key < lo && hi < last_key`) with sound B+ tree fallback!
///
/// # Locking contract
/// On cache hits, `on_leaf` executes while holding an `S3FifoPageCache` shard read lock.
/// Callers MUST NOT re-enter `cache` (e.g., triggering cold reads or cache admission) from
/// inside `on_leaf`, or they risk self-deadlock on the same shard lock.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_range_leaf_views_with_jump_and_lidx<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    lo: DbKey,
    hi: DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
    on_leaf: F,
) -> Result<(), TreeError>
where
    F: FnMut(&KvPageView<'_>),
{
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, lidx);
    scan_range_leaf_views_core::<false, false, _>(ctx, lo, hi, usize::MAX, None, on_leaf)
        .map(|_| ())
}

/// Ordered inclusive `KeyTag::FlatAccount`-only range scan `[lo, hi]` that prunes 100% of
/// interior mega-contract `FlatStorage` / `StorageMerkleAnchor` subtrees at the `BranchPage`
/// level using separator bounds — avoiding reading hundreds of co-located storage pages on
/// WETH/USDT/USDC buckets while preserving exact yellow-paper completeness!
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn scan_accounts_in_range<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    lo: DbKey,
    hi: DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    on_account: F,
) -> Result<(), TreeError>
where
    F: FnMut(DbKey, &[u8]),
{
    scan_accounts_in_range_with_lidx(
        physical_root,
        max_next_id,
        lo,
        hi,
        store,
        cache,
        jump_table,
        None,
        on_account,
    )
}

/// Milestone 57b: 1-hop `.lidx`-accelerated `FlatAccount`-only range scan `[lo, hi]` with
/// single-leaf strict-interior fast path and full branch-level mega-contract pruning on fallback.
#[allow(clippy::too_many_arguments)]
pub fn scan_accounts_in_range_with_lidx<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    lo: DbKey,
    hi: DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
    mut on_account: F,
) -> Result<(), TreeError>
where
    F: FnMut(DbKey, &[u8]),
{
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, lidx);
    scan_range_leaf_views_core::<true, false, _>(ctx, lo, hi, usize::MAX, None, |view| {
        visit_leaf_view_range::<true, _>(view, &lo, &hi, &mut on_account)
    })
    .map(|_| ())
}

type RangeNodeItem = (PageRef, Option<u8>, Option<DbKey>, Option<DbKey>);

enum FastRangeResult {
    Visited,
    Leaf(PageRef),
    Empty,
    Children(Vec<RangeNodeItem>),
    Cold(RangeNodeItem),
}

#[inline(always)]
fn emit_parsed_branch_range_children<const ACCOUNT_ONLY: bool, F>(
    branch: &ParsedBranch,
    page: &AlignedPage,
    lo: &DbKey,
    hi: &DbKey,
    p_lo: Option<&DbKey>,
    p_hi: Option<&DbKey>,
    mut emit: F,
) where
    F: FnMut(PageRef, Option<DbKey>, Option<DbKey>),
{
    if ACCOUNT_ONLY {
        branch.visit_overlapping_account_children(page, lo, hi, p_lo, p_hi, emit);
    } else {
        branch.visit_overlapping_children(page, lo, hi, |r| emit(r, None, None));
    }
}

#[inline(always)]
fn emit_kv_range_children<const ACCOUNT_ONLY: bool, F>(
    view: &KvPageView<'_>,
    lo: &DbKey,
    hi: &DbKey,
    p_lo: Option<&DbKey>,
    p_hi: Option<&DbKey>,
    mut emit: F,
) where
    F: FnMut(PageRef, Option<DbKey>, Option<DbKey>),
{
    if ACCOUNT_ONLY {
        for (r, cl, ch) in view.overlapping_account_children(lo, hi, p_lo, p_hi) {
            emit(r, cl, ch);
        }
    } else {
        for r in view.overlapping_children(lo, hi) {
            emit(r, None, None);
        }
    }
}

/// Milestone 44: Stack-only zero-allocation single-child range descent using lock-free
/// [`UpperTreePinSnapshot`] for `level >= 2` (`0` `RwLock`s, `0` `Vec`s).
#[allow(clippy::too_many_arguments)]
fn fast_descend_single_range<const ACCOUNT_ONLY: bool, F>(
    ctx: &TreeReadCtx<'_>,
    start_ref: PageRef,
    start_lvl: Option<u8>,
    lo: &DbKey,
    hi: &DbKey,
    upper_snap: Option<&UpperTreePinSnapshot>,
    allow_inline_leaf_visit: bool,
    on_leaf: &mut F,
) -> Result<FastRangeResult, TreeError>
where
    F: FnMut(&KvPageView<'_>),
{
    enum FastStep {
        Next(PageRef, u8, Option<DbKey>, Option<DbKey>),
        Visited,
        Empty,
        Children(Vec<RangeNodeItem>),
    }

    let cache = ctx.cache;
    let instance_id = ctx.instance_id;
    let mut cur_ref = start_ref;
    let mut cur_lvl = start_lvl;
    let mut p_lo: Option<DbKey> = None;
    let mut p_hi: Option<DbKey> = None;

    loop {
        if cur_lvl == Some(0) {
            return Ok(FastRangeResult::Leaf(cur_ref));
        }
        let step = probe_upper_or_cache(
            cache,
            upper_snap,
            cache_key(instance_id, cur_ref),
            cur_lvl,
            |page, parsed_branch| -> Result<FastStep, TreeError> {
                if let Some(branch) = parsed_branch {
                    check_parsed_branch(branch, cur_ref, cur_lvl)?;
                    let child_lvl = branch.tree_level - 1;
                    if ACCOUNT_ONLY {
                        return Ok(
                            match branch.single_overlapping_account_child(
                                page,
                                lo,
                                hi,
                                p_lo.as_ref(),
                                p_hi.as_ref(),
                            ) {
                                SingleAccountChild::Empty => FastStep::Empty,
                                SingleAccountChild::One(c, cl, ch) => {
                                    FastStep::Next(c, child_lvl, cl, ch)
                                }
                                SingleAccountChild::Multi => {
                                    let mut children = Vec::with_capacity(4);
                                    branch.visit_overlapping_account_children(
                                        page,
                                        lo,
                                        hi,
                                        p_lo.as_ref(),
                                        p_hi.as_ref(),
                                        |r, cl, ch| children.push((r, Some(child_lvl), cl, ch)),
                                    );
                                    FastStep::Children(children)
                                }
                            },
                        );
                    }
                    return Ok(match branch.single_overlapping_child(page, lo, hi) {
                        Some(c) => FastStep::Next(c, child_lvl, None, None),
                        None => {
                            let mut children = Vec::with_capacity(4);
                            branch.visit_overlapping_children(page, lo, hi, |r| {
                                children.push((r, Some(child_lvl), None, None));
                            });
                            FastStep::Children(children)
                        }
                    });
                }
                with_decoded_page::<true, _, _, _, _>(
                    page,
                    cur_ref,
                    cur_lvl,
                    0,
                    &mut *on_leaf,
                    |fview, page_lvl, _| {
                        let (b_lo, b_hi) = fanout_bucket_bounds(lo, hi);
                        if b_lo == b_hi {
                            return match fview.child(b_lo) {
                                Some((cref, clvl)) => {
                                    if clvl >= page_lvl {
                                        return Err(TreeError::LevelMismatch {
                                            expected: page_lvl.saturating_sub(1),
                                            actual: clvl,
                                        });
                                    }
                                    Ok(FastStep::Next(cref, clvl, None, None))
                                }
                                None => Ok(FastStep::Empty),
                            };
                        }
                        let mut children = Vec::new();
                        for b in b_lo..=b_hi {
                            if let Some((cref, clvl)) = fview.child(b) {
                                if clvl >= page_lvl {
                                    return Err(TreeError::LevelMismatch {
                                        expected: page_lvl.saturating_sub(1),
                                        actual: clvl,
                                    });
                                }
                                children.push((cref, Some(clvl), None, None));
                            }
                        }
                        Ok(match children.len() {
                            0 => FastStep::Empty,
                            1 => {
                                let (cref, Some(clvl), cl, ch) = children[0] else {
                                    unreachable!();
                                };
                                FastStep::Next(cref, clvl, cl, ch)
                            }
                            _ => FastStep::Children(children),
                        })
                    },
                    |view, page_lvl, on_leaf| match view.header.kind {
                        PageKind::Data | PageKind::DataV5 => {
                            if allow_inline_leaf_visit {
                                on_leaf(view);
                                Ok(FastStep::Visited)
                            } else {
                                Ok(FastStep::Next(cur_ref, 0, None, None))
                            }
                        }
                        PageKind::Branch | PageKind::BranchV3 => {
                            let child_lvl = page_lvl - 1;
                            let mut children = Vec::new();
                            emit_kv_range_children::<ACCOUNT_ONLY, _>(
                                view,
                                lo,
                                hi,
                                p_lo.as_ref(),
                                p_hi.as_ref(),
                                |r, cl, ch| children.push((r, Some(child_lvl), cl, ch)),
                            );
                            Ok(match children.len() {
                                0 => FastStep::Empty,
                                1 => {
                                    let (cref, Some(clvl), cl, ch) = children[0] else {
                                        unreachable!();
                                    };
                                    FastStep::Next(cref, clvl, cl, ch)
                                }
                                _ => FastStep::Children(children),
                            })
                        }
                        actual => Err(TreeError::Page(PageError::UnexpectedKind {
                            expected: PageKind::Data,
                            actual,
                        })),
                    },
                )
                .map(|(s, _)| s)
            },
        );

        match step {
            Some(Ok(FastStep::Next(c, cl, cl_lo, cl_hi))) => {
                cur_ref = c;
                cur_lvl = Some(cl);
                p_lo = cl_lo;
                p_hi = cl_hi;
            }
            Some(Ok(FastStep::Visited)) => return Ok(FastRangeResult::Visited),
            Some(Ok(FastStep::Empty)) => return Ok(FastRangeResult::Empty),
            Some(Ok(FastStep::Children(children))) => {
                return Ok(FastRangeResult::Children(children));
            }
            None => return Ok(FastRangeResult::Cold((cur_ref, cur_lvl, p_lo, p_hi))),
            Some(Err(e)) => return Err(e),
        }
    }
}

#[inline(always)]
fn visit_leaf_view_range<const ACCOUNT_ONLY: bool, F>(
    view: &KvPageView<'_>,
    lo: &DbKey,
    hi: &DbKey,
    on_entry: &mut F,
) where
    F: FnMut(DbKey, &[u8]),
{
    let start_i = view.lower_bound(lo);
    let end_i = view.upper_bound_from(start_i, hi);
    for i in start_i..end_i {
        if ACCOUNT_ONLY && view.entry_tag(i) != KeyTag::FlatAccount {
            continue;
        }
        let k = view.key_at(i);
        view.with_value_at(i, |v| on_entry(k, v));
    }
}

/// Visit a single leaf page with ONE shard lock (`cache.get_with`), avoiding redundant
/// `cache.contains` + `cache.get_with` double-locking and populating `cache` on cold misses.
fn visit_single_leaf_range<const HAS_CANCEL: bool, F>(
    ctx: &TreeReadCtx<'_>,
    lref: PageRef,
    cancel: Option<&AtomicBool>,
    on_leaf: &mut F,
) -> Result<bool, TreeError>
where
    F: FnMut(&KvPageView<'_>),
{
    let ckey = ctx.ckey(lref);
    let hit = ctx.cache.get_with(ckey, |page| {
        let view = KvPageView::from_verified_cached_checked(page, lref)?;
        if !view.is_data() {
            return Err(TreeError::Page(PageError::UnexpectedKind {
                expected: PageKind::Data,
                actual: view.header.kind,
            }));
        }
        on_leaf(&view);
        Ok(true)
    });
    match hit {
        Some(res) => res,
        None => {
            let mut batch = ctx.store.read_pages(&[lref.id]).map_err(TreeError::Io)?;
            if is_cancelled::<HAS_CANCEL>(cancel) {
                return Ok(false);
            }
            let page = batch.outcomes.pop().unwrap().map_err(TreeError::Io)?;
            let view = KvPageView::decode(&page, Some(lref), None, Some(ctx.max_next_id))
                .map_err(TreeError::Page)?;
            if !view.is_data() {
                return Err(TreeError::Page(PageError::UnexpectedKind {
                    expected: PageKind::Data,
                    actual: view.header.kind,
                }));
            }
            on_leaf(&view);
            ctx.cache.insert_arc(ckey, page, 0);
            Ok(true)
        }
    }
}

#[inline(always)]
fn try_visit_lidx_strict_interior<const ACCOUNT_ONLY: bool, F>(
    view: &KvPageView<'_>,
    expected_ref: PageRef,
    snapshot_gen: u64,
    lo: DbKey,
    hi: DbKey,
    on_leaf: &mut F,
) -> bool
where
    F: FnMut(&KvPageView<'_>),
{
    if !is_valid_lidx_leaf_view(view, expected_ref, snapshot_gen, 2) {
        return false;
    }
    if !ACCOUNT_ONLY {
        if view.cmp_key_at(0, &lo) == std::cmp::Ordering::Less
            && view.cmp_key_at(view.len() - 1, &hi) == std::cmp::Ordering::Greater
        {
            on_leaf(view);
            return true;
        }
        return false;
    }
    let first = view.key_at(0);
    let last = view.key_at(view.len() - 1);
    if first < lo && hi < last {
        if crate::page::interval_can_contain_flat_account(Some(&first), Some(&last)) {
            on_leaf(view);
        }
        return true;
    }
    false
}

/// Milestone 57b: Single-Leaf Range Fast Path (100% Soundness Proof):
/// If both endpoints map to the SAME live unretired leaf `lref` AND `first_key < lo && hi < last_key`,
/// strict B+ tree ordering guarantees 100% of `[lo, hi]` across the entire DB lives strictly
/// inside `lref` — zero L2/L1 branch reads!
fn try_visit_single_leaf_range_lidx<const ACCOUNT_ONLY: bool, const HAS_CANCEL: bool, F>(
    ctx: &TreeReadCtx<'_>,
    lo: DbKey,
    hi: DbKey,
    cancel: Option<&AtomicBool>,
    on_leaf: &mut F,
) -> Result<bool, TreeError>
where
    F: FnMut(&KvPageView<'_>),
{
    if ACCOUNT_ONLY && !crate::page::interval_can_contain_flat_account(Some(&lo), Some(&hi)) {
        return Ok(true);
    }
    let Some(pld) = ctx.bound_lidx() else {
        return Ok(false);
    };
    if let (Some(lo_ref), Some(hi_ref)) = (
        pld.lookup_live_key(&lo).filter(|r| r.id < ctx.max_next_id),
        pld.lookup_live_key(&hi).filter(|r| r.id < ctx.max_next_id),
    ) && lo_ref == hi_ref
    {
        let snapshot_gen = pld.bound_disk_gen();
        let ckey = ctx.ckey(lo_ref);
        let cached = ctx.cache.get_with(ckey, |page| {
            let Ok(view) = KvPageView::from_verified_cached_checked(page, lo_ref) else {
                return false;
            };
            try_visit_lidx_strict_interior::<ACCOUNT_ONLY, _>(
                &view,
                lo_ref,
                snapshot_gen,
                lo,
                hi,
                on_leaf,
            )
        });
        match cached {
            Some(true) => {
                pld.dir.record_hit();
                return Ok(true);
            }
            Some(false) => {
                pld.dir.record_fallback();
            }
            None => {
                if is_cancelled::<HAS_CANCEL>(cancel) {
                    return Ok(false);
                }
                pld.dir.record_disk_read();
                if let Ok(mut batch) = ctx.store.read_pages(&[lo_ref.id])
                    && let Some(Ok(page)) = batch.outcomes.pop()
                    && let Ok(view) =
                        KvPageView::decode(&page, Some(lo_ref), None, Some(ctx.max_next_id))
                {
                    let is_leaf = view.is_leaf();
                    if is_cancelled::<HAS_CANCEL>(cancel) {
                        if is_leaf && ctx.cache_enabled() {
                            ctx.cache.insert_arc(ckey, page, 0);
                        }
                        return Ok(false);
                    }
                    let handled = try_visit_lidx_strict_interior::<ACCOUNT_ONLY, _>(
                        &view,
                        lo_ref,
                        snapshot_gen,
                        lo,
                        hi,
                        on_leaf,
                    );
                    if is_leaf && ctx.cache_enabled() {
                        ctx.cache.insert_arc(ckey, page, 0);
                    }
                    if handled {
                        pld.dir.record_hit();
                        return Ok(true);
                    }
                }
                pld.dir.record_fallback();
            }
        }
    } else {
        pld.dir.record_fallback();
    }
    Ok(false)
}

/// Unified single-range leaf-view scanner shared by `scan_range_with_jump_and_lidx`,
/// `scan_range_leaf_views_with_jump_and_lidx`, `scan_accounts_in_range_with_lidx`
/// (`BOUNDED = false`), and `scan_range_leaf_views_bounded_with_jump_and_lidx` (`BOUNDED = true`).
fn scan_range_leaf_views_core<const ACCOUNT_ONLY: bool, const BOUNDED: bool, F>(
    ctx: &TreeReadCtx<'_>,
    lo: DbKey,
    hi: DbKey,
    max_leaves: usize,
    cancel: Option<&AtomicBool>,
    mut on_leaf: F,
) -> Result<bool, TreeError>
where
    F: FnMut(&KvPageView<'_>),
{
    if lo > hi {
        return Ok(true);
    }
    if is_cancelled::<BOUNDED>(cancel) {
        return Ok(false);
    }

    // In bounded mode, honor `max_leaves >= 1` upfront; in unbounded mode (M58-W1), warm caches
    // descend RAM-resident upper levels first and invoke `.lidx` only on `FastRangeResult::Cold`!
    if BOUNDED {
        if max_leaves >= 1
            && try_visit_single_leaf_range_lidx::<ACCOUNT_ONLY, true, _>(
                ctx,
                lo,
                hi,
                cancel,
                &mut on_leaf,
            )?
        {
            return Ok(true);
        }
        if is_cancelled::<true>(cancel) {
            return Ok(false);
        }
    } else if !ctx.cache_enabled()
        && try_visit_single_leaf_range_lidx::<ACCOUNT_ONLY, false, _>(
            ctx,
            lo,
            hi,
            None,
            &mut on_leaf,
        )?
    {
        return Ok(true);
    }

    let upper_guard = ctx.cache.load_upper_pin_snapshot();
    let upper_snap = upper_guard.as_deref();
    let (start_ref, start_lvl) = ctx.start_for_range(&lo, &hi);

    let leaf_refs = match fast_descend_single_range::<ACCOUNT_ONLY, _>(
        ctx,
        start_ref,
        start_lvl,
        &lo,
        &hi,
        upper_snap,
        !BOUNDED || max_leaves > 0,
        &mut on_leaf,
    )? {
        FastRangeResult::Visited | FastRangeResult::Empty => return Ok(true),
        FastRangeResult::Leaf(lref) => {
            if BOUNDED && (max_leaves == 0 || is_cancelled::<true>(cancel)) {
                return Ok(false);
            }
            return visit_single_leaf_range::<BOUNDED, _>(ctx, lref, cancel, &mut on_leaf);
        }
        FastRangeResult::Children(initial_level) => {
            match collect_single_range_leaves_ordered_from_level::<ACCOUNT_ONLY, BOUNDED>(
                ctx,
                initial_level,
                &lo,
                &hi,
                upper_snap,
                cancel,
            )? {
                Some(leaves) => leaves,
                None => return Ok(false),
            }
        }
        FastRangeResult::Cold(item) => {
            if !BOUNDED
                && ctx.cache_enabled()
                && try_visit_single_leaf_range_lidx::<ACCOUNT_ONLY, false, _>(
                    ctx,
                    lo,
                    hi,
                    None,
                    &mut on_leaf,
                )?
            {
                return Ok(true);
            }
            match collect_single_range_leaves_ordered_from_level::<ACCOUNT_ONLY, BOUNDED>(
                ctx,
                vec![item],
                &lo,
                &hi,
                upper_snap,
                cancel,
            )? {
                Some(leaves) => leaves,
                None => return Ok(false),
            }
        }
    };

    if is_cancelled::<BOUNDED>(cancel) {
        return Ok(false);
    }
    if leaf_refs.is_empty() {
        return Ok(true);
    }
    if BOUNDED && leaf_refs.len() > max_leaves {
        return Ok(false);
    }
    if leaf_refs.len() == 1 {
        return visit_single_leaf_range::<BOUNDED, _>(ctx, leaf_refs[0], cancel, &mut on_leaf);
    }

    // Batch-fetch any uncached leaf pages in ONE `read_pages` call (coalesced `io_uring` wave!).
    let cache_enabled = ctx.cache_enabled();
    let keep_local = BOUNDED || !cache_enabled;
    let mut missing: Vec<PageRef> = Vec::new();
    for &lref in &leaf_refs {
        if !cache_enabled || !ctx.cache.contains(ctx.ckey(lref)) {
            missing.push(lref);
        }
    }
    let mut local_pages: Vec<(PageRef, Arc<AlignedPage>)> = Vec::new();
    if !missing.is_empty() {
        if is_cancelled::<BOUNDED>(cancel) {
            return Ok(false);
        }
        missing.sort_unstable_by_key(|r| (r.id, r.birth_generation));
        missing.dedup();
        let pids: Vec<PageId> = missing.iter().map(|r| r.id).collect();
        let batch = ctx.store.read_pages(&pids).map_err(TreeError::Io)?;
        for (lref, outcome) in missing.into_iter().zip(batch.outcomes) {
            if is_cancelled::<BOUNDED>(cancel) {
                return Ok(false);
            }
            let page = outcome.map_err(TreeError::Io)?;
            let view = KvPageView::decode(&page, Some(lref), None, Some(ctx.max_next_id))
                .map_err(TreeError::Page)?;
            if !view.is_data() {
                return Err(TreeError::Page(PageError::UnexpectedKind {
                    expected: PageKind::Data,
                    actual: view.header.kind,
                }));
            }
            if keep_local {
                if cache_enabled {
                    ctx.cache.insert_arc(ctx.ckey(lref), Arc::clone(&page), 0);
                }
                local_pages.push((lref, page));
            } else {
                ctx.cache.insert_arc(ctx.ckey(lref), page, 0);
            }
        }
    }

    for lref in leaf_refs {
        if is_cancelled::<BOUNDED>(cancel) {
            return Ok(false);
        }
        if keep_local
            && let Ok(idx) = local_pages
                .binary_search_by_key(&(lref.id, lref.birth_generation), |(r, _)| {
                    (r.id, r.birth_generation)
                })
        {
            let view = KvPageView::from_verified_cached_checked(&local_pages[idx].1, lref)?;
            on_leaf(&view);
            continue;
        }
        let hit = ctx.cache.get_with(ctx.ckey(lref), |page| {
            let view = KvPageView::from_verified_cached_checked(page, lref)?;
            if !view.is_data() {
                return Err(TreeError::Page(PageError::UnexpectedKind {
                    expected: PageKind::Data,
                    actual: view.header.kind,
                }));
            }
            on_leaf(&view);
            Ok(())
        });
        match hit {
            Some(res) => res?,
            None => {
                // Evicted under cache pressure between batch load and visit: fetch directly.
                let mut batch = ctx.store.read_pages(&[lref.id]).map_err(TreeError::Io)?;
                if is_cancelled::<BOUNDED>(cancel) {
                    return Ok(false);
                }
                let page = batch.outcomes.pop().unwrap().map_err(TreeError::Io)?;
                let view = KvPageView::decode(&page, Some(lref), None, Some(ctx.max_next_id))
                    .map_err(TreeError::Page)?;
                if !view.is_data() {
                    return Err(TreeError::Page(PageError::UnexpectedKind {
                        expected: PageKind::Data,
                        actual: view.header.kind,
                    }));
                }
                on_leaf(&view);
            }
        }
    }
    Ok(true)
}

/// Milestone 51: Bounded, cooperatively cancellable ordered leaf-view range scan `[lo, hi]`.
///
/// Returns `Ok(true)` if the entire range `[lo, hi]` spanned `<= max_leaves` leaves and every
/// leaf was visited cleanly; returns `Ok(false)` immediately (without reading cold leaves) if
/// the range spans `> max_leaves` leaves or `cancel` becomes `true`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn scan_range_leaf_views_bounded_with_jump<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    lo: DbKey,
    hi: DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    max_leaves: usize,
    cancel: Option<&AtomicBool>,
    on_leaf: F,
) -> Result<bool, TreeError>
where
    F: FnMut(&KvPageView<'_>),
{
    scan_range_leaf_views_bounded_with_jump_and_lidx(
        physical_root,
        max_next_id,
        lo,
        hi,
        store,
        cache,
        jump_table,
        None,
        max_leaves,
        cancel,
        on_leaf,
    )
}

/// Milestone 57b: 1-hop `.lidx`-accelerated bounded, cooperatively cancellable leaf-range scanner
/// (strictly honors `max_leaves` cap and `cancel` checks, skipping L2/L1 branch reads on verified
/// single-leaf interior hits!).
#[allow(clippy::too_many_arguments)]
pub fn scan_range_leaf_views_bounded_with_jump_and_lidx<F>(
    physical_root: PageRef,
    max_next_id: PageId,
    lo: DbKey,
    hi: DbKey,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
    max_leaves: usize,
    cancel: Option<&AtomicBool>,
    on_leaf: F,
) -> Result<bool, TreeError>
where
    F: FnMut(&KvPageView<'_>),
{
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, lidx);
    scan_range_leaf_views_core::<false, true, _>(ctx, lo, hi, max_leaves, cancel, on_leaf)
}

/// Level-by-level ordered leaf collector for a SINGLE `(lo, hi)` range scan starting from an
/// already-initialized `cur_level` frontier: preserves strict left-to-right key order while
/// probing lock-free [`UpperTreePinSnapshot`] for `level >= 2` and batch-reading ALL cold branches
/// at each tree level in ONE coalesced `store.read_pages` `io_uring` wave!
fn collect_single_range_leaves_ordered_from_level<const ACCOUNT_ONLY: bool, const BOUNDED: bool>(
    ctx: &TreeReadCtx<'_>,
    mut cur_level: Vec<RangeNodeItem>,
    lo: &DbKey,
    hi: &DbKey,
    upper_snap: Option<&UpperTreePinSnapshot>,
    cancel: Option<&AtomicBool>,
) -> Result<Option<Vec<PageRef>>, TreeError> {
    enum ResolvedNode {
        Leaf(PageRef),
        Children(Vec<(PageRef, u8, Option<DbKey>, Option<DbKey>)>),
    }

    #[inline(always)]
    fn resolve_fanout_range_node(
        fview: &FanOutPageView<'_>,
        lo: &DbKey,
        hi: &DbKey,
    ) -> Result<ResolvedNode, TreeError> {
        let (b_lo, b_hi) = fanout_bucket_bounds(lo, hi);
        let mut children = Vec::new();
        for b in b_lo..=b_hi {
            if let Some((cref, clvl)) = fview.child(b) {
                children.push((cref, clvl, None, None));
            }
        }
        Ok(ResolvedNode::Children(children))
    }

    #[inline(always)]
    fn resolve_kv_range_node<const ACCOUNT_ONLY: bool>(
        view: &KvPageView<'_>,
        page_ref: PageRef,
        page_lvl: u8,
        lo: &DbKey,
        hi: &DbKey,
        p_lo: Option<&DbKey>,
        p_hi: Option<&DbKey>,
    ) -> Result<ResolvedNode, TreeError> {
        match view.header.kind {
            PageKind::Data | PageKind::DataV5 => Ok(ResolvedNode::Leaf(page_ref)),
            PageKind::Branch | PageKind::BranchV3 => {
                let child_lvl = page_lvl - 1;
                let children = if ACCOUNT_ONLY {
                    view.overlapping_account_children(lo, hi, p_lo, p_hi)
                        .into_iter()
                        .map(|(r, cl, ch)| (r, child_lvl, cl, ch))
                        .collect()
                } else {
                    view.overlapping_children(lo, hi)
                        .into_iter()
                        .map(|r| (r, child_lvl, None, None))
                        .collect()
                };
                Ok(ResolvedNode::Children(children))
            }
            actual => Err(TreeError::Page(PageError::UnexpectedKind {
                expected: PageKind::Data,
                actual,
            })),
        }
    }

    let TreeReadCtx {
        max_next_id,
        instance_id,
        store,
        cache,
        ..
    } = *ctx;
    let mut out_leaves: Vec<PageRef> = Vec::with_capacity(4);

    while !cur_level.is_empty() {
        if is_cancelled::<BOUNDED>(cancel) {
            return Ok(None);
        }
        if cur_level.iter().all(|item| item.1 == Some(0)) {
            out_leaves.extend(cur_level.into_iter().map(|item| item.0));
            break;
        }

        let mut resolved: Vec<Option<ResolvedNode>> = Vec::with_capacity(cur_level.len());
        let mut cold_indices: Vec<usize> = Vec::new();
        for (idx, item) in cur_level.iter().enumerate() {
            let (page_ref, expected_level, ref p_lo, ref p_hi) = *item;
            if expected_level == Some(0) {
                resolved.push(Some(ResolvedNode::Leaf(page_ref)));
                continue;
            }
            let hit = probe_upper_or_cache(
                cache,
                upper_snap,
                cache_key(instance_id, page_ref),
                expected_level,
                |page, parsed_branch| {
                    if let Some(branch) = parsed_branch {
                        check_parsed_branch(branch, page_ref, expected_level)?;
                        let child_lvl = branch.tree_level - 1;
                        let children = if ACCOUNT_ONLY {
                            branch
                                .overlapping_account_children(
                                    page,
                                    lo,
                                    hi,
                                    p_lo.as_ref(),
                                    p_hi.as_ref(),
                                )
                                .into_iter()
                                .map(|(r, cl, ch)| (r, child_lvl, cl, ch))
                                .collect()
                        } else {
                            branch
                                .overlapping_children(page, lo, hi)
                                .into_iter()
                                .map(|r| (r, child_lvl, None, None))
                                .collect()
                        };
                        return Ok(ResolvedNode::Children(children));
                    }
                    with_decoded_page::<true, _, _, _, _>(
                        page,
                        page_ref,
                        expected_level,
                        0,
                        (),
                        |fview, _, ()| resolve_fanout_range_node(fview, lo, hi),
                        |view, page_lvl, ()| {
                            resolve_kv_range_node::<ACCOUNT_ONLY>(
                                view,
                                page_ref,
                                page_lvl,
                                lo,
                                hi,
                                p_lo.as_ref(),
                                p_hi.as_ref(),
                            )
                        },
                    )
                    .map(|(n, _)| n)
                },
            );
            match hit {
                Some(res) => resolved.push(Some(res?)),
                None => {
                    resolved.push(None);
                    cold_indices.push(idx);
                }
            }
        }

        if !cold_indices.is_empty() {
            if is_cancelled::<BOUNDED>(cancel) {
                return Ok(None);
            }
            let pids: Vec<PageId> = cold_indices.iter().map(|&i| cur_level[i].0.id).collect();
            let batch = store.read_pages(&pids).map_err(TreeError::Io)?;
            if is_cancelled::<BOUNDED>(cancel) {
                return Ok(None);
            }
            for (idx, outcome) in cold_indices.into_iter().zip(batch.outcomes) {
                if is_cancelled::<BOUNDED>(cancel) {
                    return Ok(None);
                }
                let (page_ref, expected_level, ref p_lo, ref p_hi) = cur_level[idx];
                let page = outcome.map_err(TreeError::Io)?;
                let (node, lvl) = with_decoded_page::<false, _, _, _, _>(
                    &page,
                    page_ref,
                    expected_level,
                    max_next_id,
                    (),
                    |fview, _, ()| resolve_fanout_range_node(fview, lo, hi),
                    |view, lvl, ()| {
                        resolve_kv_range_node::<ACCOUNT_ONLY>(
                            view,
                            page_ref,
                            lvl,
                            lo,
                            hi,
                            p_lo.as_ref(),
                            p_hi.as_ref(),
                        )
                    },
                )?;
                cache.insert_arc(cache_key(instance_id, page_ref), page, lvl);
                resolved[idx] = Some(node);
            }
        }

        let mut next_level: Vec<RangeNodeItem> = Vec::new();
        let mut any_non_leaf = false;
        for node in resolved.into_iter().flatten() {
            match node {
                ResolvedNode::Leaf(r) => next_level.push((r, Some(0), None, None)),
                ResolvedNode::Children(children) => {
                    for (child, child_lvl, c_lo, c_hi) in children {
                        if child_lvl > 0 {
                            any_non_leaf = true;
                        }
                        next_level.push((child, Some(child_lvl), c_lo, c_hi));
                    }
                }
            }
        }
        if !any_non_leaf {
            out_leaves.extend(next_level.into_iter().map(|item| item.0));
            break;
        }
        cur_level = next_level;
    }

    Ok(Some(out_leaves))
}

/// Milestone 57b: 1-hop `.lidx`-accelerated range leaf collector: resolves all single-leaf
/// strict-interior ranges (`lo_ref == hi_ref`, `first_key < lo && hi < last_key`) in bounded
/// coalesced ascending `L0` waves (admitting verified leaves straight into `cache`!), falling
/// back to [`collect_range_leaves_frontier`] strictly for multi-leaf/boundary/retired ranges.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn collect_range_leaves_frontier_with_lidx(
    physical_root: PageRef,
    max_next_id: PageId,
    ranges: &[(DbKey, DbKey)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
    account_only: bool,
) -> Result<Vec<PageRef>, TreeError> {
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, lidx);
    let (mut lidx_leaves, _, fb_leaves) =
        collect_range_leaves_frontier_lidx_split(ctx, ranges, account_only, None)?;
    lidx_leaves.extend(fb_leaves);
    Ok(lidx_leaves)
}

/// Milestone 57b: Cold single-leaf `.lidx` candidate group ready for batched `read_pages`.
pub(crate) type LidxRangeColdGroup = (PageRef, Vec<(usize, DbKey, DbKey, bool)>);

/// Milestone 57b: Fetched raw cold `.lidx` leaf page ready for parallel CRC32C + `KvPageView::decode`.
pub(crate) type RawLidxRangeColdItem = (
    PageRef,
    Vec<(usize, DbKey, DbKey, bool)>,
    Result<Arc<AlignedPage>, IoError>,
);

/// Milestone 57b: Result of probing `.lidx` + `S3FifoPageCache` for single-leaf range candidates.
pub(crate) struct LidxRangeProbeOut {
    pub lidx_leaves: Vec<PageRef>,
    pub fallback_indices: Vec<usize>,
    pub cold_groups: Vec<LidxRangeColdGroup>,
    pub hits: u64,
    pub fallbacks: u64,
}

/// Milestone 58-W1: Outcome of a zero-I/O pure-RAM range descent (`PrefixJumpTable` ->
/// `UpperTreePinSnapshot` -> `S3FifoPageCache` `L1`).
enum RamRangeOutcome {
    Empty,
    Leaves(Vec<PageRef>),
    MissedBranch(PageRef),
    Fallback,
}

#[allow(clippy::too_many_arguments)]
fn descend_ram_single_range_leaves(
    physical_root: PageRef,
    lo: &DbKey,
    hi: &DbKey,
    account_only: bool,
    upper_snap: Option<&UpperTreePinSnapshot>,
    instance_id: u64,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
) -> RamRangeOutcome {
    if account_only {
        descend_ram_single_range_leaves_core::<true>(
            physical_root,
            lo,
            hi,
            upper_snap,
            instance_id,
            cache,
            jump_table,
        )
    } else {
        descend_ram_single_range_leaves_core::<false>(
            physical_root,
            lo,
            hi,
            upper_snap,
            instance_id,
            cache,
            jump_table,
        )
    }
}

fn descend_ram_single_range_leaves_core<const ACCOUNT_ONLY: bool>(
    physical_root: PageRef,
    lo: &DbKey,
    hi: &DbKey,
    upper_snap: Option<&UpperTreePinSnapshot>,
    instance_id: u64,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
) -> RamRangeOutcome {
    if cache.capacity_frames() == 0 {
        return RamRangeOutcome::MissedBranch(physical_root);
    }
    let (mut cur_ref, mut cur_lvl) = match jump_table
        .filter(|jt| jt.physical_root == physical_root)
        .and_then(|jt| jt.lookup_range(lo, hi))
    {
        Some((r, lvl)) => (r, Some(lvl)),
        None => (physical_root, None),
    };
    let mut p_lo: Option<DbKey> = None;
    let mut p_hi: Option<DbKey> = None;

    enum Step {
        Next(PageRef, u8, Option<DbKey>, Option<DbKey>),
        Empty,
        Leaves(Vec<PageRef>),
        MultiUpper,
    }

    #[inline(always)]
    fn classify_plain_children(mut children: Vec<PageRef>, child_lvl: u8) -> Step {
        match children.len() {
            0 => Step::Empty,
            1 => Step::Next(children.pop().unwrap(), child_lvl, None, None),
            _ if child_lvl == 0 => Step::Leaves(children),
            _ => Step::MultiUpper,
        }
    }

    #[inline(always)]
    fn classify_account_children(
        mut children: Vec<(PageRef, Option<DbKey>, Option<DbKey>)>,
        child_lvl: u8,
    ) -> Step {
        match children.len() {
            0 => Step::Empty,
            1 => {
                let (r, c_lo, c_hi) = children.pop().unwrap();
                Step::Next(r, child_lvl, c_lo, c_hi)
            }
            _ if child_lvl == 0 => Step::Leaves(children.into_iter().map(|(r, _, _)| r).collect()),
            _ => Step::MultiUpper,
        }
    }

    loop {
        if cur_lvl == Some(0) {
            return RamRangeOutcome::Leaves(vec![cur_ref]);
        }
        let cached = probe_upper_or_cache(
            cache,
            upper_snap,
            cache_key(instance_id, cur_ref),
            cur_lvl,
            |page, parsed_branch| -> Result<Step, ()> {
                if let Some(branch) = parsed_branch {
                    if check_parsed_branch(branch, cur_ref, cur_lvl).is_err() {
                        return Err(());
                    }
                    let child_lvl = branch.tree_level - 1;
                    if ACCOUNT_ONLY {
                        let mut single: Option<(PageRef, Option<DbKey>, Option<DbKey>)> = None;
                        let mut leaves: Option<Vec<PageRef>> = None;
                        let mut multi_upper = false;
                        branch.visit_overlapping_account_children(
                            page,
                            lo,
                            hi,
                            p_lo.as_ref(),
                            p_hi.as_ref(),
                            |r, c_lo, c_hi| {
                                if multi_upper {
                                    return;
                                }
                                if let Some(ref mut ls) = leaves {
                                    ls.push(r);
                                } else if let Some((first_r, _, _)) = single {
                                    if child_lvl == 0 {
                                        leaves = Some(vec![first_r, r]);
                                    } else {
                                        multi_upper = true;
                                    }
                                } else {
                                    single = Some((r, c_lo, c_hi));
                                }
                            },
                        );
                        return Ok(if multi_upper {
                            Step::MultiUpper
                        } else if let Some(ls) = leaves {
                            Step::Leaves(ls)
                        } else if let Some((r, c_lo, c_hi)) = single {
                            Step::Next(r, child_lvl, c_lo, c_hi)
                        } else {
                            Step::Empty
                        });
                    }
                    let mut single: Option<PageRef> = None;
                    let mut leaves: Option<Vec<PageRef>> = None;
                    let mut multi_upper = false;
                    branch.visit_overlapping_children(page, lo, hi, |r| {
                        if multi_upper {
                            return;
                        }
                        if let Some(ref mut ls) = leaves {
                            ls.push(r);
                        } else if let Some(first_r) = single {
                            if child_lvl == 0 {
                                leaves = Some(vec![first_r, r]);
                            } else {
                                multi_upper = true;
                            }
                        } else {
                            single = Some(r);
                        }
                    });
                    return Ok(if multi_upper {
                        Step::MultiUpper
                    } else if let Some(ls) = leaves {
                        Step::Leaves(ls)
                    } else if let Some(r) = single {
                        Step::Next(r, child_lvl, None, None)
                    } else {
                        Step::Empty
                    });
                }

                with_decoded_page::<true, _, _, _, _>(
                    page,
                    cur_ref,
                    cur_lvl,
                    0,
                    (),
                    |fview, _, ()| {
                        let (b_lo, b_hi) = fanout_bucket_bounds(lo, hi);
                        let mut single: Option<(PageRef, u8)> = None;
                        let mut leaves: Option<Vec<PageRef>> = None;
                        for b in b_lo..=b_hi {
                            if let Some((cref, clvl)) = fview.child(b) {
                                if let Some(ref mut ls) = leaves {
                                    if clvl != 0 {
                                        return Ok(Step::MultiUpper);
                                    }
                                    ls.push(cref);
                                } else if let Some((first_r, first_l)) = single {
                                    if first_l != 0 || clvl != 0 {
                                        return Ok(Step::MultiUpper);
                                    }
                                    leaves = Some(vec![first_r, cref]);
                                } else {
                                    single = Some((cref, clvl));
                                }
                            }
                        }
                        if let Some(ls) = leaves {
                            return Ok(Step::Leaves(ls));
                        }
                        Ok(match single {
                            None => Step::Empty,
                            Some((r, l)) => Step::Next(r, l, None, None),
                        })
                    },
                    |view, _, ()| match view.header.kind {
                        PageKind::Data | PageKind::DataV5 => Ok(Step::Leaves(vec![cur_ref])),
                        PageKind::Branch | PageKind::BranchV3 => {
                            let child_lvl = view.header.tree_level - 1;
                            if ACCOUNT_ONLY {
                                let children = view.overlapping_account_children(
                                    lo,
                                    hi,
                                    p_lo.as_ref(),
                                    p_hi.as_ref(),
                                );
                                Ok(classify_account_children(children, child_lvl))
                            } else {
                                let children = view.overlapping_children(lo, hi);
                                Ok(classify_plain_children(children, child_lvl))
                            }
                        }
                        actual => Err(TreeError::Page(PageError::UnexpectedKind {
                            expected: PageKind::Data,
                            actual,
                        })),
                    },
                )
                .map(|(s, _)| s)
                .map_err(|_| ())
            },
        );
        match cached {
            Some(Ok(Step::Next(r, l, c_lo, c_hi))) => {
                cur_ref = r;
                cur_lvl = Some(l);
                p_lo = c_lo;
                p_hi = c_hi;
            }
            Some(Ok(Step::Empty)) => return RamRangeOutcome::Empty,
            Some(Ok(Step::Leaves(ls))) => return RamRangeOutcome::Leaves(ls),
            Some(Ok(Step::MultiUpper)) | Some(Err(())) => return RamRangeOutcome::Fallback,
            None => return RamRangeOutcome::MissedBranch(cur_ref),
        }
    }
}

type RawLidxColdItem<T> = (PageRef, Vec<T>, PageOutcome);

/// Shared `.lidx` batched ascending `store.read_pages` chunk fetcher backing both
/// `fetch_lidx_range_cold_chunk` and `fetch_lidx_key_cold_chunk`.
#[inline]
fn fetch_lidx_cold_chunk<T, FIdx: Fn(T) -> usize>(
    groups: Vec<(PageRef, Vec<T>)>,
    store: &dyn PageStore,
    pld: &PublishedLeafDir,
    idx_of: FIdx,
) -> Result<Vec<RawLidxColdItem<T>>, Vec<usize>> {
    if groups.is_empty() {
        return Ok(Vec::new());
    }
    let pids: Vec<PageId> = groups.iter().map(|(r, _)| r.id).collect();
    pld.dir.record_disk_reads(pids.len() as u64);
    match store.read_pages(&pids) {
        Ok(batch) if batch.outcomes.len() == groups.len() => Ok(groups
            .into_iter()
            .zip(batch.outcomes)
            .map(|((lref, items), outcome)| (lref, items, outcome))
            .collect()),
        _ => {
            let mut fb = Vec::new();
            for (_, items) in groups {
                for item in items {
                    fb.push(idx_of(item));
                }
            }
            Err(fb)
        }
    }
}

/// Shared authoritative `L0` leaf verifier + cache admitter used by `verify_hybrid_range_cold_chunk`
/// and `verify_hybrid_key_cold_chunk`.
#[inline]
fn verify_auth_leaf_outcome(
    max_next_id: PageId,
    instance_id: u64,
    cache_enabled: bool,
    lref: PageRef,
    outcome: Result<Arc<AlignedPage>, IoError>,
    cache: &S3FifoPageCache,
) -> Result<usize, TreeError> {
    let page = outcome.map_err(TreeError::Io)?;
    let view =
        KvPageView::decode(&page, Some(lref), None, Some(max_next_id)).map_err(TreeError::Page)?;
    if !view.is_leaf() {
        return Err(TreeError::Page(PageError::UnexpectedKind {
            expected: PageKind::Data,
            actual: view.header.kind,
        }));
    }
    if cache_enabled {
        cache.insert_arc(cache_key(instance_id, lref), page, 0);
        Ok(1)
    } else {
        Ok(0)
    }
}

/// Shared cold `.lidx` single-leaf range verifier + cache admitter backing both
/// `verify_hybrid_range_cold_chunk` (`COLLECT_LEAVES = false`) and `verify_lidx_range_cold_chunk`
/// (`COLLECT_LEAVES = true`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn verify_lidx_range_leaf_item<const COLLECT_LEAVES: bool>(
    max_next_id: PageId,
    instance_id: u64,
    snapshot_gen: u64,
    cache_enabled: bool,
    lref: PageRef,
    items: Vec<(usize, DbKey, DbKey, bool)>,
    outcome: Result<Arc<AlignedPage>, IoError>,
    cache: &S3FifoPageCache,
    out: &mut LidxRangeVerifyOut,
) {
    let Ok(page) = outcome else {
        for (idx, _, _, _) in items {
            out.fallback_indices.push(idx);
            out.fallbacks += 1;
        }
        return;
    };
    let Ok(view) = KvPageView::decode(&page, Some(lref), None, Some(max_next_id)) else {
        for (idx, _, _, _) in items {
            out.fallback_indices.push(idx);
            out.fallbacks += 1;
        }
        return;
    };
    let is_leaf = view.is_leaf();
    let valid_leaf = is_valid_lidx_leaf_view(&view, lref, snapshot_gen, 2);
    let mut want_admit = false;
    if valid_leaf {
        let first = view.key_at(0);
        let last = view.key_at(view.len() - 1);
        let leaf_has_acct =
            crate::page::interval_can_contain_flat_account(Some(&first), Some(&last));
        let mut pushed_leaf = false;
        for (idx, lo, hi, acct_only) in items {
            if first < lo && hi < last {
                if !acct_only || leaf_has_acct {
                    want_admit = true;
                    if COLLECT_LEAVES && !pushed_leaf {
                        out.lidx_leaves.push(lref);
                        pushed_leaf = true;
                    }
                }
                out.hits += 1;
            } else {
                out.fallback_indices.push(idx);
                out.fallbacks += 1;
                if !acct_only || leaf_has_acct {
                    want_admit = true;
                }
            }
        }
    } else {
        for (idx, _, _, _) in items {
            out.fallback_indices.push(idx);
            out.fallbacks += 1;
        }
        want_admit = is_leaf;
    }
    if is_leaf && want_admit && cache_enabled {
        cache.insert_arc(cache_key(instance_id, lref), page, 0);
        out.admitted += 1;
    }
}

/// Shared cold `.lidx` point-key leaf verifier + cache admitter backing both
/// `verify_hybrid_key_cold_chunk` and `verify_lidx_key_cold_chunk`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn verify_lidx_key_leaf_item(
    max_next_id: PageId,
    instance_id: u64,
    snapshot_gen: u64,
    cache_enabled: bool,
    expected_ref: PageRef,
    items: Vec<(usize, DbKey)>,
    outcome: Result<Arc<AlignedPage>, IoError>,
    cache: &S3FifoPageCache,
    out: &mut LidxKeyVerifyOut,
) {
    let Ok(page) = outcome else {
        for (pos, _) in items {
            out.fallback_positions.push(pos);
            out.fallbacks += 1;
        }
        return;
    };
    let Ok(view) = KvPageView::decode(&page, Some(expected_ref), None, Some(max_next_id)) else {
        for (pos, _) in items {
            out.fallback_positions.push(pos);
            out.fallbacks += 1;
        }
        return;
    };
    let is_leaf = view.is_leaf();
    if is_valid_lidx_leaf_view(&view, expected_ref, snapshot_gen, 1) {
        if items.len() == 1 {
            let (pos, k) = &items[0];
            if view.cmp_key_at(0, k) != std::cmp::Ordering::Greater
                && view.cmp_key_at(view.len() - 1, k) != std::cmp::Ordering::Less
            {
                out.resolved.push((*pos, expected_ref));
                out.hits += 1;
            } else {
                out.fallback_positions.push(*pos);
                out.fallbacks += 1;
            }
        } else {
            let first = view.key_at(0);
            let last = view.key_at(view.len() - 1);
            for (pos, k) in items {
                if first <= k && k <= last {
                    out.resolved.push((pos, expected_ref));
                    out.hits += 1;
                } else {
                    out.fallback_positions.push(pos);
                    out.fallbacks += 1;
                }
            }
        }
    } else {
        for (pos, _) in items {
            out.fallback_positions.push(pos);
            out.fallbacks += 1;
        }
    }
    if is_leaf && cache_enabled {
        cache.insert_arc(cache_key(instance_id, expected_ref), page, 0);
        out.admitted += 1;
    }
}

/// Milestone 58-W1/C2: Per-shard output of parallel hybrid L1-first + lazy `.lidx` range probing.
pub(crate) struct HybridRangeProbeOut {
    pub auth_cold_leaves: Vec<PageRef>,
    pub lidx_cold_items: Vec<(PageRef, usize, DbKey, DbKey, bool)>,
    pub fallback_indices: Vec<usize>,
    pub fallback_branches: Vec<PageRef>,
    pub hits: u64,
    pub fallbacks: u64,
}

/// Milestone 58-W1/C2: Probe a slice of `(orig_idx, lo, hi, acct_only)` ranges with L1-first
/// RAM descent and lazy `.lidx` fallback strictly on `L1`/upper cache miss.
#[allow(clippy::too_many_arguments)]
pub(crate) fn probe_ranges_hybrid_lidx_slice(
    physical_root: PageRef,
    max_next_id: PageId,
    ranges: &[(DbKey, DbKey)],
    base_idx: usize,
    account_only_from_idx: usize,
    instance_id: u64,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    pld: &PublishedLeafDir,
) -> HybridRangeProbeOut {
    let snapshot_gen = pld.bound_disk_gen();
    let cache_enabled = cache.capacity_frames() > 0;
    let upper_guard = if cache_enabled {
        Some(cache.load_upper_pin_snapshot())
    } else {
        None
    };
    let upper_snap = upper_guard.as_ref().and_then(|g| g.as_deref());

    let mut auth_cold_leaves: Vec<PageRef> = Vec::new();
    let mut lidx_candidates: Vec<(PageRef, usize, DbKey, DbKey, bool)> = Vec::new();
    let mut fallback_indices: Vec<usize> = Vec::new();
    let mut fallback_branches: Vec<PageRef> = Vec::new();
    let mut hits = 0u64;
    let mut fallbacks = 0u64;

    for (rel, &(lo, hi)) in ranges.iter().enumerate() {
        if lo > hi {
            continue;
        }
        let orig_idx = base_idx + rel;
        let acct_only = orig_idx >= account_only_from_idx;
        if acct_only && !crate::page::interval_can_contain_flat_account(Some(&lo), Some(&hi)) {
            continue;
        }
        if cache_enabled {
            match descend_ram_single_range_leaves(
                physical_root,
                &lo,
                &hi,
                acct_only,
                upper_snap,
                instance_id,
                cache,
                jump_table,
            ) {
                RamRangeOutcome::Empty => continue,
                RamRangeOutcome::Leaves(lrefs) => {
                    for lref in lrefs {
                        if !cache.contains(cache_key(instance_id, lref)) {
                            auth_cold_leaves.push(lref);
                        }
                    }
                    continue;
                }
                RamRangeOutcome::Fallback => {
                    fallback_indices.push(orig_idx);
                    continue;
                }
                RamRangeOutcome::MissedBranch(missing_ref) => {
                    if let (Some(lo_ref), Some(hi_ref)) = (
                        pld.lookup_live_key(&lo).filter(|r| r.id < max_next_id),
                        pld.lookup_live_key(&hi).filter(|r| r.id < max_next_id),
                    ) && lo_ref == hi_ref
                    {
                        lidx_candidates.push((lo_ref, orig_idx, lo, hi, acct_only));
                    } else {
                        fallback_indices.push(orig_idx);
                        fallbacks += 1;
                        if missing_ref.id < max_next_id {
                            fallback_branches.push(missing_ref);
                        }
                    }
                    continue;
                }
            }
        }
        if let (Some(lo_ref), Some(hi_ref)) = (
            pld.lookup_live_key(&lo).filter(|r| r.id < max_next_id),
            pld.lookup_live_key(&hi).filter(|r| r.id < max_next_id),
        ) && lo_ref == hi_ref
        {
            lidx_candidates.push((lo_ref, orig_idx, lo, hi, acct_only));
        } else {
            fallback_indices.push(orig_idx);
            fallbacks += 1;
        }
    }

    let mut lidx_cold_items: Vec<(PageRef, usize, DbKey, DbKey, bool)> = Vec::new();
    if !lidx_candidates.is_empty() {
        lidx_candidates.sort_unstable_by_key(|c| (c.0.id, c.0.birth_generation));
        let mut i = 0usize;
        while i < lidx_candidates.len() {
            let lref = lidx_candidates[i].0;
            let g_start = i;
            while i < lidx_candidates.len() && lidx_candidates[i].0 == lref {
                i += 1;
            }
            let group = &lidx_candidates[g_start..i];
            let hit = cache.get_with(cache_key(instance_id, lref), |page| {
                let Ok(view) = KvPageView::from_verified_cached_checked(page, lref) else {
                    for item in group {
                        fallback_indices.push(item.1);
                        fallbacks += 1;
                    }
                    return;
                };
                if !is_valid_lidx_leaf_view(&view, lref, snapshot_gen, 2) {
                    for item in group {
                        fallback_indices.push(item.1);
                        fallbacks += 1;
                    }
                    return;
                }
                if group.len() == 1 {
                    let item = &group[0];
                    if view.cmp_key_at(0, &item.2) == std::cmp::Ordering::Less
                        && view.cmp_key_at(view.len() - 1, &item.3) == std::cmp::Ordering::Greater
                    {
                        hits += 1;
                    } else {
                        fallback_indices.push(item.1);
                        fallbacks += 1;
                    }
                } else {
                    let first = view.key_at(0);
                    let last = view.key_at(view.len() - 1);
                    for item in group {
                        if first < item.2 && item.3 < last {
                            hits += 1;
                        } else {
                            fallback_indices.push(item.1);
                            fallbacks += 1;
                        }
                    }
                }
            });
            if hit.is_none() {
                lidx_cold_items.extend_from_slice(group);
            }
        }
    }

    HybridRangeProbeOut {
        auth_cold_leaves,
        lidx_cold_items,
        fallback_indices,
        fallback_branches,
        hits,
        fallbacks,
    }
}

/// Milestone 58-C2: Single coalesced wave item for hybrid range prefetching (`AuthLeaf` +
/// `.lidx` `LidxLeaf` + `FallbackBranch` verified in parallel across `V2WorkerPool`).
pub(crate) enum HybridRangeRawItem {
    AuthLeaf(PageRef, Result<Arc<AlignedPage>, IoError>),
    LidxLeaf(
        PageRef,
        Vec<(usize, DbKey, DbKey, bool)>,
        Result<Arc<AlignedPage>, IoError>,
    ),
    FallbackBranch(PageRef, Result<Arc<AlignedPage>, IoError>),
}

/// Milestone 58-C2: Thread-safe CRC32C + decode + cache admission for a coalesced hybrid range wave.
/// Authoritative `AuthLeaf` I/O or decode errors propagate as `Err(TreeError)` while speculative
/// `.lidx` / `FallbackBranch` items fall back cleanly to authoritative B+ tree descent.
pub(crate) fn verify_hybrid_range_cold_chunk(
    max_next_id: PageId,
    instance_id: u64,
    snapshot_gen: u64,
    chunk: Vec<HybridRangeRawItem>,
    cache: &S3FifoPageCache,
) -> Result<LidxRangeVerifyOut, TreeError> {
    let cache_enabled = cache.capacity_frames() > 0;
    let mut out = LidxRangeVerifyOut {
        lidx_leaves: Vec::new(),
        fallback_indices: Vec::new(),
        admitted: 0,
        hits: 0,
        fallbacks: 0,
    };
    for item in chunk {
        match item {
            HybridRangeRawItem::AuthLeaf(lref, outcome) => {
                out.admitted += verify_auth_leaf_outcome(
                    max_next_id,
                    instance_id,
                    cache_enabled,
                    lref,
                    outcome,
                    cache,
                )?;
            }
            HybridRangeRawItem::FallbackBranch(bref, outcome) => {
                if let Ok(page) = outcome
                    && admit_speculative_branch_page(bref, max_next_id, instance_id, page, cache)
                {
                    out.admitted += 1;
                }
            }
            HybridRangeRawItem::LidxLeaf(lref, items, outcome) => {
                verify_lidx_range_leaf_item::<false>(
                    max_next_id,
                    instance_id,
                    snapshot_gen,
                    cache_enabled,
                    lref,
                    items,
                    outcome,
                    cache,
                    &mut out,
                );
            }
        }
    }
    Ok(out)
}

/// Milestone 57b: Result of verifying & admitting a chunk of cold `.lidx` single-leaf range pages.
pub(crate) struct LidxRangeVerifyOut {
    pub lidx_leaves: Vec<PageRef>,
    pub fallback_indices: Vec<usize>,
    pub admitted: usize,
    pub hits: u64,
    pub fallbacks: u64,
}

/// Milestone 57b: Probe `.lidx` + `S3FifoPageCache` for single-leaf interior range candidates.
/// Ranges at `idx >= account_only_from_idx` enforce `account_only = true` pruning (0 `FlatAccount`
/// intervals are skipped immediately; verified pure-storage leaves are never admitted or pushed).
pub(crate) fn probe_single_leaf_ranges_lidx(
    max_next_id: PageId,
    ranges: &[(DbKey, DbKey)],
    account_only_from_idx: usize,
    instance_id: u64,
    cache: &S3FifoPageCache,
    pld: &PublishedLeafDir,
) -> LidxRangeProbeOut {
    let snapshot_gen = pld.bound_disk_gen();
    let mut lidx_leaves: Vec<PageRef> = Vec::with_capacity(ranges.len());
    let mut candidates: Vec<(PageRef, usize)> = Vec::with_capacity(ranges.len());
    let mut fallback_indices: Vec<usize> = Vec::new();
    let mut hits = 0u64;

    for (idx, &(lo, hi)) in ranges.iter().enumerate() {
        if lo > hi {
            continue;
        }
        let acct_only = idx >= account_only_from_idx;
        if acct_only && !crate::page::interval_can_contain_flat_account(Some(&lo), Some(&hi)) {
            continue;
        }
        if let (Some(lo_ref), Some(hi_ref)) = (
            pld.lookup_live_key(&lo).filter(|r| r.id < max_next_id),
            pld.lookup_live_key(&hi).filter(|r| r.id < max_next_id),
        ) && lo_ref == hi_ref
        {
            candidates.push((lo_ref, idx));
        } else {
            fallback_indices.push(idx);
        }
    }

    let mut fallbacks = fallback_indices.len() as u64;
    let mut cold_groups: Vec<LidxRangeColdGroup> = Vec::new();

    if !candidates.is_empty() {
        candidates.sort_unstable_by_key(|&(r, _)| (r.id, r.birth_generation));
        let mut i = 0usize;
        while i < candidates.len() {
            let lref = candidates[i].0;
            let g_start = i;
            while i < candidates.len() && candidates[i].0 == lref {
                i += 1;
            }
            let group = &candidates[g_start..i];
            let hit = cache.get_with(cache_key(instance_id, lref), |page| {
                let Ok(view) = KvPageView::from_verified_cached_checked(page, lref) else {
                    for &(_, idx) in group {
                        fallback_indices.push(idx);
                        fallbacks += 1;
                    }
                    return;
                };
                if !is_valid_lidx_leaf_view(&view, lref, snapshot_gen, 2) {
                    for &(_, idx) in group {
                        fallback_indices.push(idx);
                        fallbacks += 1;
                    }
                    return;
                }
                let first = view.key_at(0);
                let last = view.key_at(view.len() - 1);
                let leaf_has_acct =
                    crate::page::interval_can_contain_flat_account(Some(&first), Some(&last));
                let mut pushed_leaf = false;
                for &(_, idx) in group {
                    let (lo, hi) = &ranges[idx];
                    if first < *lo && *hi < last {
                        let acct_only = idx >= account_only_from_idx;
                        if (!acct_only || leaf_has_acct) && !pushed_leaf {
                            lidx_leaves.push(lref);
                            pushed_leaf = true;
                        }
                        hits += 1;
                    } else {
                        fallback_indices.push(idx);
                        fallbacks += 1;
                    }
                }
            });

            if hit.is_none() {
                let items = group
                    .iter()
                    .map(|&(_, idx)| {
                        let (lo, hi) = ranges[idx];
                        (idx, lo, hi, idx >= account_only_from_idx)
                    })
                    .collect();
                cold_groups.push((lref, items));
            }
        }
    }

    LidxRangeProbeOut {
        lidx_leaves,
        fallback_indices,
        cold_groups,
        hits,
        fallbacks,
    }
}

/// Milestone 57b: Coalesced ascending `store.read_pages` fetch for a chunk of cold `.lidx` range groups.
#[inline(always)]
pub(crate) fn fetch_lidx_range_cold_chunk(
    groups: Vec<LidxRangeColdGroup>,
    store: &dyn PageStore,
    pld: &PublishedLeafDir,
) -> Result<Vec<RawLidxRangeColdItem>, Vec<usize>> {
    fetch_lidx_cold_chunk(groups, store, pld, |(idx, _, _, _)| idx)
}

/// Milestone 57b: Thread-safe CRC32C + `KvPageView::decode` + strict-interior verification +
/// sharded `S3FifoPageCache` admission for cold `.lidx` single-leaf range pages.
pub(crate) fn verify_lidx_range_cold_chunk(
    max_next_id: PageId,
    instance_id: u64,
    snapshot_gen: u64,
    chunk: Vec<RawLidxRangeColdItem>,
    cache: &S3FifoPageCache,
    cancel: Option<&AtomicBool>,
) -> LidxRangeVerifyOut {
    let cache_enabled = cache.capacity_frames() > 0;
    let mut out = LidxRangeVerifyOut {
        lidx_leaves: Vec::with_capacity(chunk.len()),
        fallback_indices: Vec::new(),
        admitted: 0,
        hits: 0,
        fallbacks: 0,
    };
    for (lref, items, outcome) in chunk {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            break;
        }
        verify_lidx_range_leaf_item::<true>(
            max_next_id,
            instance_id,
            snapshot_gen,
            cache_enabled,
            lref,
            items,
            outcome,
            cache,
            &mut out,
        );
    }
    out
}

fn collect_range_leaves_frontier_lidx_split(
    ctx: &TreeReadCtx<'_>,
    ranges: &[(DbKey, DbKey)],
    account_only: bool,
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<PageRef>, usize, Vec<PageRef>), TreeError> {
    if ranges.is_empty() || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Ok((Vec::new(), 0, Vec::new()));
    }
    let Some(pld) = ctx.bound_lidx() else {
        let fb = collect_range_leaves_frontier_dispatch(ctx, ranges, account_only, cancel)?;
        return Ok((Vec::new(), 0, fb));
    };

    let account_only_from = if account_only { 0 } else { ranges.len() };
    let (lidx_leaves, lidx_admitted, fb_indices) = resolve_single_leaf_ranges_lidx_indices(
        ctx.max_next_id,
        ranges,
        account_only_from,
        ctx.store,
        ctx.cache,
        pld,
        cancel,
    );
    let fb_leaves = if !fb_indices.is_empty() && !cancel.is_some_and(|c| c.load(Ordering::Acquire))
    {
        let fb_ranges: Vec<(DbKey, DbKey)> = fb_indices.into_iter().map(|i| ranges[i]).collect();
        collect_range_leaves_frontier_dispatch(ctx, &fb_ranges, account_only, cancel)?
    } else {
        Vec::new()
    };
    Ok((lidx_leaves, lidx_admitted, fb_leaves))
}

/// Milestone 57b: Coalesced mixed (`stor_ranges` + `state_ranges`) 1-hop `.lidx` range resolver
/// merging ALL single-leaf storage & state candidates into ONE single ascending `read_pages` wave!
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_mixed_range_leaves_frontier_with_lidx(
    physical_root: PageRef,
    max_next_id: PageId,
    stor_ranges: &[(DbKey, DbKey)],
    state_ranges: &[(DbKey, DbKey)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
) -> Result<Vec<PageRef>, TreeError> {
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, lidx);
    let Some(pld) = ctx.bound_lidx() else {
        let mut out = collect_range_leaves_frontier_core::<false>(ctx, stor_ranges, None)?;
        out.extend(collect_range_leaves_frontier_core::<true>(
            ctx,
            state_ranges,
            None,
        )?);
        return Ok(out);
    };

    let mut combined: Vec<(DbKey, DbKey)> =
        Vec::with_capacity(stor_ranges.len() + state_ranges.len());
    combined.extend_from_slice(stor_ranges);
    combined.extend_from_slice(state_ranges);
    let stor_len = stor_ranges.len();

    let (mut out_leaves, _, fb_indices) = resolve_single_leaf_ranges_lidx_indices(
        ctx.max_next_id,
        &combined,
        stor_len,
        ctx.store,
        ctx.cache,
        pld,
        None,
    );

    if !fb_indices.is_empty() {
        let mut fb_stor = Vec::new();
        let mut fb_state = Vec::new();
        for idx in fb_indices {
            if idx < stor_len {
                fb_stor.push(combined[idx]);
            } else {
                fb_state.push(combined[idx]);
            }
        }
        if !fb_stor.is_empty() {
            out_leaves.extend(collect_range_leaves_frontier_core::<false>(
                ctx, &fb_stor, None,
            )?);
        }
        if !fb_state.is_empty() {
            out_leaves.extend(collect_range_leaves_frontier_core::<true>(
                ctx, &fb_state, None,
            )?);
        }
    }
    Ok(out_leaves)
}

fn resolve_single_leaf_ranges_lidx_indices(
    max_next_id: PageId,
    ranges: &[(DbKey, DbKey)],
    account_only_from_idx: usize,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    pld: &PublishedLeafDir,
    cancel: Option<&AtomicBool>,
) -> (Vec<PageRef>, usize, Vec<usize>) {
    let chunk_pages = if cancel.is_some() { 64 } else { 1_024 };
    let instance_id = store.instance_id();
    let snapshot_gen = pld.bound_disk_gen();
    let mut probe = probe_single_leaf_ranges_lidx(
        max_next_id,
        ranges,
        account_only_from_idx,
        instance_id,
        cache,
        pld,
    );
    let mut lidx_admitted = 0usize;
    let mut hits = probe.hits;
    let mut fallbacks = probe.fallbacks;

    if !probe.cold_groups.is_empty() {
        let mut iter = probe.cold_groups.into_iter();
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                break;
            }
            let chunk: Vec<LidxRangeColdGroup> = iter.by_ref().take(chunk_pages).collect();
            if chunk.is_empty() {
                break;
            }
            match fetch_lidx_range_cold_chunk(chunk, store, pld) {
                Err(fb) => {
                    fallbacks += fb.len() as u64;
                    probe.fallback_indices.extend(fb);
                }
                Ok(raw_items) => {
                    let verified = verify_lidx_range_cold_chunk(
                        max_next_id,
                        instance_id,
                        snapshot_gen,
                        raw_items,
                        cache,
                        cancel,
                    );
                    probe.lidx_leaves.extend(verified.lidx_leaves);
                    probe.fallback_indices.extend(verified.fallback_indices);
                    lidx_admitted += verified.admitted;
                    hits += verified.hits;
                    fallbacks += verified.fallbacks;
                }
            }
        }
    }

    pld.dir.record_hits(hits);
    pld.dir.record_fallbacks(fallbacks);
    (probe.lidx_leaves, lidx_admitted, probe.fallback_indices)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn collect_range_leaves_frontier(
    physical_root: PageRef,
    max_next_id: PageId,
    ranges: &[(DbKey, DbKey)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    account_only: bool,
) -> Result<Vec<PageRef>, TreeError> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, None);
    collect_range_leaves_frontier_dispatch(ctx, ranges, account_only, None)
}

#[inline(always)]
fn collect_range_leaves_frontier_dispatch(
    ctx: &TreeReadCtx<'_>,
    ranges: &[(DbKey, DbKey)],
    account_only: bool,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<PageRef>, TreeError> {
    if account_only {
        collect_range_leaves_frontier_core::<true>(ctx, ranges, cancel)
    } else {
        collect_range_leaves_frontier_core::<false>(ctx, ranges, cancel)
    }
}

/// Group a contiguous slice of frontier items sharing the same `PageRef`, validating that any
/// declared `expected_level` hints agree.
#[inline(always)]
fn advance_frontier_run<T, FRef, FLvl>(
    frontier: &[T],
    i: &mut usize,
    ref_of: FRef,
    lvl_of: FLvl,
) -> Result<(PageRef, Option<u8>, usize, usize), TreeError>
where
    FRef: Fn(&T) -> PageRef,
    FLvl: Fn(&T) -> Option<u8>,
{
    let page_ref = ref_of(&frontier[*i]);
    let run_start = *i;
    let mut expected_level: Option<u8> = None;
    while *i < frontier.len() && ref_of(&frontier[*i]) == page_ref {
        if let Some(exp) = lvl_of(&frontier[*i]) {
            if let Some(prev) = expected_level {
                if prev != exp {
                    return Err(TreeError::LevelMismatch {
                        expected: prev,
                        actual: exp,
                    });
                }
            } else {
                expected_level = Some(exp);
            }
        }
        *i += 1;
    }
    Ok((page_ref, expected_level, run_start, *i))
}

fn collect_range_leaves_frontier_core<const ACCOUNT_ONLY: bool>(
    ctx: &TreeReadCtx<'_>,
    ranges: &[(DbKey, DbKey)],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<PageRef>, TreeError> {
    if ranges.is_empty() || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Ok(Vec::new());
    }
    let TreeReadCtx {
        physical_root,
        max_next_id,
        instance_id,
        store,
        cache,
        jump_table,
        ..
    } = *ctx;
    let upper_guard = cache.load_upper_pin_snapshot();
    let upper_snap = upper_guard.as_deref();
    let mut out_leaves: Vec<PageRef> = Vec::with_capacity(ranges.len() * 2);

    // Frontier item: `(page_ref, expected_level, range_idx, parent_lo, parent_hi)`.
    type FrontierItem = (PageRef, Option<u8>, usize, Option<DbKey>, Option<DbKey>);
    let mut frontier: Vec<FrontierItem> = Vec::with_capacity(ranges.len());
    for (idx, &(lo, hi)) in ranges.iter().enumerate() {
        if lo > hi {
            continue;
        }
        let (start_ref, start_lvl) = match jump_table
            .and_then(|jt| jt.lookup(&lo).zip(jt.lookup(&hi)))
            .filter(|&(a, b)| a == b)
        {
            Some(((r, lvl), _)) => (r, Some(lvl)),
            None => (physical_root, None),
        };
        if start_lvl == Some(0) {
            out_leaves.push(start_ref);
        } else {
            frontier.push((start_ref, start_lvl, idx, None, None));
        }
    }

    #[inline(always)]
    fn route_range_fanout(
        fview: &FanOutPageView<'_>,
        run: &[FrontierItem],
        ranges: &[(DbKey, DbKey)],
        out_leaves: &mut Vec<PageRef>,
        next_frontier: &mut Vec<FrontierItem>,
    ) -> Result<(), TreeError> {
        for item in run {
            let (lo, hi) = &ranges[item.2];
            let (b_lo, b_hi) = fanout_bucket_bounds(lo, hi);
            for b in b_lo..=b_hi {
                if let Some((child, child_lvl)) = fview.child(b) {
                    if child_lvl == 0 {
                        out_leaves.push(child);
                    } else {
                        next_frontier.push((child, Some(child_lvl), item.2, None, None));
                    }
                }
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn route_range_kv<const ACCOUNT_ONLY: bool>(
        view: &KvPageView<'_>,
        page_ref: PageRef,
        page_lvl: u8,
        run: &[FrontierItem],
        ranges: &[(DbKey, DbKey)],
        out_leaves: &mut Vec<PageRef>,
        next_frontier: &mut Vec<FrontierItem>,
    ) -> Result<(), TreeError> {
        match view.header.kind {
            PageKind::Data | PageKind::DataV5 => {
                out_leaves.push(page_ref);
                Ok(())
            }
            PageKind::Branch | PageKind::BranchV3 => {
                let child_lvl = page_lvl - 1;
                for item in run {
                    let (lo, hi) = &ranges[item.2];
                    emit_kv_range_children::<ACCOUNT_ONLY, _>(
                        view,
                        lo,
                        hi,
                        item.3.as_ref(),
                        item.4.as_ref(),
                        |child, c_lo, c_hi| {
                            if child_lvl == 0 {
                                out_leaves.push(child);
                            } else {
                                next_frontier.push((child, Some(child_lvl), item.2, c_lo, c_hi));
                            }
                        },
                    );
                }
                Ok(())
            }
            actual => Err(TreeError::Page(PageError::UnexpectedKind {
                expected: PageKind::Data,
                actual,
            })),
        }
    }

    let mut next_frontier: Vec<FrontierItem> = Vec::with_capacity(ranges.len());

    while !frontier.is_empty() {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(Vec::new());
        }
        next_frontier.clear();
        frontier.sort_unstable_by_key(|item| (item.0.id, item.0.birth_generation));

        let mut cold_runs: Vec<(PageRef, Option<u8>, usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < frontier.len() {
            let (page_ref, expected_level, run_start, run_end) =
                advance_frontier_run(&frontier, &mut i, |it| it.0, |it| it.1)?;
            let run = &frontier[run_start..run_end];
            let hit = probe_upper_or_cache(
                cache,
                upper_snap,
                cache_key(instance_id, page_ref),
                expected_level,
                |page, parsed_branch| {
                    if let Some(branch) = parsed_branch {
                        check_parsed_branch(branch, page_ref, expected_level)?;
                        let child_lvl = branch.tree_level - 1;
                        for item in run {
                            let (lo, hi) = &ranges[item.2];
                            emit_parsed_branch_range_children::<ACCOUNT_ONLY, _>(
                                branch,
                                page,
                                lo,
                                hi,
                                item.3.as_ref(),
                                item.4.as_ref(),
                                |child, c_lo, c_hi| {
                                    if child_lvl == 0 {
                                        out_leaves.push(child);
                                    } else {
                                        next_frontier.push((
                                            child,
                                            Some(child_lvl),
                                            item.2,
                                            c_lo,
                                            c_hi,
                                        ));
                                    }
                                },
                            );
                        }
                        return Ok(());
                    }
                    with_decoded_page::<true, _, _, _, _>(
                        page,
                        page_ref,
                        expected_level,
                        0,
                        (&mut out_leaves, &mut next_frontier),
                        |fview, _, (out_leaves, next_frontier)| {
                            route_range_fanout(fview, run, ranges, out_leaves, next_frontier)
                        },
                        |view, page_lvl, (out_leaves, next_frontier)| {
                            route_range_kv::<ACCOUNT_ONLY>(
                                view,
                                page_ref,
                                page_lvl,
                                run,
                                ranges,
                                out_leaves,
                                next_frontier,
                            )
                        },
                    )
                    .map(|((), _)| ())
                },
            );

            match hit {
                Some(res) => res?,
                None => cold_runs.push((page_ref, expected_level, run_start, run_end)),
            }
        }

        if !cold_runs.is_empty() {
            let pids: Vec<PageId> = cold_runs.iter().map(|&(r, _, _, _)| r.id).collect();
            let batch = store.read_pages(&pids).map_err(TreeError::Io)?;
            if batch.outcomes.len() != pids.len() {
                let missing_pid = pids[batch.outcomes.len().min(pids.len() - 1)];
                return Err(TreeError::Io(IoError::UnexpectedEof {
                    page_id: missing_pid,
                    got: batch.outcomes.len(),
                }));
            }
            for ((page_ref, expected_level, run_start, run_end), outcome) in
                cold_runs.into_iter().zip(batch.outcomes)
            {
                let page = outcome.map_err(TreeError::Io)?;
                let ((), lvl) = with_decoded_page::<false, _, _, _, _>(
                    &page,
                    page_ref,
                    expected_level,
                    max_next_id,
                    (&mut out_leaves, &mut next_frontier),
                    |fview, _, (out_leaves, next_frontier)| {
                        route_range_fanout(
                            fview,
                            &frontier[run_start..run_end],
                            ranges,
                            out_leaves,
                            next_frontier,
                        )
                    },
                    |view, lvl, (out_leaves, next_frontier)| {
                        route_range_kv::<ACCOUNT_ONLY>(
                            view,
                            page_ref,
                            lvl,
                            &frontier[run_start..run_end],
                            ranges,
                            out_leaves,
                            next_frontier,
                        )
                    },
                )?;
                cache.insert_arc(cache_key(instance_id, page_ref), page, lvl);
            }
        }

        std::mem::swap(&mut frontier, &mut next_frontier);
    }

    Ok(out_leaves)
}

/// Milestone 57b: Cold key-lookup `.lidx` candidate group ready for batched `read_pages`.
pub(crate) type LidxKeyColdGroup = (PageRef, Vec<(usize, DbKey)>);

/// Milestone 57b: Fetched raw cold `.lidx` leaf page ready for parallel CRC32C + `KvPageView::decode`.
pub(crate) type RawLidxKeyColdItem = (
    PageRef,
    Vec<(usize, DbKey)>,
    Result<Arc<AlignedPage>, IoError>,
);

/// Milestone 57b: Result of probing `.lidx` + `S3FifoPageCache` for point-key leaf candidates.
pub(crate) struct LidxKeyProbeOut {
    pub out_leaves: Vec<Option<PageRef>>,
    pub fallback_positions: Vec<usize>,
    pub cold_groups: Vec<LidxKeyColdGroup>,
    pub hits: u64,
    pub fallbacks: u64,
}

/// Milestone 58-W1/C2: Per-shard output of parallel hybrid L1-first + lazy `.lidx` point-key probing.
pub(crate) struct HybridKeyProbeOut {
    pub resolved: Vec<(usize, Option<PageRef>)>,
    pub auth_cold_leaves: Vec<PageRef>,
    pub lidx_cold_items: Vec<(PageRef, usize, DbKey)>,
    pub fallback_positions: Vec<usize>,
    pub fallback_branches: Vec<PageRef>,
    pub hits: u64,
    pub fallbacks: u64,
}

/// Milestone 58-W1/C2: Probe a slice of point keys with L1-first RAM descent and lazy `.lidx`
/// fallback strictly on `L1`/upper cache miss.
#[allow(clippy::too_many_arguments)]
pub(crate) fn probe_keys_hybrid_lidx_slice(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    base_pos: usize,
    instance_id: u64,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    pld: &PublishedLeafDir,
) -> HybridKeyProbeOut {
    let snapshot_gen = pld.bound_disk_gen();
    let cache_enabled = cache.capacity_frames() > 0;
    let upper_guard = if cache_enabled {
        Some(cache.load_upper_pin_snapshot())
    } else {
        None
    };
    let upper_snap = upper_guard.as_ref().and_then(|g| g.as_deref());

    let mut resolved: Vec<(usize, Option<PageRef>)> = Vec::with_capacity(keys.len());
    let mut auth_cold_leaves: Vec<PageRef> = Vec::new();
    let mut lidx_candidates: Vec<(PageRef, usize, DbKey)> = Vec::new();
    let mut fallback_positions: Vec<usize> = Vec::new();
    let mut fallback_branches: Vec<PageRef> = Vec::new();
    let mut hits = 0u64;
    let mut fallbacks = 0u64;

    for (rel, key) in keys.iter().enumerate() {
        let orig_pos = base_pos + rel;
        if cache_enabled {
            match descend_ram_until_leaf_or_miss(
                physical_root,
                key,
                instance_id,
                cache,
                jump_table,
                upper_snap,
            ) {
                RamDescentOutcome::Leaf(None) => {
                    resolved.push((orig_pos, None));
                    continue;
                }
                RamDescentOutcome::Leaf(Some(lref)) => {
                    resolved.push((orig_pos, Some(lref)));
                    if !cache.contains(cache_key(instance_id, lref)) {
                        auth_cold_leaves.push(lref);
                    }
                    continue;
                }
                RamDescentOutcome::Error(_) => {
                    fallback_positions.push(orig_pos);
                    continue;
                }
                RamDescentOutcome::MissedBranch { missing_ref, .. } => {
                    if let Some(pref) = pld.lookup_live_key(key).filter(|r| r.id < max_next_id) {
                        lidx_candidates.push((pref, orig_pos, *key));
                    } else {
                        fallback_positions.push(orig_pos);
                        fallbacks += 1;
                        if missing_ref.id < max_next_id {
                            fallback_branches.push(missing_ref);
                        }
                    }
                    continue;
                }
            }
        }
        if let Some(pref) = pld.lookup_live_key(key).filter(|r| r.id < max_next_id) {
            lidx_candidates.push((pref, orig_pos, *key));
        } else {
            fallback_positions.push(orig_pos);
            fallbacks += 1;
        }
    }

    let mut lidx_cold_items: Vec<(PageRef, usize, DbKey)> = Vec::new();
    if !lidx_candidates.is_empty() {
        lidx_candidates.sort_unstable_by_key(|c| (c.0.id, c.0.birth_generation));
        let mut i = 0usize;
        while i < lidx_candidates.len() {
            let expected_ref = lidx_candidates[i].0;
            let g_start = i;
            while i < lidx_candidates.len() && lidx_candidates[i].0 == expected_ref {
                i += 1;
            }
            let group = &lidx_candidates[g_start..i];
            let hit = cache.get_with(cache_key(instance_id, expected_ref), |page| {
                let Ok(view) = KvPageView::from_verified_cached_checked(page, expected_ref) else {
                    for item in group {
                        fallback_positions.push(item.1);
                        fallbacks += 1;
                    }
                    return;
                };
                if !is_valid_lidx_leaf_view(&view, expected_ref, snapshot_gen, 1) {
                    for item in group {
                        fallback_positions.push(item.1);
                        fallbacks += 1;
                    }
                    return;
                }
                if group.len() == 1 {
                    let item = &group[0];
                    if view.cmp_key_at(0, &item.2) != std::cmp::Ordering::Greater
                        && view.cmp_key_at(view.len() - 1, &item.2) != std::cmp::Ordering::Less
                    {
                        resolved.push((item.1, Some(expected_ref)));
                        hits += 1;
                    } else {
                        fallback_positions.push(item.1);
                        fallbacks += 1;
                    }
                } else {
                    let first = view.key_at(0);
                    let last = view.key_at(view.len() - 1);
                    for item in group {
                        if first <= item.2 && item.2 <= last {
                            resolved.push((item.1, Some(expected_ref)));
                            hits += 1;
                        } else {
                            fallback_positions.push(item.1);
                            fallbacks += 1;
                        }
                    }
                }
            });
            if hit.is_none() {
                lidx_cold_items.extend_from_slice(group);
            }
        }
    }

    HybridKeyProbeOut {
        resolved,
        auth_cold_leaves,
        lidx_cold_items,
        fallback_positions,
        fallback_branches,
        hits,
        fallbacks,
    }
}

/// Milestone 58-C2: Single coalesced wave item for hybrid point-key leaf resolution (`AuthLeaf` +
/// `.lidx` `LidxLeaf` + `FallbackBranch` verified in parallel across `V2WorkerPool`).
pub(crate) enum HybridKeyRawItem {
    AuthLeaf(PageRef, Result<Arc<AlignedPage>, IoError>),
    LidxLeaf(
        PageRef,
        Vec<(usize, DbKey)>,
        Result<Arc<AlignedPage>, IoError>,
    ),
    FallbackBranch(PageRef, Result<Arc<AlignedPage>, IoError>),
}

/// Milestone 58-C2: Thread-safe CRC32C + decode + cache admission for a coalesced hybrid key wave.
/// Authoritative `AuthLeaf` I/O or decode errors propagate as `Err(TreeError)` while speculative
/// `.lidx` / `FallbackBranch` items fall back cleanly to authoritative B+ tree descent.
pub(crate) fn verify_hybrid_key_cold_chunk(
    max_next_id: PageId,
    instance_id: u64,
    snapshot_gen: u64,
    chunk: Vec<HybridKeyRawItem>,
    cache: &S3FifoPageCache,
) -> Result<LidxKeyVerifyOut, TreeError> {
    let cache_enabled = cache.capacity_frames() > 0;
    let mut out = LidxKeyVerifyOut {
        resolved: Vec::new(),
        fallback_positions: Vec::new(),
        admitted: 0,
        hits: 0,
        fallbacks: 0,
    };
    for item in chunk {
        match item {
            HybridKeyRawItem::AuthLeaf(lref, outcome) => {
                out.admitted += verify_auth_leaf_outcome(
                    max_next_id,
                    instance_id,
                    cache_enabled,
                    lref,
                    outcome,
                    cache,
                )?;
            }
            HybridKeyRawItem::FallbackBranch(bref, outcome) => {
                if let Ok(page) = outcome
                    && admit_speculative_branch_page(bref, max_next_id, instance_id, page, cache)
                {
                    out.admitted += 1;
                }
            }
            HybridKeyRawItem::LidxLeaf(expected_ref, items, outcome) => {
                verify_lidx_key_leaf_item(
                    max_next_id,
                    instance_id,
                    snapshot_gen,
                    cache_enabled,
                    expected_ref,
                    items,
                    outcome,
                    cache,
                    &mut out,
                );
            }
        }
    }
    Ok(out)
}

/// Per-key resolution outcome from a decode-before-admit leaf wave.
pub(crate) enum KeyLeafResolution<T, E> {
    /// Key was authoritatively or `.lidx`-validly resolved directly from a verified leaf.
    Resolved(Option<T>),
    /// Key could not be resolved on the fast path (e.g. retired/boundary `.lidx` leaf,
    /// speculative failure, or uncached/invalid leaf) and MUST go to authoritative lookup.
    NeedsAuthoritativeLookup,
    /// Authoritative verification or value decoding failed for this key.
    Failed(E),
}

/// Output of L1-first + lazy `.lidx` point-key probing that decodes warm hits directly under
/// the probe shard lock and retains `(PageRef, orig_pos, DbKey)` for cold leaves so cold leaves
/// can be decoded directly from verified `Arc<AlignedPage>`s before cache admission.
pub(crate) struct HybridKeyDecodeProbeOut<T, E> {
    pub resolved: Vec<(usize, KeyLeafResolution<T, E>)>,
    pub auth_cold_items: Vec<(PageRef, usize, DbKey)>,
    pub lidx_cold_items: Vec<(PageRef, usize, DbKey)>,
    pub fallback_branches: Vec<(PageRef, Option<u8>)>,
    pub cache_hits: u64,
    pub level_hits: [u32; 8],
    pub tree_height_observed: u8,
    pub hits: u64,
    pub fallbacks: u64,
}

/// Single coalesced wave item for decode-before-admit point-key leaf resolution (`AuthLeaf` +
/// `.lidx` `LidxLeaf` + `FallbackBranch` verified & decoded in parallel across `V2WorkerPool`).
/// Each variant carries `rel` (its index in the chunk's deduplicated physical `PageId` slice) so
/// level-miss attribution is deduplicated strictly once per physical page read!
pub(crate) enum HybridKeyDecodeRawItem {
    AuthLeaf(
        usize,
        PageRef,
        Vec<(usize, DbKey)>,
        Result<Arc<AlignedPage>, IoError>,
    ),
    LidxLeaf(
        usize,
        PageRef,
        Vec<(usize, DbKey)>,
        Result<Arc<AlignedPage>, IoError>,
    ),
    FallbackBranch(
        usize,
        PageRef,
        Option<u8>,
        Result<Arc<AlignedPage>, IoError>,
    ),
}

/// Output of verifying, decoding, and admitting a chunk of cold hybrid leaf pages.
pub(crate) struct HybridKeyDecodeVerifyOut<T, E> {
    pub resolved: Vec<(usize, KeyLeafResolution<T, E>)>,
    pub observed_levels: Vec<(usize, u8)>,
    pub hits: u64,
    pub fallbacks: u64,
}

#[inline]
fn decode_auth_leaf_items<T, E, F, R>(
    view: &KvPageView<'_>,
    items: &[(usize, DbKey)],
    decode: &F,
    on_resolved: &mut R,
) where
    F: Fn(usize, &DbKey, &[u8]) -> Result<T, E>,
    R: FnMut(usize, KeyLeafResolution<T, E>),
{
    for &(pos, key) in items {
        let res = view.get_with(&key, |opt| match opt {
            Some(bytes) => match decode(pos, &key, bytes) {
                Ok(val) => KeyLeafResolution::Resolved(Some(val)),
                Err(err) => KeyLeafResolution::Failed(err),
            },
            None => KeyLeafResolution::Resolved(None),
        });
        on_resolved(pos, res);
    }
}

#[inline]
fn decode_lidx_leaf_items<T, E, F, R>(
    view: &KvPageView<'_>,
    items: &[(usize, DbKey)],
    decode: &F,
    on_resolved: &mut R,
    hits: &mut u64,
    fallbacks: &mut u64,
) where
    F: Fn(usize, &DbKey, &[u8]) -> Result<T, E>,
    R: FnMut(usize, KeyLeafResolution<T, E>),
{
    let n = view.len();
    let mut bounds: Option<(DbKey, DbKey)> = None;
    for &(pos, key) in items {
        let found = view.get_with(&key, |opt| {
            if let Some(bytes) = opt {
                let res = match decode(pos, &key, bytes) {
                    Ok(val) => KeyLeafResolution::Resolved(Some(val)),
                    Err(err) => KeyLeafResolution::Failed(err),
                };
                on_resolved(pos, res);
                true
            } else {
                false
            }
        });
        if found {
            *hits += 1;
        } else if n >= 2 {
            let (lo, hi) = bounds.get_or_insert_with(|| (view.key_at(0), view.key_at(n - 1)));
            if *lo < key && key < *hi {
                on_resolved(pos, KeyLeafResolution::Resolved(None));
                *hits += 1;
            } else {
                *fallbacks += 1;
            }
        } else {
            *fallbacks += 1;
        }
    }
}

/// Probe a slice of point keys with L1-first RAM descent and lazy `.lidx` lookup, decoding warm
/// leaf cache hits immediately under the probe shard lock and returning cold `(PageRef, pos, key)`
/// items for decode-before-admit verification.
#[allow(clippy::too_many_arguments)]
pub(crate) fn probe_keys_hybrid_lidx_decode_slice<T, E, F, M>(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    base_pos: usize,
    instance_id: u64,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    pld: &PublishedLeafDir,
    decode: F,
    map_tree_err: M,
) -> HybridKeyDecodeProbeOut<T, E>
where
    F: Fn(usize, &DbKey, &[u8]) -> Result<T, E>,
    M: Fn(TreeError) -> E,
{
    let snapshot_gen = pld.bound_disk_gen();
    let cache_enabled = cache.capacity_frames() > 0;
    let upper_guard = if cache_enabled {
        Some(cache.load_upper_pin_snapshot())
    } else {
        None
    };
    let upper_snap = upper_guard.as_ref().and_then(|g| g.as_deref());

    let mut resolved: Vec<(usize, KeyLeafResolution<T, E>)> = Vec::with_capacity(keys.len());
    let mut auth_candidates: Vec<(PageRef, usize, DbKey)> = Vec::new();
    let mut lidx_candidates: Vec<(PageRef, usize, DbKey)> = Vec::new();
    let mut fallback_branches: Vec<(PageRef, Option<u8>)> = Vec::new();
    let mut ram_stats = RamDescentStats::default();
    let mut hits = 0u64;
    let mut fallbacks = 0u64;
    let checked_jt = jump_table.filter(|jt| jt.physical_root == physical_root);

    for (rel, key) in keys.iter().enumerate() {
        let orig_pos = base_pos + rel;
        if cache_enabled {
            match descend_ram_until_leaf_or_miss_with_stats(
                physical_root,
                key,
                instance_id,
                cache,
                checked_jt,
                upper_snap,
                Some(&mut ram_stats),
            ) {
                RamDescentOutcome::Leaf(None) => {
                    resolved.push((orig_pos, KeyLeafResolution::Resolved(None)));
                    continue;
                }
                RamDescentOutcome::Leaf(Some(lref)) => {
                    if lref.id >= 2 && lref.id < max_next_id {
                        auth_candidates.push((lref, orig_pos, *key));
                    } else {
                        let page_err = if lref.id < 2 {
                            PageError::InvalidPageRef(lref)
                        } else {
                            PageError::PageRefOutOfBounds {
                                page_ref: lref,
                                next_id: max_next_id,
                            }
                        };
                        resolved.push((
                            orig_pos,
                            KeyLeafResolution::Failed(map_tree_err(TreeError::Page(page_err))),
                        ));
                    }
                    continue;
                }
                RamDescentOutcome::Error(err) => {
                    resolved.push((orig_pos, KeyLeafResolution::Failed(map_tree_err(err))));
                    continue;
                }
                RamDescentOutcome::MissedBranch {
                    missing_ref,
                    expected_level,
                } => {
                    if let Some(pref) = pld
                        .lookup_live_key(key)
                        .filter(|r| r.id >= 2 && r.id < max_next_id)
                    {
                        lidx_candidates.push((pref, orig_pos, *key));
                    } else {
                        fallbacks += 1;
                        if missing_ref.id >= 2 && missing_ref.id < max_next_id {
                            fallback_branches.push((missing_ref, expected_level));
                        }
                    }
                    continue;
                }
            }
        }
        if let Some(pref) = pld
            .lookup_live_key(key)
            .filter(|r| r.id >= 2 && r.id < max_next_id)
        {
            lidx_candidates.push((pref, orig_pos, *key));
        } else {
            fallbacks += 1;
        }
    }

    let mut cache_hits = ram_stats.cache_hits;
    let mut level_hits = ram_stats.level_hits;
    let mut tree_height_observed = ram_stats.tree_height_observed;

    let mut auth_cold_items: Vec<(PageRef, usize, DbKey)> = Vec::new();
    if !auth_candidates.is_empty() {
        auth_candidates.sort_unstable_by_key(|c| (c.0.id, c.0.birth_generation));
        let mut i = 0usize;
        while i < auth_candidates.len() {
            let lref = auth_candidates[i].0;
            let g_start = i;
            while i < auth_candidates.len() && auth_candidates[i].0 == lref {
                i += 1;
            }
            let group = &auth_candidates[g_start..i];
            let hit = cache.get_with(cache_key(instance_id, lref), |page| {
                let view = match KvPageView::from_verified_cached_checked(page, lref) {
                    Ok(v) => v,
                    Err(pe) => {
                        let tree_err = TreeError::Page(pe);
                        for &(_, pos, _) in group {
                            resolved.push((
                                pos,
                                KeyLeafResolution::Failed(map_tree_err(clone_tree_error(
                                    &tree_err,
                                ))),
                            ));
                        }
                        return;
                    }
                };
                if !view.is_leaf() {
                    let tree_err = TreeError::Page(PageError::UnexpectedKind {
                        expected: PageKind::Data,
                        actual: view.header.kind,
                    });
                    for &(_, pos, _) in group {
                        resolved.push((
                            pos,
                            KeyLeafResolution::Failed(map_tree_err(clone_tree_error(&tree_err))),
                        ));
                    }
                    return;
                }
                for &(_, pos, key) in group {
                    let res = view.get_with(&key, |opt| match opt {
                        Some(bytes) => match decode(pos, &key, bytes) {
                            Ok(val) => KeyLeafResolution::Resolved(Some(val)),
                            Err(err) => KeyLeafResolution::Failed(err),
                        },
                        None => KeyLeafResolution::Resolved(None),
                    });
                    resolved.push((pos, res));
                }
            });
            if hit.is_some() {
                cache_hits += 1;
                level_hits[0] = level_hits[0].saturating_add(1);
                tree_height_observed = tree_height_observed.max(1);
            } else {
                auth_cold_items.extend_from_slice(group);
            }
        }
    }

    let mut lidx_cold_items: Vec<(PageRef, usize, DbKey)> = Vec::new();
    if !lidx_candidates.is_empty() {
        lidx_candidates.sort_unstable_by_key(|c| (c.0.id, c.0.birth_generation));
        let mut i = 0usize;
        while i < lidx_candidates.len() {
            let expected_ref = lidx_candidates[i].0;
            let g_start = i;
            while i < lidx_candidates.len() && lidx_candidates[i].0 == expected_ref {
                i += 1;
            }
            let group = &lidx_candidates[g_start..i];
            let hit = cache.get_with(cache_key(instance_id, expected_ref), |page| {
                let Ok(view) = KvPageView::from_verified_cached_checked(page, expected_ref) else {
                    fallbacks += group.len() as u64;
                    return;
                };
                if !is_valid_lidx_leaf_view(&view, expected_ref, snapshot_gen, 1) {
                    fallbacks += group.len() as u64;
                    return;
                }
                let n = view.len();
                let mut bounds: Option<(DbKey, DbKey)> = None;
                for &(_, pos, key) in group {
                    let found = view.get_with(&key, |opt| {
                        if let Some(bytes) = opt {
                            let res = match decode(pos, &key, bytes) {
                                Ok(val) => KeyLeafResolution::Resolved(Some(val)),
                                Err(err) => KeyLeafResolution::Failed(err),
                            };
                            resolved.push((pos, res));
                            true
                        } else {
                            false
                        }
                    });
                    if found {
                        hits += 1;
                    } else if n >= 2 {
                        let (lo, hi) =
                            bounds.get_or_insert_with(|| (view.key_at(0), view.key_at(n - 1)));
                        if *lo < key && key < *hi {
                            resolved.push((pos, KeyLeafResolution::Resolved(None)));
                            hits += 1;
                        } else {
                            fallbacks += 1;
                        }
                    } else {
                        fallbacks += 1;
                    }
                }
            });
            if hit.is_some() {
                cache_hits += 1;
                level_hits[0] = level_hits[0].saturating_add(1);
                tree_height_observed = tree_height_observed.max(1);
            } else {
                lidx_cold_items.extend_from_slice(group);
            }
        }
    }

    HybridKeyDecodeProbeOut {
        resolved,
        auth_cold_items,
        lidx_cold_items,
        fallback_branches,
        cache_hits,
        level_hits,
        tree_height_observed,
        hits,
        fallbacks,
    }
}

/// Verify, decode requested rows directly from each verified `Arc<AlignedPage>` BEFORE cache
/// admission, and admit ONE cold page item into caller sinks (zero intermediate `Vec` allocation
/// for progressive `read_pages_streaming` pipelines).
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_and_decode_hybrid_key_cold_item_into<T, E, F, M, R, L>(
    max_next_id: PageId,
    instance_id: u64,
    snapshot_gen: u64,
    cache_enabled: bool,
    item: HybridKeyDecodeRawItem,
    cache: &S3FifoPageCache,
    deferred_admits: Option<&mut DeferredCacheAdmits>,
    decode: &F,
    map_tree_err: &M,
    mut on_resolved: R,
    mut on_level: L,
    hits: &mut u64,
    fallbacks: &mut u64,
) where
    F: Fn(usize, &DbKey, &[u8]) -> Result<T, E>,
    M: Fn(TreeError) -> E,
    R: FnMut(usize, KeyLeafResolution<T, E>),
    L: FnMut(usize, u8),
{
    match item {
        HybridKeyDecodeRawItem::AuthLeaf(rel, lref, items, outcome) => {
            on_level(rel, 0);
            let page = match outcome {
                Ok(p) => p,
                Err(io_err) => {
                    for (pos, _) in items {
                        on_resolved(
                            pos,
                            KeyLeafResolution::Failed(map_tree_err(TreeError::Io(
                                io_err.clone_kind(),
                            ))),
                        );
                    }
                    return;
                }
            };
            let view = match KvPageView::decode(&page, Some(lref), None, Some(max_next_id)) {
                Ok(v) => v,
                Err(pe) => {
                    let tree_err = TreeError::Page(pe);
                    for (pos, _) in items {
                        on_resolved(
                            pos,
                            KeyLeafResolution::Failed(map_tree_err(clone_tree_error(&tree_err))),
                        );
                    }
                    return;
                }
            };
            if !view.is_leaf() {
                let tree_err = TreeError::Page(PageError::UnexpectedKind {
                    expected: PageKind::Data,
                    actual: view.header.kind,
                });
                for (pos, _) in items {
                    on_resolved(
                        pos,
                        KeyLeafResolution::Failed(map_tree_err(clone_tree_error(&tree_err))),
                    );
                }
                return;
            }
            decode_auth_leaf_items(&view, &items, decode, &mut on_resolved);
            if cache_enabled {
                if let Some(def) = deferred_admits {
                    def.admit(cache, cache_key(instance_id, lref), page, 0, false);
                } else {
                    cache.insert_arc(cache_key(instance_id, lref), page, 0);
                }
            }
        }
        HybridKeyDecodeRawItem::FallbackBranch(rel, bref, expected_lvl, outcome) => {
            if let Ok(page) = outcome
                && let Some(lvl) = admit_speculative_branch_page_with_level_nonblocking(
                    bref,
                    max_next_id,
                    instance_id,
                    page,
                    cache,
                    deferred_admits,
                )
            {
                on_level(rel, lvl);
            } else if let Some(lvl) = expected_lvl {
                on_level(rel, lvl);
            }
        }
        HybridKeyDecodeRawItem::LidxLeaf(rel, expected_ref, items, outcome) => {
            on_level(rel, 0);
            let Ok(page) = outcome else {
                *fallbacks += items.len() as u64;
                return;
            };
            let Ok(view) = KvPageView::decode(&page, Some(expected_ref), None, Some(max_next_id))
            else {
                *fallbacks += items.len() as u64;
                return;
            };
            let is_leaf = view.is_leaf();
            if is_valid_lidx_leaf_view(&view, expected_ref, snapshot_gen, 1) {
                decode_lidx_leaf_items(&view, &items, decode, &mut on_resolved, hits, fallbacks);
            } else {
                *fallbacks += items.len() as u64;
            }
            if is_leaf && cache_enabled {
                if let Some(def) = deferred_admits {
                    def.admit(cache, cache_key(instance_id, expected_ref), page, 0, false);
                } else {
                    cache.insert_arc(cache_key(instance_id, expected_ref), page, 0);
                }
            }
        }
    }
}

/// Thread-safe `verify -> decode -> admit` worker for cold hybrid/authoritative leaf pages.
///
/// Requested rows are decoded directly from each verified `Arc<AlignedPage>` BEFORE cache
/// admission so cache pressure / immediate eviction can never lose already-verified rows.
/// Authoritative `AuthLeaf` I/O or page-verification errors are recorded per-key as
/// [`KeyLeafResolution::Failed`], while speculative `.lidx` / `FallbackBranch` items remain
/// unresolved so ONLY those keys enter authoritative B+ tree fallback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_and_decode_hybrid_key_cold_chunk<T, E, F, M>(
    max_next_id: PageId,
    instance_id: u64,
    snapshot_gen: u64,
    chunk: Vec<HybridKeyDecodeRawItem>,
    cache: &S3FifoPageCache,
    decode: F,
    map_tree_err: M,
) -> HybridKeyDecodeVerifyOut<T, E>
where
    F: Fn(usize, &DbKey, &[u8]) -> Result<T, E>,
    M: Fn(TreeError) -> E,
{
    let cache_enabled = cache.capacity_frames() > 0;
    let mut out = HybridKeyDecodeVerifyOut {
        resolved: Vec::new(),
        observed_levels: Vec::with_capacity(chunk.len()),
        hits: 0,
        fallbacks: 0,
    };
    for item in chunk {
        verify_and_decode_hybrid_key_cold_item_into(
            max_next_id,
            instance_id,
            snapshot_gen,
            cache_enabled,
            item,
            cache,
            None,
            &decode,
            &map_tree_err,
            |pos, res| out.resolved.push((pos, res)),
            |rel, lvl| out.observed_levels.push((rel, lvl)),
            &mut out.hits,
            &mut out.fallbacks,
        );
    }
    out
}

/// Milestone 57b: Result of verifying & admitting a chunk of cold `.lidx` point-key leaf pages.
pub(crate) struct LidxKeyVerifyOut {
    pub resolved: Vec<(usize, PageRef)>,
    pub fallback_positions: Vec<usize>,
    pub admitted: usize,
    pub hits: u64,
    pub fallbacks: u64,
}

/// Milestone 57b: Probe `.lidx` + `S3FifoPageCache` for point-key leaf candidates.
pub(crate) fn probe_keys_leaves_lidx(
    max_next_id: PageId,
    keys: &[DbKey],
    instance_id: u64,
    cache: &S3FifoPageCache,
    pld: &PublishedLeafDir,
) -> LidxKeyProbeOut {
    let snapshot_gen = pld.bound_disk_gen();
    let mut out_leaves: Vec<Option<PageRef>> = vec![None; keys.len()];
    let mut candidates: Vec<(PageRef, usize)> = Vec::with_capacity(keys.len());
    let mut fallback_positions: Vec<usize> = Vec::new();

    for (pos, key) in keys.iter().enumerate() {
        if let Some(pref) = pld.lookup_live_key(key).filter(|r| r.id < max_next_id) {
            candidates.push((pref, pos));
        } else {
            fallback_positions.push(pos);
        }
    }

    let mut hits = 0u64;
    let mut fallbacks = fallback_positions.len() as u64;
    let mut cold_groups: Vec<LidxKeyColdGroup> = Vec::new();

    if !candidates.is_empty() {
        candidates.sort_unstable_by_key(|&(r, _)| (r.id, r.birth_generation));
        let mut i = 0usize;
        while i < candidates.len() {
            let expected_ref = candidates[i].0;
            let g_start = i;
            while i < candidates.len() && candidates[i].0 == expected_ref {
                i += 1;
            }
            let group = &candidates[g_start..i];
            let hit = cache.get_with(cache_key(instance_id, expected_ref), |page| {
                let Ok(view) = KvPageView::from_verified_cached_checked(page, expected_ref) else {
                    for &(_, pos) in group {
                        fallback_positions.push(pos);
                        fallbacks += 1;
                    }
                    return;
                };
                if !is_valid_lidx_leaf_view(&view, expected_ref, snapshot_gen, 1) {
                    for &(_, pos) in group {
                        fallback_positions.push(pos);
                        fallbacks += 1;
                    }
                    return;
                }
                if group.len() == 1 {
                    let pos = group[0].1;
                    let k = &keys[pos];
                    if view.cmp_key_at(0, k) != std::cmp::Ordering::Greater
                        && view.cmp_key_at(view.len() - 1, k) != std::cmp::Ordering::Less
                    {
                        out_leaves[pos] = Some(expected_ref);
                        hits += 1;
                    } else {
                        fallback_positions.push(pos);
                        fallbacks += 1;
                    }
                } else {
                    let first = view.key_at(0);
                    let last = view.key_at(view.len() - 1);
                    for &(_, pos) in group {
                        let k = &keys[pos];
                        if first <= *k && *k <= last {
                            out_leaves[pos] = Some(expected_ref);
                            hits += 1;
                        } else {
                            fallback_positions.push(pos);
                            fallbacks += 1;
                        }
                    }
                }
            });

            if hit.is_none() {
                let items = group.iter().map(|&(_, pos)| (pos, keys[pos])).collect();
                cold_groups.push((expected_ref, items));
            }
        }
    }

    LidxKeyProbeOut {
        out_leaves,
        fallback_positions,
        cold_groups,
        hits,
        fallbacks,
    }
}

/// Milestone 57b: Coalesced ascending `store.read_pages` fetch for a chunk of cold `.lidx` key groups.
#[inline(always)]
pub(crate) fn fetch_lidx_key_cold_chunk(
    groups: Vec<LidxKeyColdGroup>,
    store: &dyn PageStore,
    pld: &PublishedLeafDir,
) -> Result<Vec<RawLidxKeyColdItem>, Vec<usize>> {
    fetch_lidx_cold_chunk(groups, store, pld, |(pos, _)| pos)
}

/// Milestone 57b: Thread-safe CRC32C + `KvPageView::decode` + `first <= key <= last` verification +
/// sharded `S3FifoPageCache` admission for cold `.lidx` point-key leaf pages.
pub(crate) fn verify_lidx_key_cold_chunk(
    max_next_id: PageId,
    instance_id: u64,
    snapshot_gen: u64,
    chunk: Vec<RawLidxKeyColdItem>,
    cache: &S3FifoPageCache,
    cancel: Option<&AtomicBool>,
) -> LidxKeyVerifyOut {
    let cache_enabled = cache.capacity_frames() > 0;
    let mut out = LidxKeyVerifyOut {
        resolved: Vec::with_capacity(chunk.len()),
        fallback_positions: Vec::new(),
        admitted: 0,
        hits: 0,
        fallbacks: 0,
    };
    for (expected_ref, items, outcome) in chunk {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            break;
        }
        verify_lidx_key_leaf_item(
            max_next_id,
            instance_id,
            snapshot_gen,
            cache_enabled,
            expected_ref,
            items,
            outcome,
            cache,
            &mut out,
        );
    }
    out
}

pub(crate) type LidxKeySplitOut = (Vec<Option<PageRef>>, usize, Vec<PageRef>);

/// Milestone 57b: 1-hop `.lidx`-accelerated key-leaf resolver returning
/// `(all_leaf_opts, lidx_admitted_count, fallback_leaves_needing_admission)` so prefetchers only
/// pass fallback leaves to `admit_missing_leaves*` (never re-checking or re-reading already
/// admitted `.lidx` leaves, and accurately counting `.lidx`-admitted pages!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_keys_leaves_frontier_lidx_split(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
    cancel: Option<&AtomicBool>,
) -> Result<LidxKeySplitOut, TreeError> {
    if keys.is_empty() || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Ok((vec![None; keys.len()], 0, Vec::new()));
    }
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, lidx);
    let Some(pld) = ctx.bound_lidx() else {
        let out = collect_keys_leaves_frontier_dispatch(ctx, keys, cancel)?;
        let fb_leaves: Vec<PageRef> = out.iter().copied().flatten().collect();
        return Ok((out, 0, fb_leaves));
    };

    let chunk_pages = if cancel.is_some() { 64 } else { 1_024 };
    let snapshot_gen = pld.bound_disk_gen();
    let mut probe = probe_keys_leaves_lidx(max_next_id, keys, ctx.instance_id, cache, pld);
    let mut lidx_admitted = 0usize;
    let mut hits = probe.hits;
    let mut fallbacks = probe.fallbacks;

    if !probe.cold_groups.is_empty() {
        let mut iter = probe.cold_groups.into_iter();
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                break;
            }
            let chunk: Vec<LidxKeyColdGroup> = iter.by_ref().take(chunk_pages).collect();
            if chunk.is_empty() {
                break;
            }
            match fetch_lidx_key_cold_chunk(chunk, store, pld) {
                Err(fb) => {
                    fallbacks += fb.len() as u64;
                    probe.fallback_positions.extend(fb);
                }
                Ok(raw_items) => {
                    let verified = verify_lidx_key_cold_chunk(
                        max_next_id,
                        ctx.instance_id,
                        snapshot_gen,
                        raw_items,
                        cache,
                        cancel,
                    );
                    for (pos, lref) in verified.resolved {
                        probe.out_leaves[pos] = Some(lref);
                    }
                    probe.fallback_positions.extend(verified.fallback_positions);
                    lidx_admitted += verified.admitted;
                    hits += verified.hits;
                    fallbacks += verified.fallbacks;
                }
            }
        }
    }

    pld.dir.record_hits(hits);
    pld.dir.record_fallbacks(fallbacks);

    let mut fb_leaves_only: Vec<PageRef> = Vec::new();
    if !probe.fallback_positions.is_empty() && !cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        let fb_keys: Vec<DbKey> = probe.fallback_positions.iter().map(|&p| keys[p]).collect();
        let fb_leaves = collect_keys_leaves_frontier_dispatch(ctx, &fb_keys, cancel)?;
        for (fb_idx, lref_opt) in fb_leaves.into_iter().enumerate() {
            probe.out_leaves[probe.fallback_positions[fb_idx]] = lref_opt;
            if let Some(lref) = lref_opt {
                fb_leaves_only.push(lref);
            }
        }
    }

    Ok((probe.out_leaves, lidx_admitted, fb_leaves_only))
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn collect_keys_leaves_frontier_with_lidx(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
) -> Result<Vec<Option<PageRef>>, TreeError> {
    let (out, _, _) = collect_keys_leaves_frontier_lidx_split(
        physical_root,
        max_next_id,
        keys,
        store,
        cache,
        jump_table,
        lidx,
        None,
    )?;
    Ok(out)
}

#[inline(always)]
pub fn collect_keys_leaves_frontier(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
) -> Result<Vec<Option<PageRef>>, TreeError> {
    if keys.is_empty() {
        return Ok(Vec::new());
    }
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, None);
    collect_keys_leaves_frontier_core(ctx, keys, None)
}

#[inline(always)]
fn collect_keys_leaves_frontier_dispatch(
    ctx: &TreeReadCtx<'_>,
    keys: &[DbKey],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<Option<PageRef>>, TreeError> {
    collect_keys_leaves_frontier_core(ctx, keys, cancel)
}

fn collect_keys_leaves_frontier_core(
    ctx: &TreeReadCtx<'_>,
    keys: &[DbKey],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<Option<PageRef>>, TreeError> {
    if keys.is_empty() || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Ok(vec![None; keys.len()]);
    }
    let TreeReadCtx {
        max_next_id,
        instance_id,
        store,
        cache,
        ..
    } = *ctx;
    let upper_guard = cache.load_upper_pin_snapshot();
    let upper_snap = upper_guard.as_deref();
    let mut out_leaves: Vec<Option<PageRef>> = vec![None; keys.len()];
    let mut frontier: Vec<(PageRef, Option<u8>, usize)> = Vec::with_capacity(keys.len());
    for (pos, key) in keys.iter().enumerate() {
        let (start_ref, start_lvl) = ctx.start_for_key(key);
        if start_lvl == Some(0) {
            out_leaves[pos] = Some(start_ref);
        } else {
            frontier.push((start_ref, start_lvl, pos));
        }
    }

    #[inline(always)]
    fn route_keys_fanout(
        fview: &FanOutPageView<'_>,
        run: &[(PageRef, Option<u8>, usize)],
        keys: &[DbKey],
        out_leaves: &mut [Option<PageRef>],
        next_frontier: &mut Vec<(PageRef, Option<u8>, usize)>,
    ) -> Result<(), TreeError> {
        for &(_, _, pos) in run {
            if let Some(b) = fanout_bucket_for_key(&keys[pos])
                && let Some((child, child_lvl)) = fview.child(b)
            {
                if child_lvl == 0 {
                    out_leaves[pos] = Some(child);
                } else {
                    next_frontier.push((child, Some(child_lvl), pos));
                }
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn route_keys_kv(
        view: &KvPageView<'_>,
        page_ref: PageRef,
        page_lvl: u8,
        run: &[(PageRef, Option<u8>, usize)],
        keys: &[DbKey],
        out_leaves: &mut [Option<PageRef>],
        next_frontier: &mut Vec<(PageRef, Option<u8>, usize)>,
    ) -> Result<(), TreeError> {
        match view.header.kind {
            PageKind::Data | PageKind::DataV5 => {
                for &(_, _, pos) in run {
                    out_leaves[pos] = Some(page_ref);
                }
                Ok(())
            }
            PageKind::Branch | PageKind::BranchV3 => {
                let child_lvl = page_lvl - 1;
                for &(_, _, pos) in run {
                    let child = view.child_for(&keys[pos]);
                    if child_lvl == 0 {
                        out_leaves[pos] = Some(child);
                    } else {
                        next_frontier.push((child, Some(child_lvl), pos));
                    }
                }
                Ok(())
            }
            actual => Err(TreeError::Page(PageError::UnexpectedKind {
                expected: PageKind::Data,
                actual,
            })),
        }
    }

    let mut next_frontier: Vec<(PageRef, Option<u8>, usize)> = Vec::with_capacity(keys.len());

    while !frontier.is_empty() {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(vec![None; keys.len()]);
        }
        next_frontier.clear();
        frontier.sort_unstable_by_key(|&(r, _, _)| (r.id, r.birth_generation));

        let mut cold_runs: Vec<(PageRef, Option<u8>, usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < frontier.len() {
            let (page_ref, expected_level, run_start, run_end) =
                advance_frontier_run(&frontier, &mut i, |it| it.0, |it| it.1)?;
            let run = &frontier[run_start..run_end];
            let hit = probe_upper_or_cache(
                cache,
                upper_snap,
                cache_key(instance_id, page_ref),
                expected_level,
                |page, parsed_branch| {
                    if let Some(branch) = parsed_branch {
                        check_parsed_branch(branch, page_ref, expected_level)?;
                        let child_lvl = branch.tree_level - 1;
                        for &(_, _, pos) in run {
                            let child = branch.child_for(page, &keys[pos]);
                            if child_lvl == 0 {
                                out_leaves[pos] = Some(child);
                            } else {
                                next_frontier.push((child, Some(child_lvl), pos));
                            }
                        }
                        return Ok(());
                    }
                    with_decoded_page::<true, _, _, _, _>(
                        page,
                        page_ref,
                        expected_level,
                        0,
                        (&mut out_leaves, &mut next_frontier),
                        |fview, _, (out_leaves, next_frontier)| {
                            route_keys_fanout(fview, run, keys, out_leaves, next_frontier)
                        },
                        |view, page_lvl, (out_leaves, next_frontier)| {
                            route_keys_kv(
                                view,
                                page_ref,
                                page_lvl,
                                run,
                                keys,
                                out_leaves,
                                next_frontier,
                            )
                        },
                    )
                    .map(|((), _)| ())
                },
            );

            match hit {
                Some(res) => res?,
                None => cold_runs.push((page_ref, expected_level, run_start, run_end)),
            }
        }

        if !cold_runs.is_empty() {
            let pids: Vec<PageId> = cold_runs.iter().map(|&(r, _, _, _)| r.id).collect();
            let mut delivered = vec![false; pids.len()];
            let mut first_err: Option<TreeError> = None;
            let mut deferred_admits = DeferredCacheAdmits::new();
            let stream_res = store.read_pages_streaming(&pids, &mut |idx, outcome| {
                if first_err.is_some() || idx >= pids.len() || delivered[idx] {
                    return;
                }
                delivered[idx] = true;
                let (page_ref, expected_level, run_start, run_end) = cold_runs[idx];
                let page = match outcome {
                    Ok(p) => p,
                    Err(e) => {
                        first_err = Some(TreeError::Io(e));
                        return;
                    }
                };
                match with_decoded_page::<false, _, _, _, _>(
                    &page,
                    page_ref,
                    expected_level,
                    max_next_id,
                    (&mut out_leaves, &mut next_frontier),
                    |fview, _, (out_leaves, next_frontier)| {
                        route_keys_fanout(
                            fview,
                            &frontier[run_start..run_end],
                            keys,
                            out_leaves,
                            next_frontier,
                        )
                    },
                    |view, lvl, (out_leaves, next_frontier)| {
                        route_keys_kv(
                            view,
                            page_ref,
                            lvl,
                            &frontier[run_start..run_end],
                            keys,
                            out_leaves,
                            next_frontier,
                        )
                    },
                ) {
                    Ok(((), lvl)) => {
                        deferred_admits.admit(
                            cache,
                            cache_key(instance_id, page_ref),
                            page,
                            lvl,
                            false,
                        );
                    }
                    Err(e) => first_err = Some(e),
                }
            });
            deferred_admits.flush(cache);
            stream_res.map_err(TreeError::Io)?;
            if let Some(err) = first_err {
                return Err(err);
            }
            if let Some(missing_idx) = delivered.iter().position(|&d| !d) {
                return Err(TreeError::Io(IoError::UnexpectedEof {
                    page_id: pids[missing_idx],
                    got: 0,
                }));
            }
        }

        std::mem::swap(&mut frontier, &mut next_frontier);
    }

    Ok(out_leaves)
}

/// Per-key output of [`collect_keys_leaves_frontier_per_key_with_stats`].
pub(crate) enum FrontierKeyTarget<T, E> {
    /// Already resolved during frontier traversal (empty fanout bucket, single-leaf physical root
    /// decoded directly before cache admission, or branch/root verification error).
    Done(KeyLeafResolution<T, E>),
    /// Authoritative level-0 leaf `PageRef` reached from a branch (`level >= 1`).
    Leaf(PageRef),
}

/// Per-key frontier leaf collector with full branch-level [`TraversalStats`], per-key error
/// isolation, and decode-before-admit for single-leaf physical roots:
/// - Single-leaf physical roots decode requested rows directly from the verified page BEFORE
///   admitting into `cache` (closing the eviction gap even for height-1 Format v1/v2 trees!).
/// - A branch I/O, short-outcome, or structural decode failure fails ONLY the keys routed
///   through that branch without discarding or retrying unaffected keys!
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_keys_leaves_frontier_per_key_with_stats<T, E, F, M>(
    physical_root: PageRef,
    max_next_id: PageId,
    keys: &[DbKey],
    base_pos: usize,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    decode: F,
    map_tree_err: M,
) -> (Vec<FrontierKeyTarget<T, E>>, TraversalStats)
where
    F: Fn(usize, &DbKey, &[u8]) -> Result<T, E>,
    M: Fn(TreeError) -> E,
{
    let mut stats = TraversalStats::default();
    if keys.is_empty() {
        return (Vec::new(), stats);
    }
    let ctx = TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, None);
    let instance_id = ctx.instance_id;
    let upper_guard = cache.load_upper_pin_snapshot();
    let upper_snap = upper_guard.as_deref();
    let mut out_targets: Vec<FrontierKeyTarget<T, E>> = (0..keys.len())
        .map(|_| FrontierKeyTarget::Done(KeyLeafResolution::Resolved(None)))
        .collect();
    let mut frontier: Vec<(PageRef, Option<u8>, usize)> = Vec::with_capacity(keys.len());
    for (pos, key) in keys.iter().enumerate() {
        let (start_ref, start_lvl) = ctx.start_for_key(key);
        if start_lvl == Some(0) {
            out_targets[pos] = FrontierKeyTarget::Leaf(start_ref);
        } else {
            frontier.push((start_ref, start_lvl, pos));
        }
    }

    #[inline(always)]
    fn route_keys_fanout<T, E>(
        fview: &FanOutPageView<'_>,
        run: &[(PageRef, Option<u8>, usize)],
        keys: &[DbKey],
        out_targets: &mut [FrontierKeyTarget<T, E>],
        next_frontier: &mut Vec<(PageRef, Option<u8>, usize)>,
    ) -> Result<(), TreeError> {
        for &(_, _, pos) in run {
            if let Some(b) = fanout_bucket_for_key(&keys[pos])
                && let Some((child, child_lvl)) = fview.child(b)
            {
                if child_lvl == 0 {
                    out_targets[pos] = FrontierKeyTarget::Leaf(child);
                } else {
                    next_frontier.push((child, Some(child_lvl), pos));
                }
            } else {
                out_targets[pos] = FrontierKeyTarget::Done(KeyLeafResolution::Resolved(None));
            }
        }
        Ok(())
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn route_keys_kv<T, E, F>(
        view: &KvPageView<'_>,
        page_lvl: u8,
        run: &[(PageRef, Option<u8>, usize)],
        keys: &[DbKey],
        base_pos: usize,
        decode: &F,
        out_targets: &mut [FrontierKeyTarget<T, E>],
        next_frontier: &mut Vec<(PageRef, Option<u8>, usize)>,
    ) -> Result<(), TreeError>
    where
        F: Fn(usize, &DbKey, &[u8]) -> Result<T, E>,
    {
        match view.header.kind {
            PageKind::Data | PageKind::DataV5 => {
                // Single-leaf physical root: decode rows directly from the verified page BEFORE
                // cache admission can evict it!
                for &(_, _, pos) in run {
                    let key = &keys[pos];
                    let res = view.get_with(key, |opt| match opt {
                        Some(bytes) => match decode(base_pos + pos, key, bytes) {
                            Ok(val) => KeyLeafResolution::Resolved(Some(val)),
                            Err(err) => KeyLeafResolution::Failed(err),
                        },
                        None => KeyLeafResolution::Resolved(None),
                    });
                    out_targets[pos] = FrontierKeyTarget::Done(res);
                }
                Ok(())
            }
            PageKind::Branch | PageKind::BranchV3 => {
                let child_lvl = page_lvl - 1;
                for &(_, _, pos) in run {
                    let child = view.child_for(&keys[pos]);
                    if child_lvl == 0 {
                        out_targets[pos] = FrontierKeyTarget::Leaf(child);
                    } else {
                        next_frontier.push((child, Some(child_lvl), pos));
                    }
                }
                Ok(())
            }
            actual => Err(TreeError::Page(PageError::UnexpectedKind {
                expected: PageKind::Data,
                actual,
            })),
        }
    }

    let mut next_frontier: Vec<(PageRef, Option<u8>, usize)> = Vec::with_capacity(keys.len());

    while !frontier.is_empty() {
        next_frontier.clear();
        frontier.sort_unstable_by_key(|&(r, _, _)| (r.id, r.birth_generation));

        let mut cold_runs: Vec<(PageRef, Option<u8>, usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < frontier.len() {
            let run_start_raw = i;
            let (page_ref, expected_level, run_start, run_end) =
                match advance_frontier_run(&frontier, &mut i, |it| it.0, |it| it.1) {
                    Ok(run_info) => run_info,
                    Err(err) => {
                        let conflict_ref = frontier[run_start_raw].0;
                        let mut end = run_start_raw;
                        while end < frontier.len() && frontier[end].0 == conflict_ref {
                            out_targets[frontier[end].2] = FrontierKeyTarget::Done(
                                KeyLeafResolution::Failed(map_tree_err(clone_tree_error(&err))),
                            );
                            end += 1;
                        }
                        i = end;
                        continue;
                    }
                };
            let run = &frontier[run_start..run_end];
            let hit = probe_upper_or_cache(
                cache,
                upper_snap,
                cache_key(instance_id, page_ref),
                expected_level,
                |page, parsed_branch| {
                    if let Some(branch) = parsed_branch {
                        check_parsed_branch(branch, page_ref, expected_level)?;
                        let lvl = branch.tree_level;
                        let child_lvl = lvl - 1;
                        for &(_, _, pos) in run {
                            let child = branch.child_for(page, &keys[pos]);
                            if child_lvl == 0 {
                                out_targets[pos] = FrontierKeyTarget::Leaf(child);
                            } else {
                                next_frontier.push((child, Some(child_lvl), pos));
                            }
                        }
                        return Ok(lvl);
                    }
                    with_decoded_page::<true, _, _, _, _>(
                        page,
                        page_ref,
                        expected_level,
                        0,
                        (&mut out_targets, &mut next_frontier),
                        |fview, _, (out_targets, next_frontier)| {
                            route_keys_fanout(fview, run, keys, out_targets, next_frontier)
                        },
                        |view, page_lvl, (out_targets, next_frontier)| {
                            route_keys_kv(
                                view,
                                page_lvl,
                                run,
                                keys,
                                base_pos,
                                &decode,
                                out_targets,
                                next_frontier,
                            )
                        },
                    )
                    .map(|((), lvl)| lvl)
                },
            );

            match hit {
                Some(Ok(lvl)) => {
                    stats.cache_hits += 1;
                    stats.level_hits[(lvl as usize).min(7)] =
                        stats.level_hits[(lvl as usize).min(7)].saturating_add(1);
                    stats.tree_height_observed =
                        stats.tree_height_observed.max(lvl.saturating_add(1));
                }
                Some(Err(err)) => {
                    stats.cache_hits += 1;
                    if let Some(lvl) = expected_level {
                        stats.level_hits[(lvl as usize).min(7)] =
                            stats.level_hits[(lvl as usize).min(7)].saturating_add(1);
                        stats.tree_height_observed =
                            stats.tree_height_observed.max(lvl.saturating_add(1));
                    }
                    for &(_, _, pos) in run {
                        out_targets[pos] = FrontierKeyTarget::Done(KeyLeafResolution::Failed(
                            map_tree_err(clone_tree_error(&err)),
                        ));
                    }
                }
                None => {
                    stats.cache_misses += 1;
                    cold_runs.push((page_ref, expected_level, run_start, run_end));
                }
            }
        }

        if !cold_runs.is_empty() {
            let mut pids: Vec<PageId> = Vec::with_capacity(cold_runs.len());
            let mut pid_ranges: Vec<(usize, usize)> = Vec::with_capacity(cold_runs.len());
            let mut scan = 0usize;
            while scan < cold_runs.len() {
                let pid = cold_runs[scan].0.id;
                let r_start = scan;
                while scan < cold_runs.len() && cold_runs[scan].0.id == pid {
                    scan += 1;
                }
                pids.push(pid);
                pid_ranges.push((r_start, scan));
            }
            stats.dependent_rounds += 1;
            stats.pages_fetched += pids.len() as u64;

            let mut pid_lvl: Vec<Option<u8>> = vec![None; pids.len()];
            let mut delivered: Vec<bool> = vec![false; pids.len()];
            let mut deferred_admits = DeferredCacheAdmits::new();

            let stream_res = store.read_pages_streaming(&pids, &mut |pidx, outcome| {
                if pidx >= pids.len() || delivered[pidx] {
                    return;
                }
                delivered[pidx] = true;
                let (r_start, r_end) = pid_ranges[pidx];
                let slice = &cold_runs[r_start..r_end];
                let page = match outcome {
                    Ok(p) => p,
                    Err(io_err) => {
                        for &(_, expected_level, run_start, run_end) in slice {
                            if let Some(lvl) = expected_level {
                                pid_lvl[pidx] = Some(pid_lvl[pidx].map_or(lvl, |p| p.max(lvl)));
                            }
                            for &(_, _, pos) in &frontier[run_start..run_end] {
                                out_targets[pos] =
                                    FrontierKeyTarget::Done(KeyLeafResolution::Failed(
                                        map_tree_err(TreeError::Io(io_err.clone_kind())),
                                    ));
                            }
                        }
                        return;
                    }
                };
                let last_idx = slice.len() - 1;
                let mut page_opt = Some(page);
                for (sub_idx, &(page_ref, expected_level, run_start, run_end)) in
                    slice.iter().enumerate()
                {
                    let page = if sub_idx == last_idx {
                        page_opt.take().unwrap()
                    } else {
                        Arc::clone(page_opt.as_ref().unwrap())
                    };
                    match with_decoded_page::<false, _, _, _, _>(
                        &page,
                        page_ref,
                        expected_level,
                        max_next_id,
                        (&mut out_targets, &mut next_frontier),
                        |fview, _, (out_targets, next_frontier)| {
                            route_keys_fanout(
                                fview,
                                &frontier[run_start..run_end],
                                keys,
                                out_targets,
                                next_frontier,
                            )
                        },
                        |view, lvl, (out_targets, next_frontier)| {
                            route_keys_kv(
                                view,
                                lvl,
                                &frontier[run_start..run_end],
                                keys,
                                base_pos,
                                &decode,
                                out_targets,
                                next_frontier,
                            )
                        },
                    ) {
                        Ok(((), lvl)) => {
                            pid_lvl[pidx] = Some(pid_lvl[pidx].map_or(lvl, |p| p.max(lvl)));
                            deferred_admits.admit(
                                cache,
                                cache_key(instance_id, page_ref),
                                page,
                                lvl,
                                false,
                            );
                        }
                        Err(err) => {
                            if let Some(lvl) = expected_level {
                                pid_lvl[pidx] = Some(pid_lvl[pidx].map_or(lvl, |p| p.max(lvl)));
                            }
                            for &(_, _, pos) in &frontier[run_start..run_end] {
                                out_targets[pos] = FrontierKeyTarget::Done(
                                    KeyLeafResolution::Failed(map_tree_err(clone_tree_error(&err))),
                                );
                            }
                        }
                    }
                }
            });
            deferred_admits.flush(cache);

            let batch_err = stream_res.err();
            for (pidx, &was_delivered) in delivered.iter().enumerate() {
                if was_delivered {
                    continue;
                }
                let (r_start, r_end) = pid_ranges[pidx];
                for &(page_ref, expected_level, run_start, run_end) in &cold_runs[r_start..r_end] {
                    if let Some(lvl) = expected_level {
                        pid_lvl[pidx] = Some(pid_lvl[pidx].map_or(lvl, |p| p.max(lvl)));
                    }
                    for &(_, _, pos) in &frontier[run_start..run_end] {
                        let io_err = match &batch_err {
                            Some(e) => e.clone_kind(),
                            None => IoError::UnexpectedEof {
                                page_id: page_ref.id,
                                got: 0,
                            },
                        };
                        out_targets[pos] = FrontierKeyTarget::Done(KeyLeafResolution::Failed(
                            map_tree_err(TreeError::Io(io_err)),
                        ));
                    }
                }
            }
            for lvl in pid_lvl.into_iter().flatten() {
                stats.level_misses[(lvl as usize).min(7)] =
                    stats.level_misses[(lvl as usize).min(7)].saturating_add(1);
                stats.tree_height_observed = stats.tree_height_observed.max(lvl.saturating_add(1));
            }
        }

        std::mem::swap(&mut frontier, &mut next_frontier);
    }

    (out_targets, stats)
}

/// Deduplicate `leaf_refs`, filter out already-cached leaves, read ALL missing level-0 leaves in
/// ONE coalesced ascending-sorted `PageStore::read_pages` wave, verify CRC32C + page structure
/// (in parallel when `>= 96` cold leaves), and admit them into `cache`.
#[inline(always)]
pub fn admit_missing_leaves(
    max_next_id: PageId,
    leaf_refs: Vec<PageRef>,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
) -> Result<usize, TreeError> {
    admit_missing_leaves_pinned(max_next_id, leaf_refs, store, cache, false)
}

/// Milestone 48: Deduplicate & batch-read uncached leaf pages without verifying them yet, so
/// callers with a persistent `V2WorkerPool` can run CRC32C + `KvPageView::decode` + sharded
/// `S3FifoPageCache` admission in parallel without spawning OS pthreads via `std::thread::scope`.
pub(crate) type RawFetchedLeafBatch = Vec<(PageRef, Result<Arc<AlignedPage>, IoError>)>;

pub(crate) fn fetch_missing_leaves_raw(
    max_next_id: PageId,
    mut leaf_refs: Vec<PageRef>,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
) -> Result<RawFetchedLeafBatch, TreeError> {
    if leaf_refs.is_empty() || cache.capacity_frames() == 0 {
        return Ok(Vec::new());
    }
    let instance_id = store.instance_id();
    leaf_refs.sort_unstable_by_key(|r| r.id);
    leaf_refs.dedup();

    for &r in &leaf_refs {
        if r.id < 2 {
            return Err(TreeError::Page(PageError::InvalidPageRef(r)));
        }
        if r.id >= max_next_id {
            return Err(TreeError::Page(PageError::PageRefOutOfBounds {
                page_ref: r,
                next_id: max_next_id,
            }));
        }
    }

    let missing: Vec<PageRef> = leaf_refs
        .into_iter()
        .filter(|r| !cache.contains(cache_key(instance_id, *r)))
        .collect();
    if missing.is_empty() {
        return Ok(Vec::new());
    }

    let pids: Vec<PageId> = missing.iter().map(|r| r.id).collect();
    let batch = store.read_pages(&pids).map_err(TreeError::Io)?;
    if batch.outcomes.len() != missing.len() {
        return Err(TreeError::Io(IoError::UnexpectedEof {
            page_id: missing[0].id,
            got: batch.outcomes.len(),
        }));
    }
    Ok(missing.into_iter().zip(batch.outcomes).collect())
}

#[inline(always)]
fn verify_and_admit_one_leaf<const PIN_LEAVES: bool>(
    max_next_id: PageId,
    instance_id: u64,
    lref: PageRef,
    outcome: Result<Arc<AlignedPage>, IoError>,
    cache: &S3FifoPageCache,
) -> Result<(), TreeError> {
    let page = outcome.map_err(TreeError::Io)?;
    let view =
        KvPageView::decode(&page, Some(lref), None, Some(max_next_id)).map_err(TreeError::Page)?;
    if !view.is_data() {
        return Err(TreeError::Page(PageError::UnexpectedKind {
            expected: PageKind::Data,
            actual: view.header.kind,
        }));
    }
    admit_leaf::<PIN_LEAVES>(cache, cache_key(instance_id, lref), page);
    Ok(())
}

fn verify_and_admit_leaf_chunk_core<const PIN_LEAVES: bool>(
    max_next_id: PageId,
    instance_id: u64,
    pairs: RawFetchedLeafBatch,
    cache: &S3FifoPageCache,
) -> Result<usize, TreeError> {
    let mut admitted = 0usize;
    for (lref, outcome) in pairs {
        verify_and_admit_one_leaf::<PIN_LEAVES>(max_next_id, instance_id, lref, outcome, cache)?;
        admitted += 1;
    }
    Ok(admitted)
}

/// Milestone 48: Verify a chunk of fetched leaf pages (`CRC32C` + structural `KvPageView::decode`
/// + `is_data()`) and admit them directly into `S3FifoPageCache` (thread-safe across 64 shards!).
#[inline(always)]
pub(crate) fn verify_and_admit_leaf_chunk(
    max_next_id: PageId,
    instance_id: u64,
    pairs: RawFetchedLeafBatch,
    cache: &S3FifoPageCache,
    pin_leaf: bool,
) -> Result<usize, TreeError> {
    if pin_leaf {
        verify_and_admit_leaf_chunk_core::<true>(max_next_id, instance_id, pairs, cache)
    } else {
        verify_and_admit_leaf_chunk_core::<false>(max_next_id, instance_id, pairs, cache)
    }
}

/// Milestone 31: Same as [`admit_missing_leaves`], with optional `pin_leaf` so Format v6
/// `merkle_root` leaves are admitted into `S3FifoPageCache`'s scan-immune `pinned_upper` tier
/// (strictly below `BranchPage`s).
pub fn admit_missing_leaves_pinned(
    max_next_id: PageId,
    leaf_refs: Vec<PageRef>,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    pin_leaf: bool,
) -> Result<usize, TreeError> {
    let pairs = fetch_missing_leaves_raw(max_next_id, leaf_refs, store, cache)?;
    if pairs.is_empty() {
        return Ok(0);
    }
    let instance_id = store.instance_id();
    let fetched = pairs.len();

    // Milestone 32: After M27's zero-copy in-place `KvPageView::decode`, verifying `< 96` 4 KiB
    // pages takes ~25–140 us serially — faster than spawning & joining 8 OS pthreads via
    // `std::thread::scope` (`~150–250 us` `clone()`/`futex()` overhead per wave!).
    if pairs.len() >= 96 {
        let threads = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(8)
            .min(pairs.len() / 4);
        if threads > 1 {
            type VerifiedPageBatch = Vec<(PageRef, Arc<AlignedPage>)>;
            let chunk_size = pairs.len().div_ceil(threads);
            let verified: Result<Vec<VerifiedPageBatch>, TreeError> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(threads);
                let mut inline_chunks = Vec::new();
                for chunk in pairs.chunks(chunk_size) {
                    let verify_chunk = move || -> Result<VerifiedPageBatch, TreeError> {
                        let mut ok_pages = Vec::with_capacity(chunk.len());
                        for (lref, outcome) in chunk {
                            let page = match outcome {
                                Ok(p) => Arc::clone(p),
                                Err(e) => return Err(TreeError::Io(e.clone_kind())),
                            };
                            let view =
                                KvPageView::decode(&page, Some(*lref), None, Some(max_next_id))
                                    .map_err(TreeError::Page)?;
                            if !view.is_data() {
                                return Err(TreeError::Page(PageError::UnexpectedKind {
                                    expected: PageKind::Data,
                                    actual: view.header.kind,
                                }));
                            }
                            ok_pages.push((*lref, page));
                        }
                        Ok(ok_pages)
                    };
                    match std::thread::Builder::new().spawn_scoped(scope, verify_chunk) {
                        Ok(h) => handles.push(h),
                        Err(_) => inline_chunks.push(verify_chunk()?),
                    }
                }
                let mut all = Vec::with_capacity(handles.len() + inline_chunks.len());
                all.extend(inline_chunks);
                for h in handles {
                    all.push(h.join().expect("prefetch verify panic")?);
                }
                Ok(all)
            });
            let admit_batches = |batches: Vec<VerifiedPageBatch>| {
                if pin_leaf {
                    for batch_ok in batches {
                        for (lref, page) in batch_ok {
                            admit_leaf::<true>(cache, cache_key(instance_id, lref), page);
                        }
                    }
                } else {
                    for batch_ok in batches {
                        for (lref, page) in batch_ok {
                            admit_leaf::<false>(cache, cache_key(instance_id, lref), page);
                        }
                    }
                }
            };
            admit_batches(verified?);
            return Ok(fetched);
        }
    }

    verify_and_admit_leaf_chunk(max_next_id, instance_id, pairs, cache, pin_leaf)
}

/// Milestone 54: Serial, chunked, cooperatively cancellable leaf admission for Wave-1 / idle
/// prewarming. Never spawns extra OS verifier threads (strictly honors `V2WorkerPool`'s
/// `exec_spec_worker_cap` during block execution) and checks `cancel` between 64-page chunks and
/// before verifying each page!
pub fn admit_missing_leaves_cancellable_serial(
    max_next_id: PageId,
    leaf_refs: Vec<PageRef>,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    pin_leaf: bool,
    cancel: Option<&AtomicBool>,
) -> Result<usize, TreeError> {
    if pin_leaf {
        admit_missing_leaves_cancellable_serial_core::<true>(
            max_next_id,
            leaf_refs,
            store,
            cache,
            cancel,
        )
    } else {
        admit_missing_leaves_cancellable_serial_core::<false>(
            max_next_id,
            leaf_refs,
            store,
            cache,
            cancel,
        )
    }
}

fn admit_missing_leaves_cancellable_serial_core<const PIN_LEAVES: bool>(
    max_next_id: PageId,
    leaf_refs: Vec<PageRef>,
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    cancel: Option<&AtomicBool>,
) -> Result<usize, TreeError> {
    if leaf_refs.is_empty() || cache.capacity_frames() == 0 {
        return Ok(0);
    }
    for &r in &leaf_refs {
        if r.id < 2 {
            return Err(TreeError::Page(PageError::InvalidPageRef(r)));
        }
        if r.id >= max_next_id {
            return Err(TreeError::Page(PageError::PageRefOutOfBounds {
                page_ref: r,
                next_id: max_next_id,
            }));
        }
    }
    let instance_id = store.instance_id();
    let mut missing: Vec<PageRef> = leaf_refs
        .into_iter()
        .filter(|lref| !cache.contains(cache_key(instance_id, *lref)))
        .collect();
    if missing.is_empty() {
        return Ok(0);
    }
    missing.sort_unstable_by_key(|r| r.id);
    missing.dedup();

    const SERIAL_ADMIT_CHUNK: usize = 64;
    let mut admitted = 0usize;
    for chunk in missing.chunks(SERIAL_ADMIT_CHUNK) {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            break;
        }
        let pids: Vec<PageId> = chunk.iter().map(|r| r.id).collect();
        let mut first_err: Option<TreeError> = None;
        let mut cancelled = false;
        let mut delivered_mask: u64 = 0;
        let mut deferred_admits = DeferredCacheAdmits::new();
        let stream_res = store.read_pages_streaming(&pids, &mut |idx, outcome| {
            if first_err.is_some() || cancelled || idx >= chunk.len() {
                return;
            }
            let bit = 1u64 << idx;
            if (delivered_mask & bit) != 0 {
                return;
            }
            delivered_mask |= bit;
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                cancelled = true;
                return;
            }
            let lref = chunk[idx];
            match outcome.map_err(TreeError::Io).and_then(|page| {
                let view = KvPageView::decode(&page, Some(lref), None, Some(max_next_id))
                    .map_err(TreeError::Page)?;
                if !view.is_data() {
                    return Err(TreeError::Page(PageError::UnexpectedKind {
                        expected: PageKind::Data,
                        actual: view.header.kind,
                    }));
                }
                Ok(page)
            }) {
                Ok(page) => {
                    deferred_admits.admit(cache, cache_key(instance_id, lref), page, 0, PIN_LEAVES);
                    admitted += 1;
                }
                Err(err) => first_err = Some(err),
            }
        });
        deferred_admits.flush(cache);
        stream_res.map_err(TreeError::Io)?;
        if let Some(err) = first_err {
            return Err(err);
        }
        if cancelled {
            return Ok(admitted);
        }
        let expected_mask = if chunk.len() == 64 {
            u64::MAX
        } else {
            (1u64 << chunk.len()) - 1
        };
        if delivered_mask != expected_mask {
            let missing_idx = (!delivered_mask).trailing_zeros() as usize;
            return Err(TreeError::Io(IoError::UnexpectedEof {
                page_id: chunk[missing_idx].id,
                got: 0,
            }));
        }
    }
    Ok(admitted)
}

#[inline(always)]
fn prefetch_ranges_core<const ACCOUNT_ONLY: bool, const CANCELLABLE_SERIAL: bool>(
    ctx: &TreeReadCtx<'_>,
    ranges: &[(DbKey, DbKey)],
    cancel: Option<&AtomicBool>,
) -> Result<usize, TreeError> {
    if ranges.is_empty() || !ctx.cache_enabled() || is_cancelled::<CANCELLABLE_SERIAL>(cancel) {
        return Ok(0);
    }
    let cancel_arg = if CANCELLABLE_SERIAL { cancel } else { None };
    let (_, lidx_admitted, fb_leaves) =
        collect_range_leaves_frontier_lidx_split(ctx, ranges, ACCOUNT_ONLY, cancel_arg)?;
    let fb_admitted = if CANCELLABLE_SERIAL {
        admit_missing_leaves_cancellable_serial_core::<false>(
            ctx.max_next_id,
            fb_leaves,
            ctx.store,
            ctx.cache,
            cancel_arg,
        )?
    } else {
        admit_missing_leaves(ctx.max_next_id, fb_leaves, ctx.store, ctx.cache)?
    };
    Ok(lidx_admitted + fb_admitted)
}

/// Coalesced level-by-level frontier prefetch of ONLY `FlatAccount`-bearing leaf pages across
/// `ranges` (skipping interior mega-contract `FlatStorage` subtrees at the `BranchPage` level!).
#[inline(always)]
pub fn prefetch_account_ranges(
    physical_root: PageRef,
    max_next_id: PageId,
    ranges: &[(DbKey, DbKey)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
) -> Result<usize, TreeError> {
    prefetch_account_ranges_with_lidx(
        physical_root,
        max_next_id,
        ranges,
        store,
        cache,
        jump_table,
        None,
    )
}

/// Milestone 57b: 1-hop `.lidx`-accelerated `FlatAccount`-only range prefetcher.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn prefetch_account_ranges_with_lidx(
    physical_root: PageRef,
    max_next_id: PageId,
    ranges: &[(DbKey, DbKey)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
) -> Result<usize, TreeError> {
    if ranges.is_empty() || cache.capacity_frames() == 0 {
        return Ok(0);
    }
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, lidx);
    prefetch_ranges_core::<true, false>(ctx, ranges, None)
}

/// Batch-prefetch all level-0 leaf pages overlapping ANY of `ranges` (`(lo, hi)` inclusive)
/// across a full block using level-by-level frontier branch deduplication + ONE ascending-sorted
/// `PageStore::read_pages` wave for missing leaves!
#[inline(always)]
pub fn prefetch_ranges(
    physical_root: PageRef,
    max_next_id: PageId,
    ranges: &[(DbKey, DbKey)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
) -> Result<usize, TreeError> {
    prefetch_ranges_with_lidx(
        physical_root,
        max_next_id,
        ranges,
        store,
        cache,
        jump_table,
        None,
    )
}

/// Milestone 57b: 1-hop `.lidx`-accelerated inclusive range prefetcher.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn prefetch_ranges_with_lidx(
    physical_root: PageRef,
    max_next_id: PageId,
    ranges: &[(DbKey, DbKey)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
) -> Result<usize, TreeError> {
    if ranges.is_empty() || cache.capacity_frames() == 0 {
        return Ok(0);
    }
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, lidx);
    prefetch_ranges_core::<false, false>(ctx, ranges, None)
}

/// Milestone 54: Cancellable single-thread-verified `prefetch_keys_with_jump` (honors exec cap).
#[inline(always)]
pub fn prefetch_keys_cancellable_serial(
    physical_root: PageRef,
    max_next_id: PageId,
    sorted_keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    cancel: Option<&AtomicBool>,
) -> Result<usize, TreeError> {
    prefetch_keys_cancellable_serial_with_lidx(
        physical_root,
        max_next_id,
        sorted_keys,
        store,
        cache,
        jump_table,
        None,
        cancel,
    )
}

/// Milestone 57b: 1-hop `.lidx`-accelerated cancellable serial key prefetcher.
#[allow(clippy::too_many_arguments)]
pub fn prefetch_keys_cancellable_serial_with_lidx(
    physical_root: PageRef,
    max_next_id: PageId,
    sorted_keys: &[DbKey],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
    cancel: Option<&AtomicBool>,
) -> Result<usize, TreeError> {
    if sorted_keys.is_empty()
        || cache.capacity_frames() == 0
        || cancel.is_some_and(|c| c.load(Ordering::Acquire))
    {
        return Ok(0);
    }
    let (_, lidx_admitted, fb_leaves) = collect_keys_leaves_frontier_lidx_split(
        physical_root,
        max_next_id,
        sorted_keys,
        store,
        cache,
        jump_table,
        lidx,
        cancel,
    )?;
    let fb_admitted = admit_missing_leaves_cancellable_serial_core::<false>(
        max_next_id,
        fb_leaves,
        store,
        cache,
        cancel,
    )?;
    Ok(lidx_admitted + fb_admitted)
}

/// Milestone 54: Cancellable single-thread-verified `prefetch_account_ranges` (honors exec cap).
#[inline(always)]
pub fn prefetch_account_ranges_cancellable_serial(
    physical_root: PageRef,
    max_next_id: PageId,
    ranges: &[(DbKey, DbKey)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    cancel: Option<&AtomicBool>,
) -> Result<usize, TreeError> {
    prefetch_account_ranges_cancellable_serial_with_lidx(
        physical_root,
        max_next_id,
        ranges,
        store,
        cache,
        jump_table,
        None,
        cancel,
    )
}

/// Milestone 57b: 1-hop `.lidx`-accelerated cancellable serial `FlatAccount` range prefetcher.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn prefetch_account_ranges_cancellable_serial_with_lidx(
    physical_root: PageRef,
    max_next_id: PageId,
    ranges: &[(DbKey, DbKey)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
    cancel: Option<&AtomicBool>,
) -> Result<usize, TreeError> {
    if ranges.is_empty()
        || cache.capacity_frames() == 0
        || cancel.is_some_and(|c| c.load(Ordering::Acquire))
    {
        return Ok(0);
    }
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, lidx);
    prefetch_ranges_core::<true, true>(ctx, ranges, cancel)
}

/// Milestone 54: Cancellable single-thread-verified `prefetch_ranges` (honors exec cap).
#[inline(always)]
pub fn prefetch_ranges_cancellable_serial(
    physical_root: PageRef,
    max_next_id: PageId,
    ranges: &[(DbKey, DbKey)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    cancel: Option<&AtomicBool>,
) -> Result<usize, TreeError> {
    prefetch_ranges_cancellable_serial_with_lidx(
        physical_root,
        max_next_id,
        ranges,
        store,
        cache,
        jump_table,
        None,
        cancel,
    )
}

/// Milestone 57b: 1-hop `.lidx`-accelerated cancellable serial inclusive range prefetcher.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn prefetch_ranges_cancellable_serial_with_lidx(
    physical_root: PageRef,
    max_next_id: PageId,
    ranges: &[(DbKey, DbKey)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    jump_table: Option<&PrefixJumpTable>,
    lidx: Option<&PublishedLeafDir>,
    cancel: Option<&AtomicBool>,
) -> Result<usize, TreeError> {
    if ranges.is_empty()
        || cache.capacity_frames() == 0
        || cancel.is_some_and(|c| c.load(Ordering::Acquire))
    {
        return Ok(0);
    }
    let ctx = &TreeReadCtx::new(physical_root, max_next_id, store, cache, jump_table, lidx);
    prefetch_ranges_core::<false, true>(ctx, ranges, cancel)
}

#[inline]
fn flush_streaming_leaves<E, F>(
    leaf_batch: &mut Vec<PageRef>,
    max_next_id: PageId,
    store: &dyn PageStore,
    on_entry: &mut F,
) -> Result<(), E>
where
    E: From<TreeError>,
    F: FnMut(DbKey, &[u8]) -> Result<(), E>,
{
    if leaf_batch.is_empty() {
        return Ok(());
    }
    let pids: Vec<PageId> = leaf_batch.iter().map(|r| r.id).collect();
    let batch = store
        .read_pages(&pids)
        .map_err(TreeError::Io)
        .map_err(E::from)?;
    for (lref, outcome) in leaf_batch.drain(..).zip(batch.outcomes) {
        let page = outcome.map_err(TreeError::Io).map_err(E::from)?;
        let view = KvPageView::decode(&page, Some(lref), None, Some(max_next_id))
            .map_err(TreeError::Page)
            .map_err(E::from)?;
        if !view.is_data() {
            return Err(E::from(TreeError::Page(PageError::UnexpectedKind {
                expected: PageKind::Data,
                actual: view.header.kind,
            })));
        }
        for i in 0..view.len() {
            let k = view.key_at(i);
            view.with_value_at(i, |v| on_entry(k, v))?;
        }
    }
    Ok(())
}

/// Shared O(height)-RAM streaming DFS walker backing both `visit_all_entries_streaming` (64-page
/// leaf readahead) and `visit_subtree_streaming` (256-page leaf readahead).
fn visit_stack_streaming<const LEAF_READAHEAD_BATCH: usize, E, F>(
    mut stack: Vec<(Vec<(PageRef, u8)>, usize)>,
    max_next_id: PageId,
    store: &dyn PageStore,
    mut on_entry: F,
) -> Result<(), E>
where
    E: From<TreeError>,
    F: FnMut(DbKey, &[u8]) -> Result<(), E>,
{
    let mut leaf_batch: Vec<PageRef> = Vec::with_capacity(LEAF_READAHEAD_BATCH);

    while let Some((children, cursor)) = stack.last_mut() {
        if *cursor >= children.len() {
            stack.pop();
            continue;
        }
        let (next_ref, exp_lvl) = children[*cursor];
        *cursor += 1;

        if exp_lvl == 0 {
            leaf_batch.push(next_ref);
            if leaf_batch.len() >= LEAF_READAHEAD_BATCH {
                flush_streaming_leaves(&mut leaf_batch, max_next_id, store, &mut on_entry)?;
            }
        } else {
            let page = store
                .read_pages(&[next_ref.id])
                .map_err(TreeError::Io)
                .map_err(E::from)?
                .outcomes
                .pop()
                .unwrap()
                .map_err(TreeError::Io)
                .map_err(E::from)?;
            let view = KvPageView::decode(&page, Some(next_ref), None, Some(max_next_id))
                .map_err(TreeError::Page)
                .map_err(E::from)?;
            if !view.is_branch() {
                return Err(E::from(TreeError::Page(PageError::UnexpectedKind {
                    expected: PageKind::Branch,
                    actual: view.header.kind,
                })));
            }
            if view.header.tree_level != exp_lvl {
                return Err(E::from(TreeError::LevelMismatch {
                    expected: exp_lvl,
                    actual: view.header.tree_level,
                }));
            }
            let sub_lvl = exp_lvl - 1;
            let mut sub_children = Vec::with_capacity(view.len() + 1);
            sub_children.push((view.header.aux_ref, sub_lvl));
            for i in 0..view.len() {
                sub_children.push((view.child_ref_at(i), sub_lvl));
            }
            stack.push((sub_children, 0));
        }
    }

    flush_streaming_leaves(&mut leaf_batch, max_next_id, store, &mut on_entry)?;
    Ok(())
}

/// Constant-RAM (`O(height)`) streaming in-order B+ tree leaf visitor with 64-page batched
/// read-ahead for 500 GB+ mainnet verification, zero-downtime backups, and snap-sync export.
///
/// Uses only ~300 KiB of RAM regardless of DB size and invokes `on_entry(DbKey, &[u8])` directly
/// on borrowed CRC32C-verified 4 KiB page slices with zero per-entry heap allocations.
pub fn visit_all_entries_streaming<E, F>(
    physical_root: PageRef,
    max_next_id: PageId,
    store: &dyn PageStore,
    mut on_entry: F,
) -> Result<(), E>
where
    E: From<TreeError>,
    F: FnMut(DbKey, &[u8]) -> Result<(), E>,
{
    let root_page = store
        .read_pages(&[physical_root.id])
        .map_err(TreeError::Io)
        .map_err(E::from)?
        .outcomes
        .pop()
        .unwrap()
        .map_err(TreeError::Io)
        .map_err(E::from)?;
    let mut stack: Vec<(Vec<(PageRef, u8)>, usize)> = Vec::with_capacity(8);

    if page_kind_fast(&root_page) == Some(PageKind::FanOut) {
        let fview = FanOutPageView::decode(&root_page, Some(physical_root), Some(max_next_id))
            .map_err(TreeError::Page)
            .map_err(E::from)?;
        let children: Vec<(PageRef, u8)> = fview
            .iter_non_null()
            .map(|(_, cref, clvl)| (cref, clvl))
            .collect();
        if !children.is_empty() {
            stack.push((children, 0));
        }
    } else {
        let root_view =
            KvPageView::decode(&root_page, Some(physical_root), None, Some(max_next_id))
                .map_err(TreeError::Page)
                .map_err(E::from)?;
        match root_view.header.kind {
            PageKind::Data | PageKind::DataV5 => {
                for i in 0..root_view.len() {
                    let k = root_view.key_at(i);
                    root_view.with_value_at(i, |v| on_entry(k, v))?;
                }
                return Ok(());
            }
            PageKind::Branch | PageKind::BranchV3 => {
                let child_lvl = root_view.header.tree_level - 1;
                let mut children = Vec::with_capacity(root_view.len() + 1);
                children.push((root_view.header.aux_ref, child_lvl));
                for i in 0..root_view.len() {
                    children.push((root_view.child_ref_at(i), child_lvl));
                }
                stack.push((children, 0));
            }
            other => {
                return Err(E::from(TreeError::Page(PageError::UnexpectedKind {
                    expected: PageKind::Data,
                    actual: other,
                })));
            }
        }
    }

    visit_stack_streaming::<64, E, F>(stack, max_next_id, store, on_entry)
}

/// Bounded-RAM (`O(height)`) ordered inclusive range scan `[lo, hi]` with early-stop callback
/// error propagation and zero cache shard lock re-entrancy.
///
/// When `ACCOUNT_ONLY` is true, prunes mega-contract storage subtrees at branch separators and
/// skips non-`FlatAccount` leaf entries identically to [`scan_accounts_in_range_with_lidx`].
pub fn visit_range_entries_streaming<const ACCOUNT_ONLY: bool, E, F>(
    physical_root: PageRef,
    max_next_id: PageId,
    lo: DbKey,
    hi: DbKey,
    store: &dyn PageStore,
    mut on_entry: F,
) -> Result<(), E>
where
    E: From<TreeError>,
    F: FnMut(DbKey, &[u8]) -> Result<(), E>,
{
    if lo > hi {
        return Ok(());
    }
    let visit_leaf = |view: &KvPageView<'_>, on_entry: &mut F| -> Result<(), E> {
        let start_i = view.lower_bound(&lo);
        let end_i = view.upper_bound_from(start_i, &hi);
        for i in start_i..end_i {
            if ACCOUNT_ONLY && view.entry_tag(i) != KeyTag::FlatAccount {
                continue;
            }
            let k = view.key_at(i);
            view.with_value_at(i, |v| on_entry(k, v))?;
        }
        Ok(())
    };
    let flush_leaves = |leaf_batch: &mut Vec<PageRef>, on_entry: &mut F| -> Result<(), E> {
        if leaf_batch.is_empty() {
            return Ok(());
        }
        let pids: Vec<PageId> = leaf_batch.iter().map(|r| r.id).collect();
        let batch = store
            .read_pages(&pids)
            .map_err(TreeError::Io)
            .map_err(E::from)?;
        for (lref, outcome) in leaf_batch.drain(..).zip(batch.outcomes) {
            let page = outcome.map_err(TreeError::Io).map_err(E::from)?;
            let view = KvPageView::decode(&page, Some(lref), None, Some(max_next_id))
                .map_err(TreeError::Page)
                .map_err(E::from)?;
            if !view.is_data() {
                return Err(E::from(TreeError::Page(PageError::UnexpectedKind {
                    expected: PageKind::Data,
                    actual: view.header.kind,
                })));
            }
            visit_leaf(&view, on_entry)?;
        }
        Ok(())
    };

    let root_page = store
        .read_pages(&[physical_root.id])
        .map_err(TreeError::Io)
        .map_err(E::from)?
        .outcomes
        .pop()
        .unwrap()
        .map_err(TreeError::Io)
        .map_err(E::from)?;

    let mut stack: Vec<(Vec<(PageRef, u8, Option<DbKey>, Option<DbKey>)>, usize)> =
        Vec::with_capacity(8);

    if page_kind_fast(&root_page) == Some(PageKind::FanOut) {
        let fview = FanOutPageView::decode(&root_page, Some(physical_root), Some(max_next_id))
            .map_err(TreeError::Page)
            .map_err(E::from)?;
        let (b_lo, b_hi) = fanout_bucket_bounds(&lo, &hi);
        let mut children = Vec::new();
        for b in b_lo..=b_hi {
            if let Some((cref, clvl)) = fview.child(b) {
                children.push((cref, clvl, None, None));
            }
        }
        if !children.is_empty() {
            stack.push((children, 0));
        }
    } else {
        let root_view =
            KvPageView::decode(&root_page, Some(physical_root), None, Some(max_next_id))
                .map_err(TreeError::Page)
                .map_err(E::from)?;
        match root_view.header.kind {
            PageKind::Data | PageKind::DataV5 => {
                return visit_leaf(&root_view, &mut on_entry);
            }
            PageKind::Branch | PageKind::BranchV3 => {
                let child_lvl = root_view.header.tree_level - 1;
                let mut children = Vec::new();
                emit_kv_range_children::<ACCOUNT_ONLY, _>(
                    &root_view,
                    &lo,
                    &hi,
                    None,
                    None,
                    |r, cl, ch| children.push((r, child_lvl, cl, ch)),
                );
                if !children.is_empty() {
                    stack.push((children, 0));
                }
            }
            other => {
                return Err(E::from(TreeError::Page(PageError::UnexpectedKind {
                    expected: PageKind::Data,
                    actual: other,
                })));
            }
        }
    }

    const LEAF_BATCH: usize = 16;
    let mut leaf_batch: Vec<PageRef> = Vec::with_capacity(LEAF_BATCH);
    while let Some((children, cursor)) = stack.last_mut() {
        if *cursor >= children.len() {
            stack.pop();
            continue;
        }
        let (next_ref, exp_lvl, p_lo, p_hi) = children[*cursor].clone();
        *cursor += 1;

        if exp_lvl == 0 {
            leaf_batch.push(next_ref);
            if leaf_batch.len() >= LEAF_BATCH {
                flush_leaves(&mut leaf_batch, &mut on_entry)?;
            }
        } else {
            flush_leaves(&mut leaf_batch, &mut on_entry)?;
            let page = store
                .read_pages(&[next_ref.id])
                .map_err(TreeError::Io)
                .map_err(E::from)?
                .outcomes
                .pop()
                .unwrap()
                .map_err(TreeError::Io)
                .map_err(E::from)?;
            let view = KvPageView::decode(&page, Some(next_ref), None, Some(max_next_id))
                .map_err(TreeError::Page)
                .map_err(E::from)?;
            if !view.is_branch() {
                return Err(E::from(TreeError::Page(PageError::UnexpectedKind {
                    expected: PageKind::Branch,
                    actual: view.header.kind,
                })));
            }
            if view.header.tree_level != exp_lvl {
                return Err(E::from(TreeError::LevelMismatch {
                    expected: exp_lvl,
                    actual: view.header.tree_level,
                }));
            }
            let sub_lvl = exp_lvl - 1;
            let mut sub_children = Vec::new();
            emit_kv_range_children::<ACCOUNT_ONLY, _>(
                &view,
                &lo,
                &hi,
                p_lo.as_ref(),
                p_hi.as_ref(),
                |r, cl, ch| sub_children.push((r, sub_lvl, cl, ch)),
            );
            if !sub_children.is_empty() {
                stack.push((sub_children, 0));
            }
        }
    }
    flush_leaves(&mut leaf_batch, &mut on_entry)?;
    Ok(())
}

/// Extract top-level disjoint subtrees `(PageRef, expected_level)` of `physical_root` for
/// parallel streaming scans (e.g. 256-subtree parallel `.sflt` `StorageSlotFilter` builds!).
///
/// Returns `(subtrees, is_fanout_root)`:
/// - When `is_fanout_root == true` (Format v3/v4 `FanOutPage`), each returned subtree corresponds
///   to a unique leading account-hash byte `0x00..=0xFF`, so NO contract ever spans two subtrees!
/// - When `is_fanout_root == false` (`Branch`/`BranchV3` or single `Data` root), subtrees are in
///   strict sorted key order, though a mega-contract may span adjacent subtrees.
pub fn collect_root_subtrees(
    physical_root: PageRef,
    max_next_id: PageId,
    store: &dyn PageStore,
) -> Result<(Vec<(PageRef, u8)>, bool), TreeError> {
    let root_page = store
        .read_pages(&[physical_root.id])?
        .outcomes
        .pop()
        .unwrap()?;
    if page_kind_fast(&root_page) == Some(PageKind::FanOut) {
        let fview = FanOutPageView::decode(&root_page, Some(physical_root), Some(max_next_id))?;
        let children: Vec<(PageRef, u8)> = fview
            .iter_non_null()
            .map(|(_, cref, clvl)| (cref, clvl))
            .collect();
        return Ok((children, true));
    }
    let root_view = KvPageView::decode(&root_page, Some(physical_root), None, Some(max_next_id))?;
    match root_view.header.kind {
        PageKind::Data | PageKind::DataV5 => Ok((vec![(physical_root, 0)], false)),
        PageKind::Branch | PageKind::BranchV3 => {
            let child_lvl = root_view.header.tree_level - 1;
            let mut children = Vec::with_capacity(root_view.len() + 1);
            children.push((root_view.header.aux_ref, child_lvl));
            for i in 0..root_view.len() {
                children.push((root_view.child_ref_at(i), child_lvl));
            }
            Ok((children, false))
        }
        other => Err(TreeError::Page(PageError::UnexpectedKind {
            expected: PageKind::Data,
            actual: other,
        })),
    }
}

/// Stream every `(DbKey, &[u8])` inside ONE subtree `(subtree_root, subtree_level)` in strict
/// sorted key order with O(height) RAM and 256-page (`1 MiB`) batched `io_uring` leaf readahead.
///
/// 100% thread-safe when invoked concurrently across disjoint subtrees returned by
/// [`collect_root_subtrees`] (each worker thread gets its own zero-contention `SINGLE_ISSUER`
/// `io_uring` ring on `IoUringDirectStore`!).
pub fn visit_subtree_streaming<E, F>(
    subtree_root: PageRef,
    subtree_level: u8,
    max_next_id: PageId,
    store: &dyn PageStore,
    mut on_entry: F,
) -> Result<(), E>
where
    E: From<TreeError>,
    F: FnMut(DbKey, &[u8]) -> Result<(), E>,
{
    if subtree_level == 0 {
        let mut one = vec![subtree_root];
        return flush_streaming_leaves(&mut one, max_next_id, store, &mut on_entry);
    }
    let mut stack: Vec<(Vec<(PageRef, u8)>, usize)> = Vec::with_capacity(8);
    stack.push((vec![(subtree_root, subtree_level)], 0));
    visit_stack_streaming::<256, E, F>(stack, max_next_id, store, on_entry)
}

#[inline]
fn flush_streaming_leaves_verified<E, Fp, F>(
    leaf_batch: &mut Vec<(PageRef, Option<DbKey>, Option<DbKey>)>,
    max_next_id: PageId,
    store: &dyn PageStore,
    prev_global_key: &mut Option<DbKey>,
    on_page: &mut Fp,
    on_entry: &mut F,
) -> Result<(), E>
where
    E: From<TreeError>,
    Fp: FnMut(PageId) -> Result<(), E>,
    F: FnMut(DbKey, &[u8]) -> Result<(), E>,
{
    if leaf_batch.is_empty() {
        return Ok(());
    }
    let pids: Vec<PageId> = leaf_batch.iter().map(|(r, _, _)| r.id).collect();
    let batch = store
        .read_pages(&pids)
        .map_err(TreeError::Io)
        .map_err(E::from)?;
    if batch.outcomes.len() != pids.len() {
        return Err(E::from(TreeError::Io(IoError::Injected(format!(
            "short read batch: requested {} leaf pages, got {}",
            pids.len(),
            batch.outcomes.len()
        )))));
    }
    for ((lref, lo_bound, hi_bound), outcome) in leaf_batch.drain(..).zip(batch.outcomes) {
        on_page(lref.id)?;
        let page = outcome.map_err(TreeError::Io).map_err(E::from)?;
        let view = KvPageView::decode(&page, Some(lref), None, Some(max_next_id))
            .map_err(TreeError::Page)
            .map_err(E::from)?;
        if !view.is_data() {
            return Err(E::from(TreeError::Page(PageError::UnexpectedKind {
                expected: PageKind::Data,
                actual: view.header.kind,
            })));
        }
        view.verify_local_singleton_hashes()
            .map_err(TreeError::Page)
            .map_err(E::from)?;
        for i in 0..view.len() {
            let k = view.key_at(i);
            if let Some(lo) = lo_bound
                && k < lo
            {
                return Err(E::from(TreeError::Page(PageError::KeysOutOfOrder(i))));
            }
            if let Some(hi) = hi_bound
                && k >= hi
            {
                return Err(E::from(TreeError::Page(PageError::KeysOutOfOrder(i))));
            }
            if let Some(prev) = *prev_global_key
                && k <= prev
            {
                return Err(E::from(TreeError::Page(PageError::KeysOutOfOrder(i))));
            }
            *prev_global_key = Some(k);
            view.with_value_at(i, |v| on_entry(k, v))?;
        }
    }
    Ok(())
}

/// Verified streaming in-order B+ tree subtree visitor used by incremental sharded bulk-load
/// verification (`V6ShardedBulkSession`).
///
/// In addition to everything checked by [`visit_subtree_streaming`], this visitor:
/// 1. Invokes `on_page(page_id)` for every visited branch and leaf page (enabling exact
///    exclusive-ownership and reachability verification against a shard's allocation extents).
/// 2. Propagates exact branch separator bounds `[lo, hi)` down every child edge, validating
///    that all branch separators and leaf keys strictly obey B+ tree routing invariants.
/// 3. Enforces strict global ascending key order across page boundaries.
pub fn visit_subtree_streaming_verified<E, Fp, F>(
    subtree_root: PageRef,
    subtree_level: u8,
    max_next_id: PageId,
    store: &dyn PageStore,
    mut on_page: Fp,
    mut on_entry: F,
) -> Result<(), E>
where
    E: From<TreeError>,
    Fp: FnMut(PageId) -> Result<(), E>,
    F: FnMut(DbKey, &[u8]) -> Result<(), E>,
{
    let mut prev_global_key: Option<DbKey> = None;
    let mut leaf_batch: Vec<(PageRef, Option<DbKey>, Option<DbKey>)> = Vec::with_capacity(256);

    if subtree_level == 0 {
        leaf_batch.push((subtree_root, None, None));
        return flush_streaming_leaves_verified(
            &mut leaf_batch,
            max_next_id,
            store,
            &mut prev_global_key,
            &mut on_page,
            &mut on_entry,
        );
    }

    type VerifiedChild = (PageRef, u8, Option<DbKey>, Option<DbKey>);
    let mut stack: Vec<(Vec<VerifiedChild>, usize)> = Vec::with_capacity(8);
    stack.push((vec![(subtree_root, subtree_level, None, None)], 0));

    while let Some((children, cursor)) = stack.last_mut() {
        if *cursor >= children.len() {
            stack.pop();
            continue;
        }
        let (next_ref, exp_lvl, lo_bound, hi_bound) = children[*cursor];
        *cursor += 1;

        if exp_lvl == 0 {
            leaf_batch.push((next_ref, lo_bound, hi_bound));
            if leaf_batch.len() >= 256 {
                flush_streaming_leaves_verified(
                    &mut leaf_batch,
                    max_next_id,
                    store,
                    &mut prev_global_key,
                    &mut on_page,
                    &mut on_entry,
                )?;
            }
        } else {
            on_page(next_ref.id)?;
            let mut outcomes = store
                .read_pages(&[next_ref.id])
                .map_err(TreeError::Io)
                .map_err(E::from)?
                .outcomes;
            if outcomes.len() != 1 {
                return Err(E::from(TreeError::Io(IoError::Injected(format!(
                    "short read batch: requested 1 branch page, got {}",
                    outcomes.len()
                )))));
            }
            let page = outcomes
                .pop()
                .unwrap()
                .map_err(TreeError::Io)
                .map_err(E::from)?;
            let view = KvPageView::decode(&page, Some(next_ref), None, Some(max_next_id))
                .map_err(TreeError::Page)
                .map_err(E::from)?;
            if !view.is_branch() {
                return Err(E::from(TreeError::Page(PageError::UnexpectedKind {
                    expected: PageKind::Branch,
                    actual: view.header.kind,
                })));
            }
            if view.header.tree_level != exp_lvl {
                return Err(E::from(TreeError::LevelMismatch {
                    expected: exp_lvl,
                    actual: view.header.tree_level,
                }));
            }
            let n = view.len();
            let sub_lvl = exp_lvl - 1;
            let mut seps = Vec::with_capacity(n);
            for i in 0..n {
                let sep = view.key_at(i);
                if let Some(lo) = lo_bound
                    && sep < lo
                {
                    return Err(E::from(TreeError::Page(PageError::KeysOutOfOrder(i))));
                }
                if let Some(hi) = hi_bound
                    && sep >= hi
                {
                    return Err(E::from(TreeError::Page(PageError::KeysOutOfOrder(i))));
                }
                seps.push(sep);
            }
            let mut sub_children = Vec::with_capacity(n + 1);
            sub_children.push((
                view.header.aux_ref,
                sub_lvl,
                lo_bound,
                seps.first().copied().or(hi_bound),
            ));
            for i in 0..n {
                let child_hi = seps.get(i + 1).copied().or(hi_bound);
                sub_children.push((view.child_ref_at(i), sub_lvl, Some(seps[i]), child_hi));
            }
            stack.push((sub_children, 0));
        }
    }

    flush_streaming_leaves_verified(
        &mut leaf_batch,
        max_next_id,
        store,
        &mut prev_global_key,
        &mut on_page,
        &mut on_entry,
    )
}

/// Dump every `(DbKey, Vec<u8>)` in the tree in sorted order (for differential & crash tests).
pub fn dump_all_entries(
    physical_root: PageRef,
    max_next_id: PageId,
    store: &dyn PageStore,
) -> Result<Vec<(DbKey, Vec<u8>)>, TreeError> {
    let mut out = Vec::new();
    dump_recursive(physical_root, max_next_id, store, &mut out)?;
    Ok(out)
}

fn dump_recursive(
    page_ref: PageRef,
    max_next_id: PageId,
    store: &dyn PageStore,
    out: &mut Vec<(DbKey, Vec<u8>)>,
) -> Result<(), TreeError> {
    let batch = store.read_pages(&[page_ref.id])?;
    let page = batch.outcomes.into_iter().next().unwrap()?;
    if page_kind_fast(&page) == Some(PageKind::FanOut) {
        let fview = FanOutPageView::decode(&page, Some(page_ref), Some(max_next_id))?;
        for (_, cref, _) in fview.iter_non_null() {
            dump_recursive(cref, max_next_id, store, out)?;
        }
        return Ok(());
    }
    let view = KvPageView::decode(&page, Some(page_ref), None, Some(max_next_id))?;
    match view.header.kind {
        PageKind::Data | PageKind::DataV5 => {
            for i in 0..view.len() {
                let k = view.key_at(i);
                view.with_value_at(i, |v| out.push((k, v.to_vec())));
            }
        }
        PageKind::Branch | PageKind::BranchV3 => {
            dump_recursive(view.header.aux_ref, max_next_id, store, out)?;
            for i in 0..view.len() {
                dump_recursive(view.child_ref_at(i), max_next_id, store, out)?;
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod jump_table_tests {
    use super::*;
    use crate::io::fault::FaultInjectingMemoryStore;
    use crate::key::{AccountHash, H256, keccak256};
    use crate::page::{encode_branch_page_for_format, encode_data_page};

    /// Build a synthetic 4-level (`H = 4`: `L3` -> `L2` -> `L1` -> `L0`) tree with `num_l2`
    /// distinct `L2` branch pages (`> 64`, e.g., `80`) so we can test `PrefixJumpTable` cold-L2
    /// expansion on large (`>= 65_536` frames) vs small (`< 65_536` frames) caches in <5 ms!
    fn build_synthetic_h4_tree(
        num_l2: usize,
    ) -> (FaultInjectingMemoryStore, PageRef, PageId, Vec<DbKey>) {
        let store = FaultInjectingMemoryStore::new();
        let mut next_id: PageId = 2;
        let birth_gen = 1u64;
        let mut writes: Vec<(PageId, AlignedPage)> = Vec::new();
        let mut sample_keys: Vec<DbKey> = Vec::new();
        let mut l2_entries: Vec<(DbKey, PageRef)> = Vec::with_capacity(num_l2);

        for i in 0..num_l2 {
            // Partition the 16-bit prefix space uniformly across `num_l2` L2 subtrees.
            let b_lo = (i * 65_536) / num_l2;
            let b_mid = b_lo + (65_536 / (2 * num_l2)).max(1);
            let mk_key = |bucket: usize, salt: u8| -> DbKey {
                let mut h = keccak256(&[&(bucket as u32).to_be_bytes()[..], &[salt]].concat()).0;
                h[0] = (bucket >> 8) as u8;
                h[1] = (bucket & 0xff) as u8;
                DbKey::flat_account(AccountHash(H256(h)))
            };
            let k0 = mk_key(b_lo, 1);
            let k1 = mk_key(b_mid, 2);
            sample_keys.push(k0);
            sample_keys.push(k1);

            let d0_id = next_id;
            next_id += 1;
            let d0_ref = PageRef {
                id: d0_id,
                birth_generation: birth_gen,
            };
            writes.push((
                d0_id,
                encode_data_page(d0_ref, &[(k0, &[0xaa; 16])]).unwrap(),
            ));

            let d1_id = next_id;
            next_id += 1;
            let d1_ref = PageRef {
                id: d1_id,
                birth_generation: birth_gen,
            };
            writes.push((
                d1_id,
                encode_data_page(d1_ref, &[(k1, &[0xbb; 16])]).unwrap(),
            ));

            let l1_id = next_id;
            next_id += 1;
            let l1_ref = PageRef {
                id: l1_id,
                birth_generation: birth_gen,
            };
            writes.push((
                l1_id,
                encode_branch_page_for_format(true, 1, l1_ref, d0_ref, &[(k1, d1_ref)]).unwrap(),
            ));

            let l2_id = next_id;
            next_id += 1;
            let l2_ref = PageRef {
                id: l2_id,
                birth_generation: birth_gen,
            };
            writes.push((
                l2_id,
                encode_branch_page_for_format(true, 2, l2_ref, l1_ref, &[(k1, l1_ref)]).unwrap(),
            ));

            l2_entries.push((k0, l2_ref));
        }

        let l3_id = next_id;
        next_id += 1;
        let l3_ref = PageRef {
            id: l3_id,
            birth_generation: birth_gen,
        };
        let aux_l2 = l2_entries[0].1;
        writes.push((
            l3_id,
            encode_branch_page_for_format(true, 3, l3_ref, aux_l2, &l2_entries[1..]).unwrap(),
        ));

        store.ensure_len(next_id).unwrap();
        let w_refs: Vec<crate::io::WritePage<'_>> = writes
            .iter()
            .map(|(id, data)| crate::io::WritePage { id: *id, data })
            .collect();
        store.write_pages(&w_refs).unwrap();
        (store, l3_ref, next_id, sample_keys)
    }

    #[test]
    fn prefix_jump_table_swizzles_cold_l2_on_large_cache_and_caps_small_cache() {
        let (store, root, next_id, sample_keys) = build_synthetic_h4_tree(80);

        // 1. Small cache (< 65_536 frames): 80 cold L2 branches exceed cold_budget = 64 ->
        //    MUST NOT batch-fetch all 80 L2 pages, leaving min_target_level == 2 (unexpanded L2).
        let small_cache = S3FifoPageCache::new(4 * 1024 * 1024); // 4 MiB (< 65_536 frames)
        assert!(small_cache.capacity_frames() > 0 && small_cache.capacity_frames() < 65_536);
        store.reset_stats();
        let jt_small = build_prefix_jump_table(root, next_id, &store, &small_cache).unwrap();
        assert_eq!(
            store.stats().read_pages_completed,
            1,
            "small cache must stop before fetching 80 cold L2 pages (only root L3 read)"
        );
        assert_eq!(jt_small.min_target_level(), 2);

        // 2. Large cache (>= 65_536 frames): MUST expand & batch-fetch all 80 cold L2
        //    pages in chunks, pinning L2 in cache and resolving jump targets below L2!
        let large_cache = S3FifoPageCache::new(300 * 1024 * 1024);
        assert!(large_cache.capacity_frames() >= 65_536);
        store.reset_stats();
        let jt_large = build_prefix_jump_table(root, next_id, &store, &large_cache).unwrap();
        assert!(
            store.stats().read_pages_completed >= 81,
            "large cache must fetch root L3 + all 80 cold L2 pages, got {}",
            store.stats().read_pages_completed
        );
        assert!(
            jt_large.min_target_level() <= 1,
            "large cache jump table must descend past L2 (got min_target_level={})",
            jt_large.min_target_level()
        );
        assert!(
            large_cache.upper_pin_snapshot_len() >= 81,
            "L3 + all 80 L2 branches must be pinned in UpperTreePinSnapshot, got {}",
            large_cache.upper_pin_snapshot_len()
        );
        assert!(
            jt_large.swizzled_count() > 0,
            "expected at least one pointer-swizzled upper target in large jump table"
        );
        // Verify exact point lookup equivalence through `jt_large`.
        for k in &sample_keys {
            let got = point_get_with_jump(
                root,
                next_id,
                k,
                &store,
                &large_cache,
                Some(&jt_large),
                |v| v.map(|b| b.to_vec()),
            )
            .unwrap();
            let exp = point_get_with(root, next_id, k, &store, &small_cache, |v| {
                v.map(|b| b.to_vec())
            })
            .unwrap();
            assert_eq!(got, exp, "jump table lookup mismatch for {k:?}");
        }
        // Verify exact range scan equivalence (`lookup_range` + `scan_range_with_jump`) across
        // swizzled boundaries!
        for pair in sample_keys.chunks(4) {
            let lo = pair[0];
            let hi = *pair.last().unwrap();
            let mut got_range = Vec::new();
            scan_range_with_jump(
                root,
                next_id,
                lo,
                hi,
                &store,
                &large_cache,
                Some(&jt_large),
                |k, v| got_range.push((k, v.to_vec())),
            )
            .unwrap();
            let mut exp_range = Vec::new();
            scan_range_with_jump(root, next_id, lo, hi, &store, &small_cache, None, |k, v| {
                exp_range.push((k, v.to_vec()))
            })
            .unwrap();
            assert_eq!(
                got_range, exp_range,
                "range scan mismatch for [{lo:?}, {hi:?}]"
            );
        }
    }

    #[test]
    fn m57b_lidx_walkers_anchors_ranges_and_retired_fallback() {
        use crate::bulk::BulkConfig;
        use crate::codec::AccountState;
        use crate::db::{BulkFlatAccount, Config, Database, FlatBlockUpdate};
        use crate::io::fault::FaultInjectingMemoryStore;
        use crate::key::{
            AccountHash, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256, NibblePath, SlotHash, U256,
            keccak256,
        };
        use crate::leaf_dir::{LeafDirIdentity, LeafDirectory, PublishedLeafDir};

        let mk_h = |tag: u8, id: u64| -> H256 {
            let mut b = [0u8; 9];
            b[0] = tag;
            b[1..9].copy_from_slice(&id.to_be_bytes());
            keccak256(&b)
        };
        let mk_acct = |id: u64| AccountHash(mk_h(1, id));
        let mk_slot = |id: u64| SlotHash(mk_h(2, id));
        let mk_st = |n: u64| AccountState {
            nonce: n,
            balance: U256::from_u64(n * 10),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };

        // Build a Format v6 DB with 400 accounts, 24 accounts sharing a 4-nibble prefix (triggering
        // co-located StateMerkleAnchor creation!), small single-leaf contracts, and a 3,000-slot
        // mega-contract (triggering co-located StorageMerkleAnchor creation!).
        let mega = mk_acct(999_001);
        let mut records: Vec<BulkFlatAccount> = Vec::new();
        let mut small_contracts = Vec::new();
        for i in 0..400u64 {
            let a = mk_acct(i);
            let mut slots = Vec::new();
            if i % 5 == 0 {
                small_contracts.push(a);
                for s in 0..4u64 {
                    slots.push((mk_slot(i * 100 + s), U256::from_u64(i * 100 + s + 1)));
                }
            }
            records.push((a, mk_st(i + 1), slots));
        }
        // Dense 4-nibble prefix cluster (`0x55, 0x55, ...`) -> guarantees Format v6 co-located
        // `StateMerkleAnchor` keys inside `physical_root`!
        let mut dense_state_accts = Vec::new();
        for i in 0..40u64 {
            let mut raw = mk_h(7, i).0;
            raw[0] = 0x55;
            raw[1] = 0x55;
            let a = AccountHash(H256(raw));
            dense_state_accts.push(a);
            records.push((a, mk_st(1_000 + i), Vec::new()));
        }
        let mut mega_slots = Vec::with_capacity(3_000);
        for s in 0..3_000u64 {
            mega_slots.push((mk_slot(50_000 + s), U256::from_u64(s + 1)));
        }
        records.push((mega, mk_st(99), mega_slots));

        let store = Arc::new(FaultInjectingMemoryStore::new());
        let cfg = Config {
            cache_bytes: 0,
            row_cache_bytes: 0,
            owner_gen_cache_bytes: 0,
            hot_subtree_cache_bytes: 0,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        };
        let (db, _, _) = Database::bulk_load_v6(
            Arc::clone(&store) as Arc<dyn PageStore>,
            cfg,
            1,
            mk_h(9, 1),
            BulkConfig {
                target_leaf_fill: 0.30,
                target_branch_fill: 0.30,
                ..Default::default()
            },
            records,
        )
        .unwrap();

        let dur = db.durable_head();
        let (root_page, _) = crate::leaf_dir::read_winning_root_readonly(store.as_ref()).unwrap();
        let identity = LeafDirIdentity::from_root_page(&root_page);
        let root = identity.physical_root;
        let next_id = identity.next_id;
        assert_eq!(dur.generation, identity.snapshot_gen);

        let dir = Arc::new(
            LeafDirectory::build_from_physical_root(identity, store.as_ref(), None).unwrap(),
        );
        let pld = PublishedLeafDir::new(Arc::clone(&dir));

        // Collect all keys in `physical_root` via streaming scan (including v6 co-located anchors!).
        let mut all_phys_keys: Vec<DbKey> = Vec::new();
        visit_all_entries_streaming::<TreeError, _>(root, next_id, store.as_ref(), |k, _| {
            all_phys_keys.push(k);
            Ok(())
        })
        .unwrap();

        let state_anchors: Vec<DbKey> = all_phys_keys
            .iter()
            .copied()
            .filter(|k| k.tag == KeyTag::StateMerkleAnchor)
            .collect();
        let stor_anchors: Vec<DbKey> = all_phys_keys
            .iter()
            .copied()
            .filter(|k| k.tag == KeyTag::StorageMerkleAnchor)
            .collect();
        assert!(
            !state_anchors.is_empty(),
            "Format v6 physical_root must contain co-located StateMerkleAnchor keys"
        );
        assert!(
            !stor_anchors.is_empty(),
            "Format v6 physical_root must contain co-located StorageMerkleAnchor keys"
        );

        // Build present-only probe list (to verify strictly fewer page reads with zero L1/L2 hops)
        // plus a mixed list with absent + boundary keys (to verify 100% exact equivalence!).
        let mut present_keys: Vec<DbKey> = state_anchors.iter().take(32).copied().collect();
        present_keys.extend(stor_anchors.iter().take(32).copied());
        for i in 0..40u64 {
            present_keys.push(DbKey::flat_account(mk_acct(i)));
            present_keys.push(DbKey::flat_storage(mega, mk_slot(50_000 + i * 50)));
        }
        for &a in dense_state_accts.iter().take(8) {
            present_keys.push(DbKey::flat_account(a));
        }
        let mut probe_keys = present_keys.clone();
        for i in 0..40u64 {
            probe_keys.push(DbKey::flat_account(mk_acct(900_000 + i)));
            probe_keys.push(DbKey::flat_storage(mega, mk_slot(800_000 + i)));
        }
        probe_keys.push(DbKey::flat_account(AccountHash(H256([0x00; 32]))));
        probe_keys.push(DbKey::flat_account(AccountHash(H256([0xff; 32]))));

        // 1a. `collect_keys_leaves_frontier_with_lidx` on present keys: 0 L1/L2 reads!
        let cache_p_base = S3FifoPageCache::new(4 * 1024 * 1024);
        let cache_p_lidx = S3FifoPageCache::new(4 * 1024 * 1024);
        store.reset_stats();
        let exp_p_leaves = collect_keys_leaves_frontier(
            root,
            next_id,
            &present_keys,
            store.as_ref(),
            &cache_p_base,
            None,
        )
        .unwrap();
        let _ = admit_missing_leaves(
            next_id,
            exp_p_leaves.iter().copied().flatten().collect(),
            store.as_ref(),
            &cache_p_base,
        )
        .unwrap();
        let base_reads = store.stats().read_pages_completed;

        store.reset_stats();
        let got_p_leaves = collect_keys_leaves_frontier_with_lidx(
            root,
            next_id,
            &present_keys,
            store.as_ref(),
            &cache_p_lidx,
            None,
            Some(&pld),
        )
        .unwrap();
        let _ = admit_missing_leaves(
            next_id,
            got_p_leaves.iter().copied().flatten().collect(),
            store.as_ref(),
            &cache_p_lidx,
        )
        .unwrap();
        let lidx_reads = store.stats().read_pages_completed;
        assert_eq!(got_p_leaves, exp_p_leaves);
        assert!(
            lidx_reads < base_reads,
            "collect_keys_leaves_frontier_with_lidx must cut total reads ({lidx_reads} < {base_reads})"
        );

        // 1b. Exact equivalence across FULL mixed list (present + absent + boundary keys)
        let cache_base = S3FifoPageCache::new(4 * 1024 * 1024);
        let cache_lidx = S3FifoPageCache::new(4 * 1024 * 1024);
        let exp_leaves = collect_keys_leaves_frontier(
            root,
            next_id,
            &probe_keys,
            store.as_ref(),
            &cache_base,
            None,
        )
        .unwrap();
        let got_leaves = collect_keys_leaves_frontier_with_lidx(
            root,
            next_id,
            &probe_keys,
            store.as_ref(),
            &cache_lidx,
            None,
            Some(&pld),
        )
        .unwrap();
        assert_eq!(got_leaves, exp_leaves);

        // 2. `visit_leaf_for_key_with_jump_pinned_and_lidx` on co-located anchors & flat keys
        let cache_v = S3FifoPageCache::new(4 * 1024 * 1024);
        for k in &probe_keys {
            let exp_val: Option<Vec<u8>> = visit_leaf_for_key_with_jump_pinned(
                root,
                next_id,
                k,
                store.as_ref(),
                &cache_base,
                None,
                false,
                |vopt| vopt.and_then(|v| v.get_with(k, |b| b.map(|s| s.to_vec()))),
            )
            .unwrap();
            let got_val: Option<Vec<u8>> = visit_leaf_for_key_with_jump_pinned_and_lidx(
                root,
                next_id,
                k,
                store.as_ref(),
                &cache_v,
                None,
                Some(&pld),
                false,
                |vopt| vopt.and_then(|v| v.get_with(k, |b| b.map(|s| s.to_vec()))),
            )
            .unwrap();
            assert_eq!(got_val, exp_val, "visit_leaf mismatch for {k:?}");
        }

        // 3. `prefetch_keys_with_jump_and_lidx` warms every target leaf with strictly fewer reads!
        let cache_pf_base = S3FifoPageCache::new(8 * 1024 * 1024);
        let cache_pf_lidx = S3FifoPageCache::new(8 * 1024 * 1024);
        store.reset_stats();
        let _ = prefetch_keys_with_jump(
            root,
            next_id,
            &present_keys,
            store.as_ref(),
            &cache_pf_base,
            None,
        );
        let pf_base_reads = store.stats().read_pages_completed;

        store.reset_stats();
        let _ = prefetch_keys_with_jump_and_lidx(
            root,
            next_id,
            &present_keys,
            store.as_ref(),
            &cache_pf_lidx,
            None,
            Some(&pld),
        );
        let pf_lidx_reads = store.stats().read_pages_completed;
        assert!(
            pf_lidx_reads < pf_base_reads,
            "prefetch_keys_with_jump_and_lidx must cut reads ({pf_lidx_reads} < {pf_base_reads})"
        );
        // Every non-None leaf must now be resident in `cache_pf_lidx`!
        let iid = store.instance_id();
        for lref in exp_p_leaves.iter().copied().flatten() {
            assert!(
                cache_pf_lidx.contains(CacheKey {
                    instance_id: iid,
                    page_id: lref.id,
                    birth_generation: lref.birth_generation,
                }),
                "prefetched leaf {lref:?} missing from cache"
            );
        }

        // 4. Range walkers: single-leaf interior, boundary-straddling, multi-leaf, and account_only!
        let mut stor_ranges: Vec<(DbKey, DbKey)> = Vec::new();
        for &sc in &small_contracts[..20] {
            stor_ranges.push((
                DbKey::flat_storage(sc, SlotHash(H256([0x00; 32]))),
                DbKey::flat_storage(sc, SlotHash(H256([0xff; 32]))),
            ));
        }
        // Single-leaf sub-prefix inside mega-contract + full multi-leaf mega-contract range
        for nib in 0u8..16 {
            let mut lo_s = [0u8; 32];
            let mut hi_s = [0xffu8; 32];
            lo_s[0] = nib << 4;
            hi_s[0] = (nib << 4) | 0x0f;
            stor_ranges.push((
                DbKey::flat_storage(mega, SlotHash(H256(lo_s))),
                DbKey::flat_storage(mega, SlotHash(H256(hi_s))),
            ));
        }
        stor_ranges.push((
            DbKey::flat_storage(mega, SlotHash(H256([0x00; 32]))),
            DbKey::flat_storage(mega, SlotHash(H256([0xff; 32]))),
        ));
        // Exact boundary-touching range using actual first/last keys
        stor_ranges.push((all_phys_keys[0], all_phys_keys[all_phys_keys.len().min(5)]));

        let mut state_ranges: Vec<(DbKey, DbKey)> = Vec::new();
        for b in [0x00u8, 0x10, 0x42, 0x80, 0xf0] {
            let mut lo_a = [0u8; 32];
            let mut hi_a = [0xffu8; 32];
            lo_a[0] = b;
            hi_a[0] = b;
            state_ranges.push((
                DbKey::flat_account(AccountHash(H256(lo_a))),
                DbKey::flat_account(AccountHash(H256(hi_a))),
            ));
        }
        // Narrow 2-byte single-leaf account prefix ranges
        for i in 0..16u64 {
            let a = mk_acct(i);
            let b0 = a.as_bytes()[0];
            let b1 = a.as_bytes()[1];
            let mut lo_a = [0u8; 32];
            let mut hi_a = [0xffu8; 32];
            lo_a[0] = b0;
            lo_a[1] = b1;
            hi_a[0] = b0;
            hi_a[1] = b1;
            state_ranges.push((
                DbKey::flat_account(AccountHash(H256(lo_a))),
                DbKey::flat_account(AccountHash(H256(hi_a))),
            ));
        }

        // Verify `scan_range_with_jump_and_lidx` and `scan_range_leaf_views_with_jump_and_lidx`
        let cache_scan = S3FifoPageCache::new(4 * 1024 * 1024);
        for &(lo, hi) in &stor_ranges {
            let mut exp = Vec::new();
            scan_range_with_jump(
                root,
                next_id,
                lo,
                hi,
                store.as_ref(),
                &cache_base,
                None,
                |k, v| {
                    exp.push((k, v.to_vec()));
                },
            )
            .unwrap();
            let mut got = Vec::new();
            scan_range_with_jump_and_lidx(
                root,
                next_id,
                lo,
                hi,
                store.as_ref(),
                &cache_scan,
                None,
                Some(&pld),
                |k, v| got.push((k, v.to_vec())),
            )
            .unwrap();
            assert_eq!(got, exp, "scan_range_with_jump_and_lidx mismatch");
        }
        // Verify `scan_accounts_in_range_with_lidx`
        for &(lo, hi) in &state_ranges {
            let mut exp = Vec::new();
            scan_accounts_in_range(
                root,
                next_id,
                lo,
                hi,
                store.as_ref(),
                &cache_base,
                None,
                |k, v| {
                    exp.push((k, v.to_vec()));
                },
            )
            .unwrap();
            let mut got = Vec::new();
            scan_accounts_in_range_with_lidx(
                root,
                next_id,
                lo,
                hi,
                store.as_ref(),
                &cache_scan,
                None,
                Some(&pld),
                |k, v| got.push((k, v.to_vec())),
            )
            .unwrap();
            assert_eq!(got, exp, "scan_accounts_in_range_with_lidx mismatch");
        }

        // Verify `collect_range_leaves_frontier_with_lidx` & `collect_mixed_range_leaves_frontier_with_lidx`
        let cache_rng = S3FifoPageCache::new(8 * 1024 * 1024);
        let mut exp_mixed = collect_range_leaves_frontier(
            root,
            next_id,
            &stor_ranges,
            store.as_ref(),
            &cache_base,
            None,
            false,
        )
        .unwrap();
        exp_mixed.extend(
            collect_range_leaves_frontier(
                root,
                next_id,
                &state_ranges,
                store.as_ref(),
                &cache_base,
                None,
                true,
            )
            .unwrap(),
        );
        exp_mixed.sort_unstable_by_key(|r| (r.id, r.birth_generation));
        exp_mixed.dedup();

        let mut got_mixed = collect_mixed_range_leaves_frontier_with_lidx(
            root,
            next_id,
            &stor_ranges,
            &state_ranges,
            store.as_ref(),
            &cache_rng,
            None,
            Some(&pld),
        )
        .unwrap();
        got_mixed.sort_unstable_by_key(|r| (r.id, r.birth_generation));
        got_mixed.dedup();
        assert_eq!(got_mixed, exp_mixed);

        // Verify `prefetch_*_with_lidx` reports accurate non-zero admission counts (P2 #4) and
        // `account_only = true` prunes storage-only intervals directly (P2 #5).
        let cache_cnt = S3FifoPageCache::new(8 * 1024 * 1024);
        let admitted_ranges = prefetch_ranges_with_lidx(
            root,
            next_id,
            &stor_ranges,
            store.as_ref(),
            &cache_cnt,
            None,
            Some(&pld),
        )
        .unwrap();
        assert!(
            admitted_ranges > 0,
            "prefetch_ranges_with_lidx must count lidx-admitted leaves"
        );
        let cache_cnt_keys = S3FifoPageCache::new(8 * 1024 * 1024);
        let mut sorted_present = present_keys.clone();
        sorted_present.sort_unstable();
        sorted_present.dedup();
        let admitted_keys = prefetch_keys_cancellable_serial_with_lidx(
            root,
            next_id,
            &sorted_present,
            store.as_ref(),
            &cache_cnt_keys,
            None,
            Some(&pld),
            None,
        )
        .unwrap();
        assert!(
            admitted_keys > 0,
            "prefetch_keys_cancellable_serial_with_lidx must count lidx-admitted leaves"
        );
        let storage_only_acct_leaves = collect_range_leaves_frontier_with_lidx(
            root,
            next_id,
            &[(
                DbKey::flat_storage(mega, SlotHash(H256([0x10; 32]))),
                DbKey::flat_storage(mega, SlotHash(H256([0x1f; 32]))),
            )],
            store.as_ref(),
            &cache_rng,
            None,
            Some(&pld),
            true,
        )
        .unwrap();
        assert!(
            storage_only_acct_leaves.is_empty(),
            "account_only=true must prune storage-only single-contract ranges"
        );

        // Verify `scan_range_leaf_views_bounded_with_jump_and_lidx` (single-leaf hit + max_leaves cap).
        let cache_bnd = S3FifoPageCache::new(4 * 1024 * 1024);
        for &(lo, hi) in &stor_ranges {
            let mut exp_b = Vec::new();
            let exp_ok = scan_range_leaf_views_bounded_with_jump(
                root,
                next_id,
                lo,
                hi,
                store.as_ref(),
                &cache_base,
                None,
                4,
                None,
                |view| {
                    visit_leaf_view_range::<false, _>(view, &lo, &hi, &mut |k, v: &[u8]| {
                        exp_b.push((k, v.to_vec()));
                    });
                },
            )
            .unwrap();
            let mut got_b = Vec::new();
            let got_ok = scan_range_leaf_views_bounded_with_jump_and_lidx(
                root,
                next_id,
                lo,
                hi,
                store.as_ref(),
                &cache_bnd,
                None,
                Some(&pld),
                4,
                None,
                |view| {
                    visit_leaf_view_range::<false, _>(view, &lo, &hi, &mut |k, v: &[u8]| {
                        got_b.push((k, v.to_vec()));
                    });
                },
            )
            .unwrap();
            assert_eq!(got_ok, exp_ok);
            if exp_ok {
                assert_eq!(got_b, exp_b);
            }
        }

        // 5. Post-checkpoint retired-leaf soundness across ranges & keys with rebound `PublishedLeafDir`!
        let old_leaves_all = collect_range_leaves_frontier(
            root,
            next_id,
            &[(all_phys_keys[0], *all_phys_keys.last().unwrap())],
            store.as_ref(),
            &cache_base,
            None,
            false,
        )
        .unwrap();
        let mut parent = db.durable_head().block;
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: 2,
                block_hash: mk_h(9, 2),
                accounts: vec![(small_contracts[0], Some(mk_st(555)))],
                storage: vec![(
                    small_contracts[0],
                    vec![(mk_slot(999_999), Some(U256::from_u64(42)))],
                )],
                wiped_storages: vec![],
            })
            .unwrap();
        parent = rec.visible.block;
        db.checkpoint_through(parent.hash).unwrap();

        let (root_after, _) = crate::leaf_dir::read_winning_root_readonly(store.as_ref()).unwrap();
        let cache_after_base = S3FifoPageCache::new(4 * 1024 * 1024);
        let new_leaves_all = collect_range_leaves_frontier(
            root_after.physical_root,
            root_after.next_id,
            &[(all_phys_keys[0], *all_phys_keys.last().unwrap())],
            store.as_ref(),
            &cache_after_base,
            None,
            false,
        )
        .unwrap();
        let new_live_ids: std::collections::HashSet<PageId> =
            new_leaves_all.iter().map(|r| r.id).collect();
        let retired_pids: Vec<PageId> = old_leaves_all
            .iter()
            .map(|r| r.id)
            .filter(|id| !new_live_ids.contains(id))
            .collect();
        assert!(
            !retired_pids.is_empty(),
            "checkpoint mutation must retire at least one leaf"
        );
        let rebound_pld = pld
            .advance_for_checkpoint(
                root_after.generation,
                root_after.physical_root,
                &retired_pids,
                &[],
            )
            .expect("rebound PublishedLeafDir must stay attached");

        let mut post_keys = probe_keys.clone();
        post_keys.push(DbKey::flat_account(small_contracts[0]));
        post_keys.push(DbKey::flat_storage(small_contracts[0], mk_slot(999_999)));

        let cache_after_lidx = S3FifoPageCache::new(4 * 1024 * 1024);
        let exp_post_leaves = collect_keys_leaves_frontier(
            root_after.physical_root,
            root_after.next_id,
            &post_keys,
            store.as_ref(),
            &cache_after_base,
            None,
        )
        .unwrap();
        let got_post_leaves = collect_keys_leaves_frontier_with_lidx(
            root_after.physical_root,
            root_after.next_id,
            &post_keys,
            store.as_ref(),
            &cache_after_lidx,
            None,
            Some(&rebound_pld),
        )
        .unwrap();
        assert_eq!(got_post_leaves, exp_post_leaves);

        for k in &post_keys {
            let exp_v: Option<Vec<u8>> = visit_leaf_for_key_with_jump_pinned(
                root_after.physical_root,
                root_after.next_id,
                k,
                store.as_ref(),
                &cache_after_base,
                None,
                false,
                |vopt| vopt.and_then(|v| v.get_with(k, |b| b.map(|s| s.to_vec()))),
            )
            .unwrap();
            let got_v: Option<Vec<u8>> = visit_leaf_for_key_with_jump_pinned_and_lidx(
                root_after.physical_root,
                root_after.next_id,
                k,
                store.as_ref(),
                &cache_after_lidx,
                None,
                Some(&rebound_pld),
                false,
                |vopt| vopt.and_then(|v| v.get_with(k, |b| b.map(|s| s.to_vec()))),
            )
            .unwrap();
            assert_eq!(
                got_v, exp_v,
                "post-checkpoint visit_leaf mismatch for {k:?}"
            );
        }

        let mut exp_post_rng = collect_range_leaves_frontier(
            root_after.physical_root,
            root_after.next_id,
            &stor_ranges,
            store.as_ref(),
            &cache_after_base,
            None,
            false,
        )
        .unwrap();
        exp_post_rng.sort_unstable_by_key(|r| (r.id, r.birth_generation));
        exp_post_rng.dedup();
        let mut got_post_rng = collect_range_leaves_frontier_with_lidx(
            root_after.physical_root,
            root_after.next_id,
            &stor_ranges,
            store.as_ref(),
            &cache_after_lidx,
            None,
            Some(&rebound_pld),
            false,
        )
        .unwrap();
        got_post_rng.sort_unstable_by_key(|r| (r.id, r.birth_generation));
        got_post_rng.dedup();
        assert_eq!(got_post_rng, exp_post_rng);

        for &(lo, hi) in &stor_ranges {
            let mut exp_s = Vec::new();
            scan_range_with_jump(
                root_after.physical_root,
                root_after.next_id,
                lo,
                hi,
                store.as_ref(),
                &cache_after_base,
                None,
                |k, v| exp_s.push((k, v.to_vec())),
            )
            .unwrap();
            let mut got_s = Vec::new();
            scan_range_with_jump_and_lidx(
                root_after.physical_root,
                root_after.next_id,
                lo,
                hi,
                store.as_ref(),
                &cache_after_lidx,
                None,
                Some(&rebound_pld),
                |k, v| got_s.push((k, v.to_vec())),
            )
            .unwrap();
            assert_eq!(got_s, exp_s, "post-checkpoint scan_range mismatch");
        }

        let _ = NibblePath::empty();
        db.verify_inline_merkle_v2().unwrap();
        db.shutdown().unwrap();
    }

    #[test]
    fn tree_dedup_asymmetric_order_bounded_zero_and_serial_admit_bounds() {
        use std::sync::atomic::AtomicUsize;

        use crate::leaf_dir::{LeafDirIdentity, LeafDirectory, PublishedLeafDir};

        let store = FaultInjectingMemoryStore::new();
        let mut alloc = EpochAllocator::new(2);
        let cache = S3FifoPageCache::new(4 * 1024 * 1024);

        // 1. Single-leaf root: bounded scan with `max_leaves == 0` MUST NOT visit the cached leaf
        //    and MUST return `Ok(false)`.
        let k_a = DbKey::flat_account(AccountHash(H256([0x10; 32])));
        let k_b = DbKey::flat_account(AccountHash(H256([0x20; 32])));
        let ops = vec![
            (k_a, TreeOp::Put(vec![1u8; 8])),
            (k_b, TreeOp::Put(vec![2u8; 8])),
        ];
        let built = build_initial_tree(&ops, &store, &cache, &mut alloc, 1).unwrap();
        let next_id = alloc.next_id();
        store.ensure_len(next_id).unwrap();
        let writes: Vec<crate::io::WritePage<'_>> = built
            .dirty_pages
            .iter()
            .map(|(id, data)| crate::io::WritePage { id: *id, data })
            .collect();
        store.write_pages(&writes).unwrap();
        let root_ref = built.new_root;

        // Warm the single-leaf root in cache first.
        let mut warm_visits = 0usize;
        assert!(
            scan_range_leaf_views_bounded_with_jump(
                root_ref,
                next_id,
                k_a,
                k_b,
                &store,
                &cache,
                None,
                1,
                None,
                |_| warm_visits += 1,
            )
            .unwrap()
        );
        assert_eq!(warm_visits, 1);

        let mut zero_visits = 0usize;
        assert!(
            !scan_range_leaf_views_bounded_with_jump(
                root_ref,
                next_id,
                k_a,
                k_b,
                &store,
                &cache,
                None,
                0,
                None,
                |_| zero_visits += 1,
            )
            .unwrap(),
            "max_leaves == 0 must return Ok(false) even when root leaf is cached"
        );
        assert_eq!(zero_visits, 0, "max_leaves == 0 must never invoke on_leaf");

        // 2. Serial cancellable admission MUST reject `id < 2` and `id >= max_next_id`.
        assert!(matches!(
            admit_missing_leaves_cancellable_serial(
                next_id,
                vec![PageRef::new(1, 1)],
                &store,
                &cache,
                false,
                None,
            ),
            Err(TreeError::Page(PageError::InvalidPageRef(_)))
        ));
        assert!(matches!(
            admit_missing_leaves_cancellable_serial(
                next_id,
                vec![PageRef::new(next_id, 1)],
                &store,
                &cache,
                false,
                None,
            ),
            Err(TreeError::Page(PageError::PageRefOutOfBounds { .. }))
        ));

        // 3. Both asymmetric-retired pair orientations `(Some, None)` and `(None, Some)` MUST
        //    invoke `on_key0` BEFORE `on_key1` under `cache_bytes == 0`!
        let (h_store, h_root, h_next_id, h_keys) = build_synthetic_h4_tree(32);
        let id = LeafDirIdentity {
            db_uuid: [7u8; 16],
            state_root: H256::ZERO,
            block_hash: H256::ZERO,
            snapshot_gen: 1,
            physical_root: h_root,
            next_id: h_next_id,
        };
        let dir = LeafDirectory::build_from_physical_root(id, &h_store, None).unwrap();
        // Retire the leaf containing `h_keys[0]` while leaving the last key live!
        let last_k = *h_keys.last().unwrap();
        let retired_ref = dir.lookup_key(&h_keys[0]).unwrap();
        let live_ref = dir.lookup_key(&last_k).unwrap();
        assert_ne!(retired_ref, live_ref);
        let pld = PublishedLeafDir::new(Arc::new(dir))
            .advance_for_checkpoint(1, h_root, &[retired_ref.id], &[])
            .unwrap();
        assert!(pld.lookup_live_key(&h_keys[0]).is_none());
        assert!(pld.lookup_live_key(&last_k).is_some());

        let zero_cache = S3FifoPageCache::new(0);
        let jt = build_prefix_jump_table(h_root, h_next_id, &h_store, &cache).unwrap();

        // Orientation A: `(Some(live), None)` -> key0 live, key1 retired
        let seq_a = AtomicUsize::new(0);
        let (a0, a1) = point_get_pair_with_jump_and_lidx(
            h_root,
            h_next_id,
            &last_k,
            &h_keys[0],
            &h_store,
            &zero_cache,
            Some(&jt),
            Some(&pld),
            |v| (seq_a.fetch_add(1, Ordering::Relaxed), v.is_some()),
            |v| (seq_a.fetch_add(1, Ordering::Relaxed), v.is_some()),
        );
        assert_eq!(a0.unwrap(), (0, true));
        assert_eq!(a1.unwrap(), (1, true));

        // Orientation B: `(None, Some(live))` -> key0 retired, key1 live
        let seq_b = AtomicUsize::new(0);
        let (b0, b1) = point_get_pair_with_jump_and_lidx(
            h_root,
            h_next_id,
            &h_keys[0],
            &last_k,
            &h_store,
            &zero_cache,
            Some(&jt),
            Some(&pld),
            |v| (seq_b.fetch_add(1, Ordering::Relaxed), v.is_some()),
            |v| (seq_b.fetch_add(1, Ordering::Relaxed), v.is_some()),
        );
        assert_eq!(b0.unwrap(), (0, true));
        assert_eq!(b1.unwrap(), (1, true));
    }

    #[test]
    fn find_best_data_split_columnar_monotonic_and_mixed_owner_dict_counterexample() {
        use crate::codec::{AccountState, FlatAccountRow, FlatStorageRow};
        use crate::key::{EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, SlotHash, U256, keccak256};

        let mut prefix30 = [0x44u8; 30];
        prefix30[0] = 0x12;
        let mk_owner = |tail: u16| -> AccountHash {
            let mut b = [0u8; 32];
            b[..30].copy_from_slice(&prefix30);
            b[30..32].copy_from_slice(&tail.to_be_bytes());
            AccountHash(H256(b))
        };
        let o_first = mk_owner(0x0000);
        let o_last = mk_owner(0x2F00);
        let v_slot = FlatStorageRow {
            storage_generation: 1,
            value: U256::from_u64(1),
        }
        .encode()
        .unwrap();
        let acct_empty = FlatAccountRow {
            storage_generation: 1,
            account: AccountState {
                nonce: 1,
                balance: U256::ZERO,
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
        }
        .encode();
        let acct_nonempty = FlatAccountRow {
            storage_generation: 1,
            account: AccountState {
                nonce: 1,
                balance: U256::ZERO,
                storage_root: keccak256(b"nonempty-root"),
                code_hash: EMPTY_KECCAK_HASH,
            },
        }
        .encode();

        let mut entries: Vec<(DbKey, Vec<u8>)> = Vec::with_capacity(225);
        for i in 0u16..107 {
            let mut sb = [0u8; 32];
            sb[0..2].copy_from_slice(&(i * 500).to_be_bytes());
            entries.push((
                DbKey::flat_storage(o_first, SlotHash(H256(sb))),
                v_slot.clone(),
            ));
        }
        entries.push((DbKey::flat_account(mk_owner(0x1000)), acct_empty.clone()));
        for t in 0x2000u16..=0x200Cu16 {
            entries.push((DbKey::flat_account(mk_owner(t)), acct_empty.clone()));
        }
        entries.push((DbKey::flat_account(o_last), acct_nonempty.clone()));
        for i in 0u16..103 {
            let mut sb = [0u8; 32];
            sb[0..2].copy_from_slice(&(i * 500).to_be_bytes());
            entries.push((
                DbKey::flat_storage(o_last, SlotHash(H256(sb))),
                v_slot.clone(),
            ));
        }
        entries.sort_by_key(|(k, _)| *k);
        assert_eq!(entries.len(), 225);

        // Both DataV5 (columnar_v6=false) and Format v6 (columnar_v6=true) MUST find the exact
        // feasible 2-page split at 107 instead of discarding it via an unsound early reject!
        for &col_v6 in &[false, true] {
            let got = find_best_data_split(&entries, true, col_v6);
            assert_eq!(
                got,
                Some(107),
                "columnar_v6={col_v6}: must find exact feasible 2-page split 107"
            );
        }

        // Mirrored 226-entry counterexample where owner-dictionary activation shrinks the LEFT
        // page as `prefix_nibbles` transitions 61 -> 60 at split 117 (while the right half fits
        // cleanly via columnar storage!). The exhaustive fallback MUST NOT break early on left
        // overflow before the 61 -> 60 transition.
        let o_mid = mk_owner(0x1000);
        let mut mirrored: Vec<(DbKey, Vec<u8>)> = Vec::with_capacity(226);
        mirrored.push((DbKey::flat_account(o_first), acct_nonempty.clone()));
        for i in 0u16..102 {
            let mut sb = [0u8; 32];
            sb[0..2].copy_from_slice(&(i * 500).to_be_bytes());
            mirrored.push((
                DbKey::flat_storage(o_first, SlotHash(H256(sb))),
                v_slot.clone(),
            ));
        }
        for t in 0x0F00u16..=0x0F0Cu16 {
            mirrored.push((DbKey::flat_account(mk_owner(t)), acct_empty.clone()));
        }
        mirrored.push((DbKey::flat_account(o_mid), acct_nonempty));
        for i in 0u16..109 {
            let mut sb = [0u8; 32];
            sb[0..2].copy_from_slice(&(i * 500).to_be_bytes());
            mirrored.push((
                DbKey::flat_storage(o_mid, SlotHash(H256(sb))),
                v_slot.clone(),
            ));
        }
        mirrored.sort_by_key(|(k, _)| *k);
        assert_eq!(mirrored.len(), 226);
        assert_eq!(
            find_best_data_split(&mirrored, true, true),
            Some(117),
            "mirrored 226-entry 61->60 left-shrink counterexample must find exact split 117"
        );
        let left_117 = encoded_data_page_bytes_with_flags(true, true, 117, |i| {
            (mirrored[i].0, mirrored[i].1.as_slice())
        });
        let right_117 = encoded_data_page_bytes_with_flags(true, true, 226 - 117, |i| {
            (mirrored[117 + i].0, mirrored[117 + i].1.as_slice())
        });
        assert!(left_117 <= PAGE_SIZE && right_117 <= PAGE_SIZE);

        // Homogeneous 1,200-entry columnar batch that cannot fit in 2 pages MUST reject cleanly.
        let mut unsplittable: Vec<(DbKey, Vec<u8>)> = Vec::with_capacity(1200);
        for i in 0u16..1200 {
            let mut sb = [0u8; 32];
            sb[0..2].copy_from_slice(&(i * 50).to_be_bytes());
            unsplittable.push((
                DbKey::flat_storage(o_first, SlotHash(H256(sb))),
                v_slot.clone(),
            ));
        }
        unsplittable.sort_by_key(|(k, _)| *k);
        assert_eq!(find_best_data_split(&unsplittable, true, true), None);
    }

    #[test]
    fn fanout_parallel_buckets_matches_sequential_bit_for_bit() {
        use crate::key::SlotHash;

        fn make_owner(bucket: u8, id: u16) -> AccountHash {
            let mut b = [0u8; 32];
            b[0] = bucket;
            b[1..3].copy_from_slice(&id.to_be_bytes());
            b[31] = bucket.wrapping_mul(3).wrapping_add(1);
            AccountHash(H256(b))
        }

        fn make_slot(idx: u16) -> SlotHash {
            let mut b = [0u8; 32];
            b[0..2].copy_from_slice(&idx.to_be_bytes());
            b[31] = (idx as u8).wrapping_mul(7);
            SlotHash(H256(b))
        }

        let mut init_ops: Vec<(DbKey, TreeOp)> = Vec::new();
        for bucket in 0u8..64u8 {
            let accts = if bucket < 8 { 20 } else { 4 };
            for a in 0u16..accts {
                let owner = make_owner(bucket, a);
                init_ops.push((
                    DbKey::flat_account(owner),
                    TreeOp::Put(vec![0x11, bucket, (a & 0xff) as u8, 0x42]),
                ));
                let slots = if bucket < 16 { 8 } else { 2 };
                for s in 0u16..slots {
                    init_ops.push((
                        DbKey::flat_storage(owner, make_slot(s)),
                        TreeOp::Put(vec![0x22u8.wrapping_add(bucket).wrapping_add(s as u8); 16]),
                    ));
                }
            }
        }
        init_ops.sort_by_key(|(k, _)| *k);

        let store_seq = FaultInjectingMemoryStore::new();
        let store_par = FaultInjectingMemoryStore::new();
        // Use a real multi-page cache (4 MiB) so parallel bucket workers exercise concurrent
        // cache admission and lookup alongside page-store reads.
        let cache_seq = S3FifoPageCache::new(4 * 1024 * 1024);
        let cache_par = S3FifoPageCache::new(4 * 1024 * 1024);
        let mut alloc_seq = EpochAllocator::new(3);
        let mut alloc_par = EpochAllocator::new(3);

        let write_all = |store: &FaultInjectingMemoryStore, pages: &[(PageId, AlignedPage)]| {
            let w: Vec<crate::io::WritePage<'_>> = pages
                .iter()
                .map(|(id, p)| crate::io::WritePage { id: *id, data: p })
                .collect();
            store.write_pages(&w).unwrap();
        };
        let root_ref = PageRef::new(2, 1);
        let empty_fanout = FanOutPage::empty(root_ref);
        let root_page = empty_fanout.encode().unwrap();
        write_all(&store_seq, &[(2, root_page.clone())]);
        write_all(&store_par, &[(2, root_page)]);

        let seed_seq = apply_mutations_fanout_inner(
            empty_fanout.clone(),
            alloc_seq.next_id(),
            &[],
            &init_ops,
            &store_seq,
            &cache_seq,
            &mut alloc_seq,
            2,
            0,
            true,
            true,
            false,
            false,
            false,
        )
        .unwrap();
        let seed_par = apply_mutations_fanout_inner(
            empty_fanout,
            alloc_par.next_id(),
            &[],
            &init_ops,
            &store_par,
            &cache_par,
            &mut alloc_par,
            2,
            0,
            true,
            true,
            false,
            false,
            true,
        )
        .unwrap();

        assert_eq!(seed_seq.new_root, seed_par.new_root);
        assert_eq!(seed_seq.retired_pages, seed_par.retired_pages);
        assert_eq!(seed_seq.new_leaf_spans, seed_par.new_leaf_spans);
        assert_eq!(seed_seq.metrics, seed_par.metrics);
        assert_eq!(seed_seq.dirty_pages.len(), seed_par.dirty_pages.len());
        for ((p1, d1), (p2, d2)) in seed_seq.dirty_pages.iter().zip(&seed_par.dirty_pages) {
            assert_eq!(p1, p2);
            assert_eq!(d1.as_slice(), d2.as_slice());
        }

        write_all(&store_seq, &seed_seq.dirty_pages);
        write_all(&store_par, &seed_par.dirty_pages);
        let fanout_seq = FanOutPage::decode(
            &seed_seq
                .dirty_pages
                .iter()
                .find(|(id, _)| *id == seed_seq.new_root.id)
                .unwrap()
                .1,
            Some(seed_seq.new_root),
            None,
        )
        .unwrap();
        let fanout_par = FanOutPage::decode(
            &seed_par
                .dirty_pages
                .iter()
                .find(|(id, _)| *id == seed_par.new_root.id)
                .unwrap()
                .1,
            Some(seed_par.new_root),
            None,
        )
        .unwrap();

        let mut wipes: Vec<AccountHash> = Vec::new();
        let mut mixed_ops: Vec<(DbKey, TreeOp)> = Vec::new();
        for bucket in 0u8..32u8 {
            wipes.push(make_owner(bucket, 0));
            wipes.push(make_owner(bucket, 999));
            mixed_ops.push((DbKey::flat_account(make_owner(bucket, 0)), TreeOp::Delete));
            mixed_ops.push((
                DbKey::flat_account(make_owner(bucket, 1)),
                TreeOp::Put(vec![0x99, bucket, 0x77, 0x88]),
            ));
        }
        for bucket in 40u8..48u8 {
            for a in 0u16..4 {
                let owner = make_owner(bucket, a);
                wipes.push(owner);
                mixed_ops.push((DbKey::flat_account(owner), TreeOp::Delete));
            }
        }
        for bucket in 64u8..96u8 {
            for a in 0u16..3 {
                let owner = make_owner(bucket, a);
                mixed_ops.push((
                    DbKey::flat_account(owner),
                    TreeOp::Put(vec![0x55, bucket, a as u8]),
                ));
            }
        }
        mixed_ops.sort_by_key(|(k, _)| *k);

        let out_seq = apply_mutations_fanout_inner(
            fanout_seq,
            alloc_seq.next_id(),
            &wipes,
            &mixed_ops,
            &store_seq,
            &cache_seq,
            &mut alloc_seq,
            3,
            0,
            true,
            true,
            false,
            false,
            false,
        )
        .unwrap();
        let out_par = apply_mutations_fanout_inner(
            fanout_par,
            alloc_par.next_id(),
            &wipes,
            &mixed_ops,
            &store_par,
            &cache_par,
            &mut alloc_par,
            3,
            0,
            true,
            true,
            false,
            false,
            true,
        )
        .unwrap();

        assert_eq!(out_seq.new_root, out_par.new_root);
        assert_eq!(out_seq.retired_pages, out_par.retired_pages);
        assert_eq!(out_seq.new_leaf_spans, out_par.new_leaf_spans);
        assert_eq!(out_seq.metrics, out_par.metrics);
        assert_eq!(out_seq.dirty_pages.len(), out_par.dirty_pages.len());
        for ((p1, d1), (p2, d2)) in out_seq.dirty_pages.iter().zip(&out_par.dirty_pages) {
            assert_eq!(p1, p2);
            assert_eq!(d1.as_slice(), d2.as_slice());
        }
    }

    #[test]
    fn tls_leaf_invalidation_clear_replacement_disabled_cache_reentrancy_and_malformed_batch() {
        use crate::codec::FlatStorageRow;
        use crate::io::{IoStatsSnapshot, ReadBatch, WritePage};
        use crate::key::{SlotHash, U256};
        use crate::page::encode_data_v5_page;
        use std::sync::RwLock;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct FakeBufferedStore {
            id: u64,
            pages: RwLock<std::collections::HashMap<PageId, AlignedPage>>,
            reads: AtomicUsize,
            return_empty_batch: AtomicBool,
        }

        impl PageStore for FakeBufferedStore {
            fn instance_id(&self) -> u64 {
                self.id
            }
            fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
                self.reads.fetch_add(ids.len(), Ordering::Relaxed);
                if self.return_empty_batch.load(Ordering::Relaxed) {
                    return Ok(ReadBatch {
                        outcomes: Vec::new(),
                    });
                }
                let g = self.pages.read().unwrap();
                let outcomes = ids
                    .iter()
                    .map(|id| {
                        g.get(id)
                            .map(|p| Arc::new(p.clone()))
                            .ok_or(IoError::UnexpectedEof {
                                page_id: *id,
                                got: 0,
                            })
                    })
                    .collect();
                Ok(ReadBatch { outcomes })
            }
            fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError> {
                let mut g = self.pages.write().unwrap();
                for wp in pages {
                    g.insert(wp.id, wp.data.clone());
                }
                Ok(())
            }
            fn sync_data(&self) -> Result<(), IoError> {
                Ok(())
            }
            fn ensure_len(&self, _pages: u64) -> Result<(), IoError> {
                Ok(())
            }
            fn len_bytes(&self) -> Result<u64, IoError> {
                Ok(1024 * 4096)
            }
            fn stats(&self) -> IoStatsSnapshot {
                IoStatsSnapshot::default()
            }
            fn reset_stats(&self) {}
        }

        let store = FakeBufferedStore {
            id: 777_001,
            pages: RwLock::new(std::collections::HashMap::new()),
            reads: AtomicUsize::new(0),
            return_empty_batch: AtomicBool::new(false),
        };
        let acct = AccountHash(keccak256(b"tls-test-acct"));
        let k1 = DbKey::flat_storage(acct, SlotHash(keccak256(b"tls-slot-1")));
        let v_old = FlatStorageRow {
            storage_generation: 1,
            value: U256::from_u64(111),
        }
        .encode()
        .unwrap();
        let v_new = FlatStorageRow {
            storage_generation: 1,
            value: U256::from_u64(222),
        }
        .encode()
        .unwrap();
        let lref = PageRef::new(2, 1);
        let page_old = encode_data_v5_page(lref, &[(k1, v_old.as_slice())]).unwrap();
        let page_new = encode_data_v5_page(lref, &[(k1, v_new.as_slice())]).unwrap();
        store.pages.write().unwrap().insert(2, page_old);

        // Helper driving `visit_leaf_for_key_from` directly at `expected_level = Some(0)` so the
        // 4-slot `TLS_LEAF_CACHE` fast path is genuinely exercised and asserted.
        let read_leaf_tls = |cache: &S3FifoPageCache| {
            let ctx = TreeReadCtx::new(lref, 10, &store, cache, None, None);
            visit_leaf_for_key_from::<false, _, _>(&ctx, lref, Some(0), &k1, |vopt| {
                vopt.and_then(|v| v.get_with(&k1, |b| b.map(|s| s.to_vec())))
            })
        };

        // 1. Warm TLS + cache hit, then clear() + overwrite same PageRef -> MUST read fresh bytes!
        let cache1 = S3FifoPageCache::new(64 * 1024);
        let r1 = read_leaf_tls(&cache1).unwrap();
        assert_eq!(r1.as_deref(), Some(v_old.as_slice()));
        assert!(
            TLS_LEAF_CACHE.with(|c| c.borrow().find(store.id, cache1.cache_gen(), lref).is_some()),
            "first buffered level-0 read must populate TLS_LEAF_CACHE"
        );
        let reads_after_first = store.reads.load(Ordering::Relaxed);
        let r2 = read_leaf_tls(&cache1).unwrap();
        assert_eq!(r2.as_deref(), Some(v_old.as_slice()));
        assert_eq!(store.reads.load(Ordering::Relaxed), reads_after_first);

        store.pages.write().unwrap().insert(2, page_new.clone());
        cache1.clear();
        assert!(
            TLS_LEAF_CACHE.with(|c| c.borrow().find(store.id, cache1.cache_gen(), lref).is_none()),
            "clear() must immediately invalidate TLS_LEAF_CACHE entry"
        );
        let r3 = read_leaf_tls(&cache1).unwrap();
        assert_eq!(
            r3.as_deref(),
            Some(v_new.as_slice()),
            "clear() must invalidate TLS leaf cache"
        );

        // 2. DB replacement on the SAME PageStore (new S3FifoPageCache, same PageRef) -> fresh bytes!
        let page_rebuilt = encode_data_v5_page(lref, &[(k1, v_old.as_slice())]).unwrap();
        store.pages.write().unwrap().insert(2, page_rebuilt);
        let cache2 = S3FifoPageCache::new(64 * 1024);
        assert!(
            TLS_LEAF_CACHE.with(|c| c.borrow().find(store.id, cache2.cache_gen(), lref).is_none()),
            "new cache incarnation must not match old TLS_LEAF_CACHE entry"
        );
        let r4 = read_leaf_tls(&cache2).unwrap();
        assert_eq!(
            r4.as_deref(),
            Some(v_old.as_slice()),
            "new cache incarnation on same store must invalidate TLS"
        );

        // 3. Disabled cache (`cache_bytes == 0`) MUST hit store every time (never cached in TLS).
        let cache0 = S3FifoPageCache::new(0);
        let before_zero = store.reads.load(Ordering::Relaxed);
        let _ = read_leaf_tls(&cache0).unwrap();
        assert!(
            TLS_LEAF_CACHE.with(|c| c.borrow().find(store.id, cache0.cache_gen(), lref).is_none()),
            "disabled cache must never publish into TLS_LEAF_CACHE"
        );
        let _ = read_leaf_tls(&cache0).unwrap();
        assert_eq!(
            store.reads.load(Ordering::Relaxed) - before_zero,
            2,
            "disabled cache must reach store on every read"
        );

        // 4. Re-entrant callback inside `point_get_with_jump_unlocked` clearing cache MUST NOT deadlock!
        let r_reent = point_get_with_jump_unlocked(lref, 10, &k1, &store, &cache2, None, |v| {
            cache2.clear();
            let nested =
                point_get_with_jump_unlocked(lref, 10, &k1, &store, &cache2, None, |v2| {
                    v2.map(|b| b.to_vec())
                })
                .unwrap();
            (v.map(|b| b.to_vec()), nested)
        })
        .unwrap();
        assert_eq!(r_reent.0.as_deref(), Some(v_old.as_slice()));
        assert_eq!(r_reent.1.as_deref(), Some(v_old.as_slice()));

        // 5. Malformed empty ReadBatch MUST return IoError::UnexpectedEof (NEVER panic!).
        store.return_empty_batch.store(true, Ordering::Relaxed);
        let mut dst = AlignedPage::zeroed();
        assert!(matches!(
            store.read_page_into(2, &mut dst),
            Err(IoError::UnexpectedEof { page_id: 2, got: 0 })
        ));
        cache2.clear();
        assert!(matches!(
            read_leaf_tls(&cache2),
            Err(TreeError::Io(IoError::UnexpectedEof { page_id: 2, got: 0 }))
        ));
    }
}
