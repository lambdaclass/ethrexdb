#![forbid(unsafe_code)]

use std::collections::HashMap;

use thiserror::Error;

use crate::alloc::EpochAllocator;
use crate::cache::{CacheKey, S3FifoPageCache};
use crate::io::{IoError, PageStore};
use crate::key::{AccountHash, DbKey};
use crate::page::{
    AlignedPage, KvPageView, PAGE_SIZE, PageError, PageId, PageKind, PageRef,
    encode_branch_page, encode_data_page, encoded_directory_page_bytes,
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
    let mut stats = TraversalStats::default();
    if keys.is_empty() {
        return (results, stats);
    }

    let instance_id = store.instance_id();
    let mut frontier: Vec<(PageRef, Option<u8>, Vec<usize>)> =
        vec![(physical_root, None, (0..keys.len()).collect())];

    while !frontier.is_empty() {
        let mut next_frontier_map: HashMap<PageRef, (u8, Vec<usize>)> = HashMap::new();
        let mut cold_work: Vec<(PageRef, Option<u8>, Vec<usize>)> = Vec::new();

        // 1. Probe S3-FIFO cache for every unique PageRef at this level.
        for (page_ref, expected_level, positions) in frontier {
            let ckey = CacheKey {
                instance_id,
                page_id: page_ref.id,
                birth_generation: page_ref.birth_generation,
            };
            let hit = cache.get_with(ckey, |page| {
                route_cached_page(page, expected_level, keys, &positions)
            });

            match hit {
                Some(Ok(RouteOutcome::Branch { level, children })) => {
                    stats.cache_hits += 1;
                    let lvl_idx = (level as usize).min(7);
                    stats.level_hits[lvl_idx] += 1;
                    if stats.tree_height_observed == 0 {
                        stats.tree_height_observed = level + 1;
                    }
                    let child_lvl = level - 1;
                    for (child_ref, pos) in children {
                        next_frontier_map
                            .entry(child_ref)
                            .or_insert_with(|| (child_lvl, Vec::new()))
                            .1
                            .push(pos);
                    }
                }
                Some(Ok(RouteOutcome::Leaf { values })) => {
                    stats.cache_hits += 1;
                    stats.level_hits[0] += 1;
                    if stats.tree_height_observed == 0 {
                        stats.tree_height_observed = 1;
                    }
                    for (pos, val) in values {
                        results[pos] = Ok(val);
                    }
                }
                Some(Err(err)) => {
                    for pos in positions {
                        results[pos] = Err(clone_tree_error(&err));
                    }
                }
                None => {
                    stats.cache_misses += 1;
                    cold_work.push((page_ref, expected_level, positions));
                }
            }
        }

        // 2. Issue ONE batched `read_pages` call for all cold misses at this level.
        if !cold_work.is_empty() {
            stats.dependent_rounds += 1;
            let page_ids: Vec<PageId> = cold_work.iter().map(|(r, _, _)| r.id).collect();
            stats.pages_fetched += page_ids.len() as u64;

            match store.read_pages(&page_ids) {
                Err(batch_err) => {
                    for (_, _, positions) in cold_work {
                        for pos in positions {
                            results[pos] = Err(TreeError::Io(batch_err.clone_kind()));
                        }
                    }
                }
                Ok(batch) => {
                    for ((page_ref, expected_level, positions), outcome) in
                        cold_work.into_iter().zip(batch.outcomes)
                    {
                        match outcome {
                            Err(io_err) => {
                                for pos in positions {
                                    results[pos] = Err(TreeError::Io(io_err.clone_kind()));
                                }
                            }
                            Ok(page) => {
                                match route_verified_page(
                                    &page,
                                    page_ref,
                                    expected_level,
                                    max_next_id,
                                    keys,
                                    &positions,
                                ) {
                                    Ok(RouteOutcome::Branch { level, children }) => {
                                        let lvl_idx = (level as usize).min(7);
                                        stats.level_misses[lvl_idx] += 1;
                                        if stats.tree_height_observed == 0 {
                                            stats.tree_height_observed = level + 1;
                                        }
                                        cache.insert(
                                            CacheKey {
                                                instance_id,
                                                page_id: page_ref.id,
                                                birth_generation: page_ref.birth_generation,
                                            },
                                            &page,
                                            level,
                                        );
                                        let child_lvl = level - 1;
                                        for (child_ref, pos) in children {
                                            next_frontier_map
                                                .entry(child_ref)
                                                .or_insert_with(|| (child_lvl, Vec::new()))
                                                .1
                                                .push(pos);
                                        }
                                    }
                                    Ok(RouteOutcome::Leaf { values }) => {
                                        stats.level_misses[0] += 1;
                                        if stats.tree_height_observed == 0 {
                                            stats.tree_height_observed = 1;
                                        }
                                        cache.insert(
                                            CacheKey {
                                                instance_id,
                                                page_id: page_ref.id,
                                                birth_generation: page_ref.birth_generation,
                                            },
                                            &page,
                                            0,
                                        );
                                        for (pos, val) in values {
                                            results[pos] = Ok(val);
                                        }
                                    }
                                    Err(err) => {
                                        for pos in positions {
                                            results[pos] = Err(clone_tree_error(&err));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Build next level frontier sorted by PageId for sequential I/O friendliness.
        let mut next: Vec<(PageRef, Option<u8>, Vec<usize>)> = next_frontier_map
            .into_iter()
            .map(|(r, (lvl, pos))| (r, Some(lvl), pos))
            .collect();
        next.sort_by_key(|(r, _, _)| r.id);
        frontier = next;
    }

    (results, stats)
}

enum RouteOutcome {
    Branch {
        level: u8,
        children: Vec<(PageRef, usize)>,
    },
    Leaf {
        values: Vec<(usize, Option<Vec<u8>>)>,
    },
}

fn route_cached_page(
    page: &AlignedPage,
    expected_level: Option<u8>,
    keys: &[DbKey],
    positions: &[usize],
) -> Result<RouteOutcome, TreeError> {
    let view = KvPageView::from_verified_cached(page)?;
    route_view(&view, expected_level, keys, positions)
}

fn route_verified_page(
    page: &AlignedPage,
    expected_ref: PageRef,
    expected_level: Option<u8>,
    max_next_id: PageId,
    keys: &[DbKey],
    positions: &[usize],
) -> Result<RouteOutcome, TreeError> {
    let view = KvPageView::decode(page, Some(expected_ref), None, Some(max_next_id))?;
    route_view(&view, expected_level, keys, positions)
}

fn route_view(
    view: &KvPageView<'_>,
    expected_level: Option<u8>,
    keys: &[DbKey],
    positions: &[usize],
) -> Result<RouteOutcome, TreeError> {
    if let Some(exp) = expected_level
        && view.header.tree_level != exp
    {
        return Err(TreeError::LevelMismatch {
            expected: exp,
            actual: view.header.tree_level,
        });
    }
    match view.header.kind {
        PageKind::Branch => {
            let mut children = Vec::with_capacity(positions.len());
            for &pos in positions {
                children.push((view.child_for(&keys[pos]), pos));
            }
            Ok(RouteOutcome::Branch {
                level: view.header.tree_level,
                children,
            })
        }
        PageKind::Data => {
            let mut values = Vec::with_capacity(positions.len());
            for &pos in positions {
                values.push((pos, view.get(&keys[pos]).map(|s| s.to_vec())));
            }
            Ok(RouteOutcome::Leaf { values })
        }
        _ => Err(TreeError::Page(PageError::UnexpectedKind {
            expected: PageKind::Data,
            actual: view.header.kind,
        })),
    }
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
    fn encoded_bytes(&self) -> usize {
        match self {
            MutableNode::Data { entries } => {
                encoded_directory_page_bytes(entries.len(), |i| (entries[i].0, entries[i].1.len()))
            }
            MutableNode::Branch { entries, .. } => {
                encoded_directory_page_bytes(entries.len(), |i| (entries[i].0, 16))
            }
        }
    }

    fn is_underfull(&self) -> bool {
        self.encoded_bytes() < UNDERFLOW_THRESHOLD
    }
}

struct CowTx<'a> {
    store: &'a dyn PageStore,
    cache: &'a S3FifoPageCache,
    max_next_id: PageId,
    scratch: Vec<Option<MutableNode>>,
    retired_pages: Vec<PageId>,
    metrics: MutationMetrics,
}

impl<'a> CowTx<'a> {
    fn new(store: &'a dyn PageStore, cache: &'a S3FifoPageCache, max_next_id: PageId) -> Self {
        Self {
            store,
            cache,
            max_next_id,
            scratch: Vec::new(),
            retired_pages: Vec::new(),
            metrics: MutationMetrics::default(),
        }
    }

    fn alloc_scratch(&mut self, node: MutableNode) -> ScratchId {
        let id = self.scratch.len();
        self.scratch.push(Some(node));
        id
    }

    fn free_scratch(&mut self, id: ScratchId) {
        self.scratch[id] = None;
    }

    fn read_committed(&self, page_ref: PageRef) -> Result<Box<AlignedPage>, TreeError> {
        let ckey = CacheKey {
            instance_id: self.store.instance_id(),
            page_id: page_ref.id,
            birth_generation: page_ref.birth_generation,
        };
        if let Some(page) = self.cache.get_with(ckey, |p| Box::new(p.clone())) {
            return Ok(page);
        }
        let batch = self.store.read_pages(&[page_ref.id])?;
        let page = batch.outcomes.into_iter().next().unwrap()?;
        let view = KvPageView::decode(&page, Some(page_ref), None, Some(self.max_next_id))?;
        self.cache.insert(ckey, &page, view.header.tree_level);
        Ok(page)
    }

    /// Copy-on-write: convert a `Committed(PageRef)` to a writer-private `Dirty(ScratchId)`
    /// once, retiring the old `PageId` once. Already-dirty handles are reused in place.
    fn ensure_dirty(&mut self, handle: NodeHandle) -> Result<ScratchId, TreeError> {
        match handle {
            NodeHandle::Dirty(sid) => Ok(sid),
            NodeHandle::Committed(page_ref) => {
                let page = self.read_committed(page_ref)?;
                let view =
                    KvPageView::decode(&page, Some(page_ref), None, Some(self.max_next_id))?;
                let node = match view.header.kind {
                    PageKind::Data => MutableNode::Data {
                        entries: view.to_data_entries(),
                    },
                    PageKind::Branch => MutableNode::Branch {
                        level: view.header.tree_level,
                        leftmost: NodeHandle::Committed(view.header.aux_ref),
                        entries: view
                            .to_branch_entries()
                            .into_iter()
                            .map(|(k, r)| (k, NodeHandle::Committed(r)))
                            .collect(),
                    },
                    other => {
                        return Err(TreeError::Page(PageError::UnexpectedKind {
                            expected: PageKind::Data,
                            actual: other,
                        }));
                    }
                };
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
                let page = self.read_committed(page_ref)?;
                let view =
                    KvPageView::decode(&page, Some(page_ref), None, Some(self.max_next_id))?;
                self.retired_pages.push(page_ref.id);
                if view.header.kind == PageKind::Branch {
                    self.retire_subtree(NodeHandle::Committed(view.header.aux_ref))?;
                    for i in 0..view.len() {
                        let (_, v) = view.entry(i);
                        self.retire_subtree(NodeHandle::Committed(PageRef::decode(v)))?;
                    }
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
            NodeHandle::Committed(r) => {
                let page = self.read_committed(r)?;
                let view = KvPageView::decode(&page, Some(r), None, Some(self.max_next_id))?;
                view.header.kind == PageKind::Branch
            }
        };

        if !is_branch {
            // Leaf (DataPage) case
            match op {
                TreeOp::Delete => {
                    // Check if key actually exists before dirtying a committed leaf!
                    if let NodeHandle::Committed(r) = handle {
                        let page = self.read_committed(r)?;
                        let view =
                            KvPageView::decode(&page, Some(r), Some(PageKind::Data), Some(self.max_next_id))?;
                        if view.get(key).is_none() {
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
                    let single_size = encoded_directory_page_bytes(1, |_| (*key, val.len()));
                    if single_size > PAGE_SIZE {
                        return Err(TreeError::ValueTooLarge(val.len()));
                    }
                    let sid = self.ensure_dirty(handle)?;
                    let needs_split = {
                        let Some(MutableNode::Data { entries }) = self.scratch[sid].as_mut() else {
                            unreachable!();
                        };
                        match entries.binary_search_by(|(k, _)| k.cmp(key)) {
                            Ok(idx) => entries[idx].1 = val.clone(),
                            Err(idx) => entries.insert(idx, (*key, val.clone())),
                        }
                        encoded_directory_page_bytes(entries.len(), |i| {
                            (entries[i].0, entries[i].1.len())
                        }) > PAGE_SIZE
                    };
                    if !needs_split {
                        return Ok((NodeHandle::Dirty(sid), Vec::new()));
                    }
                    let Some(MutableNode::Data { entries }) = self.scratch[sid].take() else {
                        unreachable!();
                    };
                    let chunks = split_data_entries_to_fit(entries);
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
            let overflows = self.scratch[sid].as_ref().unwrap().encoded_bytes() > PAGE_SIZE;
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
            let parts = split_branch_to_fit(leftmost, entries);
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

    /// Delete all keys in inclusive range `[lo, hi]`.
    fn apply_range_delete(
        &mut self,
        handle: NodeHandle,
        lo: &DbKey,
        hi: &DbKey,
    ) -> Result<NodeHandle, TreeError> {
        let is_branch = match handle {
            NodeHandle::Dirty(sid) => matches!(self.scratch[sid], Some(MutableNode::Branch { .. })),
            NodeHandle::Committed(r) => {
                let page = self.read_committed(r)?;
                let view = KvPageView::decode(&page, Some(r), None, Some(self.max_next_id))?;
                view.header.kind == PageKind::Branch
            }
        };

        if !is_branch {
            // Check if leaf has any key in [lo, hi] before dirtying!
            let has_hit = match handle {
                NodeHandle::Committed(r) => {
                    let page = self.read_committed(r)?;
                    let view =
                        KvPageView::decode(&page, Some(r), Some(PageKind::Data), Some(self.max_next_id))?;
                    if view.is_empty() {
                        false
                    } else {
                        let first = view.key_at(0);
                        let last = view.key_at(view.len() - 1);
                        last >= *lo && first <= *hi
                    }
                }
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
            NodeHandle::Committed(r) => {
                let page = self.read_committed(r)?;
                let view = KvPageView::decode(&page, Some(r), Some(PageKind::Branch), Some(self.max_next_id))?;
                let mut lo = 0usize;
                let mut hi = view.len();
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if view.key_at(mid) <= *key {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if lo == 0 {
                    Ok((0, NodeHandle::Committed(view.header.aux_ref)))
                } else {
                    let (_, val) = view.entry(lo - 1);
                    Ok((lo, NodeHandle::Committed(PageRef::decode(val))))
                }
            }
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
            NodeHandle::Committed(r) => {
                let page = self.read_committed(r)?;
                let view = KvPageView::decode(&page, Some(r), Some(PageKind::Branch), Some(self.max_next_id))?;
                Ok((
                    NodeHandle::Committed(view.header.aux_ref),
                    view.to_branch_entries()
                        .into_iter()
                        .map(|(k, cr)| (k, NodeHandle::Committed(cr)))
                        .collect(),
                ))
            }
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
            NodeHandle::Committed(r) => {
                let page = self.read_committed(r)?;
                let view = KvPageView::decode(&page, Some(r), None, Some(self.max_next_id))?;
                Ok(view.header.kind == PageKind::Data && view.is_empty())
            }
        }
    }

    fn node_is_underfull(&self, handle: NodeHandle) -> Result<bool, TreeError> {
        match handle {
            NodeHandle::Dirty(sid) => Ok(self.scratch[sid].as_ref().unwrap().is_underfull()),
            NodeHandle::Committed(r) => {
                let page = self.read_committed(r)?;
                let view = KvPageView::decode(&page, Some(r), None, Some(self.max_next_id))?;
                Ok(view.occupied_bytes() < UNDERFLOW_THRESHOLD)
            }
        }
    }

    /// Rebalance an underfull or empty child at `child_idx` inside branch `parent_sid`,
    /// preferring the right sibling, merging if combined fits or redistributing otherwise.
    fn rebalance_child(&mut self, parent_sid: ScratchId, child_idx: usize) -> Result<(), TreeError> {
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
            l_ent.extend(r_ent);

            let combined_size =
                encoded_directory_page_bytes(l_ent.len(), |i| (l_ent[i].0, l_ent[i].1.len()));
            if combined_size <= PAGE_SIZE {
                // Merge into left, discard right, drop separator in parent.
                self.scratch[left_sid] = Some(MutableNode::Data { entries: l_ent });
                self.free_scratch(right_sid);
                self.remove_branch_child(parent_sid, right_idx);
                self.metrics.merges += 1;
            } else if let Some(split_at) = find_best_data_split(&l_ent) {
                let right_entries = l_ent.split_off(split_at);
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
                // Restore original split if impossible (should not happen for valid pages).
                let mid = l_ent.len() / 2;
                let right_entries = l_ent.split_off(mid);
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

            l_ent.push((sep_fence, r_left));
            l_ent.extend(r_ent);
            let combined_size = encoded_directory_page_bytes(l_ent.len(), |i| (l_ent[i].0, 16));
            if combined_size <= PAGE_SIZE {
                self.scratch[left_sid] = Some(MutableNode::Branch {
                    level,
                    leftmost: l_left,
                    entries: l_ent,
                });
                self.free_scratch(right_sid);
                self.remove_branch_child(parent_sid, right_idx);
                self.metrics.merges += 1;
            } else if let Some(pivot) = find_best_branch_split(&l_ent) {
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

    /// Finalize every reachable dirty node bottom-up, allocating PageIds and encoding 4 KiB pages.
    fn finalize(
        &mut self,
        handle: NodeHandle,
        allocator: &mut EpochAllocator,
        new_gen: u64,
        safe_floor: u64,
        dirty_pages: &mut Vec<(PageId, AlignedPage)>,
    ) -> Result<PageRef, TreeError> {
        match handle {
            NodeHandle::Committed(r) => Ok(r),
            NodeHandle::Dirty(sid) => {
                let node = self.scratch[sid].take().expect("dirty scratch present");
                match node {
                    MutableNode::Data { entries } => {
                        let pid = allocator.alloc_one(safe_floor);
                        let own_ref = PageRef::new(pid, new_gen);
                        let slice_entries: Vec<(DbKey, &[u8])> =
                            entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
                        let page = encode_data_page(own_ref, &slice_entries)?;
                        dirty_pages.push((pid, page));
                        Ok(own_ref)
                    }
                    MutableNode::Branch {
                        level,
                        leftmost,
                        entries,
                    } => {
                        let new_leftmost =
                            self.finalize(leftmost, allocator, new_gen, safe_floor, dirty_pages)?;
                        let mut new_entries = Vec::with_capacity(entries.len());
                        for (k, child) in entries {
                            let cr =
                                self.finalize(child, allocator, new_gen, safe_floor, dirty_pages)?;
                            new_entries.push((k, cr));
                        }
                        let pid = allocator.alloc_one(safe_floor);
                        let own_ref = PageRef::new(pid, new_gen);
                        let page = encode_branch_page(level, own_ref, new_leftmost, &new_entries)?;
                        dirty_pages.push((pid, page));
                        Ok(own_ref)
                    }
                }
            }
        }
    }
}

/// Build an initial generation-0 tree from sorted `(DbKey, Vec<u8>)` entries without retiring
/// any prior pages (used by `Database::create`).
pub fn build_initial_tree(
    ops: &[(DbKey, TreeOp)],
    store: &dyn PageStore,
    cache: &S3FifoPageCache,
    allocator: &mut EpochAllocator,
    generation: u64,
) -> Result<TreeCommitOutput, TreeError> {
    let mut tx = CowTx::new(store, cache, allocator.next_id());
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
    let new_root = tx.finalize(cur_root, allocator, generation, 0, &mut dirty_pages)?;
    tx.metrics.dirty_pages = dirty_pages.len() as u64;
    Ok(TreeCommitOutput {
        new_root,
        dirty_pages,
        retired_pages: Vec::new(),
        metrics: tx.metrics,
    })
}

/// Apply storage wipes followed by sorted `(DbKey, TreeOp)` mutations to `root` in a single
/// CoW checkpoint transaction.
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
    let mut tx = CowTx::new(store, cache, max_next_id);
    let mut cur_root = NodeHandle::Committed(root);

    // 1. Erase old storage ranges for wiped owners first.
    for &owner in wiped_owners {
        let (lo, hi) = DbKey::storage_range_bounds(owner);
        cur_root = tx.apply_range_delete(cur_root, &lo, &hi)?;
        cur_root = tx.collapse_root(cur_root)?;
    }

    // 2. Apply sorted mutations (puts and deletes).
    for (key, op) in ops {
        let (updated, promoted) = tx.apply_op(cur_root, key, op)?;
        if promoted.is_empty() {
            cur_root = updated;
        } else {
            // Root split: create a new parent level!
            let child_level = match updated {
                NodeHandle::Dirty(sid) => match tx.scratch[sid].as_ref().unwrap() {
                    MutableNode::Data { .. } => 0,
                    MutableNode::Branch { level, .. } => *level,
                },
                NodeHandle::Committed(r) => {
                    let page = tx.read_committed(r)?;
                    KvPageView::decode(&page, Some(r), None, Some(max_next_id))?
                        .header
                        .tree_level
                }
            };
            let new_branch = MutableNode::Branch {
                level: child_level + 1,
                leftmost: updated,
                entries: promoted,
            };
            let new_sid = tx.alloc_scratch(new_branch);
            cur_root = NodeHandle::Dirty(new_sid);
        }
        cur_root = tx.collapse_root(cur_root)?;
    }

    // 3. Finalize surviving dirty pages bottom-up.
    let mut dirty_pages = Vec::new();
    let new_root = tx.finalize(cur_root, allocator, new_gen, safe_floor, &mut dirty_pages)?;
    tx.metrics.dirty_pages = dirty_pages.len() as u64;
    tx.metrics.retired_pages = tx.retired_pages.len() as u64;

    Ok(TreeCommitOutput {
        new_root,
        dirty_pages,
        retired_pages: tx.retired_pages,
        metrics: tx.metrics,
    })
}

/// Evaluate all feasible nonempty data-page split points, minimizing `max(left_bytes, right_bytes)`
/// and breaking ties at the smaller index (ARCHITECTURE.md §3).
fn find_best_data_split(entries: &[(DbKey, Vec<u8>)]) -> Option<usize> {
    if entries.len() < 2 {
        return None;
    }
    let mut best: Option<(usize, usize)> = None; // (max_size, split_idx)
    for split in 1..entries.len() {
        let l_sz =
            encoded_directory_page_bytes(split, |i| (entries[i].0, entries[i].1.len()));
        if l_sz > PAGE_SIZE {
            break;
        }
        let r_sz = encoded_directory_page_bytes(entries.len() - split, |i| {
            (entries[split + i].0, entries[split + i].1.len())
        });
        if r_sz <= PAGE_SIZE {
            let max_sz = l_sz.max(r_sz);
            if best.is_none_or(|(b_sz, _)| max_sz < b_sz) {
                best = Some((max_sz, split));
            }
        }
    }
    best.map(|(_, idx)| idx)
}

/// Recursively partition an overflowing data entry slice until every piece fits in 4 KiB.
fn split_data_entries_to_fit(entries: Vec<(DbKey, Vec<u8>)>) -> Vec<Vec<(DbKey, Vec<u8>)>> {
    let sz = encoded_directory_page_bytes(entries.len(), |i| (entries[i].0, entries[i].1.len()));
    if sz <= PAGE_SIZE {
        return vec![entries];
    }
    if let Some(split) = find_best_data_split(&entries) {
        let mut left = entries;
        let right = left.split_off(split);
        return vec![left, right];
    }
    // Bulk overflow (>2x): split in half and recurse.
    let mid = entries.len() / 2;
    let mut left = entries;
    let right = left.split_off(mid);
    let mut out = split_data_entries_to_fit(left);
    out.extend(split_data_entries_to_fit(right));
    out
}

/// Evaluate feasible branch pivots `j` where left has `>= 2` children (`entries[..j]`, so `j >= 1`)
/// and right has `>= 2` children (`entries[j+1..]`, so `entries.len() - 1 - j >= 1`),
/// minimizing `max(left_bytes, right_bytes)` (ARCHITECTURE.md §3).
fn find_best_branch_split(entries: &[(DbKey, NodeHandle)]) -> Option<usize> {
    if entries.len() < 3 {
        return None;
    }
    let mut best: Option<(usize, usize)> = None;
    for pivot in 1..entries.len() - 1 {
        let l_sz = encoded_directory_page_bytes(pivot, |i| (entries[i].0, 16));
        if l_sz > PAGE_SIZE {
            break;
        }
        let r_len = entries.len() - pivot - 1;
        let r_sz = encoded_directory_page_bytes(r_len, |i| (entries[pivot + 1 + i].0, 16));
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
) -> Vec<BranchSplitPart> {
    let sz = encoded_directory_page_bytes(entries.len(), |i| (entries[i].0, 16));
    if sz <= PAGE_SIZE {
        return vec![(None, leftmost, entries)];
    }
    if let Some(pivot) = find_best_branch_split(&entries) {
        let mut left = entries;
        let mut right = left.split_off(pivot);
        let (prom_fence, r_left) = right.remove(0);
        return vec![(None, leftmost, left), (Some(prom_fence), r_left, right)];
    }
    let mid = entries.len() / 2;
    let mut left = entries;
    let mut right = left.split_off(mid);
    let (prom_fence, r_left) = right.remove(0);
    let mut out = split_branch_to_fit(leftmost, left);
    let mut r_parts = split_branch_to_fit(r_left, right);
    r_parts[0].0 = Some(prom_fence);
    out.extend(r_parts);
    out
}

/// Walk the full tree and compute structural statistics (height, page counts, fill factor).
pub fn collect_tree_stats(
    physical_root: PageRef,
    max_next_id: PageId,
    store: &dyn PageStore,
) -> Result<TreeStats, TreeError> {
    let mut stats = TreeStats::default();
    let mut total_occupied = 0u64;
    let mut stack = vec![physical_root];

    while let Some(page_ref) = stack.pop() {
        let batch = store.read_pages(&[page_ref.id])?;
        let page = batch.outcomes.into_iter().next().unwrap()?;
        let view = KvPageView::decode(&page, Some(page_ref), None, Some(max_next_id))?;
        if stats.height == 0 {
            stats.height = view.header.tree_level + 1;
        }
        total_occupied += view.occupied_bytes() as u64;
        stats.physical_bytes += PAGE_SIZE as u64;

        match view.header.kind {
            PageKind::Data => {
                stats.leaf_pages += 1;
                stats.total_entries += view.len() as u64;
                for i in 0..view.len() {
                    let (k, v) = view.entry(i);
                    stats.logical_bytes += (k.path.packed_len() + 1 + v.len()) as u64;
                }
            }
            PageKind::Branch => {
                stats.branch_pages += 1;
                stack.push(view.header.aux_ref);
                for i in 0..view.len() {
                    let (_, val) = view.entry(i);
                    stack.push(PageRef::decode(val));
                }
            }
            _ => {}
        }
    }

    if stats.physical_bytes > 0 {
        stats.avg_fill_factor = total_occupied as f64 / stats.physical_bytes as f64;
    }
    Ok(stats)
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
    let view = KvPageView::decode(&page, Some(page_ref), None, Some(max_next_id))?;
    match view.header.kind {
        PageKind::Data => {
            for i in 0..view.len() {
                let (k, v) = view.entry(i);
                out.push((k, v.to_vec()));
            }
        }
        PageKind::Branch => {
            dump_recursive(view.header.aux_ref, max_next_id, store, out)?;
            for i in 0..view.len() {
                let (_, val) = view.entry(i);
                dump_recursive(PageRef::decode(val), max_next_id, store, out)?;
            }
        }
        _ => {}
    }
    Ok(())
}
