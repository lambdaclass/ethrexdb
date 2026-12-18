#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use thiserror::Error;

use crate::io::{IoError, PageStore};
use crate::page::{
    AlignedPage, FanOutPageView, FreeExtent, FreeListPage, KvPageView, MAX_EXTENTS_PER_PAGE,
    MAX_ROOT_SLOTS, PAGE_SIZE, PageError, PageId, PageKind, PageRef, RootPage, page_kind_fast,
};
use crate::tree::TreeStats;

/// First ordinary (non-root) page ID immediately following the double-buffered root slots `[0, 2)`.
pub const FIRST_ORDINARY_PAGE_ID: PageId = MAX_ROOT_SLOTS;

/// Minimum generation distance between `cur_gen` and a retired extent's `death_generation`
/// guaranteed by the two-slot `safe_floor = min(valid_slot_gens, live_reader_gens)` rule
/// (`death_generation <= safe_floor <= cur_gen - 1`).
pub const MIN_EPOCH_QUARANTINE_DISTANCE: u64 = 1;

#[derive(Debug, Error)]
pub enum AllocError {
    #[error("I/O error: {0}")]
    Io(#[from] IoError),
    #[error("page format error: {0}")]
    Page(#[from] PageError),
    #[error("cycle detected in free-list chain at page {0}")]
    FreeListCycle(PageId),
    #[error("extents across free-list chain are not ordered or overlap at page {0}")]
    ExtentsNotOrdered(PageId),
    #[error("duplicate page ownership detected for page {0}")]
    DuplicateOwnership(PageId),
    #[error("leaked/unaccounted page {0} in [2, {1})")]
    LeakedPage(PageId, PageId),
    #[error("page {0} out of range [2, {1})")]
    PageOutOfRange(PageId, PageId),
    #[error("tree level invariant violated: parent level {parent}, child level {child}")]
    InvalidChildLevel { parent: u8, child: u8 },
}

impl AllocError {
    pub fn clone_kind(&self) -> Self {
        match self {
            Self::Io(e) => Self::Io(e.clone_kind()),
            Self::Page(e) => Self::Page(e.clone()),
            Self::FreeListCycle(id) => Self::FreeListCycle(*id),
            Self::ExtentsNotOrdered(id) => Self::ExtentsNotOrdered(*id),
            Self::DuplicateOwnership(id) => Self::DuplicateOwnership(*id),
            Self::LeakedPage(a, b) => Self::LeakedPage(*a, *b),
            Self::PageOutOfRange(a, b) => Self::PageOutOfRange(*a, *b),
            Self::InvalidChildLevel { parent, child } => Self::InvalidChildLevel {
                parent: *parent,
                child: *child,
            },
        }
    }
}

/// PVLDB '26 *"How to Write to SSDs"* page lifetime hint for physical LBA grouping by deathtime.
///
/// Grouping short-lived churn pages (upper `BranchPage`s, `FreeListPage`s, and frequently-rewritten
/// Merkle anchor `DataPage`s) into a dedicated low physical offset zone `[2, hot_zone_end)` keeps
/// standard NVMe FTL erase blocks homogenous on commodity `ext4`/`xfs` filesystems (zero ZNS or
/// raw block devices required!), cutting internal SSD GC write amplification without pinning the
/// file tail (`next_id`) or introducing space amplification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageLifetime {
    /// Short-lived churn pages rewritten frequently (`BranchPage`, `FreeListPage`, Merkle anchors).
    Hot,
    /// Long-lived flat state leaf pages (`FlatAccount` / `FlatStorage`) untouched for many epochs.
    Cold,
}

/// Epoch-based extent allocator with non-recursive metadata reservation per ARCHITECTURE.md §5
/// and PVLDB '26 hot/cold physical LBA lifetime partitioning.
#[derive(Clone, Debug)]
pub struct EpochAllocator {
    /// Sorted, disjoint, coalesced extents (free and quarantined).
    extents: Vec<FreeExtent>,
    /// Exclusive high-water mark (`>= 2`).
    next_id: PageId,
    /// Metadata page IDs holding the currently durable free-list chain.
    free_list_pages: Vec<PageId>,
    /// Minimum `death_generation` across all non-empty entries in `extents` (`u64::MAX` if empty).
    /// When `safe_floor < min_death_generation`, zero extents are eligible -> O(1) instant skip!
    min_death_generation: u64,
    /// Cached `(safe_floor, hot_end)` for monotonic O(1)-amortized extent scan cursors.
    cursor_safe_floor: u64,
    cursor_hot_end: PageId,
    cursor_hot: usize,
    cursor_cold: usize,
    cursor_any: usize,
    /// True if any exhausted extent (`page_count == 0`) awaits single-pass compaction.
    has_zero_extents: bool,
    /// Telemetry: total pages reused from eligible extents.
    reused_pages: u64,
    /// Telemetry: total pages allocated by extending `next_id`.
    tail_allocated_pages: u64,
    /// Telemetry: total trailing pages reclaimed by shrinking `next_id`.
    tail_reclaimed_pages: u64,
    /// Telemetry: hot-lifetime allocations satisfied inside `[2, hot_zone_end)`.
    hot_zone_reused_pages: u64,
    /// Telemetry: cold-lifetime allocations satisfied inside `[hot_zone_end, next_id)`.
    cold_zone_reused_pages: u64,
}

impl EpochAllocator {
    /// Deterministic compile-time fingerprint of allocator protocol constants (0 runtime cost).
    #[doc(hidden)]
    pub const fn soundness_layout_fingerprint() -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let vals = [
            FIRST_ORDINARY_PAGE_ID,
            MIN_EPOCH_QUARANTINE_DISTANCE,
            MAX_EXTENTS_PER_PAGE as u64,
            PAGE_SIZE as u64,
        ];
        let mut i = 0;
        while i < vals.len() {
            h ^= vals[i];
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            i += 1;
        }
        h
    }

    /// Fresh allocator starting after root slots (`next_id = 2`).
    pub fn new(next_id: PageId) -> Self {
        Self {
            extents: Vec::new(),
            next_id: next_id.max(2),
            free_list_pages: Vec::new(),
            min_death_generation: u64::MAX,
            cursor_safe_floor: u64::MAX,
            cursor_hot_end: 0,
            cursor_hot: 0,
            cursor_cold: 0,
            cursor_any: 0,
            has_zero_extents: false,
            reused_pages: 0,
            tail_allocated_pages: 0,
            tail_reclaimed_pages: 0,
            hot_zone_reused_pages: 0,
            cold_zone_reused_pages: 0,
        }
    }

    /// Recover allocator state by walking and verifying the durable free-list chain.
    pub fn load(store: &dyn PageStore, root: &RootPage) -> Result<Self, AllocError> {
        let mut extents = Vec::new();
        let mut free_list_pages = Vec::new();
        let mut visited = HashSet::new();
        let mut cur = root.free_list_head;
        let mut prev_end = 0u64;

        while !cur.is_null() {
            if !visited.insert(cur.id) {
                return Err(AllocError::FreeListCycle(cur.id));
            }
            if cur.id < 2 || cur.id >= root.next_id {
                return Err(AllocError::PageOutOfRange(cur.id, root.next_id));
            }
            let batch = store.read_pages(&[cur.id])?;
            let page = batch
                .outcomes
                .into_iter()
                .next()
                .expect("single read outcome")?;
            let decoded = FreeListPage::decode(&page, Some(cur), root.next_id)?;
            free_list_pages.push(cur.id);
            for ext in decoded.extents {
                if !extents.is_empty() && ext.first_id < prev_end {
                    return Err(AllocError::ExtentsNotOrdered(ext.first_id));
                }
                prev_end = ext.end_id().expect("validated end_id");
                extents.push(ext);
            }
            cur = decoded.next_page;
        }

        let min_death_generation = extents
            .iter()
            .filter(|e| e.page_count > 0)
            .map(|e| e.death_generation)
            .min()
            .unwrap_or(u64::MAX);

        Ok(Self {
            extents,
            next_id: root.next_id,
            free_list_pages,
            min_death_generation,
            cursor_safe_floor: u64::MAX,
            cursor_hot_end: 0,
            cursor_hot: 0,
            cursor_cold: 0,
            cursor_any: 0,
            has_zero_extents: false,
            reused_pages: 0,
            tail_allocated_pages: 0,
            tail_reclaimed_pages: 0,
            hot_zone_reused_pages: 0,
            cold_zone_reused_pages: 0,
        })
    }

    #[inline]
    pub fn next_id(&self) -> PageId {
        self.next_id
    }

    #[inline]
    pub fn extents(&self) -> &[FreeExtent] {
        &self.extents
    }

    #[inline]
    pub fn free_list_pages(&self) -> &[PageId] {
        &self.free_list_pages
    }

    #[inline]
    pub fn reused_pages(&self) -> u64 {
        self.reused_pages
    }

    #[inline]
    pub fn tail_allocated_pages(&self) -> u64 {
        self.tail_allocated_pages
    }

    #[inline]
    pub fn tail_reclaimed_pages(&self) -> u64 {
        self.tail_reclaimed_pages
    }

    #[inline]
    pub fn hot_zone_reused_pages(&self) -> u64 {
        self.hot_zone_reused_pages
    }

    #[inline]
    pub fn cold_zone_reused_pages(&self) -> u64 {
        self.cold_zone_reused_pages
    }

    /// Dynamic boundary separating the low-offset hot churn zone `[2, hot_zone_end)` from the
    /// long-lived cold leaf zone `[hot_zone_end, next_id)`.
    ///
    /// Reserves ~6.25% of file space (clamped to `[64, 1_048_576]` pages = `256 KiB .. 4 GiB`)
    /// once `next_id >= 256`, keeping hot branches/anchors/freelist pages grouped inside dedicated
    /// low-LBA NVMe erase blocks without ever pinning `next_id` during tail truncation.
    #[inline]
    pub fn hot_zone_end(&self) -> PageId {
        if self.next_id < 256 {
            2
        } else {
            (self.next_id / 16).clamp(64, 1_048_576)
        }
    }

    #[inline]
    fn reset_cursors(&mut self) {
        self.min_death_generation = self
            .extents
            .iter()
            .filter(|e| e.page_count > 0)
            .map(|e| e.death_generation)
            .min()
            .unwrap_or(u64::MAX);
        self.cursor_safe_floor = u64::MAX;
        self.cursor_hot_end = 0;
        self.cursor_hot = 0;
        self.cursor_cold = 0;
        self.cursor_any = 0;
    }

    #[inline]
    fn ensure_cursors(&mut self, safe_floor: u64, hot_end: PageId) {
        if self.cursor_safe_floor != safe_floor || self.cursor_hot_end != hot_end {
            self.cursor_safe_floor = safe_floor;
            self.cursor_hot_end = hot_end;
            self.cursor_hot = 0;
            self.cursor_any = 0;
            self.cursor_cold = if hot_end > 2 {
                self.extents.partition_point(|e| e.first_id < hot_end)
            } else {
                0
            };
        }
    }

    #[inline]
    fn compact_zero_extents(&mut self) {
        if self.has_zero_extents {
            self.extents.retain(|e| e.page_count > 0);
            self.has_zero_extents = false;
            self.reset_cursors();
        }
    }

    /// Debit the first page from `self.extents[idx]`, removing or lazily marking empty in O(1).
    #[inline]
    fn debit_extent_start(&mut self, idx: usize) -> PageId {
        let id = self.extents[idx].first_id;
        self.extents[idx].first_id += 1;
        self.extents[idx].page_count -= 1;
        if self.extents[idx].page_count == 0 {
            if self.extents.len() <= 256 {
                self.extents.remove(idx);
                if self.cursor_hot > idx {
                    self.cursor_hot -= 1;
                }
                if self.cursor_cold > idx {
                    self.cursor_cold -= 1;
                }
                if self.cursor_any > idx {
                    self.cursor_any -= 1;
                }
            } else {
                self.has_zero_extents = true;
            }
        }
        self.reused_pages += 1;
        id
    }

    /// Allocate one page ID respecting PVLDB '26 hot/cold physical LBA grouping by deathtime.
    ///
    /// - `Hot` prefers eligible extents in `[2, hot_zone_end)`.
    /// - `Cold` prefers eligible extents in `[hot_zone_end, next_id)`.
    /// - Falls back seamlessly to `alloc_one(safe_floor)` if the preferred zone has no eligible
    ///   free extent (guaranteeing **zero** extra space amplification and never splitting extents!).
    /// - Strictly **O(1) amortized** per allocation via `min_death_generation` fast-path +
    ///   monotonic zone cursors + lazy zero-extent compaction (fixing the `O(N^2)` checkpoint CPU
    ///   bottleneck under pinned snapshots & large free-lists!).
    pub fn alloc_one_with_lifetime(&mut self, safe_floor: u64, lifetime: PageLifetime) -> PageId {
        if self.extents.is_empty() || safe_floor < self.min_death_generation {
            let id = self.next_id;
            self.next_id += 1;
            self.tail_allocated_pages += 1;
            return id;
        }
        let hot_end = self.hot_zone_end();
        self.ensure_cursors(safe_floor, hot_end);
        if hot_end > 2 {
            match lifetime {
                PageLifetime::Hot => {
                    while self.cursor_hot < self.extents.len() {
                        let e = self.extents[self.cursor_hot];
                        if e.first_id >= hot_end {
                            break;
                        }
                        if e.page_count > 0 && e.death_generation <= safe_floor {
                            self.hot_zone_reused_pages += 1;
                            let idx = self.cursor_hot;
                            return self.debit_extent_start(idx);
                        }
                        self.cursor_hot += 1;
                    }
                }
                PageLifetime::Cold => {
                    while self.cursor_cold < self.extents.len() {
                        let e = self.extents[self.cursor_cold];
                        if e.page_count > 0 && e.death_generation <= safe_floor {
                            self.cold_zone_reused_pages += 1;
                            let idx = self.cursor_cold;
                            return self.debit_extent_start(idx);
                        }
                        self.cursor_cold += 1;
                    }
                }
            }
        }
        self.alloc_one(safe_floor)
    }

    /// Lowest `PageId` currently available for reuse (`death_generation <= safe_floor`), used by
    /// online compaction to relocate stranded high-ID tail pages down into low free holes.
    pub fn lowest_eligible_free_id(&self, safe_floor: u64) -> Option<PageId> {
        if self.extents.is_empty() || safe_floor < self.min_death_generation {
            return None;
        }
        self.extents
            .iter()
            .filter(|e| e.death_generation <= safe_floor && e.page_count > 0)
            .map(|e| e.first_id)
            .min()
    }

    /// Total pages currently in free/quarantined extents.
    pub fn free_and_quarantined_count(&self) -> u64 {
        self.extents.iter().map(|e| e.page_count).sum()
    }

    /// Allocate one page ID, debiting from the start of the first eligible extent
    /// (`death_generation <= safe_floor`) or extending `next_id` in **O(1) amortized** time.
    pub fn alloc_one(&mut self, safe_floor: u64) -> PageId {
        if !self.extents.is_empty() && safe_floor >= self.min_death_generation {
            let hot_end = self.hot_zone_end();
            self.ensure_cursors(safe_floor, hot_end);
            while self.cursor_any < self.extents.len() {
                let e = self.extents[self.cursor_any];
                if e.page_count > 0 && e.death_generation <= safe_floor {
                    let idx = self.cursor_any;
                    return self.debit_extent_start(idx);
                }
                self.cursor_any += 1;
            }
            // Exhausted all eligible extents at `safe_floor`: bump lower bound so subsequent
            // allocations at this `safe_floor` skip the loop in 1 branch!
            self.min_death_generation = safe_floor.saturating_add(1);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.tail_allocated_pages += 1;
        id
    }

    /// Finalize checkpoint `new_gen`:
    /// 1. Retire replaced tree pages AND previous free-list chain pages with `death = new_gen`.
    /// 2. Sort & coalesce adjacent extents with equal `death_generation`.
    /// 3. Reserve `ceil(E / 168)` metadata pages from eligible extent starts (which cannot increase `E`)
    ///    or tail `next_id`.
    /// 4. Encode the free-list chain linked via `aux_ref` and return `(encoded_pages, head_ref)`.
    pub fn finalize_checkpoint(
        &mut self,
        retired_tree_pages: &[PageId],
        new_gen: u64,
        safe_floor: u64,
    ) -> Result<(Vec<(PageId, AlignedPage)>, PageRef), AllocError> {
        for &id in retired_tree_pages {
            debug_assert!(id >= 2 && id < self.next_id);
            self.extents.push(FreeExtent {
                first_id: id,
                page_count: 1,
                death_generation: new_gen,
            });
        }
        for &id in &self.free_list_pages {
            debug_assert!(id >= 2 && id < self.next_id);
            self.extents.push(FreeExtent {
                first_id: id,
                page_count: 1,
                death_generation: new_gen,
            });
        }
        self.free_list_pages.clear();
        self.coalesce();

        // Reclaim any eligible (`death_generation <= safe_floor`) trailing extents flush against
        // `self.next_id` so logical file size shrinks cleanly when tail pages empty!
        while let Some(last) = self.extents.last().copied() {
            if last.death_generation <= safe_floor
                && last.first_id >= 2
                && last.first_id + last.page_count == self.next_id
            {
                self.extents.pop();
                self.next_id = last.first_id;
                self.tail_reclaimed_pages += last.page_count;
            } else {
                break;
            }
        }

        if self.extents.is_empty() {
            return Ok((Vec::new(), PageRef::NULL));
        }

        let meta_pages_needed = self.extents.len().div_ceil(MAX_EXTENTS_PER_PAGE);
        let mut meta_ids = Vec::with_capacity(meta_pages_needed);
        for _ in 0..meta_pages_needed {
            // FreeListPages are rewritten on EVERY checkpoint -> group in hot LBA zone!
            meta_ids.push(self.alloc_one_with_lifetime(safe_floor, PageLifetime::Hot));
        }
        self.compact_zero_extents();
        // Debiting from starts can only preserve or reduce extent count.
        debug_assert!(self.extents.len() <= meta_pages_needed * MAX_EXTENTS_PER_PAGE);

        let mut encoded = Vec::with_capacity(meta_pages_needed);
        for (idx, &page_id) in meta_ids.iter().enumerate() {
            let start = idx * MAX_EXTENTS_PER_PAGE;
            let end = ((idx + 1) * MAX_EXTENTS_PER_PAGE).min(self.extents.len());
            let slice = if start < self.extents.len() {
                self.extents[start..end].to_vec()
            } else {
                // Trailing empty metadata page allowed by ARCHITECTURE.md §5
                Vec::new()
            };
            let next_page = if idx + 1 < meta_ids.len() {
                PageRef::new(meta_ids[idx + 1], new_gen)
            } else {
                PageRef::NULL
            };
            let fl = FreeListPage {
                own_ref: PageRef::new(page_id, new_gen),
                next_page,
                extents: slice,
            };
            encoded.push((page_id, fl.encode()?));
        }

        let head_ref = PageRef::new(meta_ids[0], new_gen);
        self.free_list_pages = meta_ids;
        Ok((encoded, head_ref))
    }

    /// Persist an initial set of reclaimed extents (for example, pages allocated by rebuilt or
    /// failed shards during an incremental bulk-load session) into a generation-`generation`
    /// `FreeListPage` chain so `[2, next_id)` satisfies the strict allocator partition invariant.
    ///
    /// When `reclaimed` contains no non-empty extents, returns `(Vec::new(), PageRef::NULL)`
    /// without mutating `next_id`.
    pub(crate) fn install_initial_free_extents(
        &mut self,
        reclaimed: Vec<FreeExtent>,
        generation: u64,
    ) -> Result<(Vec<(PageId, AlignedPage)>, PageRef), AllocError> {
        debug_assert!(self.extents.is_empty() && self.free_list_pages.is_empty());
        for mut ext in reclaimed {
            if ext.page_count == 0 {
                continue;
            }
            let end = ext
                .end_id()
                .ok_or(AllocError::PageOutOfRange(ext.first_id, self.next_id))?;
            if ext.first_id < 2 || end > self.next_id {
                return Err(AllocError::PageOutOfRange(ext.first_id, self.next_id));
            }
            ext.death_generation = generation;
            self.extents.push(ext);
        }
        if self.extents.is_empty() {
            self.reset_cursors();
            return Ok((Vec::new(), PageRef::NULL));
        }

        // Verify pairwise disjointness after sorting, then coalesce adjacent extents.
        self.extents.sort_by_key(|e| e.first_id);
        let mut prev_end = 0u64;
        for ext in &self.extents {
            if prev_end != 0 && ext.first_id < prev_end {
                return Err(AllocError::ExtentsNotOrdered(ext.first_id));
            }
            prev_end = ext
                .end_id()
                .ok_or(AllocError::PageOutOfRange(ext.first_id, self.next_id))?;
        }
        self.coalesce();

        // Reclaim any trailing reclaimed extents flush against `self.next_id`.
        while let Some(last) = self.extents.last().copied() {
            if last.death_generation <= generation
                && last.first_id >= 2
                && last.first_id + last.page_count == self.next_id
            {
                self.extents.pop();
                self.next_id = last.first_id;
                self.tail_reclaimed_pages += last.page_count;
            } else {
                break;
            }
        }
        if self.extents.is_empty() {
            self.reset_cursors();
            return Ok((Vec::new(), PageRef::NULL));
        }

        let meta_pages_needed = self.extents.len().div_ceil(MAX_EXTENTS_PER_PAGE);
        let mut meta_ids = Vec::with_capacity(meta_pages_needed);
        for _ in 0..meta_pages_needed {
            meta_ids.push(self.alloc_one_with_lifetime(generation, PageLifetime::Hot));
        }
        self.compact_zero_extents();
        debug_assert!(self.extents.len() <= meta_pages_needed * MAX_EXTENTS_PER_PAGE);

        let mut encoded = Vec::with_capacity(meta_pages_needed);
        for (idx, &page_id) in meta_ids.iter().enumerate() {
            let start = idx * MAX_EXTENTS_PER_PAGE;
            let end = ((idx + 1) * MAX_EXTENTS_PER_PAGE).min(self.extents.len());
            let slice = if start < self.extents.len() {
                self.extents[start..end].to_vec()
            } else {
                Vec::new()
            };
            let next_page = if idx + 1 < meta_ids.len() {
                PageRef::new(meta_ids[idx + 1], generation)
            } else {
                PageRef::NULL
            };
            let fl = FreeListPage {
                own_ref: PageRef::new(page_id, generation),
                next_page,
                extents: slice,
            };
            encoded.push((page_id, fl.encode()?));
        }

        let head_ref = PageRef::new(meta_ids[0], generation);
        self.free_list_pages = meta_ids;
        Ok((encoded, head_ref))
    }

    fn coalesce(&mut self) {
        self.has_zero_extents = false;
        if self.extents.is_empty() {
            self.reset_cursors();
            return;
        }
        if self.extents.len() == 1 {
            if self.extents[0].page_count == 0 {
                self.extents.clear();
            }
            self.reset_cursors();
            return;
        }
        self.extents.sort_by_key(|e| e.first_id);
        let mut merged: Vec<FreeExtent> = Vec::with_capacity(self.extents.len());
        for ext in self.extents.drain(..) {
            if ext.page_count == 0 {
                continue;
            }
            if let Some(last) = merged.last_mut() {
                let last_end = last.first_id + last.page_count;
                if last_end == ext.first_id && last.death_generation == ext.death_generation {
                    last.page_count += ext.page_count;
                    continue;
                }
            }
            merged.push(ext);
        }
        self.extents = merged;
        self.reset_cursors();
    }
}

/// Result of a full `[2, next_id)` partition audit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditReport {
    pub next_id: PageId,
    pub live_tree_pages: u64,
    pub free_list_meta_pages: u64,
    pub free_or_quarantined_pages: u64,
    pub tree_height: u8,
    pub total_entries: u64,
}

/// Offline/post-recovery full partition audit verifying that `[2, next_id)` is partitioned
/// disjointly into `live_tree_pages ∪ free_list_meta_pages ∪ recorded_free_extents`.
///
/// Milestone 21: Uses a compact lock-free `AtomicU64` page-ID bitmap (`~4 MiB` for 130 GiB / 34M
/// pages vs `~1.5 GiB` `HashSet<PageId>`) and parallel work-stealing across all root subtrees
/// (up to `512` subtrees across `FanOutPage` `physical_root` + `merkle_root`) with 256-page
/// (`1 MiB`) ascending-sorted `read_pages` batches!
pub fn audit_partition(store: &dyn PageStore, root: &RootPage) -> Result<AuditReport, AllocError> {
    let (report, _) = audit_partition_inner(store, root, false)?;
    Ok(report)
}

/// Single-pass parallel partition audit + `physical_root` `TreeStats` collection (eliminates the
/// redundant second full-DB scan in `ethrexdb-verify`).
pub fn audit_partition_with_stats(
    store: &dyn PageStore,
    root: &RootPage,
) -> Result<(AuditReport, TreeStats), AllocError> {
    audit_partition_inner(store, root, true)
}

#[inline]
fn bitmap_mark_seen(seen: &[AtomicU64], pid: PageId) -> bool {
    let word_idx = (pid >> 6) as usize;
    let bit = 1u64 << (pid & 63);
    (seen[word_idx].fetch_or(bit, Ordering::Relaxed) & bit) == 0
}

#[derive(Default)]
struct SubtreeAuditAccum {
    live_tree_pages: u64,
    total_entries: u64,
    phys_leaf_pages: u64,
    phys_branch_pages: u64,
    phys_total_entries: u64,
    phys_physical_bytes: u64,
    phys_logical_bytes: u64,
    phys_occupied_bytes: u64,
}

fn audit_partition_inner(
    store: &dyn PageStore,
    root: &RootPage,
    compute_stats: bool,
) -> Result<(AuditReport, TreeStats), AllocError> {
    if root.next_id < 2 || root.next_id > (1u64 << 34) {
        return Err(AllocError::PageOutOfRange(root.next_id, root.next_id));
    }

    let num_words = (root.next_id as usize).div_ceil(64);
    let seen: Vec<AtomicU64> = (0..num_words).map(|_| AtomicU64::new(0)).collect();

    let mut total_accum = SubtreeAuditAccum::default();
    let mut tree_height = 0u8;
    let mut phys_height = 0u8;

    // 1. Decode root page(s) (`physical_root` and optional Format v4/v5 `merkle_root`) upfront
    //    and collect all top-level child subtrees `(child_ref, expected_level, is_physical)`.
    let mut root_refs: Vec<(PageRef, bool)> = vec![(root.physical_root, true)];
    if !root.merkle_root.is_null() {
        root_refs.push((root.merkle_root, false));
    }
    let mut work_items: Vec<(PageRef, u8, bool)> = Vec::new();

    for (root_ref, is_physical) in root_refs {
        if root_ref.id < 2 || root_ref.id >= root.next_id {
            return Err(AllocError::PageOutOfRange(root_ref.id, root.next_id));
        }
        if !bitmap_mark_seen(&seen, root_ref.id) {
            return Err(AllocError::DuplicateOwnership(root_ref.id));
        }
        let page = store
            .read_pages(&[root_ref.id])?
            .outcomes
            .into_iter()
            .next()
            .unwrap()?;
        if page_kind_fast(&page) == Some(PageKind::FanOut) {
            let fview = FanOutPageView::decode(&page, Some(root_ref), Some(root.next_id))?;
            let lvl = fview.header.tree_level;
            tree_height = tree_height.max(lvl + 1);
            total_accum.live_tree_pages += 1;
            if is_physical {
                phys_height = lvl + 1;
                if compute_stats {
                    total_accum.phys_branch_pages += 1;
                    total_accum.phys_physical_bytes += PAGE_SIZE as u64;
                    total_accum.phys_occupied_bytes += fview.header.hi as u64;
                }
            }
            for (_, child_ref, child_lvl) in fview.iter_non_null() {
                work_items.push((child_ref, child_lvl, is_physical));
            }
        } else {
            let view = KvPageView::decode(&page, Some(root_ref), None, Some(root.next_id))?;
            view.verify_local_singleton_hashes()?;
            let lvl = view.header.tree_level;
            tree_height = tree_height.max(lvl + 1);
            total_accum.live_tree_pages += 1;
            if is_physical {
                phys_height = lvl + 1;
                if compute_stats {
                    total_accum.phys_physical_bytes += PAGE_SIZE as u64;
                    total_accum.phys_occupied_bytes += view.occupied_bytes() as u64;
                }
            }
            match view.header.kind {
                PageKind::Data | PageKind::DataV5 => {
                    total_accum.total_entries += view.len() as u64;
                    if is_physical && compute_stats {
                        total_accum.phys_leaf_pages += 1;
                        total_accum.phys_total_entries += view.len() as u64;
                        for i in 0..view.len() {
                            let k = view.key_at(i);
                            view.with_value_at(i, |v| {
                                total_accum.phys_logical_bytes +=
                                    (k.path.packed_len() + 1 + v.len()) as u64;
                            });
                        }
                    }
                }
                PageKind::Branch | PageKind::BranchV3 => {
                    if is_physical && compute_stats {
                        total_accum.phys_branch_pages += 1;
                    }
                    let child_lvl = lvl - 1;
                    work_items.push((view.header.aux_ref, child_lvl, is_physical));
                    for i in 0..view.len() {
                        work_items.push((view.child_ref_at(i), child_lvl, is_physical));
                    }
                }
                _ => unreachable!(),
            }
        }
    }

    // 2. Walk all subtrees in parallel with dynamic work stealing and 256-page (`1 MiB`)
    //    ascending-sorted coalesced `read_pages` batches per worker!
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
        let first_err: Mutex<Option<AllocError>> = Mutex::new(None);
        let worker_accums: Mutex<Vec<SubtreeAuditAccum>> =
            Mutex::new(Vec::with_capacity(num_workers));

        let record_err = |err: AllocError| {
            abort.store(true, Ordering::Relaxed);
            let mut g = first_err.lock().unwrap();
            if g.is_none() {
                *g = Some(err);
            }
        };

        std::thread::scope(|s| {
            for _ in 0..num_workers {
                s.spawn(|| {
                    let mut local = SubtreeAuditAccum::default();
                    let mut leaf_batch: Vec<(PageRef, bool)> = Vec::with_capacity(LEAF_BATCH);
                    let mut branch_stack: Vec<(PageRef, u8, bool)> = Vec::with_capacity(256);
                    let mut branch_batch: Vec<(PageRef, u8, bool)> =
                        Vec::with_capacity(BRANCH_BATCH);
                    let mut pids: Vec<PageId> = Vec::with_capacity(LEAF_BATCH);

                    let flush_leaves =
                        |leaf_batch: &mut Vec<(PageRef, bool)>,
                         pids: &mut Vec<PageId>,
                         local: &mut SubtreeAuditAccum|
                         -> Result<(), AllocError> {
                            if leaf_batch.is_empty() {
                                return Ok(());
                            }
                            leaf_batch.sort_unstable_by_key(|(r, _)| r.id);
                            pids.clear();
                            pids.extend(leaf_batch.iter().map(|(r, _)| r.id));
                            let batch = store.read_pages(pids)?;
                            for ((lref, is_phys), outcome) in
                                leaf_batch.drain(..).zip(batch.outcomes)
                            {
                                let page = outcome?;
                                let view = KvPageView::decode(
                                    &page,
                                    Some(lref),
                                    None,
                                    Some(root.next_id),
                                )?;
                                view.verify_local_singleton_hashes()?;
                                let lvl = view.header.tree_level;
                                if lvl != 0 {
                                    return Err(AllocError::InvalidChildLevel {
                                        parent: 1,
                                        child: lvl,
                                    });
                                }
                                if !view.is_data() {
                                    return Err(AllocError::Page(PageError::UnexpectedKind {
                                        expected: PageKind::Data,
                                        actual: view.header.kind,
                                    }));
                                }
                                local.live_tree_pages += 1;
                                local.total_entries += view.len() as u64;
                                if is_phys && compute_stats {
                                    local.phys_leaf_pages += 1;
                                    local.phys_total_entries += view.len() as u64;
                                    local.phys_physical_bytes += PAGE_SIZE as u64;
                                    local.phys_occupied_bytes += view.occupied_bytes() as u64;
                                    for i in 0..view.len() {
                                        let k = view.key_at(i);
                                        view.with_value_at(i, |v| {
                                            local.phys_logical_bytes +=
                                                (k.path.packed_len() + 1 + v.len()) as u64;
                                        });
                                    }
                                }
                            }
                            Ok(())
                        };

                    let enqueue_child = |cref: PageRef,
                                         clvl: u8,
                                         is_phys: bool,
                                         leaf_batch: &mut Vec<(PageRef, bool)>,
                                         branch_stack: &mut Vec<(PageRef, u8, bool)>|
                     -> Result<(), AllocError> {
                        if cref.id < 2 || cref.id >= root.next_id {
                            return Err(AllocError::PageOutOfRange(cref.id, root.next_id));
                        }
                        if !bitmap_mark_seen(&seen, cref.id) {
                            return Err(AllocError::DuplicateOwnership(cref.id));
                        }
                        if clvl == 0 {
                            leaf_batch.push((cref, is_phys));
                        } else {
                            branch_stack.push((cref, clvl, is_phys));
                        }
                        Ok(())
                    };

                    let mut run = || -> Result<(), AllocError> {
                        while !abort.load(Ordering::Relaxed) {
                            let idx = cursor.fetch_add(1, Ordering::Relaxed);
                            if idx >= work_items.len() {
                                break;
                            }
                            let (sub_ref, sub_lvl, is_phys) = work_items[idx];
                            enqueue_child(
                                sub_ref,
                                sub_lvl,
                                is_phys,
                                &mut leaf_batch,
                                &mut branch_stack,
                            )?;
                            if leaf_batch.len() >= LEAF_BATCH {
                                flush_leaves(&mut leaf_batch, &mut pids, &mut local)?;
                            }

                            while !branch_stack.is_empty() && !abort.load(Ordering::Relaxed) {
                                branch_batch.clear();
                                while branch_batch.len() < BRANCH_BATCH {
                                    let Some(item) = branch_stack.pop() else {
                                        break;
                                    };
                                    branch_batch.push(item);
                                }
                                branch_batch.sort_unstable_by_key(|(r, _, _)| r.id);
                                pids.clear();
                                pids.extend(branch_batch.iter().map(|(r, _, _)| r.id));
                                let batch = store.read_pages(&pids)?;
                                for ((bref, exp_lvl, b_phys), outcome) in
                                    branch_batch.drain(..).zip(batch.outcomes)
                                {
                                    let page = outcome?;
                                    if page_kind_fast(&page) == Some(PageKind::FanOut) {
                                        let fview = FanOutPageView::decode(
                                            &page,
                                            Some(bref),
                                            Some(root.next_id),
                                        )?;
                                        let lvl = fview.header.tree_level;
                                        if lvl != exp_lvl {
                                            return Err(AllocError::InvalidChildLevel {
                                                parent: exp_lvl + 1,
                                                child: lvl,
                                            });
                                        }
                                        local.live_tree_pages += 1;
                                        if b_phys && compute_stats {
                                            local.phys_branch_pages += 1;
                                            local.phys_physical_bytes += PAGE_SIZE as u64;
                                            local.phys_occupied_bytes += fview.header.hi as u64;
                                        }
                                        for (_, cref, clvl) in fview.iter_non_null() {
                                            enqueue_child(
                                                cref,
                                                clvl,
                                                b_phys,
                                                &mut leaf_batch,
                                                &mut branch_stack,
                                            )?;
                                            if leaf_batch.len() >= LEAF_BATCH {
                                                flush_leaves(
                                                    &mut leaf_batch,
                                                    &mut pids,
                                                    &mut local,
                                                )?;
                                            }
                                        }
                                        continue;
                                    }

                                    let view = KvPageView::decode(
                                        &page,
                                        Some(bref),
                                        None,
                                        Some(root.next_id),
                                    )?;
                                    view.verify_local_singleton_hashes()?;
                                    let lvl = view.header.tree_level;
                                    if lvl != exp_lvl {
                                        return Err(AllocError::InvalidChildLevel {
                                            parent: exp_lvl + 1,
                                            child: lvl,
                                        });
                                    }
                                    local.live_tree_pages += 1;
                                    match view.header.kind {
                                        PageKind::Branch | PageKind::BranchV3 => {
                                            if b_phys && compute_stats {
                                                local.phys_branch_pages += 1;
                                                local.phys_physical_bytes += PAGE_SIZE as u64;
                                                local.phys_occupied_bytes +=
                                                    view.occupied_bytes() as u64;
                                            }
                                            let child_lvl = lvl - 1;
                                            enqueue_child(
                                                view.header.aux_ref,
                                                child_lvl,
                                                b_phys,
                                                &mut leaf_batch,
                                                &mut branch_stack,
                                            )?;
                                            for i in 0..view.len() {
                                                enqueue_child(
                                                    view.child_ref_at(i),
                                                    child_lvl,
                                                    b_phys,
                                                    &mut leaf_batch,
                                                    &mut branch_stack,
                                                )?;
                                                if leaf_batch.len() >= LEAF_BATCH {
                                                    flush_leaves(
                                                        &mut leaf_batch,
                                                        &mut pids,
                                                        &mut local,
                                                    )?;
                                                }
                                            }
                                        }
                                        PageKind::Data | PageKind::DataV5 => {
                                            return Err(AllocError::InvalidChildLevel {
                                                parent: exp_lvl + 1,
                                                child: lvl,
                                            });
                                        }
                                        _ => unreachable!(),
                                    }
                                }
                            }
                        }
                        flush_leaves(&mut leaf_batch, &mut pids, &mut local)?;
                        Ok(())
                    };

                    if let Err(e) = run() {
                        record_err(e);
                    } else {
                        worker_accums.lock().unwrap().push(local);
                    }
                });
            }
        });

        if let Some(err) = first_err.into_inner().unwrap() {
            return Err(err);
        }
        for acc in worker_accums.into_inner().unwrap() {
            total_accum.live_tree_pages += acc.live_tree_pages;
            total_accum.total_entries += acc.total_entries;
            total_accum.phys_leaf_pages += acc.phys_leaf_pages;
            total_accum.phys_branch_pages += acc.phys_branch_pages;
            total_accum.phys_total_entries += acc.phys_total_entries;
            total_accum.phys_physical_bytes += acc.phys_physical_bytes;
            total_accum.phys_logical_bytes += acc.phys_logical_bytes;
            total_accum.phys_occupied_bytes += acc.phys_occupied_bytes;
        }
    }

    // 3. Walk entire free-list chain and record metadata pages + extents into the same bitmap.
    let mut free_list_meta_pages = 0u64;
    let mut free_or_quarantined_pages = 0u64;
    let mut cur = root.free_list_head;
    let mut prev_end = 0u64;
    while !cur.is_null() {
        if cur.id < 2 || cur.id >= root.next_id {
            return Err(AllocError::PageOutOfRange(cur.id, root.next_id));
        }
        if !bitmap_mark_seen(&seen, cur.id) {
            return Err(AllocError::DuplicateOwnership(cur.id));
        }
        let batch = store.read_pages(&[cur.id])?;
        let page = batch.outcomes.into_iter().next().unwrap()?;
        let fl = FreeListPage::decode(&page, Some(cur), root.next_id)?;
        free_list_meta_pages += 1;
        for ext in fl.extents {
            if prev_end > 0 && ext.first_id < prev_end {
                return Err(AllocError::ExtentsNotOrdered(ext.first_id));
            }
            let end = ext.end_id().expect("validated");
            prev_end = end;
            for pid in ext.first_id..end {
                if !bitmap_mark_seen(&seen, pid) {
                    return Err(AllocError::DuplicateOwnership(pid));
                }
            }
            free_or_quarantined_pages += ext.page_count;
        }
        cur = fl.next_page;
    }

    // 4. Verify complete 100% coverage of `[2, root.next_id)` via fast 64-bit word scan.
    let expected_total = root.next_id - 2;
    let mut seen_count = 0u64;
    for (w_idx, w_atomic) in seen.iter().enumerate() {
        let mut word = w_atomic.load(Ordering::Relaxed);
        let base_pid = (w_idx as u64) << 6;
        let mut expected_mask = u64::MAX;
        if w_idx == 0 {
            expected_mask &= !0b11u64; // exclude pages 0 & 1 (RootPage slots)
        }
        let rem = root.next_id.saturating_sub(base_pid);
        if rem < 64 {
            expected_mask &= (1u64 << rem) - 1;
        }
        word &= expected_mask;
        seen_count += word.count_ones() as u64;
        if word != expected_mask {
            let missing_bit = (expected_mask & !word).trailing_zeros() as u64;
            return Err(AllocError::LeakedPage(base_pid + missing_bit, root.next_id));
        }
    }
    debug_assert_eq!(seen_count, expected_total);

    let report = AuditReport {
        next_id: root.next_id,
        live_tree_pages: total_accum.live_tree_pages,
        free_list_meta_pages,
        free_or_quarantined_pages,
        tree_height,
        total_entries: total_accum.total_entries,
    };

    let mut stats = TreeStats {
        height: phys_height,
        leaf_pages: total_accum.phys_leaf_pages,
        branch_pages: total_accum.phys_branch_pages,
        total_entries: total_accum.phys_total_entries,
        physical_bytes: total_accum.phys_physical_bytes,
        logical_bytes: total_accum.phys_logical_bytes,
        avg_fill_factor: 0.0,
    };
    if stats.physical_bytes > 0 {
        stats.avg_fill_factor =
            total_accum.phys_occupied_bytes as f64 / stats.physical_bytes as f64;
    }

    Ok((report, stats))
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Proves `EpochAllocator::alloc_one_with_lifetime` strictly enforces the epoch quarantine
    /// safety invariant (`death_generation <= safe_floor`), never allocates reserved root slots
    /// (`id < FIRST_ORDINARY_PAGE_ID`), and conserves total free/tail page counts across all
    /// symbolic sorted disjoint extent configurations.
    #[kani::proof]
    #[kani::unwind(5)]
    fn kani_epoch_allocator_quarantine_and_page_conservation() {
        let f0: PageId = kani::any();
        let c0: u64 = kani::any();
        let d0: u64 = kani::any();
        kani::assume(f0 >= FIRST_ORDINARY_PAGE_ID && f0 < u64::MAX / 4);
        kani::assume(c0 >= 1 && c0 <= 1_000_000);
        let e0_end = f0 + c0;

        let f1: PageId = kani::any();
        let c1: u64 = kani::any();
        let d1: u64 = kani::any();
        kani::assume(f1 >= e0_end && f1 < u64::MAX / 4);
        kani::assume(c1 >= 1 && c1 <= 1_000_000);
        let e1_end = f1 + c1;

        let next_id: PageId = kani::any();
        kani::assume(next_id >= e1_end && next_id < u64::MAX / 2);

        let ext0 = FreeExtent {
            first_id: f0,
            page_count: c0,
            death_generation: d0,
        };
        let ext1 = FreeExtent {
            first_id: f1,
            page_count: c1,
            death_generation: d1,
        };
        let min_death = d0.min(d1);
        let total_free = c0 + c1;

        let mut alloc = EpochAllocator {
            extents: vec![ext0, ext1],
            next_id,
            free_list_pages: Vec::new(),
            min_death_generation: min_death,
            cursor_safe_floor: u64::MAX,
            cursor_hot_end: 0,
            cursor_hot: 0,
            cursor_cold: 0,
            cursor_any: 0,
            has_zero_extents: false,
            reused_pages: 0,
            tail_allocated_pages: 0,
            tail_reclaimed_pages: 0,
            hot_zone_reused_pages: 0,
            cold_zone_reused_pages: 0,
        };

        let safe_floor: u64 = kani::any();
        let lifetime = if kani::any::<bool>() {
            PageLifetime::Hot
        } else {
            PageLifetime::Cold
        };

        let pid = alloc.alloc_one_with_lifetime(safe_floor, lifetime);

        // 1. Never allocates reserved superblock root slots (0 or 1).
        assert!(pid >= FIRST_ORDINARY_PAGE_ID);

        let had_eligible = d0 <= safe_floor || d1 <= safe_floor;
        if pid == next_id {
            // Tail allocation only happens when NO quarantined extent was eligible.
            assert!(!had_eligible);
            assert_eq!(alloc.next_id(), next_id + 1);
            assert_eq!(alloc.free_and_quarantined_count(), total_free);
            assert_eq!(alloc.tail_allocated_pages(), 1);
            assert_eq!(alloc.reused_pages(), 0);
        } else {
            // Reused page MUST belong to an eligible extent with `death_generation <= safe_floor`!
            assert!(had_eligible);
            assert!(pid < next_id);
            let in_ext0 = pid >= f0 && pid < e0_end;
            let in_ext1 = pid >= f1 && pid < e1_end;
            assert!(in_ext0 || in_ext1);
            if in_ext0 {
                assert!(d0 <= safe_floor);
            }
            if in_ext1 {
                assert!(d1 <= safe_floor);
            }
            assert_eq!(alloc.next_id(), next_id);
            assert_eq!(alloc.free_and_quarantined_count(), total_free - 1);
            assert_eq!(alloc.reused_pages(), 1);
            assert_eq!(alloc.tail_allocated_pages(), 0);
        }
    }
}
