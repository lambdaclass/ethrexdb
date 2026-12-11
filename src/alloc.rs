#![forbid(unsafe_code)]

use std::collections::HashSet;

use thiserror::Error;

use crate::io::{IoError, PageStore};
use crate::page::{
    AlignedPage, FanOutPageView, FreeExtent, FreeListPage, KvPageView, MAX_EXTENTS_PER_PAGE,
    PageError, PageId, PageKind, PageRef, RootPage, page_kind_fast,
};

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
    /// Fresh allocator starting after root slots (`next_id = 2`).
    pub fn new(next_id: PageId) -> Self {
        Self {
            extents: Vec::new(),
            next_id: next_id.max(2),
            free_list_pages: Vec::new(),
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

        Ok(Self {
            extents,
            next_id: root.next_id,
            free_list_pages,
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

    /// Debit the first page from `self.extents[idx]`, removing the extent if exhausted.
    #[inline]
    fn debit_extent_start(&mut self, idx: usize) -> PageId {
        let id = self.extents[idx].first_id;
        self.extents[idx].first_id += 1;
        self.extents[idx].page_count -= 1;
        if self.extents[idx].page_count == 0 {
            self.extents.remove(idx);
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
    pub fn alloc_one_with_lifetime(&mut self, safe_floor: u64, lifetime: PageLifetime) -> PageId {
        let hot_end = self.hot_zone_end();
        if hot_end > 2 {
            match lifetime {
                PageLifetime::Hot => {
                    for idx in 0..self.extents.len() {
                        if self.extents[idx].first_id >= hot_end {
                            break;
                        }
                        if self.extents[idx].death_generation <= safe_floor {
                            self.hot_zone_reused_pages += 1;
                            return self.debit_extent_start(idx);
                        }
                    }
                }
                PageLifetime::Cold => {
                    let start_idx = self.extents.partition_point(|e| e.first_id < hot_end);
                    for idx in start_idx..self.extents.len() {
                        if self.extents[idx].death_generation <= safe_floor {
                            self.cold_zone_reused_pages += 1;
                            return self.debit_extent_start(idx);
                        }
                    }
                }
            }
        }
        self.alloc_one(safe_floor)
    }

    /// Lowest `PageId` currently available for reuse (`death_generation <= safe_floor`), used by
    /// online compaction to relocate stranded high-ID tail pages down into low free holes.
    pub fn lowest_eligible_free_id(&self, safe_floor: u64) -> Option<PageId> {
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
    /// (`death_generation <= safe_floor`) or extending `next_id`.
    pub fn alloc_one(&mut self, safe_floor: u64) -> PageId {
        for idx in 0..self.extents.len() {
            if self.extents[idx].death_generation <= safe_floor {
                let id = self.extents[idx].first_id;
                self.extents[idx].first_id += 1;
                self.extents[idx].page_count -= 1;
                if self.extents[idx].page_count == 0 {
                    self.extents.remove(idx);
                }
                self.reused_pages += 1;
                return id;
            }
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

    fn coalesce(&mut self) {
        if self.extents.len() <= 1 {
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
pub fn audit_partition(store: &dyn PageStore, root: &RootPage) -> Result<AuditReport, AllocError> {
    let mut seen: HashSet<PageId> = HashSet::new();
    let mut live_tree_pages = 0u64;
    let mut total_entries = 0u64;
    let mut tree_height = 0u8;

    // 1. Walk entire live tree from physical_root (and dedicated merkle_root in Format v4).
    let mut stack: Vec<(PageRef, Option<u8>)> = vec![(root.physical_root, None)];
    if !root.merkle_root.is_null() {
        stack.push((root.merkle_root, None));
    }
    while let Some((page_ref, expected_level)) = stack.pop() {
        if page_ref.id < 2 || page_ref.id >= root.next_id {
            return Err(AllocError::PageOutOfRange(page_ref.id, root.next_id));
        }
        if !seen.insert(page_ref.id) {
            return Err(AllocError::DuplicateOwnership(page_ref.id));
        }
        let batch = store.read_pages(&[page_ref.id])?;
        let page = batch.outcomes.into_iter().next().unwrap()?;
        if page_kind_fast(&page) == Some(PageKind::FanOut) {
            let fview = FanOutPageView::decode(&page, Some(page_ref), Some(root.next_id))?;
            let lvl = fview.header.tree_level;
            if let Some(exp) = expected_level {
                if lvl != exp {
                    return Err(AllocError::InvalidChildLevel {
                        parent: exp + 1,
                        child: lvl,
                    });
                }
            } else {
                tree_height = tree_height.max(lvl + 1);
            }
            live_tree_pages += 1;
            for (_, child_ref, child_lvl) in fview.iter_non_null() {
                stack.push((child_ref, Some(child_lvl)));
            }
            continue;
        }
        let view = KvPageView::decode(&page, Some(page_ref), None, Some(root.next_id))?;
        let lvl = view.header.tree_level;
        if let Some(exp) = expected_level {
            if lvl != exp {
                return Err(AllocError::InvalidChildLevel {
                    parent: exp + 1,
                    child: lvl,
                });
            }
        } else {
            tree_height = tree_height.max(lvl + 1);
        }
        live_tree_pages += 1;
        match view.header.kind {
            PageKind::Data | PageKind::DataV5 => {
                total_entries += view.len() as u64;
            }
            PageKind::Branch | PageKind::BranchV3 => {
                let child_lvl = lvl - 1;
                stack.push((view.header.aux_ref, Some(child_lvl)));
                for i in 0..view.len() {
                    stack.push((view.child_ref_at(i), Some(child_lvl)));
                }
            }
            _ => unreachable!(),
        }
    }

    // 2. Walk entire free-list chain and record metadata pages + extents.
    let mut free_list_meta_pages = 0u64;
    let mut free_or_quarantined_pages = 0u64;
    let mut cur = root.free_list_head;
    let mut prev_end = 0u64;
    while !cur.is_null() {
        if cur.id < 2 || cur.id >= root.next_id {
            return Err(AllocError::PageOutOfRange(cur.id, root.next_id));
        }
        if !seen.insert(cur.id) {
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
                if !seen.insert(pid) {
                    return Err(AllocError::DuplicateOwnership(pid));
                }
            }
            free_or_quarantined_pages += ext.page_count;
        }
        cur = fl.next_page;
    }

    // 3. Verify complete coverage of [2, next_id).
    let expected_total = root.next_id - 2;
    if seen.len() as u64 != expected_total {
        for pid in 2..root.next_id {
            if !seen.contains(&pid) {
                return Err(AllocError::LeakedPage(pid, root.next_id));
            }
        }
    }

    Ok(AuditReport {
        next_id: root.next_id,
        live_tree_pages,
        free_list_meta_pages,
        free_or_quarantined_pages,
        tree_height,
        total_entries,
    })
}
