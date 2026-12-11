#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::page::{AlignedPage, KvPageView, PAGE_SIZE, PageId, ParsedBranch};

/// Fast non-cryptographic hasher for internal fixed-size integer cache keys
/// (`(instance_id, page_id, birth_generation)`), avoiding SipHash overhead on hot hits.
#[derive(Clone, Copy, Debug, Default)]
pub struct FastBuildHasher;

pub struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            let v = u64::from_le_bytes(buf);
            self.0 = (self.0 ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0 ^ i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(i as u64);
    }
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(0x517c_c1b7_2722_0a95)
    }
}

/// Identity key for a cached immutable page per ARCHITECTURE.md §4.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub instance_id: u64,
    pub page_id: PageId,
    pub birth_generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueKind {
    Free,
    Small,
    Main,
    PinnedUpper,
}

#[derive(Clone, Copy, Debug)]
struct FrameMeta {
    key: CacheKey,
    level: u8,
    queue: QueueKind,
}

impl Default for FrameMeta {
    fn default() -> Self {
        Self {
            key: CacheKey {
                instance_id: 0,
                page_id: 0,
                birth_generation: 0,
            },
            level: 0,
            queue: QueueKind::Free,
        }
    }
}

struct Shard {
    /// Maximum frame capacity for this shard (frames/metadata grow lazily on demand up to `cap`).
    cap: usize,
    /// Immutable shared pages: zero 4 KiB `memcpy` on reads AND on `Arc<AlignedPage>` admissions.
    frames: Vec<Option<Arc<AlignedPage>>>,
    /// Optional L1-cache-resident `ParsedBranch` materialized for admitted `BranchPage`s (`level >= 1`).
    /// Shared via `Arc` so `PrefixJumpTable` can swizzle hot upper branches with zero copies!
    branches: Vec<Option<Arc<ParsedBranch>>>,
    /// Per-frame 2-bit hit counters (`0..=3`), updated atomically under a shared read lock.
    freqs: Vec<AtomicU8>,
    meta: Vec<FrameMeta>,
    free_slots: Vec<usize>,
    index: HashMap<CacheKey, usize, FastBuildHasher>,
    small: VecDeque<usize>,
    main: VecDeque<usize>,
    /// Dedicated protected FIFO/Clock queue for pinned upper-tree `BranchPage`s (`level >= 1`).
    /// Cold leaf scans (`level == 0`) NEVER evict frames from `pinned_upper`.
    pinned_upper: VecDeque<usize>,
    upper_pin_cap: usize,
    ghost_queue: VecDeque<CacheKey>,
    ghost_set: HashSet<CacheKey, FastBuildHasher>,
    ghost_cap: usize,
    level_counts: [u64; 8],
    hits: AtomicU64,
    misses: AtomicU64,
}

impl Shard {
    fn new(cap: usize, upper_pin_cap: usize) -> Self {
        let ghost_cap = cap;
        // Demand-grow all backing vectors/maps lazily up to `cap` so startup & small working
        // sets commit zero unused RSS!
        Self {
            cap,
            frames: Vec::new(),
            branches: Vec::new(),
            freqs: Vec::new(),
            meta: Vec::new(),
            free_slots: Vec::new(),
            index: HashMap::with_hasher(FastBuildHasher),
            small: VecDeque::new(),
            main: VecDeque::new(),
            pinned_upper: VecDeque::new(),
            upper_pin_cap,
            ghost_queue: VecDeque::new(),
            ghost_set: HashSet::with_hasher(FastBuildHasher),
            ghost_cap,
            level_counts: [0; 8],
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Obtain a free slot by popping recycled slots first, otherwise lazily growing up to `cap`.
    #[inline]
    fn alloc_slot(&mut self) -> Option<usize> {
        if let Some(slot) = self.free_slots.pop() {
            return Some(slot);
        }
        if self.frames.len() < self.cap {
            let slot = self.frames.len();
            self.frames.push(None);
            self.branches.push(None);
            self.freqs.push(AtomicU8::new(0));
            self.meta.push(FrameMeta::default());
            return Some(slot);
        }
        None
    }

    fn release_slot(&mut self, slot: usize, evictions: &AtomicU64) -> usize {
        let old = self.meta[slot];
        self.index.remove(&old.key);
        let lvl = (old.level as usize).min(7);
        self.level_counts[lvl] = self.level_counts[lvl].saturating_sub(1);
        self.meta[slot].queue = QueueKind::Free;
        self.frames[slot] = None;
        self.branches[slot] = None;
        self.freqs[slot].store(0, Ordering::Relaxed);
        evictions.fetch_add(1, Ordering::Relaxed);
        slot
    }

    fn evict_main(&mut self, evictions: &AtomicU64) -> Option<usize> {
        while let Some(slot) = self.main.pop_front() {
            let f = self.freqs[slot].load(Ordering::Relaxed);
            if f > 0 {
                self.freqs[slot].store(f - 1, Ordering::Relaxed);
                self.main.push_back(slot);
            } else {
                return Some(self.release_slot(slot, evictions));
            }
        }
        None
    }

    fn evict_pinned_upper(&mut self, evictions: &AtomicU64) -> Option<usize> {
        // Protect top-level branches (`level >= 2`: `FanOutPage` + L2/L3 — tiny ~1–2k pages even
        // on 500 GB Mainnet!) from EVER being evicted by `level == 1` branch churn on tight `1 GiB`
        // configs: whenever any `level == 1` frame exists in this shard (`level_counts[1] > 0`),
        // strictly skip `level >= 2` frames (guaranteed to terminate in `<= 4 * len` steps because
        // every `level == 1` frame strictly decrements `freq` from `<= 3` to `0` and is evicted!).
        let has_level1 = self.level_counts[1] > 0;
        while let Some(slot) = self.pinned_upper.pop_front() {
            if has_level1 && self.meta[slot].level >= 2 {
                self.pinned_upper.push_back(slot);
                continue;
            }
            let f = self.freqs[slot].load(Ordering::Relaxed);
            if f > 0 {
                self.freqs[slot].store(f - 1, Ordering::Relaxed);
                self.pinned_upper.push_back(slot);
            } else {
                return Some(self.release_slot(slot, evictions));
            }
        }
        None
    }

    fn push_ghost(&mut self, key: CacheKey) {
        if self.ghost_cap == 0 || self.ghost_set.contains(&key) {
            return;
        }
        while self.ghost_queue.len() >= self.ghost_cap {
            if let Some(old) = self.ghost_queue.pop_front() {
                self.ghost_set.remove(&old);
            }
        }
        self.ghost_queue.push_back(key);
        self.ghost_set.insert(key);
    }

    fn evict_small(
        &mut self,
        eff_main_cap: usize,
        evictions: &AtomicU64,
        promotions: &AtomicU64,
    ) -> Option<usize> {
        while let Some(slot) = self.small.pop_front() {
            if self.freqs[slot].load(Ordering::Relaxed) > 0 && eff_main_cap > 0 {
                self.freqs[slot].store(0, Ordering::Relaxed);
                let evicted_main = if self.main.len() >= eff_main_cap {
                    self.evict_main(evictions)
                } else {
                    None
                };
                self.meta[slot].queue = QueueKind::Main;
                self.main.push_back(slot);
                promotions.fetch_add(1, Ordering::Relaxed);
                if let Some(evicted_slot) = evicted_main {
                    return Some(evicted_slot);
                }
            } else {
                let key = self.meta[slot].key;
                let evicted = self.release_slot(slot, evictions);
                self.push_ghost(key);
                return Some(evicted);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn insert(
        &mut self,
        key: CacheKey,
        page: Arc<AlignedPage>,
        parsed_branch: Option<Arc<ParsedBranch>>,
        level: u8,
        evictions: &AtomicU64,
        promotions: &AtomicU64,
        ghost_hits: &AtomicU64,
    ) {
        if let Some(&slot) = self.index.get(&key) {
            let f = self.freqs[slot].load(Ordering::Relaxed);
            if f < 3 {
                self.freqs[slot].store(f + 1, Ordering::Relaxed);
            }
            return;
        }

        let leaf_avail = self.cap.saturating_sub(self.pinned_upper.len());
        let eff_small_cap = if leaf_avail >= 2 {
            (leaf_avail / 10).max(1)
        } else {
            leaf_avail
        };
        let eff_main_cap = leaf_avail.saturating_sub(eff_small_cap);

        // Upper-tree branch page admission (`level >= 1`): admit into protected pinned tier
        // whenever upper-branch pinning is enabled, so cold leaf scans can NEVER evict branches!
        if level >= 1 && self.upper_pin_cap > 0 {
            let slot = if self.pinned_upper.len() >= self.upper_pin_cap {
                self.evict_pinned_upper(evictions)
                    .or_else(|| self.alloc_slot())
                    .or_else(|| self.evict_small(eff_main_cap, evictions, promotions))
                    .or_else(|| self.evict_main(evictions))
            } else {
                self.alloc_slot()
                    .or_else(|| self.evict_small(eff_main_cap, evictions, promotions))
                    .or_else(|| self.evict_main(evictions))
                    .or_else(|| self.evict_pinned_upper(evictions))
            };
            let Some(slot) = slot else {
                return;
            };
            self.frames[slot] = Some(page);
            self.branches[slot] = parsed_branch;
            self.freqs[slot].store(3, Ordering::Relaxed);
            self.meta[slot] = FrameMeta {
                key,
                level,
                queue: QueueKind::PinnedUpper,
            };
            self.pinned_upper.push_back(slot);
            self.index.insert(key, slot);
            let lvl = (level as usize).min(7);
            self.level_counts[lvl] += 1;
            return;
        }

        // Standard S3-FIFO admission for leaf pages (`level == 0`) or unpinned mode.
        let in_ghost = self.ghost_set.remove(&key);
        if in_ghost {
            ghost_hits.fetch_add(1, Ordering::Relaxed);
        }
        let target_main = in_ghost && eff_main_cap > 0;

        // S3-FIFO invariant (SOSP '23): NEVER evict a resident frame while free capacity remains!
        // Only once the shard reaches 100% occupancy (`alloc_slot()` returns `None`) do we evict
        // from `small` (whenever `small.len() >= eff_small_cap`) or `main`.
        let slot = if let Some(free) = self.alloc_slot() {
            Some(free)
        } else if target_main {
            if self.main.len() >= eff_main_cap {
                self.evict_main(evictions)
                    .or_else(|| self.evict_small(eff_main_cap, evictions, promotions))
            } else {
                self.evict_small(eff_main_cap, evictions, promotions)
                    .or_else(|| self.evict_main(evictions))
            }
        } else if self.small.len() >= eff_small_cap && eff_small_cap > 0 {
            self.evict_small(eff_main_cap, evictions, promotions)
                .or_else(|| self.evict_main(evictions))
        } else {
            self.evict_main(evictions)
                .or_else(|| self.evict_small(eff_main_cap, evictions, promotions))
        };

        let Some(slot) = slot else {
            // Only pinned upper pages exist in this tiny shard; do NOT evict pinned branches for a leaf!
            return;
        };

        self.frames[slot] = Some(page);
        self.branches[slot] = parsed_branch;
        self.freqs[slot].store(0, Ordering::Relaxed);
        let queue = if target_main && eff_main_cap > 0 {
            self.main.push_back(slot);
            QueueKind::Main
        } else {
            self.small.push_back(slot);
            QueueKind::Small
        };
        self.meta[slot] = FrameMeta { key, level, queue };
        self.index.insert(key, slot);
        let lvl = (level as usize).min(7);
        self.level_counts[lvl] += 1;
    }

    fn clear(&mut self) {
        self.index.clear();
        self.small.clear();
        self.main.clear();
        self.pinned_upper.clear();
        self.ghost_queue.clear();
        self.ghost_set.clear();
        self.free_slots.clear();
        self.frames.clear();
        self.branches.clear();
        self.freqs.clear();
        self.meta.clear();
        self.level_counts = [0; 8];
    }
}

/// Telemetry snapshot for `S3FifoPageCache`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub budget_bytes: usize,
    pub capacity_frames: usize,
    pub resident_frames: usize,
    pub pinned_upper_frames: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub promotions: u64,
    pub ghost_hits: u64,
    pub resident_by_level: [u64; 8],
}

/// Fixed-budget sharded, read-mostly, zero-copy S3-FIFO page cache with pinned upper-branch
/// protection.
///
/// - **Zero-copy hits:** Pages are stored as immutable `Arc<AlignedPage>`, avoiding 4 KiB
///   `memcpy` on cache hits and on `Arc`-owned disk admissions.
/// - **Concurrent readers (`RwLock` + saturated `AtomicU8`):** All reader threads access the
///   root and internal `BranchPage`s concurrently under shared read locks with read-before-write
///   frequency counters (eliminating cache-line ping-pong across 16+ cores).
/// - **Pinned upper-branch tier:** `BranchPage`s (`level >= 1`) are protected from cold leaf
///   eviction while letting 100% of unused upper capacity serve leaves.
pub struct S3FifoPageCache {
    shards: Vec<RwLock<Shard>>,
    budget_bytes: usize,
    capacity_frames: usize,
    pin_upper_branches: bool,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    promotions: AtomicU64,
    ghost_hits: AtomicU64,
}

/// Conservative per-frame memory overhead (page + Arc + meta + HashMap + queues + ghost key).
const BYTES_PER_FRAME_BUDGET: usize = PAGE_SIZE + 256;

impl S3FifoPageCache {
    /// Construct a cache with upper-branch pinning enabled by default.
    pub fn new(cache_bytes: usize) -> Self {
        Self::with_options(cache_bytes, true)
    }

    pub fn with_options(cache_bytes: usize, pin_upper_branches: bool) -> Self {
        let total_frames = cache_bytes / BYTES_PER_FRAME_BUDGET;
        if total_frames == 0 {
            return Self {
                shards: Vec::new(),
                budget_bytes: cache_bytes,
                capacity_frames: 0,
                pin_upper_branches,
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                evictions: AtomicU64::new(0),
                promotions: AtomicU64::new(0),
                ghost_hits: AtomicU64::new(0),
            };
        }

        let shard_count = if total_frames >= 4_096 {
            128
        } else if total_frames >= 256 {
            64
        } else if total_frames >= 64 {
            16
        } else if total_frames >= 16 {
            4
        } else {
            1
        };

        // Milestone 9 / 10 / 16 (`H = 5` 500 GB Mainnet + Format v4 dual-tree branch pinning):
        // Full 496 GiB Ethereum Mainnet Format v4 (`159.01 GiB`) holds ~230k–295k branch pages
        // across `physical_root` + `merkle_root`. Scaling `upper_pin_cap` to `87.5%` (`7/8`) when
        // `cache_bytes >= 512 MiB` gives `1 GiB` hybrid (`1,016 MiB`) configs `~214k` pinned
        // branch frames (`~877 MiB`, pinning virtually all touched Format v4 branches!) while
        // still protecting `12.5%` (`~125 MiB` = `30.6k` frames) for hot leaves — and unused pin
        // slots remain 100% available to leaf pages (zero wasted RAM). Caches `< 512 MiB` keep `50%`.
        let high_pin_ratio = cache_bytes >= 512 * 1024 * 1024;
        let base = total_frames / shard_count;
        let rem = total_frames % shard_count;
        let mut shards = Vec::with_capacity(shard_count);
        for i in 0..shard_count {
            let cap = base + usize::from(i < rem);
            let upper_pin_cap = if pin_upper_branches && cap >= 2 {
                if high_pin_ratio {
                    ((cap * 7) / 8).max(1)
                } else {
                    (cap / 2).max(1)
                }
            } else {
                0
            };
            shards.push(RwLock::new(Shard::new(cap, upper_pin_cap)));
        }

        Self {
            shards,
            budget_bytes: cache_bytes,
            capacity_frames: total_frames,
            pin_upper_branches,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            promotions: AtomicU64::new(0),
            ghost_hits: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn capacity_frames(&self) -> usize {
        self.capacity_frames
    }

    #[inline]
    pub fn pin_upper_branches(&self) -> bool {
        self.pin_upper_branches
    }

    /// Aggregate maximum number of frames protected for upper-tree `BranchPage`s (`level >= 1`).
    pub fn upper_pin_capacity_frames(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.read().unwrap().upper_pin_cap)
            .sum()
    }

    #[inline]
    fn shard_idx(&self, key: CacheKey) -> usize {
        let mut h = key.page_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= key.birth_generation.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= key.instance_id;
        ((h ^ (h >> 32)) as usize) & (self.shards.len() - 1)
    }

    /// Check whether a page is currently resident without modifying hit/miss counters.
    #[inline]
    pub fn contains(&self, key: CacheKey) -> bool {
        if self.shards.is_empty() {
            return false;
        }
        let shard = self.shards[self.shard_idx(key)].read().unwrap();
        shard.index.contains_key(&key)
    }

    /// Zero-copy cache probe returning a shared `Arc<AlignedPage>` under a shared read lock.
    #[inline]
    pub fn get(&self, key: CacheKey) -> Option<Arc<AlignedPage>> {
        if self.shards.is_empty() {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let shard = self.shards[self.shard_idx(key)].read().unwrap();
        if let Some(&slot) = shard.index.get(&key)
            && let Some(ref page) = shard.frames[slot]
        {
            let cur = shard.freqs[slot].load(Ordering::Relaxed);
            if cur < 3 {
                shard.freqs[slot].store(cur + 1, Ordering::Relaxed);
            }
            shard.hits.fetch_add(1, Ordering::Relaxed);
            return Some(Arc::clone(page));
        }
        shard.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Probe the cache and run `f(&AlignedPage)` under a shared read lock (zero copy,
    /// concurrent across all reader threads even on the exact same root/branch page).
    #[inline]
    pub fn get_with<T, F>(&self, key: CacheKey, f: F) -> Option<T>
    where
        F: FnOnce(&AlignedPage) -> T,
    {
        if self.shards.is_empty() {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let shard = self.shards[self.shard_idx(key)].read().unwrap();
        if let Some(&slot) = shard.index.get(&key)
            && let Some(ref page) = shard.frames[slot]
        {
            // Read-before-write avoids cache-line dirtying on hot saturated root/branch pages.
            let cur = shard.freqs[slot].load(Ordering::Relaxed);
            if cur < 3 {
                shard.freqs[slot].store(cur + 1, Ordering::Relaxed);
            }
            shard.hits.fetch_add(1, Ordering::Relaxed);
            return Some(f(page));
        }
        shard.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Probe the cache and run `f(&AlignedPage, Option<&ParsedBranch>)` under a shared read lock.
    /// Cached `BranchPage`s provide a pre-parsed L1-resident routing index, bypassing header
    /// parsing and page-directory reads completely.
    #[inline]
    pub fn get_with_branch<T, F>(&self, key: CacheKey, f: F) -> Option<T>
    where
        F: FnOnce(&AlignedPage, Option<&ParsedBranch>) -> T,
    {
        if self.shards.is_empty() {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let shard = self.shards[self.shard_idx(key)].read().unwrap();
        if let Some(&slot) = shard.index.get(&key)
            && let Some(ref page) = shard.frames[slot]
        {
            let cur = shard.freqs[slot].load(Ordering::Relaxed);
            if cur < 3 {
                shard.freqs[slot].store(cur + 1, Ordering::Relaxed);
            }
            shard.hits.fetch_add(1, Ordering::Relaxed);
            return Some(f(page, shard.branches[slot].as_deref()));
        }
        shard.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Non-stat-mutating zero-copy fetch of `(Arc<AlignedPage>, Option<Arc<ParsedBranch>>)` for
    /// LeanStore-style lock-free upper-branch pointer swizzling inside `PrefixJumpTable`.
    #[inline]
    pub fn get_arc_and_branch(
        &self,
        key: CacheKey,
    ) -> Option<(Arc<AlignedPage>, Option<Arc<ParsedBranch>>)> {
        if self.shards.is_empty() {
            return None;
        }
        let shard = self.shards[self.shard_idx(key)].read().unwrap();
        let &slot = shard.index.get(&key)?;
        let page = shard.frames[slot].as_ref()?;
        Some((Arc::clone(page), shard.branches[slot].clone()))
    }

    /// Zero-copy admission of a verified committed `Arc<AlignedPage>` with its tree level.
    pub fn insert_arc(&self, key: CacheKey, page: Arc<AlignedPage>, level: u8) {
        if self.shards.is_empty() {
            return;
        }
        // Materialize L1-resident `ParsedBranch` outside the shard write lock for `level >= 1`.
        let parsed_branch = if level >= 1 {
            KvPageView::from_verified_cached(&page)
                .ok()
                .and_then(|v| v.to_parsed_branch())
                .map(Arc::new)
        } else {
            None
        };
        let mut shard = self.shards[self.shard_idx(key)].write().unwrap();
        shard.insert(
            key,
            page,
            parsed_branch,
            level,
            &self.evictions,
            &self.promotions,
            &self.ghost_hits,
        );
    }

    /// Admit a verified committed page with its tree level (`0` = data, `>=1` = branch).
    pub fn insert(&self, key: CacheKey, page: &AlignedPage, level: u8) {
        if self.shards.is_empty() {
            return;
        }
        self.insert_arc(key, Arc::new(page.clone()), level);
    }

    /// Clear all cached pages (useful for cold-cache benchmarks).
    pub fn clear(&self) {
        for shard in &self.shards {
            shard.write().unwrap().clear();
        }
    }

    /// Reset telemetry counters without clearing cached frames.
    pub fn reset_stats(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
        for shard in &self.shards {
            let s = shard.read().unwrap();
            s.hits.store(0, Ordering::Relaxed);
            s.misses.store(0, Ordering::Relaxed);
        }
        self.evictions.store(0, Ordering::Relaxed);
        self.promotions.store(0, Ordering::Relaxed);
        self.ghost_hits.store(0, Ordering::Relaxed);
    }

    pub fn stats(&self) -> CacheStats {
        let mut resident_frames = 0usize;
        let mut pinned_upper_frames = 0usize;
        let mut resident_by_level = [0u64; 8];
        let mut hits = self.hits.load(Ordering::Relaxed);
        let mut misses = self.misses.load(Ordering::Relaxed);
        for shard in &self.shards {
            let s = shard.read().unwrap();
            resident_frames += s.index.len();
            pinned_upper_frames += s.pinned_upper.len();
            hits += s.hits.load(Ordering::Relaxed);
            misses += s.misses.load(Ordering::Relaxed);
            for (dst, src) in resident_by_level.iter_mut().zip(s.level_counts.iter()) {
                *dst += *src;
            }
        }
        CacheStats {
            budget_bytes: self.budget_bytes,
            capacity_frames: self.capacity_frames,
            resident_frames,
            pinned_upper_frames,
            hits,
            misses,
            evictions: self.evictions.load(Ordering::Relaxed),
            promotions: self.promotions.load(Ordering::Relaxed),
            ghost_hits: self.ghost_hits.load(Ordering::Relaxed),
            resident_by_level,
        }
    }
}
