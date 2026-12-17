#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use arc_swap::ArcSwapOption;

use crate::page::{AlignedPage, KvPageView, PAGE_SIZE, PageId, ParsedBranch};

const COUNTER_STRIPES: usize = 32;

/// 64-byte cache-line-aligned atomic counter eliminating cross-core MESI false sharing.
#[repr(align(64))]
#[derive(Debug, Default)]
struct CachePaddedAtomicU64(AtomicU64);

/// Lock-free 32-stripe thread-local-indexed counter with ZERO cross-core cache-line bouncing on
/// 16–32 core read hot paths (`S3FifoPageCache` & `HotRowCache`).
#[derive(Debug)]
pub(crate) struct StripedCounter {
    stripes: Box<[CachePaddedAtomicU64]>,
}

impl Default for StripedCounter {
    fn default() -> Self {
        Self::new()
    }
}

impl StripedCounter {
    pub(crate) fn new() -> Self {
        let stripes = (0..COUNTER_STRIPES)
            .map(|_| CachePaddedAtomicU64(AtomicU64::new(0)))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self { stripes }
    }

    /// Zero-allocation counter for disabled caches (`0 B` heap footprint).
    pub(crate) fn empty() -> Self {
        Self {
            stripes: Box::new([]),
        }
    }

    #[inline]
    pub(crate) fn inc(&self) {
        if self.stripes.is_empty() {
            return;
        }
        let idx = POOL_SHARD_HINT.with(|h| *h) & (COUNTER_STRIPES - 1);
        self.stripes[idx].0.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn add(&self, n: u64) {
        if n == 0 || self.stripes.is_empty() {
            return;
        }
        let idx = POOL_SHARD_HINT.with(|h| *h) & (COUNTER_STRIPES - 1);
        self.stripes[idx].0.fetch_add(n, Ordering::Relaxed);
    }

    pub(crate) fn load(&self) -> u64 {
        self.stripes
            .iter()
            .map(|s| s.0.load(Ordering::Relaxed))
            .sum()
    }

    pub(crate) fn reset(&self) {
        for s in self.stripes.iter() {
            s.0.store(0, Ordering::Relaxed);
        }
    }
}

pub type UpperPinEntry = (Arc<AlignedPage>, Option<Arc<ParsedBranch>>);
type UpperPinMap = HashMap<CacheKey, UpperPinEntry, FastBuildHasher>;

/// Milestone 24: Immutable, lock-free read-mostly snapshot of cached `level >= 2` upper-tree
/// pages (`FanOutPage` + L2/L3 `BranchV3` — only `~1,500–2,000` pages = `~6–8 MiB` on 130.57 GiB
/// Mainnet!), allowing concurrent 16-core lookups to descend top tree levels with **0 `RwLock`
/// acquisitions, 0 `HashMap` shard locks, and 0 atomic writes**!
pub struct UpperTreePinSnapshot {
    entries: UpperPinMap,
}

impl UpperTreePinSnapshot {
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn get(&self, key: &CacheKey) -> Option<&UpperPinEntry> {
        self.entries.get(key)
    }
}

const FRAME_POOL_SHARDS: usize = 64;
static NEXT_POOL_SHARD_TID: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static POOL_SHARD_HINT: usize = NEXT_POOL_SHARD_TID.fetch_add(1, Ordering::Relaxed);
}

/// Telemetry snapshot for [`PageFramePool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageFramePoolStats {
    pub max_frames: usize,
    pub available_frames: usize,
    pub preallocated_frames: u64,
    pub pops: u64,
    pub recycles: u64,
}

/// Sharded, 100% safe (`#![forbid(unsafe_code)]`) pool of pre-faulted, uniquely-owned
/// `Arc<AlignedPage>` buffers.
///
/// Eliminates cold-ramp minor page-fault storms (e.g., `+276k` virgin `Arc<AlignedPage>` heap
/// allocations under 16-thread `mmap_lock` contention on `2 GiB+` `O_DIRECT` page caches) AND
/// steady-state `malloc`/`free` churn on S3-FIFO evictions.
pub struct PageFramePool {
    shards: Box<[Mutex<Vec<Arc<AlignedPage>>>]>,
    max_frames: usize,
    available: AtomicUsize,
    preallocated: AtomicU64,
    pops: AtomicU64,
    recycles: AtomicU64,
}

impl PageFramePool {
    /// Create an empty `PageFramePool` capped at `max_frames` pooled `Arc<AlignedPage>` buffers.
    pub fn new(max_frames: usize) -> Self {
        let shards = (0..FRAME_POOL_SHARDS)
            .map(|_| Mutex::new(Vec::new()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            shards,
            max_frames,
            available: AtomicUsize::new(0),
            preallocated: AtomicU64::new(0),
            pops: AtomicU64::new(0),
            recycles: AtomicU64::new(0),
        }
    }

    /// Pre-allocate and pre-touch up to `count` (clamped to `max_frames`) `Arc<AlignedPage>`
    /// buffers in parallel across up to 16 threads so physical OS pages are faulted at open time
    /// instead of during live block execution.
    pub fn preallocate(&self, count: usize) {
        let cur = self.available.load(Ordering::Relaxed);
        let target = count.min(self.max_frames).saturating_sub(cur);
        if target == 0 {
            return;
        }
        let threads = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .clamp(1, 16)
            .min(FRAME_POOL_SHARDS)
            .min(target);
        let base = target / FRAME_POOL_SHARDS;
        let rem = target % FRAME_POOL_SHARDS;

        std::thread::scope(|s| {
            for t in 0..threads {
                s.spawn(move || {
                    let mut local_added = 0usize;
                    let mut shard_idx = t;
                    while shard_idx < FRAME_POOL_SHARDS {
                        let want = base + usize::from(shard_idx < rem);
                        if want > 0 {
                            let mut batch = Vec::with_capacity(want);
                            for _ in 0..want {
                                let mut page = Arc::new(AlignedPage::zeroed());
                                // Touch first and last byte so the physical frame is faulted in
                                // immediately (avoiding lazy zero-page CoW faults on first read).
                                if let Some(inner) = Arc::get_mut(&mut page) {
                                    inner.0[0] = 0;
                                    inner.0[PAGE_SIZE - 1] = 0;
                                    std::hint::black_box(inner.0[0]);
                                }
                                batch.push(page);
                            }
                            let mut guard = self.shards[shard_idx].lock().unwrap();
                            guard.extend(batch);
                            local_added += want;
                        }
                        shard_idx += threads;
                    }
                    if local_added > 0 {
                        self.available.fetch_add(local_added, Ordering::Relaxed);
                        self.preallocated
                            .fetch_add(local_added as u64, Ordering::Relaxed);
                    }
                });
            }
        });
    }

    /// Pop a uniquely-owned (`Arc::get_mut` guaranteed `Some`), already-faulted `Arc<AlignedPage>`
    /// from the pool. Fast-paths to a single relaxed atomic load when empty.
    #[inline]
    pub fn pop(&self) -> Option<Arc<AlignedPage>> {
        if self.available.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let start = POOL_SHARD_HINT.with(|h| *h) & (FRAME_POOL_SHARDS - 1);
        for offset in 0..FRAME_POOL_SHARDS {
            let idx = (start + offset) & (FRAME_POOL_SHARDS - 1);
            if let Ok(mut guard) = self.shards[idx].try_lock()
                && let Some(mut page) = guard.pop()
            {
                self.available.fetch_sub(1, Ordering::Relaxed);
                if Arc::get_mut(&mut page).is_some() {
                    self.pops.fetch_add(1, Ordering::Relaxed);
                    return Some(page);
                }
            }
            if offset >= 3 && self.available.load(Ordering::Relaxed) == 0 {
                break;
            }
        }
        None
    }

    /// Recycle a sole-owner evicted `Arc<AlignedPage>` back into the pool if under `max_frames`.
    /// Shared pages (`strong_count > 1`) or contended/full pools simply drop the reference cleanly.
    #[inline]
    pub fn push(&self, mut page: Arc<AlignedPage>) {
        if self.max_frames == 0 || self.available.load(Ordering::Relaxed) >= self.max_frames {
            return;
        }
        if Arc::get_mut(&mut page).is_none() {
            return;
        }
        let start = POOL_SHARD_HINT.with(|h| *h) & (FRAME_POOL_SHARDS - 1);
        for offset in 0..2 {
            let idx = (start + offset) & (FRAME_POOL_SHARDS - 1);
            if let Ok(mut guard) = self.shards[idx].try_lock() {
                // Re-check cap inside lock to keep total pooled frames closely bounded.
                if self.available.load(Ordering::Relaxed) < self.max_frames {
                    guard.push(page);
                    self.available.fetch_add(1, Ordering::Relaxed);
                    self.recycles.fetch_add(1, Ordering::Relaxed);
                }
                return;
            }
        }
    }

    /// Snapshot pool telemetry counters.
    pub fn stats(&self) -> PageFramePoolStats {
        PageFramePoolStats {
            max_frames: self.max_frames,
            available_frames: self.available.load(Ordering::Relaxed),
            preallocated_frames: self.preallocated.load(Ordering::Relaxed),
            pops: self.pops.load(Ordering::Relaxed),
            recycles: self.recycles.load(Ordering::Relaxed),
        }
    }
}

/// Fast keyed non-cryptographic hasher for internal cache and update maps (`folded_mul` / wyhash
/// style 128-bit folded multiply keyed with a per-process OS-CSPRNG 128-bit seed, avoiding SipHash
/// overhead while preventing seed-independent multiword collisions).
#[derive(Clone, Copy, Debug, Default)]
pub struct FastBuildHasher;

pub struct FastHasher {
    state: u64,
    key: u64,
}

#[inline(always)]
fn folded_mul(a: u64, b: u64) -> u64 {
    let r = u128::from(a).wrapping_mul(u128::from(b));
    (r as u64) ^ ((r >> 64) as u64)
}

impl FastHasher {
    #[inline(always)]
    fn mix_word(&mut self, v: u64) {
        self.state = folded_mul(self.state ^ v, self.key);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        folded_mul(self.state, self.key ^ 0xbf58_476d_1ce4_e5b9)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.mix_word(u64::from_le_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rem.len()].copy_from_slice(rem);
            self.mix_word(u64::from_le_bytes(buf));
        }
        // Mix byte length so distinct trailing-zero slices cannot collide.
        self.mix_word(bytes.len() as u64);
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix_word(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix_word(i);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix_word(i as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix_word(i as u64);
    }
}

/// Per-process OS-CSPRNG 128-bit `(state, key)` seed pair for [`FastBuildHasher`].
static FAST_HASHER_SEEDS: OnceLock<[u64; 2]> = OnceLock::new();

#[inline]
pub(crate) fn fast_hasher_seeds() -> [u64; 2] {
    *FAST_HASHER_SEEDS.get_or_init(|| {
        let [k0, k1] = crate::storage_filter::os_random_seed_pair();
        let s0 = k0 ^ 0x517c_c1b7_2722_0a95;
        // Odd non-zero multiplier preserves full bijectivity in low bits while 128-bit folding
        // spreads high-bit differences across all 64 bits.
        let s1 = (k1 ^ 0x9e37_79b9_7f4a_7c15) | 1;
        [if s0 == 0 { 0x517c_c1b7_2722_0a95 } else { s0 }, s1]
    })
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        let [state, key] = fast_hasher_seeds();
        FastHasher { state, key }
    }
}

/// Identity key for a cached immutable page per ARCHITECTURE.md §4.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub instance_id: u64,
    pub page_id: PageId,
    pub birth_generation: u64,
}

#[inline]
fn bump_freq_saturating(freq: &AtomicU8) {
    let mut cur = freq.load(Ordering::Relaxed);
    while cur < 3 {
        match freq.compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueKind {
    Free,
    Small,
    Main,
    PinnedUpper,
    /// Milestone 31: Format v6 pinned `merkle_root` leaf (`level == 0`) with dedicated O(1)
    /// Clock-LRU queue, immune to `physical_root` flat-leaf scans and `level >= 2` safe.
    PinnedLeaf,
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
    /// Cold `physical_root` leaf scans (`level == 0`) NEVER evict frames from `pinned_upper`.
    pinned_upper: VecDeque<usize>,
    /// Exact count of `level == 1` frames currently resident in `pinned_upper` (distinct from
    /// `level_counts[1]`, which also counts `level == 1` frames that fell through to S3-FIFO).
    pinned_level1: usize,
    /// Milestone 31: Dedicated O(1) Clock-LRU queue for Format v6 pinned `merkle_root` leaves
    /// (`level == 0`). Shares `upper_pin_cap` with `pinned_upper`, guarantees a `25%` floor
    /// (`pinned_leaf_floor`) against retired CoW branch generations (reclaiming only `level == 1`
    /// branches, never `level >= 2`), and leaves `100%` of `upper_pin_cap` to branches on v1–v5!
    pinned_leaves: VecDeque<usize>,
    upper_pin_cap: usize,
    pinned_leaf_floor: usize,
    ghost_queue: VecDeque<CacheKey>,
    ghost_set: HashSet<CacheKey, FastBuildHasher>,
    ghost_cap: usize,
    level_counts: [u64; 8],
}

/// Upper cache-budget threshold (`2 GiB`) below which attaching `.lidx` lowers `upper_pin_cap`
/// from `7/8` (`87.5%`) / `1/2` (`50%`) to `3/8` (`37.5%`) so hot `L0` flat leaves get `62.5%`
/// of cache capacity without evicting `L2+` branches or Format v6 pinned `merkle_root` leaves.
pub const LIDX_LOWER_PIN_THRESHOLD_BYTES: usize = 2 * 1024 * 1024 * 1024;

#[inline]
fn compute_upper_pin_cap(
    cap: usize,
    budget_bytes: usize,
    pin_upper_branches: bool,
    lidx_active: bool,
) -> usize {
    if !pin_upper_branches || cap < 2 {
        return 0;
    }
    if lidx_active && budget_bytes < LIDX_LOWER_PIN_THRESHOLD_BYTES {
        ((cap * 3) / 8).max(1)
    } else if budget_bytes >= 512 * 1024 * 1024 {
        ((cap * 7) / 8).max(1)
    } else {
        (cap / 2).max(1)
    }
}

impl Shard {
    fn new(cap: usize, upper_pin_cap: usize, preallocate: bool) -> Self {
        let ghost_cap = cap;
        let pinned_leaf_floor = upper_pin_cap / 4;
        if preallocate {
            let mut frames = Vec::with_capacity(cap);
            frames.resize_with(cap, || None);
            let mut branches = Vec::with_capacity(cap);
            branches.resize_with(cap, || None);
            let mut freqs = Vec::with_capacity(cap);
            freqs.resize_with(cap, || AtomicU8::new(0));
            let mut meta = Vec::with_capacity(cap);
            meta.resize_with(cap, FrameMeta::default);
            let mut free_slots = Vec::with_capacity(cap);
            for slot in (0..cap).rev() {
                free_slots.push(slot);
            }
            let leaf_avail = cap.saturating_sub(upper_pin_cap);
            let small_cap = (leaf_avail / 10).max(1);
            let main_cap = leaf_avail.saturating_sub(small_cap);
            return Self {
                cap,
                frames,
                branches,
                freqs,
                meta,
                free_slots,
                index: HashMap::with_capacity_and_hasher(cap, FastBuildHasher),
                small: VecDeque::with_capacity(small_cap),
                main: VecDeque::with_capacity(main_cap),
                pinned_upper: VecDeque::with_capacity(upper_pin_cap),
                pinned_level1: 0,
                pinned_leaves: VecDeque::new(),
                upper_pin_cap,
                pinned_leaf_floor,
                ghost_queue: VecDeque::with_capacity(ghost_cap),
                ghost_set: HashSet::with_capacity_and_hasher(ghost_cap, FastBuildHasher),
                ghost_cap,
                level_counts: [0; 8],
            };
        }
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
            pinned_level1: 0,
            pinned_leaves: VecDeque::new(),
            upper_pin_cap,
            pinned_leaf_floor,
            ghost_queue: VecDeque::new(),
            ghost_set: HashSet::with_hasher(FastBuildHasher),
            ghost_cap,
            level_counts: [0; 8],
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

    fn release_slot(
        &mut self,
        slot: usize,
        evictions: &AtomicU64,
    ) -> (usize, Option<Arc<AlignedPage>>) {
        let old = self.meta[slot];
        self.index.remove(&old.key);
        let lvl = (old.level as usize).min(7);
        self.level_counts[lvl] = self.level_counts[lvl].saturating_sub(1);
        if old.queue == QueueKind::PinnedUpper && old.level == 1 {
            self.pinned_level1 = self.pinned_level1.saturating_sub(1);
        }
        self.meta[slot].queue = QueueKind::Free;
        let evicted_page = self.frames[slot].take();
        self.branches[slot] = None;
        self.freqs[slot].store(0, Ordering::Relaxed);
        evictions.fetch_add(1, Ordering::Relaxed);
        (slot, evicted_page)
    }

    fn evict_main(&mut self, evictions: &AtomicU64) -> Option<(usize, Option<Arc<AlignedPage>>)> {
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

    #[inline]
    fn pinned_total(&self) -> usize {
        self.pinned_upper.len() + self.pinned_leaves.len()
    }

    fn evict_pinned_leaf(
        &mut self,
        evictions: &AtomicU64,
    ) -> Option<(usize, Option<Arc<AlignedPage>>)> {
        while let Some(slot) = self.pinned_leaves.pop_front() {
            let f = self.freqs[slot].load(Ordering::Relaxed);
            if f > 0 {
                self.freqs[slot].store(f - 1, Ordering::Relaxed);
                self.pinned_leaves.push_back(slot);
            } else {
                return Some(self.release_slot(slot, evictions));
            }
        }
        None
    }

    fn evict_pinned_upper(
        &mut self,
        evictions: &AtomicU64,
        allow_evict_l2_plus: bool,
    ) -> Option<(usize, Option<Arc<AlignedPage>>)> {
        // Protect top-level branches (`level >= 2`: `FanOutPage` + L2/L3 — tiny ~1–2k pages even
        // on 500 GB Mainnet!) from EVER being evicted by `level == 1` branch churn on tight `1 GiB`
        // configs:
        // - If `level_counts[1] > 0`, strictly skip `level >= 2` frames (guaranteed to terminate
        //   in `<= 4 * len` steps because every `level == 1` frame decrements `freq` to `0`).
        // - If `level_counts[1] == 0` and `!allow_evict_l2_plus` (incoming `level == 1` or
        //   `pinned_leaf` or cap trim), refuse to evict `level >= 2` and return `None`!
        let has_level1 = self.pinned_level1 > 0;
        if !has_level1 && !allow_evict_l2_plus {
            return None;
        }
        let mut max_steps = self.pinned_upper.len().saturating_mul(4).saturating_add(1);
        while max_steps > 0
            && let Some(slot) = self.pinned_upper.pop_front()
        {
            max_steps -= 1;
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
    ) -> Option<(usize, Option<Arc<AlignedPage>>)> {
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
                if let Some(evicted) = evicted_main {
                    return Some(evicted);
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
        pinned_leaf: bool,
        evictions: &AtomicU64,
        promotions: &AtomicU64,
        ghost_hits: &AtomicU64,
    ) -> Option<Arc<AlignedPage>> {
        if let Some(&slot) = self.index.get(&key) {
            let f = self.freqs[slot].load(Ordering::Relaxed);
            if f < 3 {
                self.freqs[slot].store(f + 1, Ordering::Relaxed);
            }
            return Some(page);
        }

        let leaf_avail = self.cap.saturating_sub(self.pinned_total());
        let eff_small_cap = if leaf_avail >= 2 {
            (leaf_avail / 10).max(1)
        } else {
            leaf_avail
        };
        let eff_main_cap = leaf_avail.saturating_sub(eff_small_cap);

        // Tier 2/3: Upper-tree `BranchPage` admission (`level >= 1`).
        // Reclaims excess `pinned_leaves` above `pinned_leaf_floor` first (O(1)), then rotates
        // old/retired `level == 1` branches inside `pinned_upper` (NEVER evicting `level >= 2`
        // branches to admit a `level == 1` branch — if `pinned_upper` holds only `level >= 2`
        // at or above `upper_pin_cap`, `level == 1` falls through cleanly to S3-FIFO!).
        if level >= 1 && self.upper_pin_cap > 0 {
            let allow_evict_l2_plus = level >= 2;
            let can_pin_upper = self.pinned_total() < self.upper_pin_cap
                || allow_evict_l2_plus
                || self.pinned_level1 > 0
                || self.pinned_leaves.len() > self.pinned_leaf_floor;
            if can_pin_upper {
                let slot_and_evicted = if self.pinned_total() >= self.upper_pin_cap {
                    if self.pinned_leaves.len() > self.pinned_leaf_floor {
                        self.evict_pinned_leaf(evictions)
                            .or_else(|| self.evict_pinned_upper(evictions, allow_evict_l2_plus))
                    } else {
                        self.evict_pinned_upper(evictions, allow_evict_l2_plus)
                            .or_else(|| {
                                if allow_evict_l2_plus {
                                    self.evict_pinned_leaf(evictions)
                                } else {
                                    None
                                }
                            })
                    }
                    .or_else(|| self.alloc_slot().map(|s| (s, None)))
                    .or_else(|| self.evict_small(eff_main_cap, evictions, promotions))
                    .or_else(|| self.evict_main(evictions))
                } else {
                    self.alloc_slot()
                        .map(|s| (s, None))
                        .or_else(|| self.evict_small(eff_main_cap, evictions, promotions))
                        .or_else(|| self.evict_main(evictions))
                        .or_else(|| {
                            if self.pinned_leaves.len() > self.pinned_leaf_floor {
                                self.evict_pinned_leaf(evictions).or_else(|| {
                                    self.evict_pinned_upper(evictions, allow_evict_l2_plus)
                                })
                            } else {
                                self.evict_pinned_upper(evictions, allow_evict_l2_plus)
                                    .or_else(|| {
                                        if allow_evict_l2_plus {
                                            self.evict_pinned_leaf(evictions)
                                        } else {
                                            None
                                        }
                                    })
                            }
                        })
                };
                if let Some((slot, evicted_page)) = slot_and_evicted {
                    self.frames[slot] = Some(page);
                    self.branches[slot] = parsed_branch;
                    self.freqs[slot].store(3, Ordering::Relaxed);
                    self.meta[slot] = FrameMeta {
                        key,
                        level,
                        queue: QueueKind::PinnedUpper,
                    };
                    self.pinned_upper.push_back(slot);
                    if level == 1 {
                        self.pinned_level1 += 1;
                    }
                    self.index.insert(key, slot);
                    let lvl = (level as usize).min(7);
                    self.level_counts[lvl] += 1;
                    return evicted_page;
                }
                return Some(page);
            }
        }

        // Tier 1: Format v6 pinned `merkle_root` leaf (`level == 0, pinned_leaf == true`).
        // Dedicated O(1) Clock-LRU queue (`pinned_leaves`), immune to `physical_root` flat-leaf
        // scans, reclaiming at most retired `level == 1` branches up to `pinned_leaf_floor`
        // (NEVER evicting `level >= 2` branches!).
        if level == 0 && pinned_leaf && self.upper_pin_cap > 0 {
            let can_reclaim_l1 =
                self.pinned_leaves.len() < self.pinned_leaf_floor && self.pinned_level1 > 0;
            let can_pin = self.pinned_total() < self.upper_pin_cap
                || !self.pinned_leaves.is_empty()
                || can_reclaim_l1;
            if can_pin {
                let slot_and_evicted = if self.pinned_total() >= self.upper_pin_cap {
                    if can_reclaim_l1 {
                        self.evict_pinned_upper(evictions, false)
                            .or_else(|| self.evict_pinned_leaf(evictions))
                    } else {
                        self.evict_pinned_leaf(evictions)
                    }
                    .or_else(|| self.alloc_slot().map(|s| (s, None)))
                    .or_else(|| self.evict_small(eff_main_cap, evictions, promotions))
                    .or_else(|| self.evict_main(evictions))
                } else {
                    self.alloc_slot()
                        .map(|s| (s, None))
                        .or_else(|| self.evict_small(eff_main_cap, evictions, promotions))
                        .or_else(|| self.evict_main(evictions))
                        .or_else(|| self.evict_pinned_leaf(evictions))
                };
                let Some((slot, evicted_page)) = slot_and_evicted else {
                    return Some(page);
                };
                self.frames[slot] = Some(page);
                self.branches[slot] = None;
                self.freqs[slot].store(1, Ordering::Relaxed);
                self.meta[slot] = FrameMeta {
                    key,
                    level: 0,
                    queue: QueueKind::PinnedLeaf,
                };
                self.pinned_leaves.push_back(slot);
                self.index.insert(key, slot);
                self.level_counts[0] += 1;
                return evicted_page;
            }
        }

        // Standard S3-FIFO admission for leaf pages (`level == 0`) or unpinned mode.
        let in_ghost = self.ghost_set.remove(&key);
        if in_ghost {
            ghost_hits.fetch_add(1, Ordering::Relaxed);
        }
        let target_main = in_ghost && eff_main_cap > 0;

        // S3-FIFO invariant (SOSP '23): NEVER evict a resident frame while free capacity remains!
        // Only once the shard reaches 100% occupancy (`alloc_slot()` returns `None`) do we evict
        // from excess `level == 1` pinned branches (if `upper_pin_cap` was lowered), `small`, or `main`.
        let slot_and_evicted = if let Some(free) = self.alloc_slot() {
            Some((free, None))
        } else if self.pinned_total() > self.upper_pin_cap && self.pinned_level1 > 0 {
            self.evict_pinned_upper(evictions, false)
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

        let Some((slot, evicted_page)) = slot_and_evicted else {
            // Only pinned upper pages exist in this tiny shard; do NOT evict pinned branches for a leaf!
            return Some(page);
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
        evicted_page
    }

    /// Non-evicting direct-to-tier admission used by post-restart hot-page cache rehydration.
    ///
    /// Returns `true` iff the page was admitted into a free slot. Never evicts an already-resident
    /// frame (so background warming can never displace live traffic) and admits `admit_main` leaf
    /// hints directly into `QueueKind::Main` with `freq = 0` so rehydration fills the full cache
    /// budget without self-evicting through the 10% `small` queue.
    #[allow(clippy::too_many_arguments)]
    fn insert_warmed(
        &mut self,
        key: CacheKey,
        page: Arc<AlignedPage>,
        parsed_branch: Option<Arc<ParsedBranch>>,
        level: u8,
        pinned_leaf: bool,
        admit_main: bool,
    ) -> Result<(), Arc<AlignedPage>> {
        if self.index.contains_key(&key) {
            return Err(page);
        }
        let Some(slot) = self.alloc_slot() else {
            return Err(page);
        };

        let leaf_avail = self.cap.saturating_sub(self.pinned_total());
        let eff_small_cap = if leaf_avail >= 2 {
            (leaf_avail / 10).max(1)
        } else {
            leaf_avail
        };
        let eff_main_cap = leaf_avail.saturating_sub(eff_small_cap);

        let (queue, init_freq, store_branch) = if level >= 1
            && self.upper_pin_cap > 0
            && self.pinned_total() < self.upper_pin_cap
        {
            self.pinned_upper.push_back(slot);
            if level == 1 {
                self.pinned_level1 += 1;
            }
            (QueueKind::PinnedUpper, 3u8, parsed_branch)
        } else if level == 0
            && pinned_leaf
            && self.upper_pin_cap > 0
            && self.pinned_total() < self.upper_pin_cap
        {
            self.pinned_leaves.push_back(slot);
            (QueueKind::PinnedLeaf, 1u8, None)
        } else if admit_main && eff_main_cap > 0 && self.main.len() < eff_main_cap {
            self.main.push_back(slot);
            (QueueKind::Main, 0u8, parsed_branch)
        } else if self.small.len() < eff_small_cap || eff_main_cap == 0 {
            self.small.push_back(slot);
            (QueueKind::Small, 0u8, parsed_branch)
        } else {
            self.main.push_back(slot);
            (QueueKind::Main, 0u8, parsed_branch)
        };

        self.frames[slot] = Some(page);
        self.branches[slot] = store_branch;
        self.freqs[slot].store(init_freq, Ordering::Relaxed);
        self.meta[slot] = FrameMeta { key, level, queue };
        self.index.insert(key, slot);
        let lvl = (level as usize).min(7);
        self.level_counts[lvl] += 1;
        Ok(())
    }

    fn set_upper_pin_cap(
        &mut self,
        new_upper_pin_cap: usize,
        evictions: &AtomicU64,
        recycled: &mut Vec<Arc<AlignedPage>>,
    ) {
        self.upper_pin_cap = new_upper_pin_cap;
        self.pinned_leaf_floor = new_upper_pin_cap / 4;
        // When lowering `upper_pin_cap` (e.g. `.lidx` attached on `< 2 GiB` cache), immediately
        // reclaim excess `level == 1` branches (and excess `pinned_leaves` above floor) while
        // NEVER evicting `level >= 2` upper-tree branches.
        while self.pinned_total() > self.upper_pin_cap {
            if self.pinned_level1 > 0
                && let Some((slot, evicted_page)) = self.evict_pinned_upper(evictions, false)
            {
                self.free_slots.push(slot);
                if let Some(page) = evicted_page {
                    recycled.push(page);
                }
                continue;
            }
            if self.pinned_leaves.len() > self.pinned_leaf_floor
                && let Some((slot, evicted_page)) = self.evict_pinned_leaf(evictions)
            {
                self.free_slots.push(slot);
                if let Some(page) = evicted_page {
                    recycled.push(page);
                }
                continue;
            }
            break;
        }
    }

    fn clear(&mut self, pool: &PageFramePool, preserve_slots: bool) {
        self.index.clear();
        self.small.clear();
        self.main.clear();
        self.pinned_upper.clear();
        self.pinned_level1 = 0;
        self.pinned_leaves.clear();
        self.ghost_queue.clear();
        self.ghost_set.clear();
        for frame in &mut self.frames {
            if let Some(page) = frame.take() {
                pool.push(page);
            }
        }
        if preserve_slots {
            self.branches.fill(None);
            for f in &self.freqs {
                f.store(0, Ordering::Relaxed);
            }
            self.meta.fill(FrameMeta::default());
            self.free_slots.clear();
            for slot in (0..self.frames.len()).rev() {
                self.free_slots.push(slot);
            }
        } else {
            self.free_slots.clear();
            self.frames.clear();
            self.branches.clear();
            self.freqs.clear();
            self.meta.clear();
        }
        self.level_counts = [0; 8];
    }
}

/// Prioritized hot-page hints exported from [`S3FifoPageCache`] for fast post-restart
/// rehydration. Each entry is `(page_id, birth_generation)` belonging to the requested store
/// `instance_id`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HotPageHintSnapshot {
    pub pinned_upper: Vec<(PageId, u64)>,
    pub pinned_leaves: Vec<(PageId, u64)>,
    pub main: Vec<(PageId, u64)>,
    pub small: Vec<(PageId, u64)>,
}

impl HotPageHintSnapshot {
    #[inline]
    pub fn total_len(&self) -> usize {
        self.pinned_upper.len()
            + self.pinned_leaves.len()
            + self.main.len()
            + self.small.len()
    }
}

/// Outcome of a lock-light pre-I/O probe for post-restart hot-page warming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WarmProbe {
    /// Page is already resident in the cache (skip with zero disk I/O).
    AlreadyCached,
    /// Target shard is already at 100% capacity with zero free slots (skip with zero disk I/O).
    ShardFull,
    /// Target shard has a free slot available for non-evicting warm admission.
    Ready,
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
    frame_pool: Arc<PageFramePool>,
    /// Milestone 24: Lock-free read-mostly snapshot of `level >= 2` upper-tree pages (`FanOutPage`
    /// + L2/L3 `BranchV3`), rebuilt once per checkpoint / upper admission batch.
    upper_pin_snapshot: ArcSwapOption<UpperTreePinSnapshot>,
    upper_pin_dirty: AtomicUsize,
    upper_pin_refreshing: AtomicBool,
    preallocate_frames: bool,
    budget_bytes: usize,
    capacity_frames: usize,
    pin_upper_branches: bool,
    lidx_active: AtomicBool,
    /// Globally unique cache incarnation token allocated from [`NEXT_CACHE_GEN`] on construction
    /// and on every [`Self::clear`] so thread-local scratch leaf caches invalidate immediately
    /// across both clears and DB replacement on the same `PageStore`.
    cache_gen: AtomicU64,
    hits: StripedCounter,
    misses: StripedCounter,
    evictions: AtomicU64,
    promotions: AtomicU64,
    ghost_hits: AtomicU64,
}

/// Process-global monotonic cache generation counter (`>= 1`). Every `S3FifoPageCache`
/// construction and every `clear()` draws a fresh unique token so TLS entries can never collide
/// across database close/reopen or replacement on the same underlying `PageStore`.
static NEXT_CACHE_GEN: AtomicU64 = AtomicU64::new(1);

/// Conservative per-frame memory overhead (page + Arc + meta + HashMap + queues + ghost key).
const BYTES_PER_FRAME_BUDGET: usize = PAGE_SIZE + 256;

impl S3FifoPageCache {
    /// Construct a cache with upper-branch pinning enabled by default.
    pub fn new(cache_bytes: usize) -> Self {
        Self::with_options(cache_bytes, true)
    }

    pub fn with_options(cache_bytes: usize, pin_upper_branches: bool) -> Self {
        Self::with_full_options(cache_bytes, pin_upper_branches, false)
    }

    /// Construct a cache with explicit upper-branch pinning and optional eager pre-allocation /
    /// pre-faulting of all `Arc<AlignedPage>` frames + shard metadata tables (Milestone 20b).
    pub fn with_full_options(
        cache_bytes: usize,
        pin_upper_branches: bool,
        preallocate_frames: bool,
    ) -> Self {
        let total_frames = cache_bytes / BYTES_PER_FRAME_BUDGET;
        if total_frames == 0 {
            return Self {
                shards: Vec::new(),
                frame_pool: Arc::new(PageFramePool::new(0)),
                upper_pin_snapshot: ArcSwapOption::empty(),
                upper_pin_dirty: AtomicUsize::new(0),
                upper_pin_refreshing: AtomicBool::new(false),
                preallocate_frames,
                budget_bytes: cache_bytes,
                capacity_frames: 0,
                pin_upper_branches,
                lidx_active: AtomicBool::new(false),
                cache_gen: AtomicU64::new(NEXT_CACHE_GEN.fetch_add(1, Ordering::Relaxed)),
                hits: StripedCounter::new(),
                misses: StripedCounter::new(),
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
        let base = total_frames / shard_count;
        let rem = total_frames % shard_count;
        let mut shards = Vec::with_capacity(shard_count);
        for i in 0..shard_count {
            let cap = base + usize::from(i < rem);
            let upper_pin_cap = compute_upper_pin_cap(cap, cache_bytes, pin_upper_branches, false);
            shards.push(RwLock::new(Shard::new(
                cap,
                upper_pin_cap,
                preallocate_frames,
            )));
        }

        // Preallocated caches pool up to 100% of `total_frames` and pre-fault them in parallel at
        // open time; lazy caches keep a bounded steady-state recycle pool (zero startup RSS!) so
        // evicted frames still bypass `malloc`/`free` once full.
        let pool_max = if preallocate_frames {
            total_frames
        } else {
            total_frames.min(4_096)
        };
        let frame_pool = Arc::new(PageFramePool::new(pool_max));
        if preallocate_frames {
            frame_pool.preallocate(total_frames);
        }

        Self {
            shards,
            frame_pool,
            upper_pin_snapshot: ArcSwapOption::empty(),
            upper_pin_dirty: AtomicUsize::new(0),
            upper_pin_refreshing: AtomicBool::new(false),
            preallocate_frames,
            budget_bytes: cache_bytes,
            capacity_frames: total_frames,
            pin_upper_branches,
            lidx_active: AtomicBool::new(false),
            cache_gen: AtomicU64::new(NEXT_CACHE_GEN.fetch_add(1, Ordering::Relaxed)),
            hits: StripedCounter::new(),
            misses: StripedCounter::new(),
            evictions: AtomicU64::new(0),
            promotions: AtomicU64::new(0),
            ghost_hits: AtomicU64::new(0),
        }
    }

    /// Access the cache's shared `PageFramePool` (for attachment to `PageStore` read paths).
    #[inline]
    pub fn frame_pool(&self) -> Arc<PageFramePool> {
        Arc::clone(&self.frame_pool)
    }

    /// Snapshot telemetry for this cache's `PageFramePool`.
    #[inline]
    pub fn frame_pool_stats(&self) -> PageFramePoolStats {
        self.frame_pool.stats()
    }

    #[inline]
    pub fn capacity_frames(&self) -> usize {
        self.capacity_frames
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.capacity_frames.saturating_mul(crate::page::PAGE_SIZE)
    }

    /// Lock-free miss counter load (avoids acquiring all shard read locks in [`Self::stats`]).
    #[inline]
    pub fn misses_count(&self) -> u64 {
        self.misses.load()
    }

    #[inline]
    pub fn pin_upper_branches(&self) -> bool {
        self.pin_upper_branches
    }

    /// Lock-free atomic update of the desired `.lidx` policy flag (safe to call while holding
    /// `pub_lock` without taking any shard locks!). Returns `true` iff the state changed and
    /// [`Self::apply_lidx_policy`] should be called after releasing `pub_lock`.
    #[inline]
    pub fn set_lidx_desired(&self, active: bool) -> bool {
        self.lidx_active.swap(active, Ordering::AcqRel) != active
    }

    /// Apply the latest `lidx_active` policy across shards (MUST be called WITHOUT holding
    /// `pub_lock` to avoid lock-order inversion with callbacks holding shard read locks!).
    pub fn apply_lidx_policy(&self) {
        if self.shards.is_empty()
            || !self.pin_upper_branches
            || self.budget_bytes >= LIDX_LOWER_PIN_THRESHOLD_BYTES
        {
            return;
        }
        let mut recycled = Vec::new();
        for shard_lock in &self.shards {
            let mut shard = shard_lock.write().unwrap();
            let current_active = self.lidx_active.load(Ordering::Acquire);
            let new_cap = compute_upper_pin_cap(
                shard.cap,
                self.budget_bytes,
                self.pin_upper_branches,
                current_active,
            );
            shard.set_upper_pin_cap(new_cap, &self.evictions, &mut recycled);
        }
        for page in recycled {
            self.frame_pool.push(page);
        }
    }

    /// Milestone 58-C3: Dynamically adjust `upper_pin_cap` when `.lidx` attaches or detaches.
    ///
    /// On `< 2 GiB` caches, attaching `.lidx` lowers `upper_pin_cap` from `7/8` (`87.5%`) / `1/2`
    /// (`50%`) to `3/8` (`37.5%`), tripling hot `L0` flat-leaf cache capacity while keeping all
    /// `L2+` branches and hot Format v6 `merkle_root` leaves pinned. Detaching `.lidx` (e.g. on
    /// compaction or `clear_leaf_directory`) restores the full default `upper_pin_cap`.
    pub fn set_lidx_active(&self, active: bool) {
        if self.set_lidx_desired(active) {
            self.apply_lidx_policy();
        }
    }

    #[inline]
    pub fn is_lidx_active(&self) -> bool {
        self.lidx_active.load(Ordering::Acquire)
    }

    /// Aggregate maximum number of frames protected for upper-tree `BranchPage`s (`level >= 1`)
    /// and Format v6 pinned `merkle_root` leaves.
    pub fn upper_pin_capacity_frames(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.read().unwrap().upper_pin_cap)
            .sum()
    }

    /// Number of Format v6 pinned `merkle_root` leaf frames currently resident in `pinned_leaves`.
    pub fn pinned_leaf_frames(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.read().unwrap().pinned_leaves.len())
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

    /// Pre-I/O probe for non-evicting background cache warming: checks under one shared shard
    /// read lock whether `key` is already resident or whether the target shard is already full.
    #[inline]
    pub(crate) fn warm_probe(&self, key: CacheKey) -> WarmProbe {
        if self.shards.is_empty() {
            return WarmProbe::ShardFull;
        }
        let shard = self.shards[self.shard_idx(key)].read().unwrap();
        if shard.index.contains_key(&key) {
            WarmProbe::AlreadyCached
        } else if shard.frames.len() < shard.cap || !shard.free_slots.is_empty() {
            WarmProbe::Ready
        } else {
            WarmProbe::ShardFull
        }
    }

    /// Milestone 24: Rebuild the lock-free `UpperTreePinSnapshot` from all currently resident
    /// `level >= 2` upper-tree pages (`FanOutPage` + L2/L3 `BranchV3`, capped at `8,192` pages).
    pub fn refresh_upper_pin_snapshot(&self) -> usize {
        if self.shards.is_empty() || !self.pin_upper_branches {
            self.upper_pin_snapshot.store(None);
            return 0;
        }
        const MAX_UPPER_SNAPSHOT_ENTRIES: usize = 8_192;
        let mut entries: UpperPinMap = HashMap::with_hasher(FastBuildHasher);
        for shard_lock in &self.shards {
            let shard = shard_lock.read().unwrap();
            let has_l2_plus = shard.level_counts[2..].iter().any(|&c| c > 0);
            if !has_l2_plus {
                continue;
            }
            for &slot in &shard.pinned_upper {
                if entries.len() >= MAX_UPPER_SNAPSHOT_ENTRIES {
                    break;
                }
                let meta = shard.meta[slot];
                if meta.level >= 2
                    && let Some(ref page) = shard.frames[slot]
                {
                    entries.insert(meta.key, (Arc::clone(page), shard.branches[slot].clone()));
                }
            }
            if entries.len() >= MAX_UPPER_SNAPSHOT_ENTRIES {
                break;
            }
        }
        let count = entries.len();
        if count == 0 {
            self.upper_pin_snapshot.store(None);
        } else {
            self.upper_pin_snapshot
                .store(Some(Arc::new(UpperTreePinSnapshot { entries })));
        }
        count
    }

    fn maybe_refresh_upper_pin_snapshot(&self) {
        if self
            .upper_pin_refreshing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let _ = self.refresh_upper_pin_snapshot();
        self.upper_pin_refreshing.store(false, Ordering::Release);
    }

    /// Number of `level >= 2` pages currently exposed in the lock-free `UpperTreePinSnapshot`.
    #[inline]
    pub fn upper_pin_snapshot_len(&self) -> usize {
        self.upper_pin_snapshot
            .load()
            .as_deref()
            .map_or(0, UpperTreePinSnapshot::len)
    }

    /// Lock-free guard to the current `UpperTreePinSnapshot` (zero `RwLock`s, zero `Arc` refcount
    /// RMW on the fast path). Callers traversing multiple upper levels or a `multi_get` frontier
    /// can load this once and probe `snap.get(&key)` directly.
    #[inline]
    pub fn load_upper_pin_snapshot(&self) -> arc_swap::Guard<Option<Arc<UpperTreePinSnapshot>>> {
        self.upper_pin_snapshot.load()
    }

    /// Record a cache hit on the striped lock-free hit counter.
    #[inline]
    pub(crate) fn record_hit(&self) {
        self.hits.inc();
    }

    /// Lock-free probe of `UpperTreePinSnapshot` (`0` `RwLock`s, `0` `freq` updates, `0` shard
    /// contention!) for `level >= 2` upper-tree pages.
    #[inline]
    pub fn get_upper_pin_with<T, F>(&self, key: CacheKey, f: F) -> Option<T>
    where
        F: FnOnce(&AlignedPage, Option<&ParsedBranch>) -> T,
    {
        let guard = self.upper_pin_snapshot.load();
        let snap = guard.as_deref()?;
        let (page, branch) = snap.get(&key)?;
        self.hits.inc();
        Some(f(page, branch.as_deref()))
    }

    /// Zero-copy cache probe returning a shared `Arc<AlignedPage>` under a shared read lock.
    #[inline]
    pub fn get(&self, key: CacheKey) -> Option<Arc<AlignedPage>> {
        if self.shards.is_empty() {
            self.misses.inc();
            return None;
        }
        let shard = self.shards[self.shard_idx(key)].read().unwrap();
        if let Some(&slot) = shard.index.get(&key)
            && let Some(ref page) = shard.frames[slot]
        {
            if shard.meta[slot].queue != QueueKind::PinnedUpper {
                bump_freq_saturating(&shard.freqs[slot]);
            }
            self.hits.inc();
            return Some(Arc::clone(page));
        }
        self.misses.inc();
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
            self.misses.inc();
            return None;
        }
        let shard = self.shards[self.shard_idx(key)].read().unwrap();
        if let Some(&slot) = shard.index.get(&key)
            && let Some(ref page) = shard.frames[slot]
        {
            // Never dirty frequency counters on pinned branch pages or saturated (`>= 3`) leaves!
            // Pinned merkle leaves and S3-FIFO leaves use monotonic saturating CAS so concurrent
            // readers under a shared lock can never decrement `freq`.
            if shard.meta[slot].queue != QueueKind::PinnedUpper {
                bump_freq_saturating(&shard.freqs[slot]);
            }
            self.hits.inc();
            return Some(f(page));
        }
        self.misses.inc();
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
            self.misses.inc();
            return None;
        }
        let shard = self.shards[self.shard_idx(key)].read().unwrap();
        if let Some(&slot) = shard.index.get(&key)
            && let Some(ref page) = shard.frames[slot]
        {
            if shard.meta[slot].queue != QueueKind::PinnedUpper {
                bump_freq_saturating(&shard.freqs[slot]);
            }
            self.hits.inc();
            return Some(f(page, shard.branches[slot].as_deref()));
        }
        self.misses.inc();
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
        let evicted = {
            let mut shard = self.shards[self.shard_idx(key)].write().unwrap();
            shard.insert(
                key,
                page,
                parsed_branch,
                level,
                false,
                &self.evictions,
                &self.promotions,
                &self.ghost_hits,
            )
        };
        if let Some(evicted_page) = evicted {
            self.frame_pool.push(evicted_page);
        }
        if level >= 2 && self.pin_upper_branches {
            let dirty = self.upper_pin_dirty.fetch_add(1, Ordering::Relaxed) + 1;
            if dirty == 1 || dirty == 8 || dirty == 32 || dirty.is_multiple_of(128) {
                self.maybe_refresh_upper_pin_snapshot();
            }
        }
    }

    /// Milestone 31: Zero-copy admission of a verified Format v6 `merkle_root` leaf (`level == 0`)
    /// into the protected `pinned_upper` tier (Clock-LRU among pinned leaves, strictly below
    /// `BranchPage`s `level >= 1`, and 100% immune to `physical_root` flat-leaf scan eviction!).
    pub fn insert_arc_pinned_leaf(&self, key: CacheKey, page: Arc<AlignedPage>) {
        if self.shards.is_empty() {
            return;
        }
        let evicted = {
            let mut shard = self.shards[self.shard_idx(key)].write().unwrap();
            shard.insert(
                key,
                page,
                None,
                0,
                true,
                &self.evictions,
                &self.promotions,
                &self.ghost_hits,
            )
        };
        if let Some(evicted_page) = evicted {
            self.frame_pool.push(evicted_page);
        }
    }

    /// Non-blocking zero-copy admission for progressive `read_pages_streaming` callbacks.
    ///
    /// Attempts `try_write()` on the target shard without blocking on concurrent readers (breaking
    /// any potential cross-thread cycle between a reader holding a shard read lock and an
    /// unresolved singleflight leader). Returns:
    /// - `Ok(needs_upper_refresh)`: admitted (or cache disabled); caller should invoke
    ///   `refresh_upper_pin_if_needed()` after the streaming wave completes if `true`.
    /// - `Err(page)`: shard write lock was contended (`WouldBlock`); caller must defer admission
    ///   until after `read_pages_streaming` returns.
    pub(crate) fn try_insert_arc_nonblocking(
        &self,
        key: CacheKey,
        page: Arc<AlignedPage>,
        level: u8,
        pinned_leaf: bool,
    ) -> Result<bool, Arc<AlignedPage>> {
        if self.shards.is_empty() {
            return Ok(false);
        }
        let parsed_branch = if level >= 1 && !pinned_leaf {
            KvPageView::from_verified_cached(&page)
                .ok()
                .and_then(|v| v.to_parsed_branch())
                .map(Arc::new)
        } else {
            None
        };
        let evicted = match self.shards[self.shard_idx(key)].try_write() {
            Ok(mut shard) => shard.insert(
                key,
                page,
                parsed_branch,
                level,
                pinned_leaf,
                &self.evictions,
                &self.promotions,
                &self.ghost_hits,
            ),
            Err(std::sync::TryLockError::WouldBlock) => return Err(page),
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner().insert(
                key,
                page,
                parsed_branch,
                level,
                pinned_leaf,
                &self.evictions,
                &self.promotions,
                &self.ghost_hits,
            ),
        };
        if let Some(evicted_page) = evicted {
            self.frame_pool.push(evicted_page);
        }
        if !pinned_leaf && level >= 2 && self.pin_upper_branches {
            let dirty = self.upper_pin_dirty.fetch_add(1, Ordering::Relaxed) + 1;
            if dirty == 1 || dirty == 8 || dirty == 32 || dirty.is_multiple_of(128) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    #[inline]
    pub(crate) fn refresh_upper_pin_if_needed(&self) {
        self.maybe_refresh_upper_pin_snapshot();
    }

    /// Admit a verified committed page with its tree level (`0` = data, `>=1` = branch).
    pub fn insert(&self, key: CacheKey, page: &AlignedPage, level: u8) {
        if self.shards.is_empty() {
            return;
        }
        let arc_page = if let Some(mut pooled) = self.frame_pool.pop() {
            Arc::get_mut(&mut pooled)
                .expect("pooled frame has sole ownership")
                .0
                .copy_from_slice(&page.0);
            pooled
        } else {
            Arc::new(page.clone())
        };
        self.insert_arc(key, arc_page, level);
    }

    /// Non-evicting direct-to-tier admission for post-restart hot-page cache rehydration.
    ///
    /// Returns `true` if admitted into a free slot, or `false` if already resident, disabled, or
    /// the target shard is already full (recycling `page` back into `frame_pool` cleanly).
    pub(crate) fn insert_arc_warmed(
        &self,
        key: CacheKey,
        page: Arc<AlignedPage>,
        level: u8,
        pinned_leaf: bool,
        admit_main: bool,
    ) -> bool {
        if self.shards.is_empty() {
            return false;
        }
        let parsed_branch = if level >= 1 && !pinned_leaf {
            KvPageView::from_verified_cached(&page)
                .ok()
                .and_then(|v| v.to_parsed_branch())
                .map(Arc::new)
        } else {
            None
        };
        let res = {
            let mut shard = self.shards[self.shard_idx(key)].write().unwrap();
            shard.insert_warmed(key, page, parsed_branch, level, pinned_leaf, admit_main)
        };
        match res {
            Ok(()) => true,
            Err(rejected) => {
                self.frame_pool.push(rejected);
                false
            }
        }
    }

    /// Export up to `max_pages` resident hot-page `(page_id, birth_generation)` hints for
    /// `instance_id` in strict cache-value priority order:
    /// 1. `pinned_upper` (`level >= 2` first, then `level == 1`)
    /// 2. `pinned_leaves` (Format v6 `merkle_root` leaves, highest frequency first)
    /// 3. `main` (S3-FIFO multi-hit leaves, highest frequency first)
    /// 4. `small` (only if total is still below `max_pages`, highest frequency first)
    ///
    /// Takes only brief per-shard shared read locks so live readers are never blocked, and
    /// bounds temporary bucket accumulation directly by `max_pages`.
    pub fn collect_hot_page_hints(
        &self,
        instance_id: u64,
        max_pages: usize,
    ) -> HotPageHintSnapshot {
        if self.shards.is_empty() || max_pages == 0 {
            return HotPageHintSnapshot::default();
        }
        let mut upper_l2_plus: Vec<(PageId, u64)> = Vec::new();
        let mut upper_l1: Vec<(PageId, u64)> = Vec::new();
        let mut pinned_leaves_by_freq: [Vec<(PageId, u64)>; 4] = Default::default();
        let mut main_by_freq: [Vec<(PageId, u64)>; 4] = Default::default();
        let mut small_by_freq: [Vec<(PageId, u64)>; 4] = Default::default();

        for shard_lock in &self.shards {
            if upper_l2_plus.len() >= max_pages {
                break;
            }
            let shard = shard_lock.read().unwrap();
            for &slot in &shard.pinned_upper {
                let meta = shard.meta[slot];
                if meta.key.instance_id == instance_id && meta.key.page_id >= 2 {
                    let entry = (meta.key.page_id, meta.key.birth_generation);
                    if meta.level >= 2 {
                        if upper_l2_plus.len() < max_pages {
                            upper_l2_plus.push(entry);
                        }
                    } else if upper_l2_plus.len() + upper_l1.len() < max_pages {
                        upper_l1.push(entry);
                    }
                }
            }

            let upper_count = upper_l2_plus.len() + upper_l1.len();
            if upper_count >= max_pages {
                continue;
            }
            let rem_after_upper = max_pages - upper_count;
            for &slot in &shard.pinned_leaves {
                let meta = shard.meta[slot];
                if meta.key.instance_id == instance_id && meta.key.page_id >= 2 {
                    let f = (shard.freqs[slot].load(Ordering::Relaxed) as usize).min(3);
                    let higher: usize = pinned_leaves_by_freq[(f + 1)..]
                        .iter()
                        .map(Vec::len)
                        .sum();
                    if higher + pinned_leaves_by_freq[f].len() < rem_after_upper {
                        pinned_leaves_by_freq[f]
                            .push((meta.key.page_id, meta.key.birth_generation));
                    }
                }
            }

            let pinned_leaves_count: usize = pinned_leaves_by_freq.iter().map(Vec::len).sum();
            let rem_after_pleaves = rem_after_upper.saturating_sub(pinned_leaves_count);
            if rem_after_pleaves == 0 {
                continue;
            }
            for &slot in &shard.main {
                let meta = shard.meta[slot];
                if meta.key.instance_id == instance_id && meta.key.page_id >= 2 {
                    let f = (shard.freqs[slot].load(Ordering::Relaxed) as usize).min(3);
                    let higher: usize = main_by_freq[(f + 1)..].iter().map(Vec::len).sum();
                    if higher + main_by_freq[f].len() < rem_after_pleaves {
                        main_by_freq[f].push((meta.key.page_id, meta.key.birth_generation));
                    }
                }
            }

            let main_count: usize = main_by_freq.iter().map(Vec::len).sum();
            let rem_after_main = rem_after_pleaves.saturating_sub(main_count);
            if rem_after_main == 0 {
                continue;
            }
            for &slot in &shard.small {
                let meta = shard.meta[slot];
                if meta.key.instance_id == instance_id && meta.key.page_id >= 2 {
                    let f = (shard.freqs[slot].load(Ordering::Relaxed) as usize).min(3);
                    let higher: usize = small_by_freq[(f + 1)..].iter().map(Vec::len).sum();
                    if higher + small_by_freq[f].len() < rem_after_main {
                        small_by_freq[f].push((meta.key.page_id, meta.key.birth_generation));
                    }
                }
            }
        }

        let mut remaining = max_pages;
        let mut out = HotPageHintSnapshot::default();

        let take_into =
            |src: Vec<(PageId, u64)>, dst: &mut Vec<(PageId, u64)>, rem: &mut usize| {
                if *rem == 0 || src.is_empty() {
                    return;
                }
                let take = src.len().min(*rem);
                dst.extend_from_slice(&src[..take]);
                *rem -= take;
            };

        take_into(upper_l2_plus, &mut out.pinned_upper, &mut remaining);
        take_into(upper_l1, &mut out.pinned_upper, &mut remaining);
        for bucket in pinned_leaves_by_freq.into_iter().rev() {
            take_into(bucket, &mut out.pinned_leaves, &mut remaining);
        }
        for bucket in main_by_freq.into_iter().rev() {
            take_into(bucket, &mut out.main, &mut remaining);
        }
        for bucket in small_by_freq.into_iter().rev() {
            take_into(bucket, &mut out.small, &mut remaining);
        }
        out
    }

    /// Globally unique cache generation token that advances on every construction and [`Self::clear`]
    /// so thread-local leaf scratch caches invalidate in 1 load without ever colliding across
    /// database replacement on the same `PageStore`.
    #[inline]
    pub(crate) fn cache_gen(&self) -> u64 {
        self.cache_gen.load(Ordering::Acquire)
    }

    /// Clear all cached pages (useful for cold-cache benchmarks). Sole-owner evicted frames are
    /// recycled back into `frame_pool` up to its capacity so pre-faulted buffers stay warm.
    pub fn clear(&self) {
        let next_gen = NEXT_CACHE_GEN.fetch_add(1, Ordering::Relaxed);
        self.cache_gen.store(next_gen, Ordering::Release);
        self.upper_pin_snapshot.store(None);
        self.upper_pin_dirty.store(0, Ordering::Relaxed);
        for shard in &self.shards {
            shard
                .write()
                .unwrap()
                .clear(&self.frame_pool, self.preallocate_frames);
        }
    }

    /// Reset telemetry counters without clearing cached frames.
    pub fn reset_stats(&self) {
        self.hits.reset();
        self.misses.reset();
        self.evictions.store(0, Ordering::Relaxed);
        self.promotions.store(0, Ordering::Relaxed);
        self.ghost_hits.store(0, Ordering::Relaxed);
    }

    pub fn stats(&self) -> CacheStats {
        let mut resident_frames = 0usize;
        let mut pinned_upper_frames = 0usize;
        let mut resident_by_level = [0u64; 8];
        let hits = self.hits.load();
        let misses = self.misses.load();
        for shard in &self.shards {
            let s = shard.read().unwrap();
            resident_frames += s.index.len();
            pinned_upper_frames += s.pinned_upper.len();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_gen_is_globally_unique_across_instances_and_clears() {
        let c1 = S3FifoPageCache::new(64 * 1024);
        let c2 = S3FifoPageCache::new(64 * 1024);
        let c0 = S3FifoPageCache::new(0);
        let g1_a = c1.cache_gen();
        let g2_a = c2.cache_gen();
        let g0_a = c0.cache_gen();
        assert_ne!(g1_a, g2_a);
        assert_ne!(g1_a, g0_a);
        assert_ne!(g2_a, g0_a);

        c1.clear();
        let g1_b = c1.cache_gen();
        assert_ne!(g1_b, g1_a);
        assert_ne!(g1_b, g2_a);
        assert_ne!(g1_b, g0_a);
    }

    #[test]
    fn hot_page_hints_priority_and_non_evicting_direct_to_main_warming() {
        let cap_bytes = 512 * BYTES_PER_FRAME_BUDGET;
        let cache = S3FifoPageCache::new(cap_bytes);
        let page = Arc::new(AlignedPage::zeroed());

        // Populate upper branch (L2, gen 0 bulk-loaded!), pinned leaf, and main/small leaves
        // across instance 1 and 2.
        let k_upper = CacheKey {
            instance_id: 1,
            page_id: 10,
            birth_generation: 0,
        };
        let k_pleaf = CacheKey {
            instance_id: 1,
            page_id: 11,
            birth_generation: 3,
        };
        let k_other = CacheKey {
            instance_id: 2,
            page_id: 12,
            birth_generation: 3,
        };
        cache.insert_arc(k_upper, Arc::clone(&page), 2);
        cache.insert_arc_pinned_leaf(k_pleaf, Arc::clone(&page));
        cache.insert_arc(k_other, Arc::clone(&page), 0);

        let mut inserted_main = 0usize;
        for pid in 20u64..60 {
            let k = CacheKey {
                instance_id: 1,
                page_id: pid,
                birth_generation: 0,
            };
            if cache.insert_arc_warmed(k, Arc::clone(&page), 0, false, true) {
                inserted_main += 1;
            }
        }
        assert!(inserted_main >= 20);

        // Collect with cap = 5: must return pinned_upper (including gen 0!) first, then
        // pinned_leaf, then main, and NEVER include instance_id 2!
        let top5 = cache.collect_hot_page_hints(1, 5);
        assert_eq!(top5.total_len(), 5);
        assert_eq!(top5.pinned_upper, vec![(10, 0)]);
        assert_eq!(top5.pinned_leaves, vec![(11, 3)]);
        assert_eq!(top5.main.len(), 3);
        assert!(top5.small.is_empty());

        // Verify direct-to-main warming fills a fresh single-shard cache to 100% capacity without
        // self-evicting through the 10% small queue, and never evicts live frames once full!
        let fresh = S3FifoPageCache::with_options(15 * BYTES_PER_FRAME_BUDGET, false);
        let live_key = CacheKey {
            instance_id: 7,
            page_id: 999,
            birth_generation: 1,
        };
        fresh.insert_arc(live_key, Arc::clone(&page), 0);
        let mut admitted = 0usize;
        for pid in 2u64..100 {
            let k = CacheKey {
                instance_id: 7,
                page_id: pid,
                birth_generation: 0,
            };
            if fresh.insert_arc_warmed(k, Arc::clone(&page), 0, false, true) {
                admitted += 1;
            }
        }
        assert_eq!(admitted, fresh.capacity_frames() - 1);
        assert!(fresh.contains(live_key), "warming must never evict live pages");
        assert_eq!(fresh.stats().evictions, 0);
    }
}
