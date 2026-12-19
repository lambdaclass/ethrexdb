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

/// Sharded, 100% safe (`#![forbid(unsafe_code)]`) pool of pre-faulted, uniquely-owned transient
/// `Arc<AlignedPage>` I/O read buffers.
///
/// Resident [`S3FifoPageCache`] frames live directly in exact-4 KiB contiguous shard slabs, so
/// this pool only retains a bounded set of transient I/O buffers recycled immediately on cache
/// admission (eliminating per-read `malloc`/`free` churn and minor page faults).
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
        if count == 0 || self.max_frames == 0 {
            return;
        }
        // Atomically reserve exact target occupancy before allocating so concurrent
        // `push`/`preallocate` calls can never overshoot `self.max_frames` or double-allocate.
        let desired = count.min(self.max_frames);
        let target = loop {
            let cur = self.available.load(Ordering::Acquire);
            if cur >= desired {
                return;
            }
            if self
                .available
                .compare_exchange_weak(cur, desired, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break desired - cur;
            }
        };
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
                        self.preallocated
                            .fetch_add(local_added as u64, Ordering::Relaxed);
                    }
                });
            }
        });
    }

    /// Pop a uniquely-owned (`Arc::get_mut` guaranteed `Some`), already-faulted `Arc<AlignedPage>`
    /// from the pool. Fast-paths to a single acquire atomic load when empty.
    #[inline]
    pub fn pop(&self) -> Option<Arc<AlignedPage>> {
        if self.available.load(Ordering::Acquire) == 0 {
            return None;
        }
        let start = POOL_SHARD_HINT.with(|h| *h) & (FRAME_POOL_SHARDS - 1);
        for offset in 0..FRAME_POOL_SHARDS {
            let idx = (start + offset) & (FRAME_POOL_SHARDS - 1);
            if let Ok(mut guard) = self.shards[idx].try_lock()
                && let Some(mut page) = guard.pop()
            {
                self.available.fetch_sub(1, Ordering::AcqRel);
                if Arc::get_mut(&mut page).is_some() {
                    self.pops.fetch_add(1, Ordering::Relaxed);
                    return Some(page);
                }
            }
            if offset >= 3 && self.available.load(Ordering::Acquire) == 0 {
                break;
            }
        }
        None
    }

    /// Recycle a sole-owner transient `Arc<AlignedPage>` back into the pool if strictly under
    /// `max_frames`. Shared pages (`strong_count > 1`) or contended/full pools simply drop cleanly.
    #[inline]
    pub fn push(&self, mut page: Arc<AlignedPage>) {
        if self.max_frames == 0 || Arc::get_mut(&mut page).is_none() {
            return;
        }
        // Atomically reserve 1 slot before taking any shard mutex so concurrent pushes can NEVER
        // overshoot `self.max_frames`.
        loop {
            let cur = self.available.load(Ordering::Acquire);
            if cur >= self.max_frames {
                return;
            }
            if self
                .available
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
        }
        let start = POOL_SHARD_HINT.with(|h| *h) & (FRAME_POOL_SHARDS - 1);
        for offset in 0..2 {
            let idx = (start + offset) & (FRAME_POOL_SHARDS - 1);
            if let Ok(mut guard) = self.shards[idx].try_lock() {
                guard.push(page);
                self.recycles.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        // Contended on both probe shards: roll back reservation and drop cleanly.
        self.available.fetch_sub(1, Ordering::AcqRel);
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

/// Number of 4 KiB `AlignedPage` frames packed into each contiguous slab chunk (`32 * 4,096 B =
/// 128 KiB`, an exact jemalloc power-of-two size class with `0 B` internal fragmentation vs
/// `1,008 B` / `24.6%` wasted per `Arc<AlignedPage>` in jemalloc's `5,120 B` class).
const SLAB_CHUNK_SHIFT: usize = 5;
const SLAB_CHUNK_PAGES: usize = 1 << SLAB_CHUNK_SHIFT;
const SLAB_CHUNK_MASK: usize = SLAB_CHUNK_PAGES - 1;

/// Maximum transient `Arc<AlignedPage>` buffers retained in [`PageFramePool`] for in-flight
/// `PageStore::read_pages` I/O (`2,048` frames <= `10 MiB`), since resident cache frames live in
/// exact-4 KiB contiguous shard slabs and admit-time `Arc`s recycle immediately.
const TRANSIENT_FRAME_POOL_MAX: usize = 2_048;

const _: () = {
    assert!(SLAB_CHUNK_PAGES * PAGE_SIZE == 128 * 1024);
};

struct Shard {
    /// Maximum frame capacity for this shard (slab chunks and metadata grow lazily on demand up to `cap`).
    cap: usize,
    /// Contiguous exact-4 KiB-stride page slabs (`<= 32` `AlignedPage`s = `128 KiB` per full
    /// chunk, exact jemalloc power-of-two size class with `0 B` per-frame internal fragmentation).
    chunks: Vec<Box<[AlignedPage]>>,
    /// Number of logical slots initialized so far (`<= cap`).
    slot_count: usize,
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
    /// Compact side index of `level >= 2` slots currently resident in `pinned_upper` so
    /// `refresh_upper_pin_snapshot` visits only upper branches instead of scanning `level == 1` frames.
    pinned_l2_plus: Vec<usize>,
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
    ghost_queue: VecDeque<(CacheKey, u64)>,
    ghost_set: HashMap<CacheKey, u64, FastBuildHasher>,
    ghost_seq: u64,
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
    #[inline(always)]
    fn page_ref(&self, slot: usize) -> &AlignedPage {
        &self.chunks[slot >> SLAB_CHUNK_SHIFT][slot & SLAB_CHUNK_MASK]
    }

    #[inline(always)]
    fn page_mut(&mut self, slot: usize) -> &mut AlignedPage {
        &mut self.chunks[slot >> SLAB_CHUNK_SHIFT][slot & SLAB_CHUNK_MASK]
    }

    fn new(cap: usize, upper_pin_cap: usize, preallocate: bool) -> Self {
        let ghost_cap = cap;
        let pinned_leaf_floor = upper_pin_cap / 4;
        if preallocate {
            let chunk_count = cap.div_ceil(SLAB_CHUNK_PAGES);
            let mut chunks = Vec::with_capacity(chunk_count);
            let mut allocated = 0usize;
            while allocated < cap {
                let chunk_len = (cap - allocated).min(SLAB_CHUNK_PAGES);
                let mut chunk = vec![AlignedPage::zeroed(); chunk_len].into_boxed_slice();
                // Pre-fault physical 4 KiB OS pages immediately so cold ramp avoids minor faults.
                for page in &mut chunk {
                    page.0[0] = 0;
                    std::hint::black_box(page.0[0]);
                }
                chunks.push(chunk);
                allocated += chunk_len;
            }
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
                chunks,
                slot_count: cap,
                branches,
                freqs,
                meta,
                free_slots,
                index: HashMap::with_capacity_and_hasher(cap, FastBuildHasher),
                small: VecDeque::with_capacity(small_cap),
                main: VecDeque::with_capacity(main_cap),
                pinned_upper: VecDeque::with_capacity(upper_pin_cap),
                pinned_l2_plus: Vec::new(),
                pinned_level1: 0,
                pinned_leaves: VecDeque::new(),
                upper_pin_cap,
                pinned_leaf_floor,
                ghost_queue: VecDeque::with_capacity(ghost_cap),
                ghost_set: HashMap::with_capacity_and_hasher(ghost_cap, FastBuildHasher),
                ghost_seq: 0,
                ghost_cap,
                level_counts: [0; 8],
            };
        }
        // Demand-grow all backing slab chunks/vectors/maps lazily up to `cap` so startup & small
        // working sets commit zero unused RSS!
        Self {
            cap,
            chunks: Vec::new(),
            slot_count: 0,
            branches: Vec::new(),
            freqs: Vec::new(),
            meta: Vec::new(),
            free_slots: Vec::new(),
            index: HashMap::with_hasher(FastBuildHasher),
            small: VecDeque::new(),
            main: VecDeque::new(),
            pinned_upper: VecDeque::new(),
            pinned_l2_plus: Vec::new(),
            pinned_level1: 0,
            pinned_leaves: VecDeque::new(),
            upper_pin_cap,
            pinned_leaf_floor,
            ghost_queue: VecDeque::new(),
            ghost_set: HashMap::with_hasher(FastBuildHasher),
            ghost_seq: 0,
            ghost_cap,
            level_counts: [0; 8],
        }
    }

    /// Obtain a free slot by popping recycled slots first, otherwise lazily growing slab chunks
    /// (`128 KiB` exact jemalloc blocks) up to `cap`.
    #[inline]
    fn alloc_slot(&mut self) -> Option<usize> {
        if let Some(slot) = self.free_slots.pop() {
            return Some(slot);
        }
        if self.slot_count < self.cap {
            let slot = self.slot_count;
            let chunk_idx = slot >> SLAB_CHUNK_SHIFT;
            if chunk_idx == self.chunks.len() {
                let chunk_len = (self.cap - slot).min(SLAB_CHUNK_PAGES);
                self.chunks
                    .push(vec![AlignedPage::zeroed(); chunk_len].into_boxed_slice());
            }
            self.slot_count += 1;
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
        if old.queue == QueueKind::PinnedUpper {
            if old.level == 1 {
                self.pinned_level1 = self.pinned_level1.saturating_sub(1);
            } else if old.level >= 2
                && let Some(pos) = self.pinned_l2_plus.iter().position(|&s| s == slot)
            {
                self.pinned_l2_plus.swap_remove(pos);
            }
        }
        self.meta[slot].queue = QueueKind::Free;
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

    #[inline]
    fn pinned_total(&self) -> usize {
        self.pinned_upper.len() + self.pinned_leaves.len()
    }

    fn evict_pinned_leaf(&mut self, evictions: &AtomicU64) -> Option<usize> {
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
    ) -> Option<usize> {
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
        if self.ghost_cap == 0 || self.ghost_set.contains_key(&key) {
            return;
        }
        while self.ghost_queue.len() >= self.ghost_cap {
            if let Some((old, old_seq)) = self.ghost_queue.pop_front()
                && self.ghost_set.get(&old) == Some(&old_seq)
            {
                self.ghost_set.remove(&old);
            }
        }
        self.ghost_seq = self.ghost_seq.wrapping_add(1);
        let seq = self.ghost_seq;
        self.ghost_queue.push_back((key, seq));
        self.ghost_set.insert(key, seq);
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
    fn insert_bytes(
        &mut self,
        key: CacheKey,
        page: &AlignedPage,
        parsed_branch: Option<Arc<ParsedBranch>>,
        level: u8,
        pinned_leaf: bool,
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
                let slot_opt = if self.pinned_total() >= self.upper_pin_cap {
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
                    .or_else(|| self.alloc_slot())
                    .or_else(|| self.evict_small(eff_main_cap, evictions, promotions))
                    .or_else(|| self.evict_main(evictions))
                } else {
                    self.alloc_slot()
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
                if let Some(slot) = slot_opt {
                    self.page_mut(slot).0.copy_from_slice(&page.0);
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
                    } else if level >= 2 {
                        self.pinned_l2_plus.push(slot);
                    }
                    // Clear any stale ghost record so a resident key is never simultaneously in `ghost_set`.
                    self.ghost_set.remove(&key);
                    self.index.insert(key, slot);
                    let lvl = (level as usize).min(7);
                    self.level_counts[lvl] += 1;
                }
                return;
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
                let slot_opt = if self.pinned_total() >= self.upper_pin_cap {
                    if can_reclaim_l1 {
                        self.evict_pinned_upper(evictions, false)
                            .or_else(|| self.evict_pinned_leaf(evictions))
                    } else {
                        self.evict_pinned_leaf(evictions)
                    }
                    .or_else(|| self.alloc_slot())
                    .or_else(|| self.evict_small(eff_main_cap, evictions, promotions))
                    .or_else(|| self.evict_main(evictions))
                } else {
                    self.alloc_slot()
                        .or_else(|| self.evict_small(eff_main_cap, evictions, promotions))
                        .or_else(|| self.evict_main(evictions))
                        .or_else(|| self.evict_pinned_leaf(evictions))
                };
                let Some(slot) = slot_opt else {
                    return;
                };
                self.page_mut(slot).0.copy_from_slice(&page.0);
                self.branches[slot] = None;
                self.freqs[slot].store(1, Ordering::Relaxed);
                self.meta[slot] = FrameMeta {
                    key,
                    level: 0,
                    queue: QueueKind::PinnedLeaf,
                };
                self.pinned_leaves.push_back(slot);
                // Clear any stale ghost record so a resident key is never simultaneously in `ghost_set`.
                self.ghost_set.remove(&key);
                self.index.insert(key, slot);
                self.level_counts[0] += 1;
                return;
            }
        }

        // Standard S3-FIFO admission for leaf pages (`level == 0`) or unpinned mode.
        let in_ghost = self.ghost_set.remove(&key).is_some();
        if in_ghost {
            ghost_hits.fetch_add(1, Ordering::Relaxed);
        }
        let target_main = in_ghost && eff_main_cap > 0;

        // S3-FIFO invariant (SOSP '23): NEVER evict a resident frame while free capacity remains!
        // Only once the shard reaches 100% occupancy (`alloc_slot()` returns `None`) do we evict
        // from excess `level == 1` pinned branches (if `upper_pin_cap` was lowered), `small`, or `main`.
        let slot_opt = if let Some(free) = self.alloc_slot() {
            Some(free)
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

        let Some(slot) = slot_opt else {
            // Only pinned upper pages exist in this tiny shard; do NOT evict pinned branches for a leaf!
            return;
        };

        self.page_mut(slot).0.copy_from_slice(&page.0);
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

    /// Non-evicting direct-to-tier admission used by post-restart hot-page cache rehydration.
    ///
    /// Returns `true` iff the page was admitted into a free slot. Never evicts an already-resident
    /// frame (so background warming can never displace live traffic) and admits `admit_main` leaf
    /// hints directly into `QueueKind::Main` with `freq = 0` so rehydration fills the full cache
    /// budget without self-evicting through the 10% `small` queue.
    #[allow(clippy::too_many_arguments)]
    fn insert_warmed_bytes(
        &mut self,
        key: CacheKey,
        page: &AlignedPage,
        parsed_branch: Option<Arc<ParsedBranch>>,
        level: u8,
        pinned_leaf: bool,
        admit_main: bool,
    ) -> bool {
        if self.index.contains_key(&key) {
            return false;
        }
        let Some(slot) = self.alloc_slot() else {
            return false;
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
            } else if level >= 2 {
                self.pinned_l2_plus.push(slot);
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

        self.page_mut(slot).0.copy_from_slice(&page.0);
        self.branches[slot] = store_branch;
        self.freqs[slot].store(init_freq, Ordering::Relaxed);
        self.meta[slot] = FrameMeta { key, level, queue };
        // Clear any stale ghost record so a warmed resident key is never simultaneously in `ghost_set`.
        self.ghost_set.remove(&key);
        self.index.insert(key, slot);
        let lvl = (level as usize).min(7);
        self.level_counts[lvl] += 1;
        true
    }

    fn set_upper_pin_cap(&mut self, new_upper_pin_cap: usize, evictions: &AtomicU64) {
        self.upper_pin_cap = new_upper_pin_cap;
        self.pinned_leaf_floor = new_upper_pin_cap / 4;
        // When lowering `upper_pin_cap` (e.g. `.lidx` attached on `< 2 GiB` cache), immediately
        // reclaim excess `level == 1` branches (and excess `pinned_leaves` above floor) while
        // NEVER evicting `level >= 2` upper-tree branches.
        while self.pinned_total() > self.upper_pin_cap {
            if self.pinned_level1 > 0
                && let Some(slot) = self.evict_pinned_upper(evictions, false)
            {
                self.free_slots.push(slot);
                continue;
            }
            if self.pinned_leaves.len() > self.pinned_leaf_floor
                && let Some(slot) = self.evict_pinned_leaf(evictions)
            {
                self.free_slots.push(slot);
                continue;
            }
            break;
        }
    }

    fn clear(&mut self, preserve_slots: bool) {
        self.index.clear();
        self.small.clear();
        self.main.clear();
        self.pinned_upper.clear();
        self.pinned_l2_plus.clear();
        self.pinned_level1 = 0;
        self.pinned_leaves.clear();
        self.ghost_queue.clear();
        self.ghost_set.clear();
        if preserve_slots {
            self.branches.fill(None);
            for f in &self.freqs {
                f.store(0, Ordering::Relaxed);
            }
            self.meta.fill(FrameMeta::default());
            self.free_slots.clear();
            for slot in (0..self.slot_count).rev() {
                self.free_slots.push(slot);
            }
        } else {
            self.free_slots.clear();
            self.chunks.clear();
            self.chunks.shrink_to_fit();
            self.slot_count = 0;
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

/// Fixed-budget sharded, read-mostly, exact-4 KiB slab-backed S3-FIFO page cache with pinned
/// upper-branch protection.
///
/// - **Zero-copy in-slab hits:** Resident pages live in contiguous `128 KiB` (`32 × 4,096 B`)
///   shard slabs (`0 B` jemalloc internal fragmentation vs `1,008 B` / `24.6%` wasted per
///   `Arc<AlignedPage>`), served directly via [`Self::get_with`] / [`Self::get_with_branch`].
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
    /// Serializes `upper_pin_snapshot` publication against `clear()` so a reader can never
    /// observe a stale pre-clear snapshot after `clear()` returns. Never acquired on hot reads.
    upper_pin_lock: Mutex<()>,
    upper_pin_dirty: AtomicUsize,
    upper_pin_refreshing: AtomicBool,
    /// Monotonic epoch incremented around `clear()` so a concurrent `refresh_upper_pin_snapshot`
    /// that began before `clear()` cannot publish pre-clear page references afterward.
    clear_epoch: AtomicU64,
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

/// Maximum frame slots scanned per `RwLock::read()` acquisition when collecting hot-page hints.
/// Each lock hold only copies active slot metadata into a pre-allocated scratch buffer (zero
/// `HashSet` or bucket reallocations under the shard read lock) so live page admissions stay
/// responsive during periodic background hint persistence.
const HOT_HINT_LOCK_CHUNK: usize = 2_048;

impl S3FifoPageCache {
    /// Construct a cache with upper-branch pinning enabled by default.
    pub fn new(cache_bytes: usize) -> Self {
        Self::with_options(cache_bytes, true)
    }

    pub fn with_options(cache_bytes: usize, pin_upper_branches: bool) -> Self {
        Self::with_full_options(cache_bytes, pin_upper_branches, false)
    }

    /// Construct a cache with explicit upper-branch pinning and optional eager pre-allocation /
    /// pre-faulting of all exact-4 KiB slab chunks + shard metadata tables (Milestone 20b).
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
                upper_pin_lock: Mutex::new(()),
                upper_pin_dirty: AtomicUsize::new(0),
                upper_pin_refreshing: AtomicBool::new(false),
                clear_epoch: AtomicU64::new(0),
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
        let shards: Vec<RwLock<Shard>> = if preallocate_frames && shard_count > 1 {
            let threads = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(4)
                .clamp(1, 16)
                .min(shard_count);
            let mut slots: Vec<Option<RwLock<Shard>>> = (0..shard_count).map(|_| None).collect();
            let per_thread = shard_count.div_ceil(threads);
            std::thread::scope(|s| {
                for (t, slice) in slots.chunks_mut(per_thread).enumerate() {
                    let start_idx = t * per_thread;
                    s.spawn(move || {
                        for (off, dst) in slice.iter_mut().enumerate() {
                            let i = start_idx + off;
                            let cap = base + usize::from(i < rem);
                            let upper_pin_cap =
                                compute_upper_pin_cap(cap, cache_bytes, pin_upper_branches, false);
                            *dst = Some(RwLock::new(Shard::new(cap, upper_pin_cap, true)));
                        }
                    });
                }
            });
            slots.into_iter().map(Option::unwrap).collect()
        } else {
            (0..shard_count)
                .map(|i| {
                    let cap = base + usize::from(i < rem);
                    let upper_pin_cap =
                        compute_upper_pin_cap(cap, cache_bytes, pin_upper_branches, false);
                    RwLock::new(Shard::new(cap, upper_pin_cap, preallocate_frames))
                })
                .collect()
        };

        // Resident frames live directly in exact-4 KiB contiguous shard slabs (`0 B` jemalloc
        // fragmentation), so `PageFramePool` only retains a proportionally bounded transient pool
        // (`6.25%` of `total_frames` for caches >= 256 frames, clamped to `[16, 2_048]` and
        // `<= total_frames`) for in-flight `PageStore::read_pages` buffers.
        let pool_max = (total_frames / 16)
            .clamp(16, TRANSIENT_FRAME_POOL_MAX)
            .min(total_frames);
        let frame_pool = Arc::new(PageFramePool::new(pool_max));
        if preallocate_frames {
            frame_pool.preallocate(pool_max);
        }

        Self {
            shards,
            frame_pool,
            upper_pin_snapshot: ArcSwapOption::empty(),
            upper_pin_lock: Mutex::new(()),
            upper_pin_dirty: AtomicUsize::new(0),
            upper_pin_refreshing: AtomicBool::new(false),
            clear_epoch: AtomicU64::new(0),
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
        for shard_lock in &self.shards {
            let mut shard = shard_lock.write().unwrap();
            let current_active = self.lidx_active.load(Ordering::Acquire);
            let new_cap = compute_upper_pin_cap(
                shard.cap,
                self.budget_bytes,
                self.pin_upper_branches,
                current_active,
            );
            shard.set_upper_pin_cap(new_cap, &self.evictions);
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
        } else if shard.slot_count < shard.cap || !shard.free_slots.is_empty() {
            WarmProbe::Ready
        } else {
            WarmProbe::ShardFull
        }
    }

    /// Milestone 24: Rebuild the lock-free `UpperTreePinSnapshot` from all currently resident
    /// `level >= 2` upper-tree pages (`FanOutPage` + L2/L3 `BranchV3`, capped at `8,192` pages).
    pub fn refresh_upper_pin_snapshot(&self) -> usize {
        self.refresh_upper_pin_snapshot_with_hook(|| ())
    }

    fn refresh_upper_pin_snapshot_with_hook<F: FnOnce()>(&self, before_publish: F) -> usize {
        if self.shards.is_empty() || !self.pin_upper_branches {
            self.upper_pin_snapshot.store(None);
            return 0;
        }
        const MAX_UPPER_SNAPSHOT_ENTRIES: usize = 8_192;
        let epoch_before = self.clear_epoch.load(Ordering::Acquire);
        let prev_guard = self.upper_pin_snapshot.load();
        let prev_snap = prev_guard.as_deref();
        let mut entries: UpperPinMap = HashMap::with_hasher(FastBuildHasher);
        for shard_lock in &self.shards {
            let shard = shard_lock.read().unwrap();
            let has_l2_plus = shard.level_counts[2..].iter().any(|&c| c > 0);
            if !has_l2_plus {
                continue;
            }
            for &slot in &shard.pinned_l2_plus {
                if entries.len() >= MAX_UPPER_SNAPSHOT_ENTRIES {
                    break;
                }
                let meta = shard.meta[slot];
                if meta.level >= 2 {
                    let page_arc = if let Some((existing, _)) =
                        prev_snap.and_then(|snap| snap.get(&meta.key))
                    {
                        Arc::clone(existing)
                    } else {
                        Arc::new(shard.page_ref(slot).clone())
                    };
                    entries.insert(meta.key, (page_arc, shard.branches[slot].clone()));
                }
            }
            if entries.len() >= MAX_UPPER_SNAPSHOT_ENTRIES {
                break;
            }
        }
        before_publish();
        let _pub_guard = self.upper_pin_lock.lock().unwrap();
        if self.clear_epoch.load(Ordering::Acquire) != epoch_before {
            return 0;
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

    /// Cache probe returning an owned `Arc<AlignedPage>` copy (prefer [`Self::get_with`] or
    /// [`Self::get_with_branch`] on hot paths for zero-copy in-slab reads).
    #[inline]
    pub fn get(&self, key: CacheKey) -> Option<Arc<AlignedPage>> {
        if self.shards.is_empty() {
            self.misses.inc();
            return None;
        }
        let shard = self.shards[self.shard_idx(key)].read().unwrap();
        if let Some(&slot) = shard.index.get(&key) {
            if shard.meta[slot].queue != QueueKind::PinnedUpper {
                bump_freq_saturating(&shard.freqs[slot]);
            }
            self.hits.inc();
            let mut out = self
                .frame_pool
                .pop()
                .unwrap_or_else(|| Arc::new(AlignedPage::zeroed()));
            Arc::get_mut(&mut out)
                .expect("fresh or pooled Arc has sole ownership")
                .0
                .copy_from_slice(&shard.page_ref(slot).0);
            return Some(out);
        }
        self.misses.inc();
        None
    }

    /// Probe the cache and run `f(&AlignedPage)` under a shared read lock (zero copy directly
    /// from the shard's exact-4 KiB slab, concurrent across all reader threads).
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
        if let Some(&slot) = shard.index.get(&key) {
            // Never dirty frequency counters on pinned branch pages or saturated (`>= 3`) leaves!
            // Pinned merkle leaves and S3-FIFO leaves use monotonic saturating CAS so concurrent
            // readers under a shared lock can never decrement `freq`.
            if shard.meta[slot].queue != QueueKind::PinnedUpper {
                bump_freq_saturating(&shard.freqs[slot]);
            }
            self.hits.inc();
            return Some(f(shard.page_ref(slot)));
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
        if let Some(&slot) = shard.index.get(&key) {
            if shard.meta[slot].queue != QueueKind::PinnedUpper {
                bump_freq_saturating(&shard.freqs[slot]);
            }
            self.hits.inc();
            return Some(f(shard.page_ref(slot), shard.branches[slot].as_deref()));
        }
        self.misses.inc();
        None
    }

    /// Non-stat-mutating fetch of `(Arc<AlignedPage>, Option<Arc<ParsedBranch>>)` for
    /// LeanStore-style lock-free upper-branch pointer swizzling inside `PrefixJumpTable`.
    #[inline]
    pub fn get_arc_and_branch(
        &self,
        key: CacheKey,
    ) -> Option<(Arc<AlignedPage>, Option<Arc<ParsedBranch>>)> {
        if self.shards.is_empty() {
            return None;
        }
        if let Some(snap) = self.upper_pin_snapshot.load().as_deref()
            && let Some((page, branch)) = snap.get(&key)
        {
            return Some((Arc::clone(page), branch.clone()));
        }
        let shard = self.shards[self.shard_idx(key)].read().unwrap();
        let &slot = shard.index.get(&key)?;
        Some((
            Arc::new(shard.page_ref(slot).clone()),
            shard.branches[slot].clone(),
        ))
    }

    /// Admission of a verified committed `Arc<AlignedPage>` with its tree level, copying bytes
    /// into the shard's exact-4 KiB slab and immediately recycling sole-owner transient `Arc`s
    /// back into `frame_pool`.
    pub fn insert_arc(&self, key: CacheKey, page: Arc<AlignedPage>, level: u8) {
        self.insert(key, &page, level);
        self.frame_pool.push(page);
    }

    /// Milestone 31: Admission of a verified Format v6 `merkle_root` leaf (`level == 0`) into the
    /// protected `pinned_upper` tier (Clock-LRU among pinned leaves, strictly below `BranchPage`s
    /// `level >= 1`, and 100% immune to `physical_root` flat-leaf scan eviction!), recycling
    /// sole-owner transient `Arc`s back into `frame_pool`.
    pub fn insert_arc_pinned_leaf(&self, key: CacheKey, page: Arc<AlignedPage>) {
        self.insert_pinned_leaf(key, &page);
        self.frame_pool.push(page);
    }

    /// Direct zero-`Arc` admission of a verified Format v6 `merkle_root` leaf (`level == 0`)
    /// into the protected `pinned_leaves` tier.
    pub fn insert_pinned_leaf(&self, key: CacheKey, page: &AlignedPage) {
        if self.shards.is_empty() {
            return;
        }
        let mut shard = self.shards[self.shard_idx(key)].write().unwrap();
        shard.insert_bytes(
            key,
            page,
            None,
            0,
            true,
            &self.evictions,
            &self.promotions,
            &self.ghost_hits,
        );
    }

    /// Non-blocking admission for progressive `read_pages_streaming` callbacks.
    ///
    /// Attempts `try_write()` on the target shard without blocking on concurrent readers (breaking
    /// any potential cross-thread cycle between a reader holding a shard read lock and an
    /// unresolved singleflight leader). Returns:
    /// - `Ok(needs_upper_refresh)`: admitted (or cache disabled) and transient `page` recycled;
    ///   caller should invoke `refresh_upper_pin_if_needed()` after the streaming wave completes
    ///   if `true`.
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
        match self.shards[self.shard_idx(key)].try_write() {
            Ok(mut shard) => shard.insert_bytes(
                key,
                &page,
                parsed_branch,
                level,
                pinned_leaf,
                &self.evictions,
                &self.promotions,
                &self.ghost_hits,
            ),
            Err(std::sync::TryLockError::WouldBlock) => return Err(page),
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner().insert_bytes(
                key,
                &page,
                parsed_branch,
                level,
                pinned_leaf,
                &self.evictions,
                &self.promotions,
                &self.ghost_hits,
            ),
        }
        self.frame_pool.push(page);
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

    /// Borrowed-page batch admission helper for checkpoint `cache_admit`: copies the verified page
    /// directly into the shard's exact-4 KiB slab (zero `Arc` allocation) and defers the
    /// `UpperTreePinSnapshot` rebuild so the caller refreshes it once per checkpoint batch.
    ///
    /// Returns `true` if a `level >= 2` upper branch was admitted and the caller should invoke
    /// [`Self::refresh_upper_pin_if_needed`] once after the batch completes.
    pub(crate) fn insert_ref_deferred_refresh(
        &self,
        key: CacheKey,
        page: &AlignedPage,
        level: u8,
        pinned_leaf: bool,
    ) -> bool {
        if self.shards.is_empty() {
            return false;
        }
        let parsed_branch = if !pinned_leaf && level >= 1 {
            KvPageView::from_verified_cached(page)
                .ok()
                .and_then(|v| v.to_parsed_branch())
                .map(Arc::new)
        } else {
            None
        };
        {
            let mut shard = self.shards[self.shard_idx(key)].write().unwrap();
            shard.insert_bytes(
                key,
                page,
                parsed_branch,
                level,
                pinned_leaf,
                &self.evictions,
                &self.promotions,
                &self.ghost_hits,
            );
        }
        if !pinned_leaf && level >= 2 && self.pin_upper_branches {
            self.upper_pin_dirty.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    /// Direct zero-`Arc` admission of a verified committed page with its tree level (`0` = data,
    /// `>=1` = branch) straight into the shard's exact-4 KiB slab.
    pub fn insert(&self, key: CacheKey, page: &AlignedPage, level: u8) {
        if self.shards.is_empty() {
            return;
        }
        // Materialize L1-resident `ParsedBranch` outside the shard write lock for `level >= 1`.
        let parsed_branch = if level >= 1 {
            KvPageView::from_verified_cached(page)
                .ok()
                .and_then(|v| v.to_parsed_branch())
                .map(Arc::new)
        } else {
            None
        };
        {
            let mut shard = self.shards[self.shard_idx(key)].write().unwrap();
            shard.insert_bytes(
                key,
                page,
                parsed_branch,
                level,
                false,
                &self.evictions,
                &self.promotions,
                &self.ghost_hits,
            );
        }
        if level >= 2 && self.pin_upper_branches {
            let dirty = self.upper_pin_dirty.fetch_add(1, Ordering::Relaxed) + 1;
            if dirty == 1 || dirty == 8 || dirty == 32 || dirty.is_multiple_of(128) {
                self.maybe_refresh_upper_pin_snapshot();
            }
        }
    }

    /// Non-evicting direct-to-tier admission for post-restart hot-page cache rehydration.
    ///
    /// Returns `true` if admitted into a free slot, or `false` if already resident, disabled, or
    /// the target shard is already full. Always recycles sole-owner `page` back into `frame_pool`.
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
        let admitted = {
            let mut shard = self.shards[self.shard_idx(key)].write().unwrap();
            shard.insert_warmed_bytes(key, &page, parsed_branch, level, pinned_leaf, admit_main)
        };
        self.frame_pool.push(page);
        admitted
    }

    /// Export up to `max_pages` resident hot-page `(page_id, birth_generation)` hints for
    /// `instance_id` in strict cache-value priority order:
    /// 1. `pinned_upper` (`level >= 2` first, then `level == 1`)
    /// 2. `pinned_leaves` (Format v6 `merkle_root` leaves, highest frequency first)
    /// 3. `main` (S3-FIFO multi-hit leaves, highest frequency first)
    /// 4. `small` (only if total is still below `max_pages`, highest frequency first)
    ///
    /// Scans stable per-shard slot indices in bounded (`<= 2,048`-slot) non-allocating read-lock
    /// copies into reusable scratch storage, then deduplicates and buckets outside the lock so
    /// live readers and writers are never stalled and continuously resident pages are never
    /// skipped by concurrent S3-FIFO/Clock rotations.
    pub fn collect_hot_page_hints(
        &self,
        instance_id: u64,
        max_pages: usize,
    ) -> HotPageHintSnapshot {
        self.collect_hot_page_hints_inner(
            instance_id,
            max_pages,
            None,
            || true,
            HOT_HINT_LOCK_CHUNK,
        )
        .unwrap_or_default()
    }

    /// Cancellable variant of [`Self::collect_hot_page_hints`] that checks `cancel` (before and
    /// after invoking `on_chunk_yield()`) outside shard read locks between shards, every
    /// `<= 2,048` frame slots, and during final snapshot assembly.
    ///
    /// Returns `None` immediately when `cancel` is set or `on_chunk_yield()` returns `false`.
    pub fn collect_hot_page_hints_cancellable<F>(
        &self,
        instance_id: u64,
        max_pages: usize,
        cancel: &AtomicBool,
        on_chunk_yield: F,
    ) -> Option<HotPageHintSnapshot>
    where
        F: FnMut() -> bool,
    {
        self.collect_hot_page_hints_inner(
            instance_id,
            max_pages,
            Some(cancel),
            on_chunk_yield,
            HOT_HINT_LOCK_CHUNK,
        )
    }

    fn collect_hot_page_hints_inner<F>(
        &self,
        instance_id: u64,
        max_pages: usize,
        cancel: Option<&AtomicBool>,
        mut on_chunk_yield: F,
        chunk_size: usize,
    ) -> Option<HotPageHintSnapshot>
    where
        F: FnMut() -> bool,
    {
        #[derive(Clone, Copy)]
        struct SlotHintSample {
            page_id: PageId,
            birth_generation: u64,
            level: u8,
            queue: QueueKind,
            freq: u8,
        }

        let chunk_size = chunk_size.max(1);
        let is_cancelled =
            |cancel: Option<&AtomicBool>| cancel.is_some_and(|c| c.load(Ordering::Acquire));
        let should_stop = |cancel: Option<&AtomicBool>, on_yield: &mut F| -> bool {
            if is_cancelled(cancel) {
                return true;
            }
            if !on_yield() {
                return true;
            }
            is_cancelled(cancel)
        };

        if should_stop(cancel, &mut on_chunk_yield) {
            return None;
        }
        if self.shards.is_empty() || max_pages == 0 {
            return Some(HotPageHintSnapshot::default());
        }
        let mut upper_l2_plus: Vec<(PageId, u64)> = Vec::new();
        let mut upper_l1: Vec<(PageId, u64)> = Vec::new();
        let mut pinned_leaves_by_freq: [Vec<(PageId, u64)>; 4] = Default::default();
        let mut main_by_freq: [Vec<(PageId, u64)>; 4] = Default::default();
        let mut small_by_freq: [Vec<(PageId, u64)>; 4] = Default::default();
        // Fixed-capacity reusable scratch buffer populated under `shard_lock.read()` so ZERO
        // HashSet/Vec allocations or rehashing ever occur while holding a shard read lock.
        let mut chunk_scratch: Vec<SlotHintSample> = Vec::with_capacity(chunk_size);
        // Per-shard dedup set used ONLY when a shard spans > 1 chunk (so an evicted & re-admitted
        // page landing in a later slot index cannot appear twice). Keys are strictly disjoint
        // across shards, so clearing between shards keeps peak RAM <= 1/shard_count of cache.
        let mut shard_seen: HashSet<(PageId, u64), FastBuildHasher> =
            HashSet::with_hasher(FastBuildHasher);

        for shard_lock in &self.shards {
            if upper_l2_plus.len() >= max_pages {
                break;
            }
            let mut offset = 0usize;
            let mut multi_chunk = false;
            loop {
                if should_stop(cancel, &mut on_chunk_yield) {
                    return None;
                }
                chunk_scratch.clear();
                let reached_end = {
                    let shard = shard_lock.read().unwrap();
                    let len = shard.slot_count;
                    if offset >= len {
                        true
                    } else {
                        let end = (offset + chunk_size).min(len);
                        if offset == 0 && end < len {
                            multi_chunk = true;
                        }
                        for slot in offset..end {
                            let meta = shard.meta[slot];
                            if meta.queue != QueueKind::Free
                                && meta.key.instance_id == instance_id
                                && meta.key.page_id >= 2
                            {
                                chunk_scratch.push(SlotHintSample {
                                    page_id: meta.key.page_id,
                                    birth_generation: meta.key.birth_generation,
                                    level: meta.level,
                                    queue: meta.queue,
                                    freq: shard.freqs[slot].load(Ordering::Relaxed).min(3),
                                });
                            }
                        }
                        offset = end;
                        offset >= len
                    }
                };

                if offset == chunk_size && multi_chunk {
                    shard_seen.clear();
                }

                // Bucket & deduplicate strictly OUTSIDE the shard read lock!
                for sample in &chunk_scratch {
                    let entry = (sample.page_id, sample.birth_generation);
                    match sample.queue {
                        QueueKind::Free => {}
                        QueueKind::PinnedUpper => {
                            if sample.level >= 2 {
                                if upper_l2_plus.len() < max_pages
                                    && (!multi_chunk || shard_seen.insert(entry))
                                {
                                    upper_l2_plus.push(entry);
                                }
                            } else if upper_l2_plus.len() + upper_l1.len() < max_pages
                                && (!multi_chunk || shard_seen.insert(entry))
                            {
                                upper_l1.push(entry);
                            }
                        }
                        QueueKind::PinnedLeaf => {
                            let rem_after_upper =
                                max_pages.saturating_sub(upper_l2_plus.len() + upper_l1.len());
                            if rem_after_upper > 0 {
                                let f = sample.freq as usize;
                                let higher: usize = pinned_leaves_by_freq[(f + 1)..]
                                    .iter()
                                    .map(Vec::len)
                                    .sum();
                                if higher + pinned_leaves_by_freq[f].len() < rem_after_upper
                                    && (!multi_chunk || shard_seen.insert(entry))
                                {
                                    pinned_leaves_by_freq[f].push(entry);
                                }
                            }
                        }
                        QueueKind::Main => {
                            let rem_after_upper =
                                max_pages.saturating_sub(upper_l2_plus.len() + upper_l1.len());
                            let pinned_leaves_count: usize =
                                pinned_leaves_by_freq.iter().map(Vec::len).sum();
                            let rem_after_pleaves =
                                rem_after_upper.saturating_sub(pinned_leaves_count);
                            if rem_after_pleaves > 0 {
                                let f = sample.freq as usize;
                                let higher: usize =
                                    main_by_freq[(f + 1)..].iter().map(Vec::len).sum();
                                if higher + main_by_freq[f].len() < rem_after_pleaves
                                    && (!multi_chunk || shard_seen.insert(entry))
                                {
                                    main_by_freq[f].push(entry);
                                }
                            }
                        }
                        QueueKind::Small => {
                            let rem_after_upper =
                                max_pages.saturating_sub(upper_l2_plus.len() + upper_l1.len());
                            let pinned_leaves_count: usize =
                                pinned_leaves_by_freq.iter().map(Vec::len).sum();
                            let main_count: usize = main_by_freq.iter().map(Vec::len).sum();
                            let rem_after_main = rem_after_upper
                                .saturating_sub(pinned_leaves_count)
                                .saturating_sub(main_count);
                            if rem_after_main > 0 {
                                let f = sample.freq as usize;
                                let higher: usize =
                                    small_by_freq[(f + 1)..].iter().map(Vec::len).sum();
                                if higher + small_by_freq[f].len() < rem_after_main
                                    && (!multi_chunk || shard_seen.insert(entry))
                                {
                                    small_by_freq[f].push(entry);
                                }
                            }
                        }
                    }
                }

                if reached_end || upper_l2_plus.len() >= max_pages {
                    break;
                }
            }
        }

        if should_stop(cancel, &mut on_chunk_yield) {
            return None;
        }

        let mut remaining = max_pages;
        let mut out = HotPageHintSnapshot::default();

        let mut take_buckets = |buckets: Vec<Vec<(PageId, u64)>>,
                                dst: &mut Vec<(PageId, u64)>,
                                rem: &mut usize|
         -> bool {
            if *rem == 0 {
                return true;
            }
            let total_avail: usize = buckets.iter().map(Vec::len).sum();
            let target_len = total_avail.min(*rem);
            if target_len == 0 {
                return true;
            }
            // Fast O(1) ownership transfer when a single non-empty bucket covers the whole tier.
            let non_empty_count = buckets.iter().filter(|b| !b.is_empty()).count();
            if non_empty_count == 1 {
                let only = buckets
                    .into_iter()
                    .find(|b| !b.is_empty())
                    .expect("counted one non-empty bucket");
                if only.len() <= *rem {
                    *rem -= only.len();
                    *dst = only;
                    return true;
                }
                dst.reserve_exact(target_len);
                for chunk in only[..target_len].chunks(chunk_size) {
                    if should_stop(cancel, &mut on_chunk_yield) {
                        return false;
                    }
                    dst.extend_from_slice(chunk);
                }
                *rem -= target_len;
                return true;
            }
            // Preallocate exact final capacity so chunked copies never trigger mid-loop
            // full-vector reallocations.
            dst.reserve_exact(target_len);
            for src in buckets {
                if *rem == 0 {
                    break;
                }
                if src.is_empty() {
                    continue;
                }
                let take = src.len().min(*rem);
                for chunk in src[..take].chunks(chunk_size) {
                    if should_stop(cancel, &mut on_chunk_yield) {
                        return false;
                    }
                    dst.extend_from_slice(chunk);
                }
                *rem -= take;
            }
            true
        };

        if !take_buckets(
            vec![upper_l2_plus, upper_l1],
            &mut out.pinned_upper,
            &mut remaining,
        ) {
            return None;
        }
        if !take_buckets(
            pinned_leaves_by_freq.into_iter().rev().collect(),
            &mut out.pinned_leaves,
            &mut remaining,
        ) {
            return None;
        }
        if !take_buckets(
            main_by_freq.into_iter().rev().collect(),
            &mut out.main,
            &mut remaining,
        ) {
            return None;
        }
        if !take_buckets(
            small_by_freq.into_iter().rev().collect(),
            &mut out.small,
            &mut remaining,
        ) {
            return None;
        }
        Some(out)
    }

    /// Globally unique cache generation token that advances on every construction and [`Self::clear`]
    /// so thread-local leaf scratch caches invalidate in 1 load without ever colliding across
    /// database replacement on the same `PageStore`.
    #[inline]
    pub(crate) fn cache_gen(&self) -> u64 {
        self.cache_gen.load(Ordering::Acquire)
    }

    /// Clear all cached pages (useful for cold-cache benchmarks). Preallocated caches preserve
    /// their pre-faulted slab chunks; lazy caches release slab chunks immediately.
    pub fn clear(&self) {
        let _pub_guard = self.upper_pin_lock.lock().unwrap();
        self.clear_epoch.fetch_add(1, Ordering::AcqRel);
        let next_gen = NEXT_CACHE_GEN.fetch_add(1, Ordering::Relaxed);
        self.cache_gen.store(next_gen, Ordering::Release);
        self.upper_pin_snapshot.store(None);
        self.upper_pin_dirty.store(0, Ordering::Relaxed);
        for shard in &self.shards {
            shard.write().unwrap().clear(self.preallocate_frames);
        }
        self.clear_epoch.fetch_add(1, Ordering::AcqRel);
        self.upper_pin_snapshot.store(None);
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

    fn key(id: u64) -> CacheKey {
        CacheKey {
            instance_id: 12,
            page_id: id,
            birth_generation: 1,
        }
    }

    fn page() -> Arc<AlignedPage> {
        Arc::new(AlignedPage::zeroed())
    }

    #[test]
    fn pinned_l2_plus_index_tracks_inserts_evictions_and_clear() {
        let cache = S3FifoPageCache::with_options(64 * BYTES_PER_FRAME_BUDGET, true);
        // Mix level 1 and level 2+ pages across shards.
        for id in 0..40 {
            cache.insert_arc(key(id), page(), 1);
        }
        for id in 100..112 {
            cache.insert_arc(key(id), page(), 2);
        }
        for id in 200..204 {
            cache.insert_arc(key(id), page(), 3);
        }
        let count = cache.refresh_upper_pin_snapshot();
        assert_eq!(
            count, 16,
            "snapshot must contain exactly the 16 level>=2 pages"
        );
        for id in 100..112 {
            assert!(cache.get_upper_pin_with(key(id), |_, _| ()).is_some());
        }
        for id in 200..204 {
            assert!(cache.get_upper_pin_with(key(id), |_, _| ()).is_some());
        }
        for id in 0..40 {
            assert!(cache.get_upper_pin_with(key(id), |_, _| ()).is_none());
        }
        cache.clear();
        assert_eq!(cache.refresh_upper_pin_snapshot(), 0);
        assert!(cache.get_upper_pin_with(key(100), |_, _| ()).is_none());
    }

    #[test]
    fn clear_serializes_with_concurrent_refresh_so_readers_never_see_pre_clear_snapshot() {
        let cache = Arc::new(S3FifoPageCache::with_options(
            64 * BYTES_PER_FRAME_BUDGET,
            true,
        ));
        let k = key(1000);
        cache.insert_arc(k, page(), 2);

        // Deterministically pause the refresher AFTER it has captured `k` from the shards and
        // right BEFORE it acquires `upper_pin_publish_lock`, run `clear()` to completion on this
        // thread, and then release the refresher to verify it cannot publish the stale snapshot.
        let captured = Arc::new(std::sync::Barrier::new(2));
        let cleared = Arc::new(std::sync::Barrier::new(2));
        let c_ref = Arc::clone(&cache);
        let cap_ref = Arc::clone(&captured);
        let clr_ref = Arc::clone(&cleared);
        let refresher = std::thread::spawn(move || {
            c_ref.refresh_upper_pin_snapshot_with_hook(|| {
                cap_ref.wait();
                clr_ref.wait();
            })
        });

        captured.wait();
        cache.clear();
        assert!(
            cache.get_upper_pin_with(k, |_, _| ()).is_none(),
            "pre-clear key must not be visible immediately after clear()"
        );
        cleared.wait();
        let published = refresher.join().unwrap();
        assert_eq!(
            published, 0,
            "stale refresh started before clear() must abort publication"
        );
        assert!(
            cache.get_upper_pin_with(k, |_, _| ()).is_none(),
            "pre-clear key must never reappear after stale refresh finishes"
        );
        assert_eq!(cache.upper_pin_snapshot_len(), 0);
    }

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

    #[test]
    fn collect_hot_page_hints_chunked_dedup_and_cancellation() {
        // 1. Single-shard cache (15 frames) forces true same-shard multi-chunk continuation
        //    with `chunk_size = 2` (8 chunks inside shard 0!) and proves continuously resident
        //    high-priority pages are NEVER skipped even under concurrent S3-FIFO/Clock rotations!
        let single_shard_cache =
            S3FifoPageCache::with_options(15 * BYTES_PER_FRAME_BUDGET, true);
        assert_eq!(single_shard_cache.shards.len(), 1);
        let page = Arc::new(AlignedPage::zeroed());

        // Populate 2 upper L2, 1 upper L1, 2 pinned leaves, 8 main leaves, and 2 small leaves
        // inside shard 0.
        for pid in 2u64..4 {
            single_shard_cache.insert_arc(
                CacheKey {
                    instance_id: 1,
                    page_id: pid,
                    birth_generation: 0,
                },
                Arc::clone(&page),
                2,
            );
        }
        single_shard_cache.insert_arc(
            CacheKey {
                instance_id: 1,
                page_id: 4,
                birth_generation: 0,
            },
            Arc::clone(&page),
            1,
        );
        for pid in 5u64..7 {
            single_shard_cache.insert_arc_pinned_leaf(
                CacheKey {
                    instance_id: 1,
                    page_id: pid,
                    birth_generation: 1,
                },
                Arc::clone(&page),
            );
        }
        let mut main_keys = Vec::new();
        for pid in 10u64..18 {
            let k = CacheKey {
                instance_id: 1,
                page_id: pid,
                birth_generation: 2,
            };
            assert!(single_shard_cache.insert_arc_warmed(k, Arc::clone(&page), 0, false, true));
            // Bump freq on pid 17 to 3 so it must always be preserved in main!
            if pid == 17 {
                for _ in 0..4 {
                    assert!(single_shard_cache.get_with(k, |_| ()).is_some());
                }
            }
            main_keys.push(k);
        }
        for pid in 20u64..22 {
            let k = CacheKey {
                instance_id: 1,
                page_id: pid,
                birth_generation: 2,
            };
            single_shard_cache.insert_arc(k, Arc::clone(&page), 0);
            // Bump freq on every small entry so the next eviction promotes small -> main and
            // triggers a real Clock rotation inside `main`!
            assert!(single_shard_cache.get_with(k, |_| ()).is_some());
        }
        // Give the front of `main` freq >= 1 so `evict_main` actually rotates `main`!
        let main_front_before = *single_shard_cache.shards[0]
            .read()
            .unwrap()
            .main
            .front()
            .expect("non-empty main queue");
        let main_front_key = single_shard_cache.shards[0].read().unwrap().meta[main_front_before].key;
        assert!(single_shard_cache.get_with(main_front_key, |_| ()).is_some());

        let unchunked = single_shard_cache.collect_hot_page_hints(1, 64);
        let cancel = AtomicBool::new(false);
        let mut yields = 0usize;
        let mut main_rotated = false;
        let chunked = single_shard_cache
            .collect_hot_page_hints_inner(
                1,
                64,
                Some(&cancel),
                || {
                    yields += 1;
                    // Trigger an eviction + real `main` Clock rotation mid-shard on chunk #2!
                    // Continuously resident freq-3 page (pid=17) must NEVER be skipped!
                    if yields == 3 {
                        for extra_pid in 99u64..103 {
                            let evict_trigger = CacheKey {
                                instance_id: 1,
                                page_id: extra_pid,
                                birth_generation: 9,
                            };
                            single_shard_cache.insert_arc(evict_trigger, Arc::clone(&page), 0);
                        }
                        let shard = single_shard_cache.shards[0].read().unwrap();
                        let main_front_after = *shard
                            .main
                            .front()
                            .expect("non-empty main queue after rotation");
                        // True Clock rotation: `main_front_before` moved off the front while
                        // remaining resident inside `main` with its frequency decremented to 0!
                        main_rotated = main_front_after != main_front_before
                            && shard.main.contains(&main_front_before)
                            && shard.freqs[main_front_before].load(Ordering::Relaxed) == 0;
                        drop(shard);
                        let _ = single_shard_cache.get_with(main_keys[7], |_| ());
                    }
                    true
                },
                2,
            )
            .expect("multi-chunk same-shard scan must succeed");
        assert!(
            main_rotated,
            "expected mid-shard insertions to rotate `main` queue"
        );
        assert!(
            yields >= 8,
            "expected >= 8 yields across single-shard chunks, got {yields}"
        );
        assert_eq!(chunked.pinned_upper, unchunked.pinned_upper);
        assert_eq!(chunked.pinned_leaves, unchunked.pinned_leaves);
        assert!(
            chunked.main.contains(&(17, 2)),
            "continuously resident freq-3 page must NEVER be skipped by mid-shard rotation"
        );
        let mut uniq_single: HashSet<(PageId, u64), FastBuildHasher> =
            HashSet::with_hasher(FastBuildHasher);
        for entry in chunked
            .pinned_upper
            .iter()
            .chain(chunked.pinned_leaves.iter())
            .chain(chunked.main.iter())
            .chain(chunked.small.iter())
        {
            assert!(uniq_single.insert(*entry), "duplicate entry {entry:?}");
        }

        // Mid-shard cancellation stops INSIDE shard 0 (before reaching chunk 8)!
        let mut mid_shard_calls = 0usize;
        assert!(
            single_shard_cache
                .collect_hot_page_hints_inner(
                    1,
                    64,
                    Some(&cancel),
                    || {
                        mid_shard_calls += 1;
                        mid_shard_calls < 3
                    },
                    2,
                )
                .is_none()
        );
        assert_eq!(mid_shard_calls, 3);

        // Pre-set cancel returns None immediately with 0 yields.
        let pre_cancel = AtomicBool::new(true);
        let mut pre_yields = 0usize;
        assert!(
            single_shard_cache
                .collect_hot_page_hints_cancellable(1, 64, &pre_cancel, || {
                    pre_yields += 1;
                    true
                })
                .is_none()
        );
        assert_eq!(pre_yields, 0);

        // Cancellation set DURING on_chunk_yield (even when returning true!) is observed immediately!
        let during_cancel = AtomicBool::new(false);
        let mut during_calls = 0usize;
        assert!(
            single_shard_cache
                .collect_hot_page_hints_inner(
                    1,
                    64,
                    Some(&during_cancel),
                    || {
                        during_calls += 1;
                        if during_calls == 2 {
                            during_cancel.store(true, Ordering::Release);
                        }
                        true
                    },
                    2,
                )
                .is_none()
        );
        assert_eq!(during_calls, 2);

        // 2. Concurrent multi-thread mutation stress across multi-chunk single shard produces
        //    zero panics and zero duplicate `(page_id, birth_generation)` pairs!
        let stress_cache = Arc::new(single_shard_cache);
        let stop = Arc::new(AtomicBool::new(false));
        let w_cache = Arc::clone(&stress_cache);
        let w_stop = Arc::clone(&stop);
        let writer = std::thread::spawn(move || {
            let p = Arc::new(AlignedPage::zeroed());
            let mut birth_gen = 3u64;
            while !w_stop.load(Ordering::Relaxed) {
                for pid in 10u64..40 {
                    let k = CacheKey {
                        instance_id: 1,
                        page_id: pid,
                        birth_generation: birth_gen % 4,
                    };
                    w_cache.insert_arc(k, Arc::clone(&p), 0);
                    let _ = w_cache.get_with(k, |_| ());
                }
                birth_gen = birth_gen.wrapping_add(1);
            }
        });
        for _ in 0..16 {
            let snap = stress_cache
                .collect_hot_page_hints_inner(1, 64, Some(&cancel), || true, 2)
                .expect("concurrent chunked scan must succeed");
            let mut uniq: HashSet<(PageId, u64), FastBuildHasher> =
                HashSet::with_hasher(FastBuildHasher);
            for entry in snap
                .pinned_upper
                .iter()
                .chain(snap.pinned_leaves.iter())
                .chain(snap.main.iter())
                .chain(snap.small.iter())
            {
                assert!(
                    uniq.insert(*entry),
                    "chunked scan must never emit duplicate hint {entry:?}"
                );
            }
        }
        stop.store(true, Ordering::Relaxed);
        writer.join().unwrap();
    }

    #[test]
    fn exact_4k_slab_growth_partial_tail_recycle_and_clear() {
        // 1. Directly exercise `Shard` across chunk boundaries (`SLAB_CHUNK_PAGES = 32`), partial
        //    tail chunks, slot >= 32 and >= 64 indexing, eviction reuse, and clear(true/false).
        for &cap in &[1usize, 31, 32, 33, 45, 63, 64, 65] {
            for &prealloc in &[false, true] {
                let mut shard = Shard::new(cap, 0, prealloc);
                let expected_chunks = cap.div_ceil(SLAB_CHUNK_PAGES);
                if prealloc {
                    assert_eq!(shard.chunks.len(), expected_chunks);
                    assert_eq!(shard.slot_count, cap);
                    let total_slab_slots: usize = shard.chunks.iter().map(|c| c.len()).sum();
                    assert_eq!(total_slab_slots, cap);
                } else {
                    assert!(shard.chunks.is_empty());
                    assert_eq!(shard.slot_count, 0);
                }

                let ev = AtomicU64::new(0);
                let pr = AtomicU64::new(0);
                let gh = AtomicU64::new(0);
                let fill_total = cap + 25;
                for pid in 1..=(fill_total as u64) {
                    let mut page = AlignedPage::zeroed();
                    page.0[0..8].copy_from_slice(&pid.to_le_bytes());
                    page.0[PAGE_SIZE - 8..PAGE_SIZE].copy_from_slice(&(!pid).to_le_bytes());
                    let k = CacheKey {
                        instance_id: 9,
                        page_id: pid,
                        birth_generation: 1,
                    };
                    shard.insert_bytes(k, &page, None, 0, false, &ev, &pr, &gh);
                }
                assert_eq!(shard.chunks.len(), expected_chunks);
                assert_eq!(shard.slot_count, cap);
                let total_slab_slots: usize = shard.chunks.iter().map(|c| c.len()).sum();
                assert_eq!(total_slab_slots, cap);
                assert_eq!(shard.index.len(), cap);
                assert!(ev.load(Ordering::Relaxed) >= 25);

                // Every currently resident entry must match its exact key payload (zero aliasing!).
                for (&k, &slot) in &shard.index {
                    let p = shard.page_ref(slot);
                    assert_eq!(&p.0[0..8], &k.page_id.to_le_bytes());
                    assert_eq!(&p.0[PAGE_SIZE - 8..PAGE_SIZE], &(!k.page_id).to_le_bytes());
                }

                // Clear, verify chunk retention/release, and refill across the full capacity.
                shard.clear(prealloc);
                assert_eq!(shard.index.len(), 0);
                if prealloc {
                    assert_eq!(shard.chunks.len(), expected_chunks);
                    assert_eq!(shard.free_slots.len(), cap);
                } else {
                    assert!(shard.chunks.is_empty());
                    assert_eq!(shard.slot_count, 0);
                }
                for pid in 1000..=(1000 + cap as u64 - 1) {
                    let mut page = AlignedPage::zeroed();
                    page.0[0..8].copy_from_slice(&pid.to_le_bytes());
                    let k = CacheKey {
                        instance_id: 9,
                        page_id: pid,
                        birth_generation: 2,
                    };
                    shard.insert_bytes(k, &page, None, 0, false, &ev, &pr, &gh);
                }
                assert_eq!(shard.index.len(), cap);
                for (&k, &slot) in &shard.index {
                    assert_eq!(&shard.page_ref(slot).0[0..8], &k.page_id.to_le_bytes());
                }
            }
        }

        // 2. Verify `S3FifoPageCache` transient `PageFramePool` proportional cap & recycling.
        let cache = S3FifoPageCache::with_full_options(512 * BYTES_PER_FRAME_BUDGET, true, true);
        assert_eq!(cache.capacity_frames(), 512);
        let init_pool = cache.frame_pool_stats();
        assert_eq!(init_pool.max_frames, 32); // 512 / 16 = 32 (never 2x duplication!)
        assert_eq!(init_pool.preallocated_frames, 32);
        let k0 = CacheKey {
            instance_id: 3,
            page_id: 42,
            birth_generation: 7,
        };
        let mut p = AlignedPage::zeroed();
        p.0[0] = 0xAB;
        p.0[PAGE_SIZE - 1] = 0xCD;
        cache.insert_arc(k0, Arc::new(p), 0);
        assert_eq!(
            cache.get_with(k0, |g| (g.0[0], g.0[PAGE_SIZE - 1])),
            Some((0xAB, 0xCD))
        );
        cache.clear();
        assert!(!cache.contains(k0));
        assert!(cache.get_upper_pin_with(k0, |_, _| ()).is_none());
    }

    #[test]
    fn frame_pool_strict_atomic_cap_under_concurrent_saturation() {
        let max_frames = 32usize;
        let pool = Arc::new(PageFramePool::new(max_frames));
        std::thread::scope(|s| {
            for t in 0..16usize {
                let pool = Arc::clone(&pool);
                s.spawn(move || {
                    if t % 4 == 0 {
                        pool.preallocate(max_frames);
                    }
                    for i in 0..200 {
                        let page = pool
                            .pop()
                            .unwrap_or_else(|| Arc::new(AlignedPage::zeroed()));
                        pool.push(page);
                        if i % 10 == 0 {
                            let st = pool.stats();
                            assert!(
                                st.available_frames <= max_frames,
                                "PageFramePool exceeded max_frames: {} > {}",
                                st.available_frames,
                                max_frames
                            );
                        }
                    }
                });
            }
        });
        let physical_frames: usize = pool.shards.iter().map(|s| s.lock().unwrap().len()).sum();
        let st = pool.stats();
        assert_eq!(physical_frames, st.available_frames);
        assert!(physical_frames <= max_frames);

        // Verify `preallocate(count)` preserves target-occupancy (idempotent) semantics.
        let idemp = PageFramePool::new(64);
        idemp.preallocate(16);
        idemp.preallocate(16);
        let phys_idemp: usize = idemp.shards.iter().map(|s| s.lock().unwrap().len()).sum();
        assert_eq!(phys_idemp, 16);
        assert_eq!(idemp.stats().available_frames, 16);
    }

    #[test]
    fn s9_pinned_and_warmed_admission_clears_stale_ghost_membership() {
        let ev = AtomicU64::new(0);
        let pr = AtomicU64::new(0);
        let gh = AtomicU64::new(0);
        let page = AlignedPage::zeroed();
        let mk_key = |pid: u64| CacheKey {
            instance_id: 1,
            page_id: pid,
            birth_generation: 1,
        };

        // 1. PinnedLeaf re-admission of a ghost-evicted key must clear `ghost_set`.
        let mut shard = Shard::new(2, 1, false);
        let ka = mk_key(1);
        let kb = mk_key(2);
        let kc = mk_key(3);
        shard.insert_bytes(ka, &page, None, 0, false, &ev, &pr, &gh);
        shard.insert_bytes(kb, &page, None, 0, false, &ev, &pr, &gh);
        shard.insert_bytes(kc, &page, None, 0, false, &ev, &pr, &gh);
        assert!(shard.ghost_set.contains_key(&ka), "ka should have evicted to ghost");
        assert!(!shard.index.contains_key(&ka));
        shard.insert_bytes(ka, &page, None, 0, true, &ev, &pr, &gh);
        assert!(shard.index.contains_key(&ka));
        assert!(
            !shard.ghost_set.contains_key(&ka),
            "PinnedLeaf admission must clear stale ghost membership for resident key"
        );

        // 2. PinnedUpper re-admission of a ghost-evicted key must clear `ghost_set`.
        let mut shard2 = Shard::new(2, 1, false);
        shard2.insert_bytes(ka, &page, None, 0, false, &ev, &pr, &gh);
        shard2.insert_bytes(kb, &page, None, 0, false, &ev, &pr, &gh);
        shard2.insert_bytes(kc, &page, None, 0, false, &ev, &pr, &gh);
        assert!(shard2.ghost_set.contains_key(&ka));
        shard2.insert_bytes(ka, &page, None, 2, false, &ev, &pr, &gh);
        assert!(shard2.index.contains_key(&ka));
        assert!(
            !shard2.ghost_set.contains_key(&ka),
            "PinnedUpper admission must clear stale ghost membership for resident key"
        );

        // 3. Warmed admission (`insert_warmed_bytes`) of a key still in `ghost_set` must clear it.
        let mut shard3 = Shard::new(3, 1, false);
        shard3.insert_bytes(ka, &page, None, 0, false, &ev, &pr, &gh);
        shard3.insert_bytes(kb, &page, None, 0, false, &ev, &pr, &gh);
        shard3.insert_bytes(kc, &page, None, 0, false, &ev, &pr, &gh);
        // Push ka into ghost by filling and evicting it, then release a slot so warmed admission fits.
        let kd = mk_key(4);
        shard3.insert_bytes(kd, &page, None, 0, false, &ev, &pr, &gh);
        assert!(shard3.ghost_set.contains_key(&ka));
        let freed = shard3.evict_small(1, &ev, &pr).or_else(|| shard3.evict_main(&ev)).unwrap();
        shard3.free_slots.push(freed);
        assert!(shard3.insert_warmed_bytes(ka, &page, None, 0, false, true));
        assert!(shard3.index.contains_key(&ka));
        assert!(
            !shard3.ghost_set.contains_key(&ka),
            "insert_warmed_bytes must clear stale ghost membership for resident key"
        );

        // 4. Generation-tagged ghost queue must never let an older tombstone expire a newer ghost
        //    entry for the same key (P2-05 regression).
        let mut shard4 = Shard::new(4, 1, false);
        let ke = mk_key(5);
        let kf = mk_key(6);
        let kg = mk_key(7);
        let kh = mk_key(8);
        for k in [ka, kb, kc, kd, ke] {
            shard4.insert_bytes(k, &page, None, 0, false, &ev, &pr, &gh);
        }
        assert!(shard4.ghost_set.contains_key(&ka));
        // Re-admit `ka` as pinned (leaves older tombstone `(ka, seq1)` in `ghost_queue`), replace
        // it with pinned `kf`, then reinsert `ka` ordinarily and evict it to ghost again as `seq2`.
        shard4.insert_bytes(ka, &page, None, 0, true, &ev, &pr, &gh);
        assert!(!shard4.ghost_set.contains_key(&ka));
        shard4.insert_bytes(kf, &page, None, 0, true, &ev, &pr, &gh);
        shard4.insert_bytes(ka, &page, None, 0, false, &ev, &pr, &gh);
        // Hit remaining resident leaves so `ka` (freq=0 in small) is evicted to ghost with newer seq.
        for k in [kd, ke] {
            if let Some(&slot) = shard4.index.get(&k) {
                shard4.freqs[slot].store(2, Ordering::Relaxed);
            }
        }
        shard4.insert_bytes(kg, &page, None, 0, false, &ev, &pr, &gh);
        assert!(
            shard4.ghost_set.contains_key(&ka),
            "ka should be re-recorded in ghost_set with newer sequence"
        );
        // Expiring the older `(ka, seq1)` tombstone from `ghost_queue` must NOT erase `(ka, seq2)`!
        shard4.insert_bytes(kh, &page, None, 0, false, &ev, &pr, &gh);
        assert!(
            shard4.ghost_set.contains_key(&ka),
            "expiring an older ghost tombstone must NOT invalidate a newer ghost entry for the same key!"
        );
    }

    #[test]
    fn warmed_level2_upper_branch_published_in_upper_pin_snapshot() {
        let cache = S3FifoPageCache::with_full_options(256 * BYTES_PER_FRAME_BUDGET, true, true);
        let k_l1 = CacheKey {
            instance_id: 9,
            page_id: 101,
            birth_generation: 1,
        };
        let k_l2 = CacheKey {
            instance_id: 9,
            page_id: 202,
            birth_generation: 2,
        };
        let mut p_l1 = AlignedPage::zeroed();
        p_l1.0[0] = 0x11;
        let mut p_l2 = AlignedPage::zeroed();
        p_l2.0[0] = 0x22;

        assert!(cache.insert_arc_warmed(k_l1, Arc::new(p_l1), 1, false, false));
        assert!(cache.insert_arc_warmed(k_l2, Arc::new(p_l2), 2, false, false));

        assert_eq!(cache.refresh_upper_pin_snapshot(), 1);
        assert_eq!(cache.get_upper_pin_with(k_l2, |p, _| p.0[0]), Some(0x22));
        assert!(cache.get_upper_pin_with(k_l1, |_, _| ()).is_none());
    }
}
