#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::page::{AlignedPage, PAGE_SIZE, PageId};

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
}

#[derive(Clone, Copy, Debug)]
struct FrameMeta {
    key: CacheKey,
    freq: u8,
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
            freq: 0,
            level: 0,
            queue: QueueKind::Free,
        }
    }
}

struct Shard {
    frames: Vec<AlignedPage>,
    meta: Vec<FrameMeta>,
    free_slots: Vec<usize>,
    index: HashMap<CacheKey, usize>,
    small: VecDeque<usize>,
    main: VecDeque<usize>,
    small_cap: usize,
    main_cap: usize,
    ghost_queue: VecDeque<CacheKey>,
    ghost_set: HashSet<CacheKey>,
    ghost_cap: usize,
    level_counts: [u64; 8],
}

impl Shard {
    fn new(cap: usize) -> Self {
        let small_cap = if cap >= 2 { (cap / 10).max(1) } else { cap };
        let main_cap = cap.saturating_sub(small_cap);
        let ghost_cap = cap;
        let frames = vec![AlignedPage::zeroed(); cap];
        let meta = vec![FrameMeta::default(); cap];
        let free_slots = (0..cap).rev().collect();
        Self {
            frames,
            meta,
            free_slots,
            index: HashMap::with_capacity(cap),
            small: VecDeque::with_capacity(small_cap + 1),
            main: VecDeque::with_capacity(main_cap + 1),
            small_cap,
            main_cap,
            ghost_queue: VecDeque::with_capacity(ghost_cap + 1),
            ghost_set: HashSet::with_capacity(ghost_cap),
            ghost_cap,
            level_counts: [0; 8],
        }
    }

    fn evict_main(&mut self, evictions: &AtomicU64) -> Option<usize> {
        while let Some(slot) = self.main.pop_front() {
            if self.meta[slot].freq > 0 {
                self.meta[slot].freq -= 1;
                self.main.push_back(slot);
            } else {
                let old = self.meta[slot];
                self.index.remove(&old.key);
                let lvl = (old.level as usize).min(7);
                self.level_counts[lvl] = self.level_counts[lvl].saturating_sub(1);
                self.meta[slot].queue = QueueKind::Free;
                evictions.fetch_add(1, Ordering::Relaxed);
                return Some(slot);
            }
        }
        None
    }

    fn evict_small(
        &mut self,
        evictions: &AtomicU64,
        promotions: &AtomicU64,
    ) -> Option<usize> {
        while let Some(slot) = self.small.pop_front() {
            if self.meta[slot].freq >= 2 && self.main_cap > 0 {
                // Promote hot page from small FIFO to main FIFO.
                self.meta[slot].freq = 0;
                self.meta[slot].queue = QueueKind::Main;
                promotions.fetch_add(1, Ordering::Relaxed);
                if self.main.len() >= self.main_cap
                    && let Some(victim) = self.evict_main(evictions)
                {
                    self.free_slots.push(victim);
                }
                self.main.push_back(slot);
                if let Some(freed) = self.free_slots.pop() {
                    return Some(freed);
                }
            } else {
                // Evict from small FIFO and record key in ghost FIFO.
                let old = self.meta[slot];
                self.index.remove(&old.key);
                let lvl = (old.level as usize).min(7);
                self.level_counts[lvl] = self.level_counts[lvl].saturating_sub(1);
                self.meta[slot].queue = QueueKind::Free;
                evictions.fetch_add(1, Ordering::Relaxed);
                self.push_ghost(old.key);
                return Some(slot);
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

    fn insert(
        &mut self,
        key: CacheKey,
        page: &AlignedPage,
        level: u8,
        evictions: &AtomicU64,
        promotions: &AtomicU64,
        ghost_hits: &AtomicU64,
    ) {
        if self.frames.is_empty() {
            return;
        }
        if let Some(&slot) = self.index.get(&key) {
            self.meta[slot].freq = (self.meta[slot].freq + 1).min(3);
            return;
        }

        let in_ghost = self.ghost_set.remove(&key);
        if in_ghost {
            ghost_hits.fetch_add(1, Ordering::Relaxed);
        }
        let target_main = in_ghost && self.main_cap > 0;

        let slot = if target_main {
            if self.main.len() >= self.main_cap {
                self.evict_main(evictions)
                    .or_else(|| self.free_slots.pop())
                    .or_else(|| self.evict_small(evictions, promotions))
            } else {
                self.free_slots
                    .pop()
                    .or_else(|| self.evict_small(evictions, promotions))
                    .or_else(|| self.evict_main(evictions))
            }
        } else if self.small.len() >= self.small_cap {
            self.evict_small(evictions, promotions)
                .or_else(|| self.free_slots.pop())
                .or_else(|| self.evict_main(evictions))
        } else {
            self.free_slots
                .pop()
                .or_else(|| self.evict_small(evictions, promotions))
                .or_else(|| self.evict_main(evictions))
        };

        let Some(slot) = slot else {
            return;
        };

        self.frames[slot].0.copy_from_slice(&page.0);
        let queue = if target_main {
            self.main.push_back(slot);
            QueueKind::Main
        } else {
            self.small.push_back(slot);
            QueueKind::Small
        };
        self.meta[slot] = FrameMeta {
            key,
            freq: 0,
            level,
            queue,
        };
        self.index.insert(key, slot);
        let lvl = (level as usize).min(7);
        self.level_counts[lvl] += 1;
    }

    fn clear(&mut self) {
        self.index.clear();
        self.small.clear();
        self.main.clear();
        self.ghost_queue.clear();
        self.ghost_set.clear();
        self.free_slots.clear();
        for i in (0..self.frames.len()).rev() {
            self.meta[i].queue = QueueKind::Free;
            self.meta[i].freq = 0;
            self.free_slots.push(i);
        }
        self.level_counts = [0; 8];
    }
}

/// Telemetry snapshot for `S3FifoPageCache`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub budget_bytes: usize,
    pub capacity_frames: usize,
    pub resident_frames: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub promotions: u64,
    pub ghost_hits: u64,
    pub resident_by_level: [u64; 8],
}

/// Fixed-budget sharded S3-FIFO page cache per ARCHITECTURE.md §4.
///
/// Charges page frames, metadata, hash table slots, queue nodes, and ghost keys
/// strictly against `cache_bytes` at construction time.
pub struct S3FifoPageCache {
    shards: Vec<Mutex<Shard>>,
    budget_bytes: usize,
    capacity_frames: usize,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    promotions: AtomicU64,
    ghost_hits: AtomicU64,
}

/// Conservative per-frame memory overhead (page + meta + HashMap + queues + ghost key).
const BYTES_PER_FRAME_BUDGET: usize = PAGE_SIZE + 256;

impl S3FifoPageCache {
    pub fn new(cache_bytes: usize) -> Self {
        let total_frames = cache_bytes / BYTES_PER_FRAME_BUDGET;
        if total_frames == 0 {
            return Self {
                shards: Vec::new(),
                budget_bytes: cache_bytes,
                capacity_frames: 0,
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                evictions: AtomicU64::new(0),
                promotions: AtomicU64::new(0),
                ghost_hits: AtomicU64::new(0),
            };
        }

        let shard_count = if total_frames >= 64 {
            16
        } else if total_frames >= 16 {
            4
        } else {
            1
        };

        let base = total_frames / shard_count;
        let rem = total_frames % shard_count;
        let mut shards = Vec::with_capacity(shard_count);
        for i in 0..shard_count {
            let cap = base + usize::from(i < rem);
            shards.push(Mutex::new(Shard::new(cap)));
        }

        Self {
            shards,
            budget_bytes: cache_bytes,
            capacity_frames: total_frames,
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
    fn shard_idx(&self, key: CacheKey) -> usize {
        let mut h = key.page_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= key.birth_generation.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= key.instance_id;
        ((h ^ (h >> 32)) as usize) % self.shards.len()
    }

    /// Probe the cache and run `f(&AlignedPage)` under a short shard lock without copying the page.
    pub fn get_with<T, F>(&self, key: CacheKey, f: F) -> Option<T>
    where
        F: FnOnce(&AlignedPage) -> T,
    {
        if self.shards.is_empty() {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let mut shard = self.shards[self.shard_idx(key)].lock().unwrap();
        if let Some(&slot) = shard.index.get(&key) {
            shard.meta[slot].freq = (shard.meta[slot].freq + 1).min(3);
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Some(f(&shard.frames[slot]));
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Admit a verified committed page with its tree level (`0` = data, `>=1` = branch).
    pub fn insert(&self, key: CacheKey, page: &AlignedPage, level: u8) {
        if self.shards.is_empty() {
            return;
        }
        let mut shard = self.shards[self.shard_idx(key)].lock().unwrap();
        shard.insert(
            key,
            page,
            level,
            &self.evictions,
            &self.promotions,
            &self.ghost_hits,
        );
    }

    /// Clear all cached pages (useful for cold-cache benchmarks).
    pub fn clear(&self) {
        for shard in &self.shards {
            shard.lock().unwrap().clear();
        }
    }

    /// Reset telemetry counters without clearing cached frames.
    pub fn reset_stats(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
        self.evictions.store(0, Ordering::Relaxed);
        self.promotions.store(0, Ordering::Relaxed);
        self.ghost_hits.store(0, Ordering::Relaxed);
    }

    pub fn stats(&self) -> CacheStats {
        let mut resident_frames = 0usize;
        let mut resident_by_level = [0u64; 8];
        for shard in &self.shards {
            let s = shard.lock().unwrap();
            resident_frames += s.index.len();
            for (dst, src) in resident_by_level.iter_mut().zip(s.level_counts.iter()) {
                *dst += *src;
            }
        }
        CacheStats {
            budget_bytes: self.budget_bytes,
            capacity_frames: self.capacity_frames,
            resident_frames,
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            promotions: self.promotions.load(Ordering::Relaxed),
            ghost_hits: self.ghost_hits.load(Ordering::Relaxed),
            resident_by_level,
        }
    }
}
