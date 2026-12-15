#![forbid(unsafe_code)]

//! Bf-Tree compact authenticated mini-bucket cache (`HotStorageBucketCache`) for unsplit
//! multi-slot storage buckets (`2..=storage_split_threshold` slots, `depth = 0..=7`).
//!
//! ## Why this exists
//! In Format v6, `Empty` and `SingleLeaf` storage children are already resolved in RAM without
//! touching `physical_root`. The remaining warm-drain work inside `stor_merkle` is unsplit
//! multi-slot storage buckets (`2..=20` slots), where `scan_and_merge_storage_prefix_with_scratch`
//! otherwise descends the `H = 5` `physical_root` B+ tree (`scan_range_leaf_views_with_jump`) and
//! decodes every `DataV5` slot in `[lo, hi]` (owner dictionary + varint + `U256`).
//!
//! Caching strictly the committed durable `physical_root` base slots of hot unsplit buckets as
//! variable-sized compact mini-buckets (`Arc<[(CompactPath, U256)]>`, `65 B/slot`, ~`400–800 B`
//! total vs `4,112 B` physical page) packs ~5–8× more hot storage subtrees into RAM and skips both
//! the `physical_root` B+ tree descent AND `DataV5` leaf decoding on warm hits!
//!
//! ## MVCC, Overlay, Wipe & Reorg Soundness
//! - Stores **strictly committed durable `disk` base slots** (pre-overlay, pre-mutation): reorgs
//!   and rollbacks only pop overlays and never mutate durable `physical_root`, so cached buckets
//!   remain 100% sound across arbitrary forks and rollbacks.
//! - Every entry records its durable `storage_generation` (`expected_gen`), and lookups verify
//!   `entry.storage_generation == expected_gen` AND callers bypass the cache whenever the owner is
//!   wiped/deleted in live overlays (`owner_wiped_in_overlays`).
//! - Uses an O(1) epoch-versioned seqlock (`gen_seq = 2 * disk_gen` when quiescent, `2 * disk_gen
//!   + 1` while advancing) + `PrevEpochDirtyBuckets` (mirroring `V2DeepAnchorCache`):
//!   - On checkpoint (`G -> G + 1`), `advance_epoch` invalidates all wiped/deleted owners AND all
//!     ancestor prefixes `0..=CompactAnchorPrefix::MAX_LEN` of every mutated `(AccountHash,
//!     SlotHash)` in `sealed_overlays`, while keeping untouched sibling prefixes of the same
//!     contract hot!
//!   - Pinned pre-checkpoint `ReadSnapshot`s (`disk_gen == G`) NEVER observe post-checkpoint
//!     mutations (`prev_epoch_dirty` rejects every mutated prefix / wiped owner; snapshots `>= 2`
//!     epochs behind bypass in 1 atomic load).
//!   - In-flight `insert`s hold `epoch_gate.read()` and re-check `gen_seq == 2 * disk_gen`,
//!     preventing any stale pre-checkpoint insert from landing after `advance_epoch` begins.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::cache::{FastBuildHasher, StripedCounter};
use crate::codec::AccountState;
use crate::key::{AccountHash, CompactAnchorPrefix, CompactPath, SlotHash, U256};
use crate::merkle_v2::StorageBucketAuth;

/// Maximum number of concurrent SIEVE shards (`64` shards minimize contention across 16 workers).
const HOT_BUCKET_MAX_SHARDS: usize = 64;

/// Minimum byte budget per shard so even small test budgets can hold 20-slot buckets (`~2.1 KiB`
/// with precomputed `StorageBucketAuth`).
const MIN_SHARD_BUDGET_BYTES: usize = 4 * 1024;

/// Sentinel index for the intrusive SIEVE doubly-linked list.
const SIEVE_NONE: u32 = u32::MAX;

/// Conservative fixed memory overhead per cached mini-bucket (SIEVE entry + visited bit +
/// HashMap bucket slack + `Arc` header + allocator alignment).
const ENTRY_FIXED_OVERHEAD_BYTES: usize = 176;

/// Conservative heap charge for an attached `Arc<StorageBucketAuth>` (`16 B` ArcInner header +
/// `size_of::<StorageBucketAuth>()` = `564 B`, rounded up to `592 B` for allocator slab slack).
const AUTH_OVERHEAD_BYTES: usize = 592;

/// Minimum durable base slot count required to attach precomputed [`StorageBucketAuth`].
pub const MIN_AUTH_BUCKET_SLOTS: usize = 4;

/// Maximum durable base slot count supported by stack-only [`StorageBucketAuth`] (`u8` offsets &
/// `64`-slot stack SIMD slab).
pub const MAX_AUTH_BUCKET_SLOTS: usize = 64;

/// Compact payload bytes per cached storage slot (`CompactPath` 33 B + `U256` 32 B = 65 B).
const BYTES_PER_SLOT: usize = std::mem::size_of::<(CompactPath, U256)>();

/// Conservative memory charge per entry retained in `PrevEpochDirtyBuckets` (accounting for
/// HashSet load factor and 2-generation peak overlap).
const PREV_DIRTY_ENTRY_BYTES: usize = 128;

/// Maximum valid durable generation representable as an even seqlock value (`disk_gen * 2`).
/// Generations `>= MAX_VALID_DISK_GEN` cleanly bypass the cache instead of saturating/colliding.
const MAX_VALID_DISK_GEN: u64 = 1u64 << 63;

/// Odd seqlock sentinel published if `disk_gen` ever reaches `MAX_VALID_DISK_GEN`.
const GEN_SEQ_OVERFLOW: u64 = u64::MAX;

const _: () = assert!(BYTES_PER_SLOT == 65);
const _: () = assert!(std::mem::size_of::<(AccountHash, CompactAnchorPrefix)>() == 36);
const _: () = assert!(AUTH_OVERHEAD_BYTES >= 16 + std::mem::size_of::<StorageBucketAuth>());

/// Key identifying an unsplit durable storage prefix bucket (`36` bytes).
pub type HotBucketKey = (AccountHash, CompactAnchorPrefix);

/// Compact shared slice of sorted durable base storage slots (`65` bytes per slot).
pub type HotBucketSlots = Arc<[(CompactPath, U256)]>;

/// Cached durable base storage mini-bucket: compact sorted `(CompactPath, U256)` slots plus
/// optional precomputed 16-child authenticated MPT references ([`StorageBucketAuth`]) for buckets
/// with `4..=64` durable base slots and `prefix.len() < 64`.
#[derive(Clone, Debug)]
pub struct HotBucketEntry {
    pub slots: HotBucketSlots,
    pub auth: Option<Arc<StorageBucketAuth>>,
}

/// Telemetry snapshot for [`HotStorageBucketCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HotStorageBucketStats {
    pub budget_bytes: usize,
    pub used_bytes: usize,
    pub entries: usize,
    pub shards: usize,
    pub hits: u64,
    pub fast_hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub invalidations: u64,
    pub prefetch_skips: u64,
}

#[derive(Clone, Debug)]
struct HotBucketVal {
    storage_generation: u64,
    entry: HotBucketEntry,
}

#[derive(Debug)]
struct SieveBucketEntry {
    key: HotBucketKey,
    val: Option<HotBucketVal>,
    weight: u32,
    prev: u32,
    next: u32,
    occupied: bool,
}

/// Strictly byte-budgeted NSDI '24 **SIEVE** shard for variable-sized compact mini-buckets.
#[derive(Debug)]
struct SieveBucketShard {
    budget_bytes: usize,
    used_bytes: usize,
    entries: Vec<SieveBucketEntry>,
    visited: Vec<AtomicBool>,
    index: HashMap<HotBucketKey, usize, FastBuildHasher>,
    free_slots: Vec<usize>,
    head: u32,
    tail: u32,
    hand: u32,
}

impl SieveBucketShard {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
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
    fn get(&self, key: &HotBucketKey, expected_gen: u64) -> Option<HotBucketEntry> {
        let &slot = self.index.get(key)?;
        let val = self.entries[slot].val.as_ref()?;
        if val.storage_generation != expected_gen {
            return None;
        }
        if !self.visited[slot].load(Ordering::Relaxed) {
            self.visited[slot].store(true, Ordering::Relaxed);
        }
        Some(val.entry.clone())
    }

    #[inline]
    fn contains(&self, key: &HotBucketKey, expected_gen: u64) -> bool {
        self.index.get(key).is_some_and(|&slot| {
            self.entries[slot]
                .val
                .as_ref()
                .is_some_and(|v| v.storage_generation == expected_gen)
        })
    }

    #[inline]
    fn contains_auth(&self, key: &HotBucketKey, expected_gen: u64) -> bool {
        self.index.get(key).is_some_and(|&slot| {
            self.entries[slot]
                .val
                .as_ref()
                .is_some_and(|v| v.storage_generation == expected_gen && v.entry.auth.is_some())
        })
    }

    #[inline]
    fn peek_slots_if_unauth(&self, key: &HotBucketKey, expected_gen: u64) -> Option<HotBucketSlots> {
        let &slot = self.index.get(key)?;
        let val = self.entries[slot].val.as_ref()?;
        if val.storage_generation != expected_gen || val.entry.auth.is_some() {
            return None;
        }
        Some(Arc::clone(&val.entry.slots))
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

    fn evict_one(&mut self, evictions: &AtomicU64) -> bool {
        if self.index.is_empty() || self.tail == SIEVE_NONE {
            return false;
        }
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
        let old_weight = self.entries[victim].weight as usize;
        self.index.remove(&old_key);
        self.unlink(victim);
        self.entries[victim].val = None;
        self.entries[victim].weight = 0;
        self.visited[victim].store(false, Ordering::Relaxed);
        self.used_bytes = self.used_bytes.saturating_sub(old_weight);
        self.free_slots.push(victim);
        evictions.fetch_add(1, Ordering::Relaxed);
        true
    }

    fn insert(
        &mut self,
        key: HotBucketKey,
        storage_generation: u64,
        entry: HotBucketEntry,
        evictions: &AtomicU64,
    ) -> bool {
        if self.budget_bytes == 0 {
            return false;
        }
        // Preserve any concurrently promoted `auth` if an existing same-gen entry already has it.
        if entry.auth.is_none()
            && let Some(&slot) = self.index.get(&key)
            && let Some(ref existing) = self.entries[slot].val
            && existing.storage_generation == storage_generation
            && existing.entry.auth.is_some()
        {
            if !self.visited[slot].load(Ordering::Relaxed) {
                self.visited[slot].store(true, Ordering::Relaxed);
            }
            return true;
        }
        let weight =
            HotStorageBucketCache::entry_bytes_with_auth(entry.slots.len(), entry.auth.is_some());
        if weight > self.budget_bytes || weight > u32::MAX as usize {
            // Preserve any existing smaller entry rather than evicting it on overweight rejection.
            return false;
        }
        if let Some(&slot) = self.index.get(&key) {
            let old_weight = self.entries[slot].weight as usize;
            let base_bytes = self.used_bytes.saturating_sub(old_weight);
            if base_bytes + weight <= self.budget_bytes {
                self.entries[slot].val = Some(HotBucketVal {
                    storage_generation,
                    entry,
                });
                self.entries[slot].weight = weight as u32;
                self.used_bytes = base_bytes + weight;
                if !self.visited[slot].load(Ordering::Relaxed) {
                    self.visited[slot].store(true, Ordering::Relaxed);
                }
                return true;
            }
            // Entry grew past remaining slack: remove first so we never self-evict.
            let _ = self.remove(&key);
        }

        while self.used_bytes + weight > self.budget_bytes {
            if !self.evict_one(evictions) {
                return false;
            }
        }
        debug_assert!(self.used_bytes + weight <= self.budget_bytes);

        let val = Some(HotBucketVal {
            storage_generation,
            entry,
        });
        let slot = if let Some(s) = self.free_slots.pop() {
            self.entries[s] = SieveBucketEntry {
                key,
                val,
                weight: weight as u32,
                prev: SIEVE_NONE,
                next: SIEVE_NONE,
                occupied: true,
            };
            self.visited[s].store(false, Ordering::Relaxed);
            s
        } else {
            let s = self.entries.len();
            self.entries.push(SieveBucketEntry {
                key,
                val,
                weight: weight as u32,
                prev: SIEVE_NONE,
                next: SIEVE_NONE,
                occupied: true,
            });
            self.visited.push(AtomicBool::new(false));
            s
        };
        self.push_head(slot);
        self.index.insert(key, slot);
        self.used_bytes += weight;
        true
    }

    fn remove(&mut self, key: &HotBucketKey) -> Option<usize> {
        if let Some(slot) = self.index.remove(key) {
            let old_weight = self.entries[slot].weight as usize;
            self.unlink(slot);
            self.entries[slot].val = None;
            self.entries[slot].weight = 0;
            self.visited[slot].store(false, Ordering::Relaxed);
            self.used_bytes = self.used_bytes.saturating_sub(old_weight);
            self.free_slots.push(slot);
            Some(old_weight)
        } else {
            None
        }
    }

    fn remove_matching<F: Fn(&HotBucketKey) -> bool>(&mut self, pred: F) -> (usize, usize) {
        let doomed: Vec<(HotBucketKey, usize)> = self
            .index
            .iter()
            .filter_map(|(&k, &slot)| pred(&k).then_some((k, slot)))
            .collect();
        let count = doomed.len();
        let mut removed_bytes = 0usize;
        for (k, slot) in doomed {
            self.index.remove(&k);
            let old_weight = self.entries[slot].weight as usize;
            removed_bytes += old_weight;
            self.unlink(slot);
            self.entries[slot].val = None;
            self.entries[slot].weight = 0;
            self.visited[slot].store(false, Ordering::Relaxed);
            self.used_bytes = self.used_bytes.saturating_sub(old_weight);
            self.free_slots.push(slot);
        }
        (count, removed_bytes)
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.entries.shrink_to_fit();
        self.visited.clear();
        self.visited.shrink_to_fit();
        self.index.clear();
        self.index.shrink_to_fit();
        self.free_slots.clear();
        self.free_slots.shrink_to_fit();
        self.used_bytes = 0;
        self.head = SIEVE_NONE;
        self.tail = SIEVE_NONE;
        self.hand = SIEVE_NONE;
    }
}

/// Dirty keys recorded during the most recent `G -> G + 1` checkpoint advance so in-flight
/// `disk_gen == G` snapshots can safely keep serving untouched buckets while returning `None`
/// for any bucket whose owner was wiped or whose prefix contains a modified slot.
#[derive(Debug)]
struct PrevEpochDirtyBuckets {
    valid_for_disk_gen: u64,
    wiped_owners: HashSet<AccountHash, FastBuildHasher>,
    dirty_prefixes: HashSet<HotBucketKey, FastBuildHasher>,
}

impl Default for PrevEpochDirtyBuckets {
    fn default() -> Self {
        Self {
            valid_for_disk_gen: u64::MAX,
            wiped_owners: HashSet::with_hasher(FastBuildHasher),
            dirty_prefixes: HashSet::with_hasher(FastBuildHasher),
        }
    }
}

impl PrevEpochDirtyBuckets {
    fn clear_and_invalidate(&mut self) {
        self.valid_for_disk_gen = u64::MAX;
        self.wiped_owners = HashSet::with_hasher(FastBuildHasher);
        self.dirty_prefixes = HashSet::with_hasher(FastBuildHasher);
    }
}

/// Epoch-versioned, MVCC-safe, strictly byte-budgeted Bf-Tree compact mini-bucket cache for
/// unsplit durable storage buckets (`2..=storage_split_threshold` slots).
#[derive(Debug)]
pub struct HotStorageBucketCache {
    budget_bytes: usize,
    prev_dirty_budget_bytes: usize,
    shard_mask: usize,
    /// Even `2 * disk_gen` when quiescent; odd `2 * disk_gen + 1` while `advance_epoch` mutates;
    /// `GEN_SEQ_OVERFLOW` (`u64::MAX`, odd) if `disk_gen >= MAX_VALID_DISK_GEN`.
    gen_seq: AtomicU64,
    /// Serializes `advance_epoch` and `clear` (never contended by readers or inserters).
    advance_mu: Mutex<()>,
    /// Held read-locked by `insert`, write-locked by `advance_epoch` / `clear`.
    epoch_gate: RwLock<()>,
    prev_epoch_dirty: RwLock<PrevEpochDirtyBuckets>,
    shards: Vec<RwLock<SieveBucketShard>>,
    live_entries: AtomicUsize,
    total_used_bytes: AtomicUsize,
    hits: StripedCounter,
    fast_hits: StripedCounter,
    misses: StripedCounter,
    inserts: StripedCounter,
    prefetch_skips: StripedCounter,
    evictions: AtomicU64,
    invalidations: AtomicU64,
}

impl HotStorageBucketCache {
    /// Deterministic compile-time fingerprint of `HotStorageBucketCache` seqlock/layout constants.
    #[doc(hidden)]
    pub const fn soundness_layout_fingerprint() -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let vals = [
            HOT_BUCKET_MAX_SHARDS as u64,
            MIN_AUTH_BUCKET_SLOTS as u64,
            MAX_AUTH_BUCKET_SLOTS as u64,
            BYTES_PER_SLOT as u64,
            MAX_VALID_DISK_GEN,
            GEN_SEQ_OVERFLOW,
        ];
        let mut i = 0;
        while i < vals.len() {
            h ^= vals[i];
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            i += 1;
        }
        h
    }

    /// Conservative memory charge (in bytes) for caching an unsplit mini-bucket of `slot_count`
    /// durable storage slots without precomputed [`StorageBucketAuth`].
    #[inline]
    pub const fn entry_bytes(slot_count: usize) -> usize {
        ENTRY_FIXED_OVERHEAD_BYTES.saturating_add(slot_count.saturating_mul(BYTES_PER_SLOT))
    }

    /// Conservative memory charge (in bytes) for caching an unsplit mini-bucket of `slot_count`
    /// durable storage slots with optional precomputed [`StorageBucketAuth`].
    #[inline]
    pub const fn entry_bytes_with_auth(slot_count: usize, has_auth: bool) -> usize {
        Self::entry_bytes(slot_count).saturating_add(if has_auth { AUTH_OVERHEAD_BYTES } else { 0 })
    }

    /// Default Bf-Tree mini-bucket budget for an auto-sized `total_cache_bytes` configuration
    /// (verified on 496 GiB Ethereum Mainnet `AB/BA` under equal total RAM budgets):
    /// - `>= 3 GiB` (UTILITY / 4+ GiB caches): `256 MiB` (`-0.82 ms` steady, `-0.36 ms` drain,
    ///   `-305 MiB` lower RSS vs `0 MiB`)
    /// - `2..3 GiB`: `128 MiB`
    /// - `< 2 GiB` (constrained `1 GiB` cold SIGMA): `0 B` (preserves 100% of `S3FifoPageCache`
    ///   for cold `O_DIRECT` `SLOAD` pages)
    #[inline]
    pub const fn auto_budget_for_total_cache(total_cache_bytes: usize) -> usize {
        const MIB: usize = 1024 * 1024;
        const GIB: usize = 1024 * MIB;
        if total_cache_bytes >= 3 * GIB {
            256 * MIB
        } else if total_cache_bytes >= 2 * GIB {
            128 * MIB
        } else {
            0
        }
    }

    /// Resolve effective byte budget, allowing `ETHREXDB_HOT_SUBTREE_MIB` (in MiB) to override
    /// `configured_bytes` so a single binary can cleanly A/B `0 / 32 / 128 / 256 MiB`.
    pub fn resolve_budget_bytes(configured_bytes: usize) -> usize {
        if let Ok(val) = std::env::var("ETHREXDB_HOT_SUBTREE_MIB")
            && let Ok(mib) = val.trim().parse::<usize>()
        {
            return mib.saturating_mul(1024 * 1024);
        }
        configured_bytes
    }

    /// Parse explicit `ETHREXDB_HOT_SUBTREE_MIB` override if present in the process environment.
    pub fn env_override_bytes() -> Option<usize> {
        std::env::var("ETHREXDB_HOT_SUBTREE_MIB")
            .ok()
            .and_then(|val| val.trim().parse::<usize>().ok())
            .map(|mib| mib.saturating_mul(1024 * 1024))
    }

    /// Construct a new `HotStorageBucketCache` strictly bounded by `budget_bytes` (`0` disables
    /// the cache with zero shard allocations).
    ///
    /// Carves `prev_dirty_budget_bytes` (`budget_bytes / 16`) strictly inside `budget_bytes` so
    /// `sum(shard.used_bytes) + prev_epoch_dirty_bytes <= budget_bytes` holds at all times.
    pub fn new(budget_bytes: usize, initial_disk_gen: u64) -> Self {
        let prev_dirty_budget_bytes = budget_bytes / 16;
        let shard_budget_total = budget_bytes.saturating_sub(prev_dirty_budget_bytes);
        let (shards, shard_mask) = if budget_bytes == 0 || shard_budget_total == 0 {
            (Vec::new(), 0)
        } else {
            let raw =
                (shard_budget_total / MIN_SHARD_BUDGET_BYTES).clamp(1, HOT_BUCKET_MAX_SHARDS);
            let num_shards = 1usize << (usize::BITS - 1 - raw.leading_zeros());
            let base = shard_budget_total / num_shards;
            let rem = shard_budget_total % num_shards;
            let shards = (0..num_shards)
                .map(|i| RwLock::new(SieveBucketShard::new(base + usize::from(i < rem))))
                .collect();
            (shards, num_shards - 1)
        };
        let initial_seq = if initial_disk_gen < MAX_VALID_DISK_GEN {
            initial_disk_gen * 2
        } else {
            GEN_SEQ_OVERFLOW
        };
        let mk_counter = || {
            if budget_bytes == 0 {
                StripedCounter::empty()
            } else {
                StripedCounter::new()
            }
        };
        Self {
            budget_bytes,
            prev_dirty_budget_bytes,
            shard_mask,
            gen_seq: AtomicU64::new(initial_seq),
            advance_mu: Mutex::new(()),
            epoch_gate: RwLock::new(()),
            prev_epoch_dirty: RwLock::new(PrevEpochDirtyBuckets::default()),
            shards,
            live_entries: AtomicUsize::new(0),
            total_used_bytes: AtomicUsize::new(0),
            hits: mk_counter(),
            fast_hits: mk_counter(),
            misses: mk_counter(),
            inserts: mk_counter(),
            prefetch_skips: mk_counter(),
            evictions: AtomicU64::new(0),
            invalidations: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.budget_bytes > 0
    }

    #[inline]
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    #[inline]
    fn shard_idx(&self, acct: AccountHash, prefix: CompactAnchorPrefix) -> usize {
        let a0 = u64::from_le_bytes(acct.0.0[0..8].try_into().unwrap());
        let a1 = u64::from_le_bytes(acct.0.0[8..16].try_into().unwrap());
        let p0 = prefix.raw_u32() as u64;
        let h = a0.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ a1.wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ p0.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        ((h ^ (h >> 32)) as usize) & self.shard_mask
    }

    /// Lock-free (against `epoch_gate`) lookup of committed durable base storage slots for
    /// `(acct, prefix)` at `disk_gen`, verified against `expected_gen`.
    #[inline]
    pub fn get(
        &self,
        disk_gen: u64,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
        expected_gen: u64,
    ) -> Option<HotBucketSlots> {
        self.get_entry(disk_gen, acct, prefix, expected_gen)
            .map(|e| e.slots)
    }

    /// Lock-free (against `epoch_gate`) lookup of committed durable base storage slots AND
    /// optional precomputed [`StorageBucketAuth`] for `(acct, prefix)` at `disk_gen`, verified
    /// against `expected_gen`.
    #[inline]
    pub fn get_entry(
        &self,
        disk_gen: u64,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
        expected_gen: u64,
    ) -> Option<HotBucketEntry> {
        if !self.is_enabled() || disk_gen >= MAX_VALID_DISK_GEN {
            return None;
        }
        let want = disk_gen * 2;
        let seq = self.gen_seq.load(Ordering::Acquire);
        let active_seq = if seq == want {
            want
        } else if want.checked_add(2) == Some(seq) {
            let dirty = self.prev_epoch_dirty.read().unwrap();
            if dirty.valid_for_disk_gen != disk_gen
                || dirty.wiped_owners.contains(&acct)
                || dirty.dirty_prefixes.contains(&(acct, prefix))
            {
                drop(dirty);
                self.misses.inc();
                return None;
            }
            seq
        } else {
            self.misses.inc();
            return None;
        };

        let idx = self.shard_idx(acct, prefix);
        let res = self.shards[idx]
            .read()
            .unwrap()
            .get(&(acct, prefix), expected_gen);
        if self.gen_seq.load(Ordering::Acquire) != active_seq {
            self.misses.inc();
            return None;
        }
        if res.is_some() {
            self.hits.inc();
        } else {
            self.misses.inc();
        }
        res
    }

    /// Fast lock-free existence check used by `build_v2_inline_merkle_overlay` and session
    /// prefetchers to skip redundant `stor_ranges` prefetch B-tree descents when an unsplit
    /// bucket is already resident.
    #[inline]
    pub fn contains(
        &self,
        disk_gen: u64,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
        expected_gen: u64,
    ) -> bool {
        if !self.is_enabled() || disk_gen >= MAX_VALID_DISK_GEN {
            return false;
        }
        let want = disk_gen * 2;
        let seq = self.gen_seq.load(Ordering::Acquire);
        let active_seq = if seq == want {
            want
        } else if want.checked_add(2) == Some(seq) {
            let dirty = self.prev_epoch_dirty.read().unwrap();
            if dirty.valid_for_disk_gen != disk_gen
                || dirty.wiped_owners.contains(&acct)
                || dirty.dirty_prefixes.contains(&(acct, prefix))
            {
                return false;
            }
            seq
        } else {
            return false;
        };
        let idx = self.shard_idx(acct, prefix);
        let present = self.shards[idx]
            .read()
            .unwrap()
            .contains(&(acct, prefix), expected_gen);
        present && self.gen_seq.load(Ordering::Acquire) == active_seq
    }

    /// Fast lock-free check verifying that `(acct, prefix)` is resident at `disk_gen` /
    /// `expected_gen` WITH precomputed [`StorageBucketAuth`] (used by co-located leaf bundle
    /// loading to skip redundant `DataV5` slot decoding when an O(dirty) auth hit is available).
    #[inline]
    pub fn contains_auth(
        &self,
        disk_gen: u64,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
        expected_gen: u64,
    ) -> bool {
        if !self.is_enabled() || disk_gen >= MAX_VALID_DISK_GEN {
            return false;
        }
        let want = disk_gen * 2;
        let seq = self.gen_seq.load(Ordering::Acquire);
        let active_seq = if seq == want {
            want
        } else if want.checked_add(2) == Some(seq) {
            let dirty = self.prev_epoch_dirty.read().unwrap();
            if dirty.valid_for_disk_gen != disk_gen
                || dirty.wiped_owners.contains(&acct)
                || dirty.dirty_prefixes.contains(&(acct, prefix))
            {
                return false;
            }
            seq
        } else {
            return false;
        };
        let idx = self.shard_idx(acct, prefix);
        let present = self.shards[idx]
            .read()
            .unwrap()
            .contains_auth(&(acct, prefix), expected_gen);
        present && self.gen_seq.load(Ordering::Acquire) == active_seq
    }

    /// Read-locked peek returning cached durable slots for `(acct, prefix)` at the active
    /// `disk_gen` iff it is currently resident with `auth: None` (without perturbing `hits`/`misses`
    /// stats). Used by Wave-1 / idle-slot prewarmers to promote `StorageBucketAuth` without
    /// re-scanning `physical_root`.
    #[inline]
    pub fn peek_slots_if_unauth(
        &self,
        disk_gen: u64,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
        expected_gen: u64,
    ) -> Option<HotBucketSlots> {
        if !self.is_enabled() || disk_gen >= MAX_VALID_DISK_GEN {
            return None;
        }
        let want = disk_gen * 2;
        if self.gen_seq.load(Ordering::Acquire) != want {
            return None;
        }
        let idx = self.shard_idx(acct, prefix);
        let res = self.shards[idx]
            .read()
            .unwrap()
            .peek_slots_if_unauth(&(acct, prefix), expected_gen);
        if self.gen_seq.load(Ordering::Acquire) != want {
            return None;
        }
        res
    }

    #[inline]
    pub fn record_fast_hit(&self) {
        self.fast_hits.inc();
    }

    #[inline]
    pub fn record_prefetch_skip(&self) {
        self.prefetch_skips.inc();
    }

    /// Lock-free O(1) point-in-time byte usage estimate (exact when quiescent).
    #[inline]
    pub fn used_bytes_approx(&self) -> usize {
        self.total_used_bytes.load(Ordering::Relaxed)
    }

    /// Lock-free O(1) hit counter load for per-block telemetry.
    #[inline]
    pub fn hits_approx(&self) -> u64 {
        self.hits.load()
    }

    /// Lock-free O(1) authenticated fast-path hit counter load for per-block telemetry.
    #[inline]
    pub fn fast_hits_approx(&self) -> u64 {
        self.fast_hits.load()
    }

    /// Lock-free O(1) miss counter load for per-block telemetry.
    #[inline]
    pub fn misses_approx(&self) -> u64 {
        self.misses.load()
    }

    /// Admit strictly pre-overlay committed durable base storage slots (without precomputed auth)
    /// into the active `disk_gen`.
    #[inline]
    pub fn insert(
        &self,
        disk_gen: u64,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
        storage_generation: u64,
        slots: HotBucketSlots,
    ) {
        let _ = self.insert_entry(
            disk_gen,
            acct,
            prefix,
            storage_generation,
            HotBucketEntry { slots, auth: None },
        );
    }

    /// Admit strictly pre-overlay committed durable base storage slots with optional precomputed
    /// [`StorageBucketAuth`] into the active `disk_gen`. Returns `true` iff admitted.
    #[inline]
    pub fn insert_entry(
        &self,
        disk_gen: u64,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
        storage_generation: u64,
        entry: HotBucketEntry,
    ) -> bool {
        if !self.is_enabled() || disk_gen >= MAX_VALID_DISK_GEN {
            return false;
        }
        let want = disk_gen * 2;
        if self.gen_seq.load(Ordering::Acquire) != want {
            return false;
        }
        let _gate = self.epoch_gate.read().unwrap();
        if self.gen_seq.load(Ordering::Acquire) != want {
            return false;
        }
        let idx = self.shard_idx(acct, prefix);
        let mut sh = self.shards[idx].write().unwrap();
        let before = sh.index.len();
        let before_bytes = sh.used_bytes;
        let admitted = sh.insert((acct, prefix), storage_generation, entry, &self.evictions);
        let after = sh.index.len();
        let after_bytes = sh.used_bytes;
        // Publish count and byte deltas while still holding the shard write lock so concurrent
        // evictions on the same shard can never reorder a subtraction ahead of an addition!
        if after > before {
            self.live_entries.fetch_add(after - before, Ordering::Relaxed);
        } else if before > after {
            self.live_entries.fetch_sub(before - after, Ordering::Relaxed);
        }
        if after_bytes > before_bytes {
            self.total_used_bytes
                .fetch_add(after_bytes - before_bytes, Ordering::Relaxed);
        } else if before_bytes > after_bytes {
            self.total_used_bytes
                .fetch_sub(before_bytes - after_bytes, Ordering::Relaxed);
        }
        drop(sh);
        if admitted {
            self.inserts.inc();
        }
        admitted
    }

    /// Milestone 53: 2nd-touch lazy promotion attaching precomputed [`StorageBucketAuth`] to a
    /// proven-hot cached mini-bucket (strictly honoring `budget_bytes`, MVCC epoch gate, and
    /// shard-locked byte accounting without double-counting `inserts`). Returns `true` iff
    /// promoted; preserves any existing slots-only entry if the auth entry exceeds shard budget.
    #[inline]
    pub fn promote_auth(
        &self,
        disk_gen: u64,
        acct: AccountHash,
        prefix: CompactAnchorPrefix,
        storage_generation: u64,
        slots: HotBucketSlots,
        auth: Arc<StorageBucketAuth>,
    ) -> bool {
        if !self.is_enabled() || disk_gen >= MAX_VALID_DISK_GEN {
            return false;
        }
        let want = disk_gen * 2;
        if self.gen_seq.load(Ordering::Acquire) != want {
            return false;
        }
        let _gate = self.epoch_gate.read().unwrap();
        if self.gen_seq.load(Ordering::Acquire) != want {
            return false;
        }
        let weight = Self::entry_bytes_with_auth(slots.len(), true);
        let idx = self.shard_idx(acct, prefix);
        let mut sh = self.shards[idx].write().unwrap();
        if weight > sh.budget_bytes || sh.budget_bytes == 0 || weight > u32::MAX as usize {
            // Preserve any existing smaller slots-only entry rather than evicting it!
            return false;
        }
        let before = sh.index.len();
        let before_bytes = sh.used_bytes;
        let admitted = sh.insert(
            (acct, prefix),
            storage_generation,
            HotBucketEntry {
                slots,
                auth: Some(auth),
            },
            &self.evictions,
        );
        let after = sh.index.len();
        let after_bytes = sh.used_bytes;
        if after > before {
            self.live_entries.fetch_add(after - before, Ordering::Relaxed);
        } else if before > after {
            self.live_entries.fetch_sub(before - after, Ordering::Relaxed);
        }
        if after_bytes > before_bytes {
            self.total_used_bytes
                .fetch_add(after_bytes - before_bytes, Ordering::Relaxed);
        } else if before_bytes > after_bytes {
            self.total_used_bytes
                .fetch_sub(before_bytes - after_bytes, Ordering::Relaxed);
        }
        drop(sh);
        admitted
    }

    /// Advance the durable epoch on checkpoint or compaction (`old_disk_gen -> new_disk_gen`),
    /// invalidating every wiped/deleted owner and all ancestor prefixes (`0..=7`) of every
    /// modified durable storage slot while preserving MVCC isolation for pinned snapshots.
    ///
    /// Strictly bounds `PrevEpochDirtyBuckets` memory against `budget_bytes`: if the dirty set
    /// exceeds the budget cap (or if the cache is currently empty when mutations occur), all
    /// shards are cleared and prev-epoch lookups are cleanly bypassed (`valid_for_disk_gen = u64::MAX`).
    pub(crate) fn advance_epoch<IS, IW>(&self, new_disk_gen: u64, dirty_slots: IS, wiped_owners: IW)
    where
        IS: IntoIterator<Item = (AccountHash, SlotHash)>,
        IW: IntoIterator<Item = AccountHash>,
    {
        if !self.is_enabled() {
            return;
        }
        let _adv = self.advance_mu.lock().unwrap();
        let old_seq = self.gen_seq.load(Ordering::Acquire);
        if old_seq == GEN_SEQ_OVERFLOW {
            return;
        }
        let old_disk_gen = old_seq / 2;
        if new_disk_gen >= MAX_VALID_DISK_GEN {
            self.gen_seq.store(GEN_SEQ_OVERFLOW, Ordering::Release);
            let _gate = self.epoch_gate.write().unwrap();
            let mut cleared = 0u64;
            for shard in &self.shards {
                let mut sh = shard.write().unwrap();
                cleared += sh.index.len() as u64;
                sh.clear();
            }
            self.live_entries.store(0, Ordering::Relaxed);
            self.total_used_bytes.store(0, Ordering::Relaxed);
            if cleared > 0 {
                self.invalidations.fetch_add(cleared, Ordering::Relaxed);
            }
            self.prev_epoch_dirty.write().unwrap().clear_and_invalidate();
            return;
        }
        if new_disk_gen <= old_disk_gen {
            return;
        }

        let max_dirty_entries = self.prev_dirty_budget_bytes / PREV_DIRTY_ENTRY_BYTES;
        let cache_empty = self.live_entries.load(Ordering::Relaxed) == 0;
        let mut overflowed = false;
        let mut wiped_set: HashSet<AccountHash, FastBuildHasher> =
            HashSet::with_hasher(FastBuildHasher);
        let mut dirty_prefixes: HashSet<HotBucketKey, FastBuildHasher> =
            HashSet::with_hasher(FastBuildHasher);

        for acct in wiped_owners {
            if cache_empty || max_dirty_entries == 0 || wiped_set.len() >= max_dirty_entries {
                overflowed = true;
                break;
            }
            wiped_set.insert(acct);
        }
        if !overflowed {
            let max_prefixes_per_key = CompactAnchorPrefix::MAX_LEN + 1;
            'slots: for (acct, slot_hash) in dirty_slots {
                if wiped_set.contains(&acct) {
                    continue;
                }
                if cache_empty
                    || max_dirty_entries == 0
                    || wiped_set.len() + dirty_prefixes.len() + max_prefixes_per_key
                        > max_dirty_entries
                {
                    overflowed = true;
                    break 'slots;
                }
                dirty_prefixes.insert((acct, CompactAnchorPrefix::EMPTY));
                let b = slot_hash.0.0;
                let raw = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
                for d in 1..=CompactAnchorPrefix::MAX_LEN {
                    let nibs = raw >> (32 - d * 4);
                    let cp = CompactAnchorPrefix::from_bucket_index(nibs as usize, d);
                    dirty_prefixes.insert((acct, cp));
                }
            }
        }

        self.gen_seq.store(old_seq + 1, Ordering::Release);
        let _gate = self.epoch_gate.write().unwrap();

        if overflowed {
            drop(wiped_set);
            drop(dirty_prefixes);
            let mut cleared = 0u64;
            for shard in &self.shards {
                let mut sh = shard.write().unwrap();
                cleared += sh.index.len() as u64;
                sh.clear();
            }
            self.live_entries.store(0, Ordering::Relaxed);
            self.total_used_bytes.store(0, Ordering::Relaxed);
            if cleared > 0 {
                self.invalidations.fetch_add(cleared, Ordering::Relaxed);
            }
            self.prev_epoch_dirty.write().unwrap().clear_and_invalidate();
        } else {
            let mut removed_total = 0usize;
            let mut removed_bytes = 0usize;
            if !wiped_set.is_empty() {
                for shard in &self.shards {
                    let (cnt, bytes) = shard
                        .write()
                        .unwrap()
                        .remove_matching(|(acct, _)| wiped_set.contains(acct));
                    removed_total += cnt;
                    removed_bytes += bytes;
                }
            }
            for &(acct, cp) in &dirty_prefixes {
                let idx = self.shard_idx(acct, cp);
                if let Some(bytes) = self.shards[idx].write().unwrap().remove(&(acct, cp)) {
                    removed_total += 1;
                    removed_bytes += bytes;
                }
            }
            if removed_total > 0 {
                self.live_entries.fetch_sub(removed_total, Ordering::Relaxed);
                self.total_used_bytes
                    .fetch_sub(removed_bytes, Ordering::Relaxed);
                self.invalidations
                    .fetch_add(removed_total as u64, Ordering::Relaxed);
            }

            let mut prev = self.prev_epoch_dirty.write().unwrap();
            if new_disk_gen == old_disk_gen + 1 {
                prev.valid_for_disk_gen = old_disk_gen;
                prev.wiped_owners = wiped_set;
                prev.dirty_prefixes = dirty_prefixes;
            } else {
                prev.clear_and_invalidate();
            }
        }

        self.gen_seq.store(new_disk_gen * 2, Ordering::Release);
    }

    /// Drop all cached entries (for cold-cache benchmark isolation).
    pub fn clear(&self) {
        if !self.is_enabled() {
            return;
        }
        let _adv = self.advance_mu.lock().unwrap();
        let _gate = self.epoch_gate.write().unwrap();
        for shard in &self.shards {
            shard.write().unwrap().clear();
        }
        self.live_entries.store(0, Ordering::Relaxed);
        self.total_used_bytes.store(0, Ordering::Relaxed);
        self.prev_epoch_dirty.write().unwrap().clear_and_invalidate();
    }

    /// Reset telemetry counters.
    pub fn reset_stats(&self) {
        self.hits.reset();
        self.fast_hits.reset();
        self.misses.reset();
        self.inserts.reset();
        self.prefetch_skips.reset();
        self.evictions.store(0, Ordering::Relaxed);
        self.invalidations.store(0, Ordering::Relaxed);
    }

    /// Return exact point-in-time telemetry snapshot.
    pub fn stats(&self) -> HotStorageBucketStats {
        let mut used_bytes = 0usize;
        let mut entries = 0usize;
        for shard in &self.shards {
            let sh = shard.read().unwrap();
            used_bytes += sh.used_bytes;
            entries += sh.index.len();
        }
        HotStorageBucketStats {
            budget_bytes: self.budget_bytes,
            used_bytes,
            entries,
            shards: self.shards.len(),
            hits: self.hits.load(),
            fast_hits: self.fast_hits.load(),
            misses: self.misses.load(),
            inserts: self.inserts.load(),
            evictions: self.evictions.load(Ordering::Relaxed),
            invalidations: self.invalidations.load(Ordering::Relaxed),
            prefetch_skips: self.prefetch_skips.load(),
        }
    }
}

// ============================================================================
// Milestone 56: HotStateBucketCache (`StateBucketAuth` reusing `StorageBucketAuth`)
// ============================================================================

/// Minimum byte budget per state shard (`8 KiB` comfortably holds a 20–40 account bucket + auth).
const MIN_STATE_SHARD_BUDGET_BYTES: usize = 8 * 1024;

/// Compact payload bytes per cached state account (`CompactPath` + `AccountState`).
const BYTES_PER_ACCOUNT: usize = std::mem::size_of::<(CompactPath, AccountState)>();

/// Conservative memory charge per dirty prefix retained in `PrevEpochDirtyStateBuckets`
/// (accounting for HashSet load factor and 2-generation overlap).
const PREV_STATE_DIRTY_ENTRY_BYTES: usize = 64;

/// Compact shared slice of sorted durable base state accounts.
pub type HotStateBucketAccounts = Arc<[(CompactPath, AccountState)]>;

/// Cached durable base state mini-bucket: compact sorted `(CompactPath, AccountState)` accounts
/// plus optional precomputed 16-child authenticated MPT references ([`StorageBucketAuth`]) for
/// buckets with `4..=64` durable base accounts and `prefix.len() < 64`.
#[derive(Clone, Debug)]
pub struct HotStateBucketEntry {
    pub accounts: HotStateBucketAccounts,
    pub auth: Option<Arc<StorageBucketAuth>>,
}

/// Telemetry snapshot for [`HotStateBucketCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HotStateBucketStats {
    pub budget_bytes: usize,
    pub used_bytes: usize,
    pub entries: usize,
    pub shards: usize,
    pub hits: u64,
    pub fast_hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub invalidations: u64,
    pub prefetch_skips: u64,
}

#[derive(Debug)]
struct SieveStateEntry {
    key: CompactAnchorPrefix,
    val: Option<HotStateBucketEntry>,
    weight: u32,
    prev: u32,
    next: u32,
    occupied: bool,
}

#[derive(Debug)]
struct SieveStateShard {
    budget_bytes: usize,
    used_bytes: usize,
    entries: Vec<SieveStateEntry>,
    visited: Vec<AtomicBool>,
    index: HashMap<CompactAnchorPrefix, usize, FastBuildHasher>,
    free_slots: Vec<usize>,
    head: u32,
    tail: u32,
    hand: u32,
}

impl SieveStateShard {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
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
    fn get(&self, key: &CompactAnchorPrefix) -> Option<HotStateBucketEntry> {
        let &slot = self.index.get(key)?;
        let val = self.entries[slot].val.as_ref()?;
        if !self.visited[slot].load(Ordering::Relaxed) {
            self.visited[slot].store(true, Ordering::Relaxed);
        }
        Some(val.clone())
    }

    #[inline]
    fn contains(&self, key: &CompactAnchorPrefix) -> bool {
        self.index
            .get(key)
            .is_some_and(|&slot| self.entries[slot].val.is_some())
    }

    #[inline]
    fn contains_auth(&self, key: &CompactAnchorPrefix) -> bool {
        self.index.get(key).is_some_and(|&slot| {
            self.entries[slot]
                .val
                .as_ref()
                .is_some_and(|v| v.auth.is_some())
        })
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

    fn evict_one(&mut self, evictions: &AtomicU64) -> bool {
        if self.index.is_empty() || self.tail == SIEVE_NONE {
            return false;
        }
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
        let old_weight = self.entries[victim].weight as usize;
        self.index.remove(&old_key);
        self.unlink(victim);
        self.entries[victim].val = None;
        self.entries[victim].weight = 0;
        self.visited[victim].store(false, Ordering::Relaxed);
        self.used_bytes = self.used_bytes.saturating_sub(old_weight);
        self.free_slots.push(victim);
        evictions.fetch_add(1, Ordering::Relaxed);
        true
    }

    fn insert(
        &mut self,
        key: CompactAnchorPrefix,
        entry: HotStateBucketEntry,
        evictions: &AtomicU64,
    ) -> bool {
        if self.budget_bytes == 0 {
            return false;
        }
        if entry.auth.is_none()
            && let Some(&slot) = self.index.get(&key)
            && let Some(ref existing) = self.entries[slot].val
            && existing.auth.is_some()
        {
            if !self.visited[slot].load(Ordering::Relaxed) {
                self.visited[slot].store(true, Ordering::Relaxed);
            }
            return true;
        }
        let weight = HotStateBucketCache::entry_bytes_with_auth(
            entry.accounts.len(),
            entry.auth.is_some(),
        );
        if weight > self.budget_bytes || weight > u32::MAX as usize {
            return false;
        }
        if let Some(&slot) = self.index.get(&key) {
            let old_weight = self.entries[slot].weight as usize;
            let base_bytes = self.used_bytes.saturating_sub(old_weight);
            if base_bytes + weight <= self.budget_bytes {
                self.entries[slot].val = Some(entry);
                self.entries[slot].weight = weight as u32;
                self.used_bytes = base_bytes + weight;
                if !self.visited[slot].load(Ordering::Relaxed) {
                    self.visited[slot].store(true, Ordering::Relaxed);
                }
                return true;
            }
            let _ = self.remove(&key);
        }

        while self.used_bytes + weight > self.budget_bytes {
            if !self.evict_one(evictions) {
                return false;
            }
        }
        debug_assert!(self.used_bytes + weight <= self.budget_bytes);

        let val = Some(entry);
        let slot = if let Some(s) = self.free_slots.pop() {
            self.entries[s] = SieveStateEntry {
                key,
                val,
                weight: weight as u32,
                prev: SIEVE_NONE,
                next: SIEVE_NONE,
                occupied: true,
            };
            self.visited[s].store(false, Ordering::Relaxed);
            s
        } else {
            let s = self.entries.len();
            self.entries.push(SieveStateEntry {
                key,
                val,
                weight: weight as u32,
                prev: SIEVE_NONE,
                next: SIEVE_NONE,
                occupied: true,
            });
            self.visited.push(AtomicBool::new(false));
            s
        };
        self.push_head(slot);
        self.index.insert(key, slot);
        self.used_bytes += weight;
        true
    }

    fn remove(&mut self, key: &CompactAnchorPrefix) -> Option<usize> {
        if let Some(slot) = self.index.remove(key) {
            let old_weight = self.entries[slot].weight as usize;
            self.unlink(slot);
            self.entries[slot].val = None;
            self.entries[slot].weight = 0;
            self.visited[slot].store(false, Ordering::Relaxed);
            self.used_bytes = self.used_bytes.saturating_sub(old_weight);
            self.free_slots.push(slot);
            Some(old_weight)
        } else {
            None
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.entries.shrink_to_fit();
        self.visited.clear();
        self.visited.shrink_to_fit();
        self.index.clear();
        self.index.shrink_to_fit();
        self.free_slots.clear();
        self.free_slots.shrink_to_fit();
        self.used_bytes = 0;
        self.head = SIEVE_NONE;
        self.tail = SIEVE_NONE;
        self.hand = SIEVE_NONE;
    }
}

#[derive(Debug)]
struct PrevEpochDirtyStateBuckets {
    valid_for_disk_gen: u64,
    dirty_prefixes: HashSet<CompactAnchorPrefix, FastBuildHasher>,
}

impl Default for PrevEpochDirtyStateBuckets {
    fn default() -> Self {
        Self {
            valid_for_disk_gen: u64::MAX,
            dirty_prefixes: HashSet::with_hasher(FastBuildHasher),
        }
    }
}

impl PrevEpochDirtyStateBuckets {
    fn clear_and_invalidate(&mut self) {
        self.valid_for_disk_gen = u64::MAX;
        self.dirty_prefixes = HashSet::with_hasher(FastBuildHasher);
    }
}

/// Epoch-versioned, MVCC-safe, strictly byte-budgeted Bf-Tree compact mini-bucket cache for
/// unsplit durable state account buckets (`2..=state_split_threshold` accounts), reusing the
/// exact 548 B `Copy` [`StorageBucketAuth`] 16-child reference table!
#[derive(Debug)]
pub struct HotStateBucketCache {
    budget_bytes: usize,
    prev_dirty_budget_bytes: usize,
    shard_mask: usize,
    gen_seq: AtomicU64,
    advance_mu: Mutex<()>,
    epoch_gate: RwLock<()>,
    prev_epoch_dirty: RwLock<PrevEpochDirtyStateBuckets>,
    shards: Vec<RwLock<SieveStateShard>>,
    live_entries: AtomicUsize,
    total_used_bytes: AtomicUsize,
    hits: StripedCounter,
    fast_hits: StripedCounter,
    misses: StripedCounter,
    inserts: StripedCounter,
    prefetch_skips: StripedCounter,
    evictions: AtomicU64,
    invalidations: AtomicU64,
}

impl HotStateBucketCache {
    /// Deterministic compile-time fingerprint of `HotStateBucketCache` seqlock/layout constants.
    #[doc(hidden)]
    pub const fn soundness_layout_fingerprint() -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let vals = [
            HOT_BUCKET_MAX_SHARDS as u64,
            MIN_AUTH_BUCKET_SLOTS as u64,
            MAX_AUTH_BUCKET_SLOTS as u64,
            BYTES_PER_ACCOUNT as u64,
            MAX_VALID_DISK_GEN,
            GEN_SEQ_OVERFLOW,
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
    pub const fn entry_bytes(account_count: usize) -> usize {
        ENTRY_FIXED_OVERHEAD_BYTES.saturating_add(account_count.saturating_mul(BYTES_PER_ACCOUNT))
    }

    #[inline]
    pub const fn entry_bytes_with_auth(account_count: usize, has_auth: bool) -> usize {
        Self::entry_bytes(account_count)
            .saturating_add(if has_auth { AUTH_OVERHEAD_BYTES } else { 0 })
    }

    /// Construct a new `HotStateBucketCache` strictly bounded by `budget_bytes` (`0` disables the
    /// cache with zero allocations). Carves `prev_dirty_budget_bytes = budget_bytes / 4` (`<= 25%`)
    /// strictly inside `budget_bytes` so total retained RAM never exceeds `budget_bytes`.
    pub fn new(budget_bytes: usize, initial_disk_gen: u64) -> Self {
        let prev_dirty_budget_bytes = budget_bytes / 4;
        let shard_budget_total = budget_bytes.saturating_sub(prev_dirty_budget_bytes);
        let (shards, shard_mask) = if budget_bytes == 0 || shard_budget_total == 0 {
            (Vec::new(), 0)
        } else {
            let raw = (shard_budget_total / MIN_STATE_SHARD_BUDGET_BYTES)
                .clamp(1, HOT_BUCKET_MAX_SHARDS);
            let num_shards = 1usize << (usize::BITS - 1 - raw.leading_zeros());
            let base = shard_budget_total / num_shards;
            let rem = shard_budget_total % num_shards;
            let shards = (0..num_shards)
                .map(|i| RwLock::new(SieveStateShard::new(base + usize::from(i < rem))))
                .collect();
            (shards, num_shards - 1)
        };
        let initial_seq = if initial_disk_gen < MAX_VALID_DISK_GEN {
            initial_disk_gen * 2
        } else {
            GEN_SEQ_OVERFLOW
        };
        let mk_counter = || {
            if budget_bytes == 0 {
                StripedCounter::empty()
            } else {
                StripedCounter::new()
            }
        };
        Self {
            budget_bytes,
            prev_dirty_budget_bytes,
            shard_mask,
            gen_seq: AtomicU64::new(initial_seq),
            advance_mu: Mutex::new(()),
            epoch_gate: RwLock::new(()),
            prev_epoch_dirty: RwLock::new(PrevEpochDirtyStateBuckets::default()),
            shards,
            live_entries: AtomicUsize::new(0),
            total_used_bytes: AtomicUsize::new(0),
            hits: mk_counter(),
            fast_hits: mk_counter(),
            misses: mk_counter(),
            inserts: mk_counter(),
            prefetch_skips: mk_counter(),
            evictions: AtomicU64::new(0),
            invalidations: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.budget_bytes > 0
    }

    #[inline]
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    #[inline]
    fn shard_idx(&self, prefix: CompactAnchorPrefix) -> usize {
        let h = (prefix.raw_u32() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        ((h ^ (h >> 32)) as usize) & self.shard_mask
    }

    #[inline]
    pub fn get_entry(
        &self,
        disk_gen: u64,
        prefix: CompactAnchorPrefix,
    ) -> Option<HotStateBucketEntry> {
        if !self.is_enabled() || disk_gen >= MAX_VALID_DISK_GEN {
            return None;
        }
        let want = disk_gen * 2;
        let seq = self.gen_seq.load(Ordering::Acquire);
        let active_seq = if seq == want {
            want
        } else if want.checked_add(2) == Some(seq) {
            let dirty = self.prev_epoch_dirty.read().unwrap();
            if dirty.valid_for_disk_gen != disk_gen || dirty.dirty_prefixes.contains(&prefix) {
                drop(dirty);
                self.misses.inc();
                return None;
            }
            seq
        } else {
            self.misses.inc();
            return None;
        };

        let idx = self.shard_idx(prefix);
        let res = self.shards[idx].read().unwrap().get(&prefix);
        if self.gen_seq.load(Ordering::Acquire) != active_seq {
            self.misses.inc();
            return None;
        }
        if res.is_some() {
            self.hits.inc();
        } else {
            self.misses.inc();
        }
        res
    }

    #[inline]
    pub fn contains(&self, disk_gen: u64, prefix: CompactAnchorPrefix) -> bool {
        if !self.is_enabled() || disk_gen >= MAX_VALID_DISK_GEN {
            return false;
        }
        let want = disk_gen * 2;
        let seq = self.gen_seq.load(Ordering::Acquire);
        let active_seq = if seq == want {
            want
        } else if want.checked_add(2) == Some(seq) {
            let dirty = self.prev_epoch_dirty.read().unwrap();
            if dirty.valid_for_disk_gen != disk_gen || dirty.dirty_prefixes.contains(&prefix) {
                return false;
            }
            seq
        } else {
            return false;
        };
        let idx = self.shard_idx(prefix);
        let present = self.shards[idx].read().unwrap().contains(&prefix);
        present && self.gen_seq.load(Ordering::Acquire) == active_seq
    }

    #[inline]
    pub fn contains_auth(&self, disk_gen: u64, prefix: CompactAnchorPrefix) -> bool {
        if !self.is_enabled() || disk_gen >= MAX_VALID_DISK_GEN {
            return false;
        }
        let want = disk_gen * 2;
        let seq = self.gen_seq.load(Ordering::Acquire);
        let active_seq = if seq == want {
            want
        } else if want.checked_add(2) == Some(seq) {
            let dirty = self.prev_epoch_dirty.read().unwrap();
            if dirty.valid_for_disk_gen != disk_gen || dirty.dirty_prefixes.contains(&prefix) {
                return false;
            }
            seq
        } else {
            return false;
        };
        let idx = self.shard_idx(prefix);
        let present = self.shards[idx].read().unwrap().contains_auth(&prefix);
        present && self.gen_seq.load(Ordering::Acquire) == active_seq
    }

    #[inline]
    pub fn record_fast_hit(&self) {
        self.fast_hits.inc();
    }

    #[inline]
    pub fn record_prefetch_skip(&self) {
        self.prefetch_skips.inc();
    }

    #[inline]
    pub fn used_bytes_approx(&self) -> usize {
        self.total_used_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn hits_approx(&self) -> u64 {
        self.hits.load()
    }

    #[inline]
    pub fn fast_hits_approx(&self) -> u64 {
        self.fast_hits.load()
    }

    #[inline]
    pub fn misses_approx(&self) -> u64 {
        self.misses.load()
    }

    #[inline]
    pub fn insert(
        &self,
        disk_gen: u64,
        prefix: CompactAnchorPrefix,
        accounts: HotStateBucketAccounts,
    ) {
        let _ = self.insert_entry(
            disk_gen,
            prefix,
            HotStateBucketEntry {
                accounts,
                auth: None,
            },
        );
    }

    #[inline]
    pub fn insert_entry(
        &self,
        disk_gen: u64,
        prefix: CompactAnchorPrefix,
        entry: HotStateBucketEntry,
    ) -> bool {
        if !self.is_enabled() || disk_gen >= MAX_VALID_DISK_GEN {
            return false;
        }
        let want = disk_gen * 2;
        if self.gen_seq.load(Ordering::Acquire) != want {
            return false;
        }
        let _gate = self.epoch_gate.read().unwrap();
        if self.gen_seq.load(Ordering::Acquire) != want {
            return false;
        }
        let idx = self.shard_idx(prefix);
        let mut sh = self.shards[idx].write().unwrap();
        let before = sh.index.len();
        let before_bytes = sh.used_bytes;
        let admitted = sh.insert(prefix, entry, &self.evictions);
        let after = sh.index.len();
        let after_bytes = sh.used_bytes;
        if after > before {
            self.live_entries.fetch_add(after - before, Ordering::Relaxed);
        } else if before > after {
            self.live_entries.fetch_sub(before - after, Ordering::Relaxed);
        }
        if after_bytes > before_bytes {
            self.total_used_bytes
                .fetch_add(after_bytes - before_bytes, Ordering::Relaxed);
        } else if before_bytes > after_bytes {
            self.total_used_bytes
                .fetch_sub(before_bytes - after_bytes, Ordering::Relaxed);
        }
        drop(sh);
        if admitted {
            self.inserts.inc();
        }
        admitted
    }

    #[inline]
    pub fn promote_auth(
        &self,
        disk_gen: u64,
        prefix: CompactAnchorPrefix,
        accounts: HotStateBucketAccounts,
        auth: Arc<StorageBucketAuth>,
    ) -> bool {
        if !self.is_enabled() || disk_gen >= MAX_VALID_DISK_GEN {
            return false;
        }
        let want = disk_gen * 2;
        if self.gen_seq.load(Ordering::Acquire) != want {
            return false;
        }
        let _gate = self.epoch_gate.read().unwrap();
        if self.gen_seq.load(Ordering::Acquire) != want {
            return false;
        }
        let weight = Self::entry_bytes_with_auth(accounts.len(), true);
        let idx = self.shard_idx(prefix);
        let mut sh = self.shards[idx].write().unwrap();
        if weight > sh.budget_bytes || sh.budget_bytes == 0 || weight > u32::MAX as usize {
            return false;
        }
        let before = sh.index.len();
        let before_bytes = sh.used_bytes;
        let admitted = sh.insert(
            prefix,
            HotStateBucketEntry {
                accounts,
                auth: Some(auth),
            },
            &self.evictions,
        );
        let after = sh.index.len();
        let after_bytes = sh.used_bytes;
        if after > before {
            self.live_entries.fetch_add(after - before, Ordering::Relaxed);
        } else if before > after {
            self.live_entries.fetch_sub(before - after, Ordering::Relaxed);
        }
        if after_bytes > before_bytes {
            self.total_used_bytes
                .fetch_add(after_bytes - before_bytes, Ordering::Relaxed);
        } else if before_bytes > after_bytes {
            self.total_used_bytes
                .fetch_sub(before_bytes - after_bytes, Ordering::Relaxed);
        }
        drop(sh);
        admitted
    }

    /// Advance the durable epoch on checkpoint (`old_disk_gen -> new_disk_gen`), invalidating all
    /// ancestor prefixes `0..=CompactAnchorPrefix::MAX_LEN` of every modified durable account while
    /// preserving MVCC isolation for pinned snapshots.
    pub(crate) fn advance_epoch<IA>(&self, new_disk_gen: u64, dirty_accounts: IA)
    where
        IA: IntoIterator<Item = AccountHash>,
    {
        if !self.is_enabled() {
            return;
        }
        let _adv = self.advance_mu.lock().unwrap();
        let old_seq = self.gen_seq.load(Ordering::Acquire);
        if old_seq == GEN_SEQ_OVERFLOW {
            return;
        }
        let old_disk_gen = old_seq / 2;
        if new_disk_gen >= MAX_VALID_DISK_GEN {
            self.gen_seq.store(GEN_SEQ_OVERFLOW, Ordering::Release);
            let _gate = self.epoch_gate.write().unwrap();
            let mut cleared = 0u64;
            for shard in &self.shards {
                let mut sh = shard.write().unwrap();
                cleared += sh.index.len() as u64;
                sh.clear();
            }
            self.live_entries.store(0, Ordering::Relaxed);
            self.total_used_bytes.store(0, Ordering::Relaxed);
            if cleared > 0 {
                self.invalidations.fetch_add(cleared, Ordering::Relaxed);
            }
            self.prev_epoch_dirty.write().unwrap().clear_and_invalidate();
            return;
        }
        if new_disk_gen <= old_disk_gen {
            return;
        }

        let max_dirty_entries = self.prev_dirty_budget_bytes / PREV_STATE_DIRTY_ENTRY_BYTES;
        let cache_empty = self.live_entries.load(Ordering::Relaxed) == 0;
        let mut overflowed = false;
        let mut dirty_prefixes: HashSet<CompactAnchorPrefix, FastBuildHasher> =
            HashSet::with_hasher(FastBuildHasher);

        let max_prefixes_per_key = CompactAnchorPrefix::MAX_LEN + 1;
        for acct in dirty_accounts {
            if cache_empty
                || max_dirty_entries == 0
                || dirty_prefixes.len() + max_prefixes_per_key > max_dirty_entries
            {
                overflowed = true;
                break;
            }
            dirty_prefixes.insert(CompactAnchorPrefix::EMPTY);
            let b = acct.0.0;
            let raw = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
            for d in 1..=CompactAnchorPrefix::MAX_LEN {
                let nibs = raw >> (32 - d * 4);
                let cp = CompactAnchorPrefix::from_bucket_index(nibs as usize, d);
                dirty_prefixes.insert(cp);
            }
        }

        self.gen_seq.store(old_seq + 1, Ordering::Release);
        let _gate = self.epoch_gate.write().unwrap();

        if overflowed {
            drop(dirty_prefixes);
            let mut cleared = 0u64;
            for shard in &self.shards {
                let mut sh = shard.write().unwrap();
                cleared += sh.index.len() as u64;
                sh.clear();
            }
            self.live_entries.store(0, Ordering::Relaxed);
            self.total_used_bytes.store(0, Ordering::Relaxed);
            if cleared > 0 {
                self.invalidations.fetch_add(cleared, Ordering::Relaxed);
            }
            self.prev_epoch_dirty.write().unwrap().clear_and_invalidate();
        } else {
            let mut removed_total = 0usize;
            let mut removed_bytes = 0usize;
            for &cp in &dirty_prefixes {
                let idx = self.shard_idx(cp);
                if let Some(bytes) = self.shards[idx].write().unwrap().remove(&cp) {
                    removed_total += 1;
                    removed_bytes += bytes;
                }
            }
            if removed_total > 0 {
                self.live_entries.fetch_sub(removed_total, Ordering::Relaxed);
                self.total_used_bytes
                    .fetch_sub(removed_bytes, Ordering::Relaxed);
                self.invalidations
                    .fetch_add(removed_total as u64, Ordering::Relaxed);
            }

            let mut prev = self.prev_epoch_dirty.write().unwrap();
            if new_disk_gen == old_disk_gen + 1 {
                prev.valid_for_disk_gen = old_disk_gen;
                prev.dirty_prefixes = dirty_prefixes;
            } else {
                prev.clear_and_invalidate();
            }
        }

        self.gen_seq.store(new_disk_gen * 2, Ordering::Release);
    }

    /// Clear all cached entries and advance `gen_seq` cleanly (used on compaction/truncate).
    pub(crate) fn clear_and_advance_epoch(&self, new_disk_gen: u64) {
        if !self.is_enabled() {
            return;
        }
        let _adv = self.advance_mu.lock().unwrap();
        let old_seq = self.gen_seq.load(Ordering::Acquire);
        if old_seq == GEN_SEQ_OVERFLOW {
            return;
        }
        let old_disk_gen = old_seq / 2;
        let next_seq = if new_disk_gen >= MAX_VALID_DISK_GEN {
            GEN_SEQ_OVERFLOW
        } else if new_disk_gen > old_disk_gen {
            new_disk_gen * 2
        } else {
            old_seq
        };
        self.gen_seq.store(old_seq | 1, Ordering::Release);
        let _gate = self.epoch_gate.write().unwrap();
        let mut cleared = 0u64;
        for shard in &self.shards {
            let mut sh = shard.write().unwrap();
            cleared += sh.index.len() as u64;
            sh.clear();
        }
        self.live_entries.store(0, Ordering::Relaxed);
        self.total_used_bytes.store(0, Ordering::Relaxed);
        if cleared > 0 {
            self.invalidations.fetch_add(cleared, Ordering::Relaxed);
        }
        self.prev_epoch_dirty.write().unwrap().clear_and_invalidate();
        self.gen_seq.store(next_seq, Ordering::Release);
    }

    /// Drop all cached entries (for cold-cache benchmark isolation).
    pub fn clear(&self) {
        if !self.is_enabled() {
            return;
        }
        let _adv = self.advance_mu.lock().unwrap();
        let _gate = self.epoch_gate.write().unwrap();
        for shard in &self.shards {
            shard.write().unwrap().clear();
        }
        self.live_entries.store(0, Ordering::Relaxed);
        self.total_used_bytes.store(0, Ordering::Relaxed);
        self.prev_epoch_dirty.write().unwrap().clear_and_invalidate();
    }

    pub fn reset_stats(&self) {
        self.hits.reset();
        self.fast_hits.reset();
        self.misses.reset();
        self.inserts.reset();
        self.prefetch_skips.reset();
        self.evictions.store(0, Ordering::Relaxed);
        self.invalidations.store(0, Ordering::Relaxed);
    }

    pub fn stats(&self) -> HotStateBucketStats {
        let mut used_bytes = 0usize;
        let mut entries = 0usize;
        for shard in &self.shards {
            let sh = shard.read().unwrap();
            used_bytes += sh.used_bytes;
            entries += sh.index.len();
        }
        HotStateBucketStats {
            budget_bytes: self.budget_bytes,
            used_bytes,
            entries,
            shards: self.shards.len(),
            hits: self.hits.load(),
            fast_hits: self.fast_hits.load(),
            misses: self.misses.load(),
            inserts: self.inserts.load(),
            evictions: self.evictions.load(Ordering::Relaxed),
            invalidations: self.invalidations.load(Ordering::Relaxed),
            prefetch_skips: self.prefetch_skips.load(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::key::{H256, NibblePath, keccak256};
    use crate::merkle_v2::compute_storage_bucket_auth;

    fn mk_acct(i: u64) -> AccountHash {
        AccountHash(keccak256(&i.to_le_bytes()))
    }

    fn mk_slots(seed: u64, count: usize) -> HotBucketSlots {
        let mut v: Vec<(CompactPath, U256)> = (0..count)
            .map(|j| {
                let mut buf = [0u8; 16];
                buf[..8].copy_from_slice(&seed.to_le_bytes());
                buf[8..].copy_from_slice(&(j as u64).to_le_bytes());
                let h = keccak256(&buf);
                let mut val = [0u8; 32];
                val[24..].copy_from_slice(&(j as u64 + 1).to_be_bytes());
                (CompactPath::from_h256(&h), U256(val))
            })
            .collect();
        v.sort_unstable_by_key(|(p, _)| *p);
        v.into()
    }

    fn mk_entry(slots: HotBucketSlots, with_auth: bool) -> HotBucketEntry {
        let auth = if with_auth && slots.len() >= MIN_AUTH_BUCKET_SLOTS {
            let unpacked: Vec<(NibblePath, U256)> = slots
                .iter()
                .map(|&(p, v)| (p.to_nibble_path(), v))
                .collect();
            Some(Arc::new(compute_storage_bucket_auth(0, &unpacked)))
        } else {
            None
        };
        HotBucketEntry { slots, auth }
    }

    #[test]
    fn hot_storage_bucket_cache_strict_byte_budget_and_sieve_eviction() {
        let budget = 32 * 1024; // 32 KiB across 8 shards of 4 KiB each
        let cache = HotStorageBucketCache::new(budget, 0);
        assert!(cache.is_enabled());

        // Oversubscribe by > 15x with precomputed StorageBucketAuth (~1.4 KiB/entry >> 32 KiB).
        for i in 0..400u64 {
            let acct = mk_acct(i);
            let cp = CompactAnchorPrefix::from_bucket_index((i as usize) & 0x0f, 1);
            let slots = mk_slots(i, 10);
            cache.insert_entry(0, acct, cp, 1, mk_entry(slots, true));
            let st = cache.stats();
            assert!(
                st.used_bytes <= budget,
                "byte budget exceeded at insert {i}: used={} > budget={budget}",
                st.used_bytes
            );
            assert_eq!(cache.used_bytes_approx(), st.used_bytes);
        }
        let st = cache.stats();
        assert!(st.used_bytes <= budget);
        assert!(
            st.evictions > 0,
            "expected SIEVE evictions under 15x oversubscription"
        );
        assert!(st.entries > 0);
    }

    #[test]
    fn hot_storage_bucket_cache_mvcc_epoch_and_prefix_invalidation() {
        let cache = HotStorageBucketCache::new(256 * 1024, 0);
        let acct = mk_acct(1);
        let other = mk_acct(2);

        // Slot hash starting with nibble prefix 0xab...
        let mut s_bytes = [0u8; 32];
        s_bytes[0] = 0xab;
        s_bytes[1] = 0xcd;
        let touched_slot = SlotHash(H256(s_bytes));

        let cp0 = CompactAnchorPrefix::EMPTY;
        let cp1_hit = CompactAnchorPrefix::from_bucket_index(0x0a, 1);
        let cp2_hit = CompactAnchorPrefix::from_bucket_index(0xab, 2);
        let cp2_sibling = CompactAnchorPrefix::from_bucket_index(0xac, 2);

        let slots_v0 = mk_slots(10, 4);
        let slots_sib = mk_slots(20, 4);
        let slots_other = mk_slots(30, 3);

        cache.insert_entry(0, acct, cp0, 1, mk_entry(Arc::clone(&slots_v0), true));
        cache.insert_entry(0, acct, cp1_hit, 1, mk_entry(Arc::clone(&slots_v0), true));
        cache.insert_entry(0, acct, cp2_hit, 1, mk_entry(Arc::clone(&slots_v0), true));
        cache.insert_entry(0, acct, cp2_sibling, 1, mk_entry(Arc::clone(&slots_sib), true));
        cache.insert(0, other, cp0, 1, Arc::clone(&slots_other));

        // Verify `contains_auth` distinguishes auth vs non-auth entries and checks generation.
        assert!(cache.contains_auth(0, acct, cp2_hit, 1));
        assert!(!cache.contains_auth(0, acct, cp2_hit, 2));
        assert!(cache.contains(0, other, cp0, 1));
        assert!(!cache.contains_auth(0, other, cp0, 1));

        // Verify wrong storage_generation NEVER hits!
        assert!(cache.get_entry(0, acct, cp2_hit, 2).is_none());
        let hit = cache.get_entry(0, acct, cp2_hit, 1).expect("expected hit");
        assert_eq!(&*hit.slots, &*slots_v0);
        assert!(hit.auth.is_some());
        cache.record_fast_hit();
        assert_eq!(cache.stats().fast_hits, 1);

        // Advance checkpoint 0 -> 1 touching ONLY (acct, touched_slot) and wiping `other`.
        cache.advance_epoch(1, [(acct, touched_slot)], [other]);
        assert_eq!(cache.used_bytes_approx(), cache.stats().used_bytes);

        // Pre-checkpoint snapshot (disk_gen = 0):
        // - Touched ancestor prefixes (cp0, cp1_hit, cp2_hit) MUST miss!
        // - Wiped owner `other` MUST miss!
        // - Untouched sibling prefix `cp2_sibling` of `acct` STILL hits!
        assert!(cache.get(0, acct, cp0, 1).is_none());
        assert!(cache.get(0, acct, cp1_hit, 1).is_none());
        assert!(cache.get(0, acct, cp2_hit, 1).is_none());
        assert!(!cache.contains_auth(0, acct, cp2_hit, 1));
        assert!(cache.get(0, other, cp0, 1).is_none());
        assert_eq!(cache.get(0, acct, cp2_sibling, 1).as_deref(), Some(&*slots_sib));
        assert!(cache.contains_auth(0, acct, cp2_sibling, 1));

        // Post-checkpoint reader (disk_gen = 1) populates new value for `cp2_hit`.
        let slots_v1 = mk_slots(99, 5);
        cache.insert_entry(1, acct, cp2_hit, 1, mk_entry(Arc::clone(&slots_v1), true));
        assert_eq!(cache.get(1, acct, cp2_hit, 1).as_deref(), Some(&*slots_v1));

        // Pinned pre-checkpoint snapshot (disk_gen = 0) STILL MUST NOT see `slots_v1`!
        assert!(cache.get(0, acct, cp2_hit, 1).is_none());
        assert!(!cache.contains_auth(0, acct, cp2_hit, 1));

        // Advance checkpoint 1 -> 2: snapshot at disk_gen = 0 is now 2 epochs behind -> ALL miss!
        cache.advance_epoch(2, std::iter::empty(), std::iter::empty());
        assert!(cache.get(0, acct, cp2_sibling, 1).is_none());
        // Snapshot at disk_gen = 1 still hits untouched entries!
        assert_eq!(cache.get(1, acct, cp2_hit, 1).as_deref(), Some(&*slots_v1));
        assert_eq!(cache.get(2, acct, cp2_hit, 1).as_deref(), Some(&*slots_v1));
        assert_eq!(cache.used_bytes_approx(), cache.stats().used_bytes);
        // Verify NibblePath roundtrip compatibility
        assert_eq!(
            NibblePath::from(slots_v1[0].0),
            slots_v1[0].0.to_nibble_path()
        );
    }

    #[test]
    fn hot_storage_bucket_cache_prev_dirty_cap_overflow_gen_guard_and_monotonic_advance() {
        // 1. P1: Tight 16 KiB budget -> max_dirty_entries = (16384/4)/64 = 64.
        //    A checkpoint touching 200 distinct slots overflows the cap cleanly: clears all
        //    shards, invalidates `prev_epoch_dirty`, and prevents stale prev-epoch hits!
        let cache = HotStorageBucketCache::new(16 * 1024, 0);
        let acct = mk_acct(7);
        let untouched = mk_acct(8);
        let cp = CompactAnchorPrefix::EMPTY;
        cache.insert(0, acct, cp, 1, mk_slots(1, 3));
        cache.insert(0, untouched, cp, 1, mk_slots(2, 3));
        assert_eq!(cache.stats().entries, 2);
        assert_eq!(cache.used_bytes_approx(), cache.stats().used_bytes);

        let huge_dirty: Vec<(AccountHash, SlotHash)> = (0..200u64)
            .map(|i| (acct, SlotHash(keccak256(&i.to_le_bytes()))))
            .collect();
        cache.advance_epoch(1, huge_dirty, std::iter::empty());
        assert_eq!(cache.stats().entries, 0, "overflowed advance must clear shards");
        assert_eq!(cache.used_bytes_approx(), 0);
        {
            let prev = cache.prev_epoch_dirty.read().unwrap();
            assert_eq!(prev.valid_for_disk_gen, u64::MAX);
            assert!(prev.dirty_prefixes.is_empty());
            assert!(prev.wiped_owners.is_empty());
        }
        // Post-checkpoint insert at gen 1 MUST NOT be visible to prev-epoch gen 0 reader!
        let s1 = mk_slots(9, 4);
        cache.insert_entry(1, untouched, cp, 1, mk_entry(Arc::clone(&s1), true));
        assert!(cache.get(0, untouched, cp, 1).is_none());
        assert_eq!(cache.get(1, untouched, cp, 1).as_deref(), Some(&*s1));

        // 2. P2 #3: Non-monotonic epoch advance (same or older gen) MUST be ignored!
        cache.advance_epoch(1, std::iter::empty(), [untouched]);
        cache.advance_epoch(0, std::iter::empty(), [untouched]);
        assert_eq!(cache.get(1, untouched, cp, 1).as_deref(), Some(&*s1));

        // 3. P2 #2: Generations >= 2^63 cleanly bypass without saturating or colliding!
        let hi_gen = MAX_VALID_DISK_GEN;
        let hi_gen2 = u64::MAX;
        assert!(cache.get(hi_gen, untouched, cp, 1).is_none());
        assert!(cache.get(hi_gen2, untouched, cp, 1).is_none());
        assert!(!cache.contains(hi_gen, untouched, cp, 1));
        assert!(!cache.contains_auth(hi_gen, untouched, cp, 1));
        cache.insert(hi_gen, untouched, cp, 1, mk_slots(10, 3));
        cache.advance_epoch(hi_gen, std::iter::empty(), std::iter::empty());
        assert_eq!(cache.stats().entries, 0);
        assert_eq!(cache.used_bytes_approx(), 0);
        assert!(cache.get(hi_gen, untouched, cp, 1).is_none());
        assert!(cache.get(hi_gen2, untouched, cp, 1).is_none());

        let overflow_init = HotStorageBucketCache::new(16 * 1024, hi_gen);
        overflow_init.insert(hi_gen, untouched, cp, 1, mk_slots(11, 3));
        assert!(overflow_init.get(hi_gen, untouched, cp, 1).is_none());
    }

    fn mk_accts(seed: u64, count: usize) -> HotStateBucketAccounts {
        let mut v: Vec<(CompactPath, AccountState)> = (0..count)
            .map(|j| {
                let mut buf = [0u8; 16];
                buf[..8].copy_from_slice(&seed.to_le_bytes());
                buf[8..].copy_from_slice(&(j as u64).to_le_bytes());
                let h = keccak256(&buf);
                let acct = AccountState {
                    nonce: j as u64 + 1,
                    balance: U256::from_u64(seed * 100 + j as u64),
                    ..Default::default()
                };
                (CompactPath::from_h256(&h), acct)
            })
            .collect();
        v.sort_unstable_by_key(|(p, _)| *p);
        v.into()
    }

    fn mk_state_entry(accounts: HotStateBucketAccounts, with_auth: bool) -> HotStateBucketEntry {
        let auth = if with_auth && accounts.len() >= MIN_AUTH_BUCKET_SLOTS {
            let unpacked: Vec<(NibblePath, AccountState)> = accounts
                .iter()
                .map(|&(p, a)| (p.to_nibble_path(), a))
                .collect();
            Some(Arc::new(crate::merkle_v2::compute_state_bucket_auth(
                0, &unpacked,
            )))
        } else {
            None
        };
        HotStateBucketEntry { accounts, auth }
    }

    #[test]
    fn hot_state_bucket_cache_budget_sieve_mvcc_and_compaction_clear() {
        let budget = 64 * 1024;
        let cache = HotStateBucketCache::new(budget, 0);
        assert!(cache.is_enabled());

        // Oversubscribe >10x and verify strict byte budget + SIEVE eviction.
        for i in 0..300u32 {
            let cp = CompactAnchorPrefix::from_bucket_index(i as usize, 3);
            let accts = mk_accts(i as u64, 10);
            cache.insert_entry(0, cp, mk_state_entry(accts, true));
            let st = cache.stats();
            assert!(
                st.used_bytes <= budget,
                "state budget exceeded at {i}: used={} > budget={budget}",
                st.used_bytes
            );
            assert_eq!(cache.used_bytes_approx(), st.used_bytes);
        }
        assert!(cache.stats().evictions > 0);

        // MVCC prefix invalidation & pinned pre-checkpoint snapshot isolation.
        let mvcc = HotStateBucketCache::new(512 * 1024, 0);
        let mut a_bytes = [0u8; 32];
        a_bytes[0] = 0xab;
        a_bytes[1] = 0xcd;
        let dirty_acct = AccountHash(H256(a_bytes));
        let cp3_hit = CompactAnchorPrefix::from_bucket_index(0xabc, 3);
        let cp4_hit = CompactAnchorPrefix::from_bucket_index(0xabcd, 4);
        let cp4_sib = CompactAnchorPrefix::from_bucket_index(0xabce, 4);

        let a_v0 = mk_accts(1, 5);
        let a_sib = mk_accts(2, 5);
        mvcc.insert_entry(0, cp3_hit, mk_state_entry(Arc::clone(&a_v0), true));
        mvcc.insert_entry(0, cp4_hit, mk_state_entry(Arc::clone(&a_v0), true));
        mvcc.insert_entry(0, cp4_sib, mk_state_entry(Arc::clone(&a_sib), true));
        assert!(mvcc.contains_auth(0, cp4_hit));

        mvcc.advance_epoch(1, [dirty_acct]);
        assert!(mvcc.get_entry(0, cp3_hit).is_none());
        assert!(mvcc.get_entry(0, cp4_hit).is_none());
        assert!(!mvcc.contains_auth(0, cp4_hit));
        assert_eq!(
            mvcc.get_entry(0, cp4_sib).map(|e| e.accounts).as_deref(),
            Some(&*a_sib)
        );

        let a_v1 = mk_accts(99, 6);
        mvcc.insert_entry(1, cp4_hit, mk_state_entry(Arc::clone(&a_v1), true));
        assert!(mvcc.get_entry(0, cp4_hit).is_none());
        assert_eq!(
            mvcc.get_entry(1, cp4_hit).map(|e| e.accounts).as_deref(),
            Some(&*a_v1)
        );

        // Compaction clears & advances epoch cleanly to gen 2.
        mvcc.clear_and_advance_epoch(2);
        assert_eq!(mvcc.stats().entries, 0);
        assert_eq!(mvcc.used_bytes_approx(), 0);
        assert!(mvcc.get_entry(1, cp4_sib).is_none());
        let a_v2 = mk_accts(123, 5);
        mvcc.insert_entry(2, cp4_sib, mk_state_entry(Arc::clone(&a_v2), true));
        assert!(mvcc.get_entry(1, cp4_sib).is_none());
        assert_eq!(
            mvcc.get_entry(2, cp4_sib).map(|e| e.accounts).as_deref(),
            Some(&*a_v2)
        );
    }
}
