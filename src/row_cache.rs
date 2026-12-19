#![forbid(unsafe_code)]

//! Compact, MVCC-sound, wipe-safe decoded hot-row cache sitting in front of the 4 KiB page cache.
//!
//! Why this exists on 32 GiB `SIGMA` / 64 GiB `UTILITY` nodes:
//! A 4 KiB `DataPage` holds ~40–60 storage slots, typically 1 hot DeFi slot next to 50 cold
//! neighbors. Caching decoded `(AccountHash -> Option<FlatAccountRow>)` and
//! `((AccountHash, SlotHash) -> (owner_gen, Option<U256>))` packs **~32–40× more hot Ethereum
//! state entries** into the exact same RAM budget, turning Zipfian mainnet reads into ~100 ns
//! RAM hits without wasting 95% of RAM on cold sibling slots.
//!
//! ## MVCC & Wipe Soundness
//! - Tracks the single active durable `DiskVersion` via an even/odd seqlock generation counter
//!   (`gen_state = disk_gen * 2` when stable, `disk_gen * 2 + 1` during checkpoint invalidation).
//! - Readers whose snapshot `disk.generation * 2 != gen_state` (historical MVCC snapshots or
//!   readers racing a checkpoint flip) seamlessly bypass the row cache in 1 atomic load and read
//!   their immutable 4 KiB CoW pages directly.
//! - Storage entries record `verified_owner_gen`; a lookup only hits when `entry.owner_gen ==
//!   current_owner_gen`, making `SELFDESTRUCT` / storage wipes instantaneously immune to stale
//!   reads without scanning or purging wiped slots.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::BuildHasher;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::cache::{FastBuildHasher, StripedCounter};
use crate::codec::{FlatAccountRow, StorageAnchorLoc};
use crate::key::{AccountHash, SlotHash, U256};

/// Conservative memory charge per cached account row (key + value + hash slot + clock slot).
const BYTES_PER_ACCOUNT_ENTRY: usize = 160;

/// Conservative memory charge per cached storage row (64 B key + 40 B value + hash/clock overhead).
const BYTES_PER_STORAGE_ENTRY: usize = 144;

/// Conservative memory charge per compact `AccountHash -> Option<u64>` owner-generation entry
/// (~85× denser than a 4 KiB page: 40 MiB holds ~700,000+ contract incarnations).
const BYTES_PER_OWNER_GEN_ENTRY: usize = 56;

/// Telemetry snapshot for `HotRowCache`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowCacheStats {
    pub budget_bytes: usize,
    pub owner_gen_capacity: usize,
    pub owner_gen_entries: usize,
    pub account_capacity: usize,
    pub account_entries: usize,
    pub storage_capacity: usize,
    pub storage_entries: usize,
    pub owner_gen_hits: u64,
    pub owner_gen_misses: u64,
    pub account_hits: u64,
    pub account_misses: u64,
    pub storage_hits: u64,
    pub storage_misses: u64,
    pub storage_ghost_rejects: u64,
    pub storage_ghost_admits: u64,
    pub evictions: u64,
    pub invalidations: u64,
}

const SIEVE_NONE: u32 = u32::MAX;

struct SieveEntry<K, V> {
    key: K,
    val: V,
    prev: u32,
    next: u32,
    occupied: bool,
}

/// NSDI '24 **SIEVE** cache eviction shard (Zhang et al., *"SIEVE is Simpler than LRU"*).
///
/// Uses an intrusive slab-indexed FIFO queue (`head -> next -> ... -> tail`), a sifting eviction
/// `hand`, and a single `AtomicBool` `visited` bit per slot:
/// - **Read hit (`get`):** zero lock promotion, zero list relinking, and **zero dirty cache-line
///   writes** once `visited == true` (`if !visited.load(Relaxed) { visited.store(true) }`)!
/// - **Eviction:** `hand` sweeps from `tail` toward `head`, clearing visited bits until finding an
///   unvisited victim, naturally filtering one-hit-wonder scans with strictly lower miss ratio than
///   LRU/Clock.
struct SieveShard<K, V> {
    cap: usize,
    entries: Vec<SieveEntry<K, V>>,
    visited: Vec<AtomicBool>,
    index: HashMap<K, usize, FastBuildHasher>,
    free_slots: Vec<usize>,
    head: u32,
    tail: u32,
    hand: u32,
    /// Optional 2nd-miss ghost admission filter (`ghost_cap > 0` on the `storage` tier):
    /// records a compact 64-bit fingerprint on 1st miss and only admits into SIEVE on 2nd miss,
    /// shielding hot slots from one-shot cold `SLOAD` storms!
    ghost_cap: usize,
    ghost_set: HashSet<u64, FastBuildHasher>,
    ghost_fifo: VecDeque<u64>,
}

impl<K: Copy + Eq + std::hash::Hash + Default, V: Clone + Default> SieveShard<K, V> {
    fn new(cap: usize) -> Self {
        Self::with_ghost(cap, 0)
    }

    fn with_ghost(cap: usize, ghost_cap: usize) -> Self {
        // Demand-grow entries/visited/index/ghost lazily so unused budget commits zero RSS!
        Self {
            cap,
            entries: Vec::new(),
            visited: Vec::new(),
            index: HashMap::with_hasher(FastBuildHasher),
            free_slots: Vec::new(),
            head: SIEVE_NONE,
            tail: SIEVE_NONE,
            hand: SIEVE_NONE,
            ghost_cap,
            ghost_set: HashSet::with_hasher(FastBuildHasher),
            ghost_fifo: VecDeque::new(),
        }
    }

    /// 2nd-miss ghost-filtered admission:
    /// - Already resident -> update value in place + set `visited`.
    /// - Not resident & `ghost_cap > 0`:
    ///   - 1st miss -> insert 64-bit fingerprint into bounded ghost FIFO, reject admission (zero
    ///     SIEVE allocation or eviction!).
    ///   - 2nd miss (ghost hit!) -> remove from ghost and admit into SIEVE.
    fn insert_ghost_filtered(
        &mut self,
        key: K,
        val: V,
        evictions: &AtomicU64,
        ghost_rejects: &AtomicU64,
        ghost_admits: &AtomicU64,
    ) {
        if self.cap == 0 {
            return;
        }
        if let Some(&slot) = self.index.get(&key) {
            self.entries[slot].val = val;
            if !self.visited[slot].load(Ordering::Relaxed) {
                self.visited[slot].store(true, Ordering::Relaxed);
            }
            return;
        }
        if self.ghost_cap > 0 {
            let fp = FastBuildHasher.hash_one(key);
            if self.ghost_set.remove(&fp) {
                ghost_admits.fetch_add(1, Ordering::Relaxed);
                self.insert(key, val, evictions);
            } else {
                if self.ghost_set.len() >= self.ghost_cap {
                    while let Some(old) = self.ghost_fifo.pop_front() {
                        if self.ghost_set.remove(&old) {
                            break;
                        }
                    }
                }
                self.ghost_set.insert(fp);
                self.ghost_fifo.push_back(fp);
                ghost_rejects.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        self.insert(key, val, evictions);
    }

    #[inline]
    fn get(&self, key: &K) -> Option<V> {
        let &slot = self.index.get(key)?;
        if !self.visited[slot].load(Ordering::Relaxed) {
            self.visited[slot].store(true, Ordering::Relaxed);
        }
        Some(self.entries[slot].val.clone())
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

    fn insert(&mut self, key: K, val: V, evictions: &AtomicU64) {
        if self.cap == 0 {
            return;
        }
        if let Some(&slot) = self.index.get(&key) {
            self.entries[slot].val = val;
            if !self.visited[slot].load(Ordering::Relaxed) {
                self.visited[slot].store(true, Ordering::Relaxed);
            }
            return;
        }

        let slot = if let Some(slot) = self.free_slots.pop() {
            self.entries[slot] = SieveEntry {
                key,
                val,
                prev: SIEVE_NONE,
                next: SIEVE_NONE,
                occupied: true,
            };
            self.visited[slot].store(false, Ordering::Relaxed);
            slot
        } else if self.entries.len() < self.cap {
            let slot = self.entries.len();
            self.entries.push(SieveEntry {
                key,
                val,
                prev: SIEVE_NONE,
                next: SIEVE_NONE,
                occupied: true,
            });
            self.visited.push(AtomicBool::new(false));
            slot
        } else {
            // SIEVE eviction: sift from `hand` (or `tail`) toward `head` until `visited == false`.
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
            self.index.remove(&old_key);
            self.unlink(victim);
            evictions.fetch_add(1, Ordering::Relaxed);

            self.entries[victim] = SieveEntry {
                key,
                val,
                prev: SIEVE_NONE,
                next: SIEVE_NONE,
                occupied: true,
            };
            self.visited[victim].store(false, Ordering::Relaxed);
            victim
        };

        self.push_head(slot);
        self.index.insert(key, slot);
    }

    fn invalidate(&mut self, key: &K, invalidations: &AtomicU64) {
        if let Some(slot) = self.index.remove(key) {
            self.unlink(slot);
            self.visited[slot].store(false, Ordering::Relaxed);
            self.free_slots.push(slot);
            invalidations.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn invalidate_matching(&mut self, mut pred: impl FnMut(&K) -> bool, invalidations: &AtomicU64) {
        if self.index.is_empty() {
            return;
        }
        let doomed: Vec<(K, usize)> = self
            .index
            .iter()
            .filter_map(|(&k, &slot)| pred(&k).then_some((k, slot)))
            .collect();
        let removed = doomed.len() as u64;
        for (k, slot) in doomed {
            self.index.remove(&k);
            self.unlink(slot);
            self.visited[slot].store(false, Ordering::Relaxed);
            self.free_slots.push(slot);
        }
        if removed > 0 {
            invalidations.fetch_add(removed, Ordering::Relaxed);
        }
    }

    fn clear(&mut self) {
        self.index.clear();
        self.free_slots.clear();
        self.entries.clear();
        self.visited.clear();
        self.head = SIEVE_NONE;
        self.tail = SIEVE_NONE;
        self.hand = SIEVE_NONE;
        self.ghost_set.clear();
        self.ghost_fifo.clear();
    }
}

#[derive(Clone, Copy, Default)]
struct CachedStorageVal {
    owner_gen: u64,
    value: Option<U256>,
}

type CachedAccountEntry = Option<(FlatAccountRow, StorageAnchorLoc)>;

/// Fixed-budget sharded decoded hot-row cache (NSDI '24 SIEVE eviction) for accounts, storage
/// slots, and compact `AccountHash -> Option<u64>` owner-generation incarnation tokens.
pub struct HotRowCache {
    owner_gen_shards: Vec<RwLock<SieveShard<AccountHash, Option<u64>>>>,
    account_shards: Vec<RwLock<SieveShard<AccountHash, CachedAccountEntry>>>,
    storage_shards: Vec<RwLock<SieveShard<(AccountHash, SlotHash), CachedStorageVal>>>,
    /// Even `g * 2` = stable at disk generation `g`; odd = checkpoint invalidation in progress.
    gen_state: AtomicU64,
    budget_bytes: usize,
    owner_gen_capacity: usize,
    account_capacity: usize,
    storage_capacity: usize,
    owner_gen_hits: StripedCounter,
    owner_gen_misses: StripedCounter,
    account_hits: StripedCounter,
    account_misses: StripedCounter,
    storage_hits: StripedCounter,
    storage_misses: StripedCounter,
    storage_ghost_rejects: AtomicU64,
    storage_ghost_admits: AtomicU64,
    evictions: AtomicU64,
    invalidations: AtomicU64,
}

impl HotRowCache {
    /// Allocate a fixed-budget hot-row cache (25% accounts, 75% storage slots) plus an optional
    /// compact `owner_gen_bytes` table (which also receives 15% of `budget_bytes` when enabled).
    pub fn new(budget_bytes: usize, initial_disk_gen: u64) -> Self {
        Self::with_owner_gen_budget(budget_bytes, 0, initial_disk_gen)
    }

    pub fn with_owner_gen_budget(
        budget_bytes: usize,
        extra_owner_gen_bytes: usize,
        initial_disk_gen: u64,
    ) -> Self {
        Self::with_tier_budgets(budget_bytes, extra_owner_gen_bytes, None, initial_disk_gen)
    }

    /// Allocate a fixed-budget hot-row cache with optional explicit override for the storage tier
    /// (`storage_bytes_override == Some(0)` completely disables `row_stor` — zero RAM, zero lock,
    /// zero ghost-filter overhead when an outer `FlatStateCache` already absorbs hot `SLOAD`s —
    /// while keeping `row_acct` and `owner_gen` at full speed!).
    pub fn with_tier_budgets(
        budget_bytes: usize,
        extra_owner_gen_bytes: usize,
        storage_bytes_override: Option<usize>,
        initial_disk_gen: u64,
    ) -> Self {
        let (acct_bytes, stor_bytes, og_bytes) = match storage_bytes_override {
            None => {
                let og_from_row = budget_bytes * 15 / 100;
                let rem_row = budget_bytes.saturating_sub(og_from_row);
                let acct = rem_row / 4;
                let stor = rem_row.saturating_sub(acct);
                (acct, stor, og_from_row.saturating_add(extra_owner_gen_bytes))
            }
            Some(stor_override) => {
                let stor = stor_override.min(budget_bytes);
                let rem = budget_bytes.saturating_sub(stor);
                let og_from_row = if extra_owner_gen_bytes == 0 {
                    rem * 15 / 100
                } else {
                    0
                };
                let acct = rem.saturating_sub(og_from_row);
                (acct, stor, og_from_row.saturating_add(extra_owner_gen_bytes))
            }
        };

        let og_total = og_bytes / BYTES_PER_OWNER_GEN_ENTRY;
        let acct_total = acct_bytes / BYTES_PER_ACCOUNT_ENTRY;
        let stor_total = stor_bytes / BYTES_PER_STORAGE_ENTRY;

        let build_shards = |total: usize| -> usize {
            if total == 0 {
                0
            } else if total >= 256 {
                64
            } else if total >= 64 {
                16
            } else if total >= 16 {
                4
            } else {
                1
            }
        };

        let og_n = build_shards(og_total);
        let mut owner_gen_shards = Vec::with_capacity(og_n);
        for i in 0..og_n {
            let cap = (og_total / og_n) + usize::from(i < (og_total % og_n));
            owner_gen_shards.push(RwLock::new(SieveShard::new(cap)));
        }

        let acct_n = build_shards(acct_total);
        let mut account_shards = Vec::with_capacity(acct_n);
        for i in 0..acct_n {
            let cap = (acct_total / acct_n) + usize::from(i < (acct_total % acct_n));
            account_shards.push(RwLock::new(SieveShard::new(cap)));
        }

        let stor_n = build_shards(stor_total);
        let mut storage_shards = Vec::with_capacity(stor_n);
        for i in 0..stor_n {
            let cap = (stor_total / stor_n) + usize::from(i < (stor_total % stor_n));
            // Milestone 13: 2nd-miss ghost admission filter strictly on `storage` tier (keeping
            // `accounts` & `owner_gen` immediate admission untouched!).
            let ghost_cap = cap.clamp(64, 4_096);
            storage_shards.push(RwLock::new(SieveShard::with_ghost(cap, ghost_cap)));
        }

        Self {
            owner_gen_shards,
            account_shards,
            storage_shards,
            gen_state: AtomicU64::new(initial_disk_gen.wrapping_mul(2)),
            budget_bytes: budget_bytes.saturating_add(extra_owner_gen_bytes),
            owner_gen_capacity: og_total,
            account_capacity: acct_total,
            storage_capacity: stor_total,
            owner_gen_hits: StripedCounter::new(),
            owner_gen_misses: StripedCounter::new(),
            account_hits: StripedCounter::new(),
            account_misses: StripedCounter::new(),
            storage_hits: StripedCounter::new(),
            storage_misses: StripedCounter::new(),
            storage_ghost_rejects: AtomicU64::new(0),
            storage_ghost_admits: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            invalidations: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        !self.owner_gen_shards.is_empty()
            || !self.account_shards.is_empty()
            || !self.storage_shards.is_empty()
    }

    #[inline]
    pub fn storage_enabled(&self) -> bool {
        !self.storage_shards.is_empty()
    }

    #[inline]
    fn og_shard_idx(&self, acct: &AccountHash) -> usize {
        let b = acct.as_bytes();
        let h = u64::from_le_bytes(b[0..8].try_into().unwrap())
            ^ u64::from_le_bytes(b[8..16].try_into().unwrap()).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        ((h ^ (h >> 32)) as usize) & (self.owner_gen_shards.len() - 1)
    }

    /// Ultra-compact MVCC-safe lookup of an account's `storage_generation` (`None` = cache miss,
    /// `Some(None)` = account absent on disk, `Some(Some(g))` = live contract with generation `g`).
    /// Eliminates the extra `flat_account` NVMe page read on storage slot lookups!
    #[inline]
    pub fn get_owner_gen(&self, disk_gen: u64, acct: AccountHash) -> Option<Option<u64>> {
        if self.owner_gen_shards.is_empty() {
            return None;
        }
        let expected = disk_gen.wrapping_mul(2);
        if self.gen_state.load(Ordering::Acquire) != expected {
            return None;
        }
        let shard = self.owner_gen_shards[self.og_shard_idx(&acct)]
            .read()
            .unwrap();
        let hit = shard.get(&acct);
        drop(shard);
        if self.gen_state.load(Ordering::Acquire) != expected {
            return None;
        }
        if hit.is_some() {
            self.owner_gen_hits.inc();
        } else {
            self.owner_gen_misses.inc();
        }
        hit
    }

    #[inline]
    pub fn insert_owner_gen(&self, disk_gen: u64, acct: AccountHash, owner_gen: Option<u64>) {
        if self.owner_gen_shards.is_empty() {
            return;
        }
        let expected = disk_gen.wrapping_mul(2);
        if self.gen_state.load(Ordering::Acquire) != expected {
            return;
        }
        let mut shard = self.owner_gen_shards[self.og_shard_idx(&acct)]
            .write()
            .unwrap();
        if self.gen_state.load(Ordering::Acquire) != expected {
            return;
        }
        shard.insert(acct, owner_gen, &self.evictions);
    }

    #[inline]
    fn acct_shard_idx(&self, acct: &AccountHash) -> usize {
        let b = acct.as_bytes();
        let h = u64::from_le_bytes(b[0..8].try_into().unwrap())
            ^ u64::from_le_bytes(b[8..16].try_into().unwrap()).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        ((h ^ (h >> 32)) as usize) & (self.account_shards.len() - 1)
    }

    #[inline]
    fn stor_shard_idx(&self, acct: &AccountHash, slot: &SlotHash) -> usize {
        let ab = acct.as_bytes();
        let sb = slot.as_bytes();
        let h = u64::from_le_bytes(ab[0..8].try_into().unwrap())
            ^ u64::from_le_bytes(sb[0..8].try_into().unwrap()).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        ((h ^ (h >> 32)) as usize) & (self.storage_shards.len() - 1)
    }

    /// MVCC-safe lookup of a flat account row at `disk_gen`.
    #[inline]
    pub fn get_account(
        &self,
        disk_gen: u64,
        acct: AccountHash,
    ) -> Option<Option<FlatAccountRow>> {
        self.get_account_with_loc(disk_gen, acct)
            .map(|opt| opt.map(|(row, _)| row))
    }

    /// Format v6 MVCC-safe lookup of `(FlatAccountRow, StorageAnchorLoc)` at `disk_gen`.
    #[inline]
    pub fn get_account_with_loc(
        &self,
        disk_gen: u64,
        acct: AccountHash,
    ) -> Option<Option<(FlatAccountRow, StorageAnchorLoc)>> {
        if self.account_shards.is_empty() {
            return None;
        }
        let expected = disk_gen.wrapping_mul(2);
        if self.gen_state.load(Ordering::Acquire) != expected {
            return None;
        }
        let shard = self.account_shards[self.acct_shard_idx(&acct)]
            .read()
            .unwrap();
        let hit = shard.get(&acct);
        drop(shard);
        if self.gen_state.load(Ordering::Acquire) != expected {
            return None;
        }
        if hit.is_some() {
            self.account_hits.inc();
        } else {
            self.account_misses.inc();
        }
        hit
    }

    /// Admit a verified disk account row at `disk_gen` (no-op if `disk_gen` is no longer active).
    #[inline]
    pub fn insert_account(
        &self,
        disk_gen: u64,
        acct: AccountHash,
        row: Option<FlatAccountRow>,
    ) {
        self.insert_account_with_loc(
            disk_gen,
            acct,
            row.map(|r| (r, StorageAnchorLoc::Unknown)),
        );
    }

    /// Format v6: admit a verified disk `(FlatAccountRow, StorageAnchorLoc)` at `disk_gen`.
    #[inline]
    pub fn insert_account_with_loc(
        &self,
        disk_gen: u64,
        acct: AccountHash,
        row: Option<(FlatAccountRow, StorageAnchorLoc)>,
    ) {
        if self.account_shards.is_empty() {
            return;
        }
        let expected = disk_gen.wrapping_mul(2);
        if self.gen_state.load(Ordering::Acquire) != expected {
            return;
        }
        let mut shard = self.account_shards[self.acct_shard_idx(&acct)]
            .write()
            .unwrap();
        // Re-check inside write lock to prevent stale-generation insertion across checkpoints.
        if self.gen_state.load(Ordering::Acquire) != expected {
            return;
        }
        shard.insert(acct, row, &self.evictions);
    }

    /// MVCC-safe, wipe-safe lookup of a flat storage slot at `(disk_gen, owner_gen)`.
    #[inline]
    pub fn get_storage(
        &self,
        disk_gen: u64,
        acct: AccountHash,
        owner_gen: u64,
        slot: SlotHash,
    ) -> Option<Option<U256>> {
        if self.storage_shards.is_empty() {
            return None;
        }
        let expected = disk_gen.wrapping_mul(2);
        if self.gen_state.load(Ordering::Acquire) != expected {
            return None;
        }
        let shard = self.storage_shards[self.stor_shard_idx(&acct, &slot)]
            .read()
            .unwrap();
        let hit = shard.get(&(acct, slot));
        drop(shard);
        if self.gen_state.load(Ordering::Acquire) != expected {
            return None;
        }
        match hit {
            Some(entry) if entry.owner_gen == owner_gen => {
                self.storage_hits.inc();
                Some(entry.value)
            }
            _ => {
                self.storage_misses.inc();
                None
            }
        }
    }

    /// Admit a verified disk storage slot at `(disk_gen, owner_gen)`.
    #[inline]
    pub fn insert_storage(
        &self,
        disk_gen: u64,
        acct: AccountHash,
        owner_gen: u64,
        slot: SlotHash,
        value: Option<U256>,
    ) {
        if self.storage_shards.is_empty() {
            return;
        }
        let expected = disk_gen.wrapping_mul(2);
        if self.gen_state.load(Ordering::Acquire) != expected {
            return;
        }
        let mut shard = self.storage_shards[self.stor_shard_idx(&acct, &slot)]
            .write()
            .unwrap();
        if self.gen_state.load(Ordering::Acquire) != expected {
            return;
        }
        shard.insert_ghost_filtered(
            (acct, slot),
            CachedStorageVal { owner_gen, value },
            &self.evictions,
            &self.storage_ghost_rejects,
            &self.storage_ghost_admits,
        );
    }

    /// Atomically transition the active durable disk generation from `old_gen` to `new_gen`,
    /// invalidating only the keys mutated by the checkpointed overlays.
    pub fn advance_generation(
        &self,
        new_gen: u64,
        dirty_accounts: impl IntoIterator<Item = AccountHash>,
        dirty_slots: impl IntoIterator<Item = (AccountHash, SlotHash)>,
    ) {
        self.advance_generation_with_wipes(
            new_gen,
            dirty_accounts,
            dirty_slots,
            std::iter::empty(),
        );
    }

    /// Atomically transition the active durable disk generation from `old_gen` to `new_gen`,
    /// invalidating dirty accounts, dirty slots, AND all cached storage slots belonging to any
    /// wiped/deleted owner (guaranteeing zero phantom pre-`SELFDESTRUCT` storage hits even if
    /// an account is deleted and recreated across checkpoints).
    pub fn advance_generation_with_wipes(
        &self,
        new_gen: u64,
        dirty_accounts: impl IntoIterator<Item = AccountHash>,
        dirty_slots: impl IntoIterator<Item = (AccountHash, SlotHash)>,
        wiped_owners: impl IntoIterator<Item = AccountHash>,
    ) {
        let odd = new_gen.wrapping_mul(2).wrapping_sub(1);
        self.gen_state.store(odd, Ordering::Release);

        let has_og = !self.owner_gen_shards.is_empty();
        let has_acct = !self.account_shards.is_empty();
        if has_og || has_acct {
            for acct in dirty_accounts {
                if has_og {
                    let mut shard = self.owner_gen_shards[self.og_shard_idx(&acct)]
                        .write()
                        .unwrap();
                    shard.invalidate(&acct, &self.invalidations);
                }
                if has_acct {
                    let mut shard = self.account_shards[self.acct_shard_idx(&acct)]
                        .write()
                        .unwrap();
                    shard.invalidate(&acct, &self.invalidations);
                }
            }
        }
        if !self.storage_shards.is_empty() {
            for (acct, slot) in dirty_slots {
                let mut shard = self.storage_shards[self.stor_shard_idx(&acct, &slot)]
                    .write()
                    .unwrap();
                shard.invalidate(&(acct, slot), &self.invalidations);
            }
            let wiped_set: std::collections::HashSet<AccountHash, FastBuildHasher> =
                wiped_owners.into_iter().collect();
            if !wiped_set.is_empty() {
                for shard_lock in &self.storage_shards {
                    let mut shard = shard_lock.write().unwrap();
                    shard.invalidate_matching(|(acct, _)| wiped_set.contains(acct), &self.invalidations);
                }
            }
        }

        self.gen_state
            .store(new_gen.wrapping_mul(2), Ordering::Release);
    }

    pub fn clear(&self) {
        for shard in &self.owner_gen_shards {
            shard.write().unwrap().clear();
        }
        for shard in &self.account_shards {
            shard.write().unwrap().clear();
        }
        for shard in &self.storage_shards {
            shard.write().unwrap().clear();
        }
    }

    pub fn reset_stats(&self) {
        self.owner_gen_hits.reset();
        self.owner_gen_misses.reset();
        self.account_hits.reset();
        self.account_misses.reset();
        self.storage_hits.reset();
        self.storage_misses.reset();
        self.storage_ghost_rejects.store(0, Ordering::Relaxed);
        self.storage_ghost_admits.store(0, Ordering::Relaxed);
        self.evictions.store(0, Ordering::Relaxed);
        self.invalidations.store(0, Ordering::Relaxed);
    }

    pub fn stats(&self) -> RowCacheStats {
        let owner_gen_entries = self
            .owner_gen_shards
            .iter()
            .map(|s| s.read().unwrap().index.len())
            .sum();
        let account_entries = self
            .account_shards
            .iter()
            .map(|s| s.read().unwrap().index.len())
            .sum();
        let storage_entries = self
            .storage_shards
            .iter()
            .map(|s| s.read().unwrap().index.len())
            .sum();
        RowCacheStats {
            budget_bytes: self.budget_bytes,
            owner_gen_capacity: self.owner_gen_capacity,
            owner_gen_entries,
            account_capacity: self.account_capacity,
            account_entries,
            storage_capacity: self.storage_capacity,
            storage_entries,
            owner_gen_hits: self.owner_gen_hits.load(),
            owner_gen_misses: self.owner_gen_misses.load(),
            account_hits: self.account_hits.load(),
            account_misses: self.account_misses.load(),
            storage_hits: self.storage_hits.load(),
            storage_misses: self.storage_misses.load(),
            storage_ghost_rejects: self.storage_ghost_rejects.load(Ordering::Relaxed),
            storage_ghost_admits: self.storage_ghost_admits.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            invalidations: self.invalidations.load(Ordering::Relaxed),
        }
    }
}
