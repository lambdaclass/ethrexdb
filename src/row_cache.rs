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

use std::collections::HashMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use crate::cache::FastBuildHasher;
use crate::codec::FlatAccountRow;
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
    pub evictions: u64,
    pub invalidations: u64,
}

struct ClockEntry<K, V> {
    key: K,
    val: V,
    occupied: bool,
}

struct ClockShard<K, V> {
    cap: usize,
    entries: Vec<ClockEntry<K, V>>,
    freqs: Vec<AtomicU8>,
    index: HashMap<K, usize, FastBuildHasher>,
    free_slots: Vec<usize>,
    hand: usize,
}

impl<K: Copy + Eq + std::hash::Hash + Default, V: Clone + Default> ClockShard<K, V> {
    fn new(cap: usize) -> Self {
        // Demand-grow entries/freqs/index lazily up to `cap` so unused row-cache budget commits
        // zero RSS at startup or on small working sets!
        Self {
            cap,
            entries: Vec::new(),
            freqs: Vec::new(),
            index: HashMap::with_hasher(FastBuildHasher),
            free_slots: Vec::new(),
            hand: 0,
        }
    }

    #[inline]
    fn get(&self, key: &K) -> Option<V> {
        let &slot = self.index.get(key)?;
        let cur = self.freqs[slot].load(Ordering::Relaxed);
        if cur < 3 {
            self.freqs[slot].store(cur + 1, Ordering::Relaxed);
        }
        Some(self.entries[slot].val.clone())
    }

    fn insert(&mut self, key: K, val: V, evictions: &AtomicU64) {
        if self.cap == 0 {
            return;
        }
        if let Some(&slot) = self.index.get(&key) {
            self.entries[slot].val = val;
            let cur = self.freqs[slot].load(Ordering::Relaxed);
            if cur < 3 {
                self.freqs[slot].store(cur + 1, Ordering::Relaxed);
            }
            return;
        }

        if let Some(slot) = self.free_slots.pop() {
            self.entries[slot] = ClockEntry {
                key,
                val,
                occupied: true,
            };
            self.freqs[slot].store(1, Ordering::Relaxed);
            self.index.insert(key, slot);
            return;
        }

        if self.entries.len() < self.cap {
            let slot = self.entries.len();
            self.entries.push(ClockEntry {
                key,
                val,
                occupied: true,
            });
            self.freqs.push(AtomicU8::new(1));
            self.index.insert(key, slot);
            return;
        }

        let len = self.entries.len();
        let slot = loop {
            let s = self.hand;
            self.hand = (self.hand + 1) % len;
            let f = self.freqs[s].load(Ordering::Relaxed);
            if f > 0 {
                self.freqs[s].store(f - 1, Ordering::Relaxed);
            } else {
                if self.entries[s].occupied {
                    let old_key = self.entries[s].key;
                    self.index.remove(&old_key);
                    evictions.fetch_add(1, Ordering::Relaxed);
                }
                break s;
            }
        };

        self.entries[slot] = ClockEntry {
            key,
            val,
            occupied: true,
        };
        self.freqs[slot].store(1, Ordering::Relaxed);
        self.index.insert(key, slot);
    }

    fn invalidate(&mut self, key: &K, invalidations: &AtomicU64) {
        if let Some(slot) = self.index.remove(key) {
            self.entries[slot].occupied = false;
            self.freqs[slot].store(0, Ordering::Relaxed);
            self.free_slots.push(slot);
            invalidations.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn invalidate_matching(&mut self, mut pred: impl FnMut(&K) -> bool, invalidations: &AtomicU64) {
        if self.index.is_empty() {
            return;
        }
        let mut removed = 0u64;
        self.index.retain(|k, &mut slot| {
            if pred(k) {
                self.entries[slot].occupied = false;
                self.freqs[slot].store(0, Ordering::Relaxed);
                self.free_slots.push(slot);
                removed += 1;
                false
            } else {
                true
            }
        });
        if removed > 0 {
            invalidations.fetch_add(removed, Ordering::Relaxed);
        }
    }

    fn clear(&mut self) {
        self.index.clear();
        self.free_slots.clear();
        self.entries.clear();
        self.freqs.clear();
        self.hand = 0;
    }
}

#[derive(Clone, Copy, Default)]
struct CachedStorageVal {
    owner_gen: u64,
    value: Option<U256>,
}

/// Fixed-budget sharded decoded hot-row cache for accounts, storage slots, and compact
/// `AccountHash -> Option<u64>` owner-generation incarnation tokens.
pub struct HotRowCache {
    owner_gen_shards: Vec<RwLock<ClockShard<AccountHash, Option<u64>>>>,
    account_shards: Vec<RwLock<ClockShard<AccountHash, Option<FlatAccountRow>>>>,
    storage_shards: Vec<RwLock<ClockShard<(AccountHash, SlotHash), CachedStorageVal>>>,
    /// Even `g * 2` = stable at disk generation `g`; odd = checkpoint invalidation in progress.
    gen_state: AtomicU64,
    budget_bytes: usize,
    owner_gen_capacity: usize,
    account_capacity: usize,
    storage_capacity: usize,
    owner_gen_hits: AtomicU64,
    owner_gen_misses: AtomicU64,
    account_hits: AtomicU64,
    account_misses: AtomicU64,
    storage_hits: AtomicU64,
    storage_misses: AtomicU64,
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
        let og_from_row = budget_bytes * 15 / 100;
        let rem_row = budget_bytes.saturating_sub(og_from_row);
        let acct_bytes = rem_row / 4;
        let stor_bytes = rem_row.saturating_sub(acct_bytes);
        let og_bytes = og_from_row.saturating_add(extra_owner_gen_bytes);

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
            owner_gen_shards.push(RwLock::new(ClockShard::new(cap)));
        }

        let acct_n = build_shards(acct_total);
        let mut account_shards = Vec::with_capacity(acct_n);
        for i in 0..acct_n {
            let cap = (acct_total / acct_n) + usize::from(i < (acct_total % acct_n));
            account_shards.push(RwLock::new(ClockShard::new(cap)));
        }

        let stor_n = build_shards(stor_total);
        let mut storage_shards = Vec::with_capacity(stor_n);
        for i in 0..stor_n {
            let cap = (stor_total / stor_n) + usize::from(i < (stor_total % stor_n));
            storage_shards.push(RwLock::new(ClockShard::new(cap)));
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
            owner_gen_hits: AtomicU64::new(0),
            owner_gen_misses: AtomicU64::new(0),
            account_hits: AtomicU64::new(0),
            account_misses: AtomicU64::new(0),
            storage_hits: AtomicU64::new(0),
            storage_misses: AtomicU64::new(0),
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
            self.owner_gen_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.owner_gen_misses.fetch_add(1, Ordering::Relaxed);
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
            self.account_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.account_misses.fetch_add(1, Ordering::Relaxed);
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
                self.storage_hits.fetch_add(1, Ordering::Relaxed);
                Some(entry.value)
            }
            _ => {
                self.storage_misses.fetch_add(1, Ordering::Relaxed);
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
        shard.insert(
            (acct, slot),
            CachedStorageVal { owner_gen, value },
            &self.evictions,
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
        self.owner_gen_hits.store(0, Ordering::Relaxed);
        self.owner_gen_misses.store(0, Ordering::Relaxed);
        self.account_hits.store(0, Ordering::Relaxed);
        self.account_misses.store(0, Ordering::Relaxed);
        self.storage_hits.store(0, Ordering::Relaxed);
        self.storage_misses.store(0, Ordering::Relaxed);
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
            owner_gen_hits: self.owner_gen_hits.load(Ordering::Relaxed),
            owner_gen_misses: self.owner_gen_misses.load(Ordering::Relaxed),
            account_hits: self.account_hits.load(Ordering::Relaxed),
            account_misses: self.account_misses.load(Ordering::Relaxed),
            storage_hits: self.storage_hits.load(Ordering::Relaxed),
            storage_misses: self.storage_misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            invalidations: self.invalidations.load(Ordering::Relaxed),
        }
    }
}
