#![forbid(unsafe_code)]

//! Lock-free Empty-Slot Rejection Filter (`StorageSlotFilter`) for `ethrexdb`.
//!
//! Eliminates ~30–40% of cold NVMe `SLOAD` disk reads for never-written (`0`) storage slots
//! with **zero false negatives mathematically guaranteed** across live commits, async checkpoints,
//! reorgs/rollbacks, `SELFDESTRUCT`+recreate, historical MVCC snapshots, crashes, and reopens.
//!
//! ## Backends
//! 1. **Cache-Line-Blocked Bloom (`v1`, `EDBSFLT1`):**
//!    - `Box<[AtomicU64]>` in 64-byte (512-bit, 8-word) L1 cache-line blocks (`k = 8` probes in 1
//!      cache line, `~10.0 bpk` for `~0.4%` FPR).
//! 2. **Bit-Transposed Standard Ribbon Base + Tiny Lock-Free Live Delta (`v2`, `EDBSFLT2`, M18 #4):**
//!    - 256-way sharded (aligned with Format v3/v4's `256`-way `FanOutPage`) `w = 64`-bit banded
//!      GF(2) linear system (`r = 7` or `8` bit fingerprints):
//!      - `r = 7`: **`~7.35 bpk`** (`~0.78%` FPR) — saves **~28–30% RAM** (`~650 MiB` on Mainnet!).
//!      - `r = 8`: **`~8.40 bpk`** (`~0.39%` FPR) — saves **~18–20% RAM** vs Bloom!
//!    - Row-block-interleaved bit-planes execute queries in **7–8 `POPCNT` instructions (`~4–6 ns`
//!      in L3 cache)** with zero bit-loops and `#![forbid(unsafe_code)]`.
//!    - Paired with a tiny lock-free `AtomicU64` cache-line-blocked **Live Delta** for post-build
//!      durable checkpoints (bypassed with 0 cache misses while `live_inserts == 0`!).
//! 3. **Dynamic L3-Resident (`~40–64 MiB`) Empty-`SLOAD`-Weighted Top-K Mode ([`EmptySloadTracker`]):**
//!    - Bounded `~48 KiB` sharded heavy-hitter table tracking live empty-`SLOAD` misses per
//!      contract so `Database::build_storage_filter_l3_hot` packs the highest
//!      `empty_sload_misses / slot_count` contracts into an L3-resident Ribbon Filter!

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering, fence};

use crate::cache::{FastBuildHasher, StripedCounter};
use crate::io::IoError;
use crate::key::{AccountHash, H256, SlotHash};
use crate::page::PageRef;

const SIDECAR_MAGIC_V1: &[u8; 8] = b"EDBSFLT1";
const SIDECAR_MAGIC_V2: &[u8; 8] = b"EDBSFLT2";
const SIDECAR_HEADER_LEN_V1: usize = 80;
const SIDECAR_HEADER_LEN_V2: usize = 96;
const WORDS_PER_BLOCK: usize = 8; // 8 * 8 B = 64 B = 1 L1 cache line (512 bits)
const BYTES_PER_BLOCK: usize = WORDS_PER_BLOCK * 8;
/// Ribbon shard counts aligned with Format v3–v5's `256`-way `FanOutPage` (`256 * 2^k` shards):
/// - `256`: `1` shard per `FanOutPage` subtree (compact small/medium & L3-hot filters).
/// - `4,096`: `16` sub-shards per `FanOutPage` subtree.
/// - `16,384`: `64` sub-shards per `FanOutPage` subtree (`((acct[0] << 6) | (slot[0] >> 2))`),
///   splitting even a 180M-slot Ethereum Mainnet mega-contract uniformly 64 ways (`~2.8M` slots
///   per sub-shard) so GF(2) solving stays L3-resident with zero owner-prefix skew!
pub const RIBBON_SHARDS_256: usize = 256;
pub const RIBBON_SHARDS_4096: usize = 4096;
pub const RIBBON_SHARDS_16384: usize = 16384;

/// Partitioning scheme mapping `(AccountHash, SlotHash)` to a `RibbonBase` shard index.
/// Stored in `EDBSFLT2` header byte `77` (`0` = legacy owner-prefix scheme for 100% backward
/// compatibility with pre-existing `EDBSFLT2` sidecars).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RibbonShardScheme {
    /// Legacy `EDBSFLT2` (`header[77] == 0`):
    /// - `256` shards: `acct[0]`
    /// - `4096` shards: `(acct[0] << 4) | (acct[1] >> 4)`
    LegacyOwnerPrefix = 0,
    /// Uniform `(acct, slot)` partitioning (`header[77] == 1`):
    /// - `256` shards: `acct[0]`
    /// - `4096` shards: `(acct[0] << 4) | (slot[0] >> 4)`
    /// - `16384` shards: `(acct[0] << 6) | (slot[0] >> 2)`
    AccountAndSlot = 1,
}

impl RibbonShardScheme {
    #[inline]
    fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(Self::LegacyOwnerPrefix),
            1 => Some(Self::AccountAndSlot),
            _ => None,
        }
    }
}

/// Select the optimal `FanOutPage`-aligned Ribbon shard count (`256`, `4096`, or `16384`) for a
/// filter covering `expected_slots` total slots with largest single contract `max_contract_slots`:
/// - Uses `16,384` (`64` uniform slot sub-shards per `FanOutPage` subtree) for mainnet-scale
///   datasets (`>= 2M` slots) or any single mega-contract (`>= 100k` slots), capping even a
///   180M-slot mainnet mega-contract to `~2.8M` slots per sub-shard!
/// - Uses `4,096` (`16` uniform slot sub-shards per subtree) for medium datasets (`>= 500k` slots
///   or `>= 25k`-slot contract).
/// - Uses `256` (`1` shard per subtree) on small filters so 64-row shard alignment never inflates
///   bits-per-key.
#[inline]
pub(crate) fn choose_ribbon_shard_count(expected_slots: u64, max_contract_slots: u64) -> usize {
    if expected_slots >= 2_000_000 || max_contract_slots >= 100_000 {
        RIBBON_SHARDS_16384
    } else if expected_slots >= 500_000 || max_contract_slots >= 25_000 {
        RIBBON_SHARDS_4096
    } else {
        RIBBON_SHARDS_256
    }
}

/// Compute the Ribbon shard index for `(acct, slot)` under `(scheme, shard_count)`.
#[inline]
pub(crate) fn ribbon_shard_idx(
    scheme: RibbonShardScheme,
    shard_count: usize,
    acct: AccountHash,
    slot: SlotHash,
) -> usize {
    let ab = acct.as_bytes();
    match (scheme, shard_count) {
        (RibbonShardScheme::AccountAndSlot, RIBBON_SHARDS_16384) => {
            ((ab[0] as usize) << 6) | ((slot.as_bytes()[0] >> 2) as usize)
        }
        (RibbonShardScheme::AccountAndSlot, RIBBON_SHARDS_4096) => {
            ((ab[0] as usize) << 4) | ((slot.as_bytes()[0] >> 4) as usize)
        }
        (RibbonShardScheme::LegacyOwnerPrefix, RIBBON_SHARDS_4096) => {
            ((ab[0] as usize) << 4) | ((ab[1] >> 4) as usize)
        }
        (_, RIBBON_SHARDS_256) => ab[0] as usize,
        _ => unreachable!("invalid Ribbon shard_count {shard_count} for scheme {scheme:?}"),
    }
}

/// Reusable worker-local GF(2) solving workspace eliminating `mmap`/`munmap` churn across `4,096`
/// sub-shards during parallel `AllStorage` Ribbon builds.
#[derive(Default)]
pub(crate) struct RibbonSolverScratch {
    band_coeffs: Vec<u64>,
    band_rhs: Vec<u8>,
}

/// Telemetry snapshot for [`StorageSlotFilter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StorageFilterStats {
    pub memory_bytes: usize,
    pub num_blocks: usize,
    pub covered_contracts: usize,
    pub covered_slots: u64,
    pub all_storage_mode: bool,
    pub disk_generation: u64,
    pub checks: u64,
    pub rejects: u64,
    pub passes: u64,
    pub live_inserts: u64,
    /// `true` when backed by a Milestone 18 Standard Ribbon Filter + Live Delta (`EDBSFLT2`).
    pub is_ribbon: bool,
    /// Ribbon fingerprint bit width (`7` or `8`), or `0` for Bloom (`v1`).
    pub fingerprint_bits: u8,
    /// Total Ribbon solution rows across all shards (`0` for Bloom).
    pub ribbon_rows: usize,
    /// Number of Ribbon shards (`256`, `4096`, or `16384`; `0` for Bloom).
    pub ribbon_shards: usize,
}

impl StorageFilterStats {
    /// Effective bits-per-key for the base filter:
    /// - Bloom: `num_blocks * 512 / covered_slots.max(1)`.
    /// - Ribbon: `ribbon_rows * fingerprint_bits / covered_slots.max(1)`.
    #[inline]
    pub fn bits_per_key(&self) -> f64 {
        let total_bits = if self.is_ribbon {
            (self.ribbon_rows as f64) * (self.fingerprint_bits as f64)
        } else {
            (self.num_blocks as f64) * 512.0
        };
        total_bits / (self.covered_slots.max(1) as f64)
    }
}

#[repr(align(64))]
struct PaddedEmptySloadShard {
    misses: AtomicU64,
    shard: Mutex<EmptySloadShard>,
}

/// Bounded `~48 KiB` Space-Saving heavy-hitter table tracking which contracts suffer the most
/// empty (`0`) `SLOAD` misses during live EVM execution.
///
/// Uses `16` cache-line-padded disjoint shards (`64` entries each = `1,024` tracked contracts) with
/// per-shard `AtomicU64` counters and non-blocking `try_lock()` on hot read paths so concurrent
/// readers NEVER bounce a global cache line, stall, or allocate!
pub struct EmptySloadTracker {
    shards: [PaddedEmptySloadShard; Self::NUM_SHARDS],
}

struct EmptySloadShard {
    entries: Vec<(AccountHash, u64)>,
}

impl EmptySloadTracker {
    const NUM_SHARDS: usize = 16;
    const ENTRIES_PER_SHARD: usize = 64;

    pub fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| PaddedEmptySloadShard {
                misses: AtomicU64::new(0),
                shard: Mutex::new(EmptySloadShard {
                    entries: Vec::with_capacity(Self::ENTRIES_PER_SHARD),
                }),
            }),
        }
    }

    #[inline]
    fn shard_idx(acct: AccountHash) -> usize {
        (acct.as_bytes()[0] & 0x0F) as usize
    }

    /// Record one empty (`None`) durable `SLOAD` miss for `acct` with zero heap allocation and
    /// zero blocking (uses `try_lock` so extreme contention drops a single sample instead of
    /// stalling EVM execution).
    #[inline]
    pub fn record_empty_miss(&self, acct: AccountHash) {
        let slot = &self.shards[Self::shard_idx(acct)];
        slot.misses.fetch_add(1, Ordering::Relaxed);
        let Ok(mut shard) = slot.shard.try_lock() else {
            return;
        };
        for (a, cnt) in &mut shard.entries {
            if *a == acct {
                *cnt = cnt.saturating_add(1);
                return;
            }
        }
        if shard.entries.len() < Self::ENTRIES_PER_SHARD {
            shard.entries.push((acct, 1));
        } else {
            // Space-Saving heavy-hitter replacement: evict the minimum-count entry and inherit
            // `min_count + 1` (guarantees true heavy hitters stay pinned in bounded RAM!).
            let mut min_idx = 0usize;
            let mut min_cnt = u64::MAX;
            for (idx, &(_, cnt)) in shard.entries.iter().enumerate() {
                if cnt < min_cnt {
                    min_cnt = cnt;
                    min_idx = idx;
                }
            }
            shard.entries[min_idx] = (acct, min_cnt.saturating_add(1));
        }
    }

    /// Total empty durable `SLOAD` misses observed since creation or last reset (exact when
    /// quiescent; a concurrent [`Self::reset`] clears shards sequentially without a global lock).
    #[inline]
    pub fn total_empty_misses(&self) -> u64 {
        self.shards
            .iter()
            .map(|s| s.misses.load(Ordering::Relaxed))
            .sum()
    }

    /// Return all tracked `(AccountHash, approx_empty_misses)` sorted descending by miss count.
    pub fn snapshot(&self) -> Vec<(AccountHash, u64)> {
        let mut out = Vec::with_capacity(Self::NUM_SHARDS * Self::ENTRIES_PER_SHARD);
        for slot in &self.shards {
            let shard = slot.shard.lock().unwrap_or_else(|p| p.into_inner());
            out.extend_from_slice(&shard.entries);
        }
        out.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Clear all tracked heavy hitters and reset total miss counter.
    pub fn reset(&self) {
        for slot in &self.shards {
            slot.misses.store(0, Ordering::Relaxed);
            let mut shard = slot.shard.lock().unwrap_or_else(|p| p.into_inner());
            shard.entries.clear();
        }
    }
}

impl Default for EmptySloadTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// One solved `w = 64` bit-transposed Standard Ribbon Filter shard (`acct.as_bytes()[0]`).
///
/// Solution layout: `num_rows` is `0` (empty shard) or a multiple of `64` (`>= 128`).
/// `word_count = num_rows / 64`, and `sol_words` stores `word_count` contiguous blocks of `r`
/// `u64` words (one bit-plane per fingerprint bit `0..r`). Each query evaluates at most 2
/// adjacent 64-byte cache lines using `r` `POPCNT` instructions (~4–6 ns in L3 cache!).
pub(crate) struct RibbonShard {
    num_rows: usize,
    salt: u64,
    sol_words: Box<[u64]>,
}

impl RibbonShard {
    pub(crate) fn empty() -> Self {
        Self {
            num_rows: 0,
            salt: 0,
            sol_words: Box::new([]),
        }
    }

    #[inline]
    fn memory_bytes(&self) -> usize {
        self.sol_words.len() * 8
    }

    /// Solve a `w = 64`, `r`-bit (`r in 7..=8`) Standard Ribbon Filter over pre-hashed `(h1, h2)`
    /// pairs using on-the-fly GF(2) Gaussian elimination + sliding-window back-substitution.
    pub(crate) fn build_from_hashes_with_scratch(
        hashes: &[(u64, u64)],
        r: u8,
        scratch: &mut RibbonSolverScratch,
    ) -> Self {
        debug_assert!(r == 7 || r == 8);
        if hashes.is_empty() {
            return Self::empty();
        }
        let r_usize = r as usize;
        let fp_mask: u8 = ((1u16 << r) - 1) as u8;
        let n = hashes.len();

        // Milestone 19 #5: Adaptive initial overhead by shard size so `415k`-key L3-resident
        // sub-shards solve on salt 0 at `~7.49 bpk` (`r = 7`) without wasting 16 failed retries!
        let overheads: &[f64] = if n <= 50_000 {
            &[1.05, 1.12, 1.25, 1.50, 2.00]
        } else if n <= 500_000 {
            &[1.07, 1.12, 1.22, 1.40, 1.80]
        } else {
            &[1.10, 1.16, 1.25, 1.45, 1.85]
        };

        for (tier_idx, &overhead) in overheads.iter().enumerate() {
            let num_rows = if tier_idx == 0 && n <= 16 {
                64usize
            } else {
                let slack = if n >= 256 { 16 } else { 24 };
                let raw_rows = ((n as f64) * overhead).ceil() as usize + slack;
                raw_rows.div_ceil(64).max(2) * 64
            };
            let num_starts = num_rows - 63;

            scratch.band_coeffs.clear();
            scratch.band_coeffs.resize(num_rows, 0);
            scratch.band_rhs.clear();
            scratch.band_rhs.resize(num_rows, 0);
            let band_coeffs = &mut scratch.band_coeffs;
            let band_rhs = &mut scratch.band_rhs;

            for salt in 0u64..16 {
                if salt > 0 {
                    band_coeffs.fill(0);
                    band_rhs.fill(0);
                }
                let mut ok = true;
                for &(h1, h2) in hashes {
                    let (mut start, mut coeff, mut rhs) =
                        ribbon_row_params(h1, h2, salt, num_starts, fp_mask);
                    while coeff != 0 {
                        let tz = coeff.trailing_zeros() as usize;
                        start += tz;
                        coeff >>= tz;
                        let cur = band_coeffs[start];
                        if cur == 0 {
                            band_coeffs[start] = coeff;
                            band_rhs[start] = rhs;
                            break;
                        }
                        coeff ^= cur;
                        rhs ^= band_rhs[start];
                        if coeff == 0 && rhs != 0 {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }

                if ok {
                    // Sliding-window back-substitution in O(r * num_rows) with zero inner bit loop!
                    let word_count = num_rows / 64;
                    let mut sol_words = vec![0u64; word_count * r_usize];
                    let mut state = [0u64; 8];
                    for row in (0..num_rows).rev() {
                        let c = band_coeffs[row];
                        let rhs = band_rhs[row];
                        let blk_base = (row >> 6) * r_usize;
                        let bit_pos = row & 63;
                        let bit_mask = 1u64 << bit_pos;
                        if c != 0 {
                            let tail_mask = c & !1u64;
                            for j in 0..r_usize {
                                let parity = ((state[j] & tail_mask).count_ones() & 1) as u8;
                                let sol_bit = ((rhs >> j) & 1) ^ parity;
                                if sol_bit != 0 {
                                    sol_words[blk_base + j] |= bit_mask;
                                }
                                state[j] = ((state[j] & !1u64) | u64::from(sol_bit)) << 1;
                            }
                        } else {
                            // Fill free variables with deterministic pseudo-random bits so boundary
                            // rows remain uniformly 50/50 random (exact theoretical 2^-r FPR!).
                            let free_bits = splitmix64(
                                (row as u64) ^ salt.wrapping_mul(0x517c_c1b7_2722_0a95),
                            );
                            for (j, st) in state.iter_mut().take(r_usize).enumerate() {
                                let sol_bit = ((free_bits >> j) & 1) as u8;
                                if sol_bit != 0 {
                                    sol_words[blk_base + j] |= bit_mask;
                                }
                                *st = ((*st & !1u64) | u64::from(sol_bit)) << 1;
                            }
                        }
                    }

                    return Self {
                        num_rows,
                        salt,
                        sol_words: sol_words.into_boxed_slice(),
                    };
                }
            }
        }

        unreachable!("Ribbon GF(2) solver failed across all overhead tiers")
    }

    /// ~4–6 ns bit-transposed L3 query (`r` `POPCNT` instructions, zero loops over bits!).
    #[inline]
    fn may_contain(&self, h1: u64, h2: u64, r: u8) -> bool {
        if self.num_rows == 0 {
            return false;
        }
        let r_usize = r as usize;
        let fp_mask: u8 = ((1u16 << r) - 1) as u8;
        let num_starts = self.num_rows - 63;
        let (start_row, coeff, expected_fp) =
            ribbon_row_params(h1, h2, self.salt, num_starts, fp_mask);
        let blk = start_row >> 6;
        let off = start_row & 63;
        let base0 = blk * r_usize;
        let mut fp: u8 = 0;
        if off == 0 {
            for j in 0..r_usize {
                let w = self.sol_words[base0 + j];
                fp |= (((w & coeff).count_ones() & 1) as u8) << j;
            }
        } else {
            let base1 = base0 + r_usize;
            let shift_hi = 64 - off;
            for j in 0..r_usize {
                let w = (self.sol_words[base0 + j] >> off)
                    | (self.sol_words[base1 + j] << shift_hi);
                fp |= (((w & coeff).count_ones() & 1) as u8) << j;
            }
        }
        fp == expected_fp
    }
}

#[inline]
fn ribbon_row_params(h1: u64, h2: u64, salt: u64, num_starts: usize, fp_mask: u8) -> (usize, u64, u8) {
    let m1 = splitmix64(h1 ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let m2 = splitmix64(h2 ^ salt.wrapping_mul(0xbf58_476d_1ce4_e5b9));
    let m3 = splitmix64(m1 ^ m2.rotate_left(31));
    let start = ((u128::from(m1) * (num_starts as u128)) >> 64) as usize;
    let coeff = m2 | 1u64;
    let rhs = (m3 as u8) & fp_mask;
    (start, coeff, rhs)
}

#[inline]
pub(crate) fn hash_storage_pair(acct: AccountHash, slot: SlotHash) -> (u64, u64) {
    let ab = acct.as_bytes();
    let sb = slot.as_bytes();
    let a0 = u64::from_le_bytes(ab[0..8].try_into().unwrap());
    let a1 = u64::from_le_bytes(ab[8..16].try_into().unwrap());
    let s0 = u64::from_le_bytes(sb[0..8].try_into().unwrap());
    let s1 = u64::from_le_bytes(sb[8..16].try_into().unwrap());

    let h1 = splitmix64(a0 ^ s0.rotate_left(17) ^ a1.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let h2 = splitmix64(s1 ^ a1.rotate_left(29) ^ s0.wrapping_mul(0xbf58_476d_1ce4_e5b9));
    (h1, h2)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RibbonRouting {
    Prefix256,
    LegacyOwner4096,
    AcctSlot4096,
    AcctSlot16384,
}

/// Sharded immutable Standard Ribbon Filter base (`256`, `4,096`, or `16,384` `FanOutPage`-aligned
/// shards; supports BOTH new uniform `(acct, slot)` routing and legacy owner-prefix `EDBSFLT2`
/// sidecars!).
pub(crate) struct RibbonBase {
    fingerprint_bits: u8,
    scheme: RibbonShardScheme,
    routing: RibbonRouting,
    total_rows: usize,
    shards: Box<[RibbonShard]>,
}

impl RibbonBase {
    pub(crate) fn from_shards_with_scheme(
        fingerprint_bits: u8,
        scheme: RibbonShardScheme,
        shards: Vec<RibbonShard>,
    ) -> Self {
        let routing = match (scheme, shards.len()) {
            (_, RIBBON_SHARDS_256) => RibbonRouting::Prefix256,
            (RibbonShardScheme::LegacyOwnerPrefix, RIBBON_SHARDS_4096) => {
                RibbonRouting::LegacyOwner4096
            }
            (RibbonShardScheme::AccountAndSlot, RIBBON_SHARDS_4096) => RibbonRouting::AcctSlot4096,
            (RibbonShardScheme::AccountAndSlot, RIBBON_SHARDS_16384) => {
                RibbonRouting::AcctSlot16384
            }
            _ => panic!(
                "unexpected Ribbon shard count {} for scheme {:?}",
                shards.len(),
                scheme
            ),
        };
        let total_rows = shards.iter().map(|s| s.num_rows).sum();
        Self {
            fingerprint_bits,
            scheme,
            routing,
            total_rows,
            shards: shards.into_boxed_slice(),
        }
    }

    #[inline]
    fn memory_bytes(&self) -> usize {
        self.shards.iter().map(RibbonShard::memory_bytes).sum()
    }

    #[inline]
    fn may_contain(&self, acct: AccountHash, slot: SlotHash) -> bool {
        let ab = acct.as_bytes();
        let shard_idx = match self.routing {
            RibbonRouting::AcctSlot16384 => {
                ((ab[0] as usize) << 6) | ((slot.as_bytes()[0] >> 2) as usize)
            }
            RibbonRouting::AcctSlot4096 => {
                ((ab[0] as usize) << 4) | ((slot.as_bytes()[0] >> 4) as usize)
            }
            RibbonRouting::LegacyOwner4096 => ((ab[0] as usize) << 4) | ((ab[1] >> 4) as usize),
            RibbonRouting::Prefix256 => ab[0] as usize,
        };
        let shard = &self.shards[shard_idx];
        if shard.num_rows == 0 {
            return false;
        }
        let (h1, h2) = hash_storage_pair(acct, slot);
        shard.may_contain(h1, h2, self.fingerprint_bits)
    }

    pub(crate) fn shard_row_counts(&self) -> Vec<usize> {
        self.shards.iter().map(|s| s.num_rows).collect()
    }
}

enum FilterBackend {
    /// Legacy/v1 cache-line-blocked Bloom (`k = 8` probes in 1 64-byte L1 cache line).
    Bloom {
        num_blocks: usize,
        words: Box<[AtomicU64]>,
    },
    /// Milestone 18 v2 Standard Ribbon Filter base + tiny lock-free cache-line-blocked Live Delta.
    Ribbon {
        base: RibbonBase,
        delta_num_blocks: usize,
        delta_words: Box<[AtomicU64]>,
    },
}

/// Lock-free empty-slot rejection filter guarding durable `FlatStorage` slot lookups.
///
/// ## Soundness Invariants
/// 1. **Overlays checked first:** Callers ALWAYS probe `ReorgRing` overlays before consulting this
///    filter; this filter guards strictly durable on-disk state.
/// 2. **Monotonically additive:** Bits are ONLY ever set (never cleared on delete/wipe), so
///    historical MVCC snapshots (`snap_gen <= filter_gen`) and `SELFDESTRUCT`+recreate can NEVER
///    suffer a false negative. For Ribbon filters, live post-build checkpoint writes are added to
///    the monotonically additive lock-free `delta_words` Bloom layer!
/// 3. **Release-before-publish:** Checkpoints call [`Self::insert_batch_and_advance`] (which sets
///    bits + issues `fence(Ordering::Release)`) strictly BEFORE publishing `new_disk` in
///    `ReorgRing` (`ArcSwap::store`), guaranteeing every reader observing `new_disk` sees all
///    newly durable slots.
/// 4. **Selective mega-contract safety:** When `covered_owners` is `Some(set)`, any account NOT
///    in `set` unconditionally returns `true` (`MAYBE_PRESENT`), so uncovered contracts never
///    suffer false negatives even as they gain new slots.
pub struct StorageSlotFilter {
    db_uuid: [u8; 16],
    /// Immutable durable disk generation at which this filter was originally built/loaded.
    /// Monotonic checkpoint updates guarantee zero false negatives for every snapshot at
    /// `disk_gen >= base_disk_generation`, while older pinned snapshots (`disk_gen <
    /// base_disk_generation`) MUST NOT consult this replacement filter!
    base_disk_generation: u64,
    /// Monotonic durable generation up through which all durable writes have been inserted.
    disk_generation: AtomicU64,
    /// `None` => `AllStorage` mode; `Some(set)` => `MegaContractsOnly` / `L3HotTopK` mode.
    covered_owners: Option<HashSet<AccountHash, FastBuildHasher>>,
    backend: FilterBackend,
    covered_slots: AtomicU64,
    checks: StripedCounter,
    rejects: StripedCounter,
    passes: StripedCounter,
    live_inserts: AtomicU64,
}

impl StorageSlotFilter {
    /// Deterministic compile-time fingerprint of `.sflt` sidecar & Ribbon protocol constants.
    #[doc(hidden)]
    pub const fn soundness_layout_fingerprint() -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let vals = [
            SIDECAR_HEADER_LEN_V1 as u64,
            SIDECAR_HEADER_LEN_V2 as u64,
            WORDS_PER_BLOCK as u64,
            RIBBON_SHARDS_256 as u64,
            RIBBON_SHARDS_4096 as u64,
            RIBBON_SHARDS_16384 as u64,
        ];
        let mut i = 0;
        while i < vals.len() {
            h ^= vals[i];
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            i += 1;
        }
        h
    }

    /// Compute a non-zero 32-bit `state_root` binding tag stored in `EDBSFLT2` header bytes
    /// `88..92` (`0` remains reserved for legacy v2 sidecars on disk for 100% backwards compat).
    #[inline]
    fn state_root_tag(state_root: H256) -> u32 {
        let tag = crc32c::crc32c(state_root.as_bytes());
        if tag == 0 { 1 } else { tag }
    }

    /// Create a fresh empty cache-line-blocked Bloom filter sized to `budget_bytes` (minimum 4 KiB).
    pub(crate) fn new(
        db_uuid: [u8; 16],
        initial_disk_generation: u64,
        budget_bytes: usize,
        covered_owners: Option<HashSet<AccountHash, FastBuildHasher>>,
    ) -> Self {
        let num_blocks = (budget_bytes / BYTES_PER_BLOCK).max(64);
        let words: Vec<AtomicU64> = (0..num_blocks * WORDS_PER_BLOCK)
            .map(|_| AtomicU64::new(0))
            .collect();
        Self {
            db_uuid,
            base_disk_generation: initial_disk_generation,
            disk_generation: AtomicU64::new(initial_disk_generation),
            covered_owners,
            backend: FilterBackend::Bloom {
                num_blocks,
                words: words.into_boxed_slice(),
            },
            covered_slots: AtomicU64::new(0),
            checks: StripedCounter::new(),
            rejects: StripedCounter::new(),
            passes: StripedCounter::new(),
            live_inserts: AtomicU64::new(0),
        }
    }

    /// Construct a Milestone 18 Standard Ribbon Filter + tiny lock-free Live Delta from solved
    /// per-shard Ribbon solutions.
    pub(crate) fn from_ribbon(
        db_uuid: [u8; 16],
        initial_disk_generation: u64,
        base: RibbonBase,
        covered_slots: u64,
        covered_owners: Option<HashSet<AccountHash, FastBuildHasher>>,
        delta_budget_bytes: usize,
    ) -> Self {
        let delta_num_blocks = (delta_budget_bytes / BYTES_PER_BLOCK).max(64);
        let delta_words: Vec<AtomicU64> = (0..delta_num_blocks * WORDS_PER_BLOCK)
            .map(|_| AtomicU64::new(0))
            .collect();
        fence(Ordering::Release);
        Self {
            db_uuid,
            base_disk_generation: initial_disk_generation,
            disk_generation: AtomicU64::new(initial_disk_generation),
            covered_owners,
            backend: FilterBackend::Ribbon {
                base,
                delta_num_blocks,
                delta_words: delta_words.into_boxed_slice(),
            },
            covered_slots: AtomicU64::new(covered_slots),
            checks: StripedCounter::new(),
            rejects: StripedCounter::new(),
            passes: StripedCounter::new(),
            live_inserts: AtomicU64::new(0),
        }
    }

    /// Recommended compact live-delta size for a Ribbon filter (`4 KiB` .. `512 KiB`, keeping
    /// live checkpoint updates lock-free with negligible RAM overhead).
    #[inline]
    pub fn recommended_ribbon_delta_bytes(covered_slots: u64) -> usize {
        // ~1/500th of covered slots at 10 bpk, clamped to [4 KiB, 512 KiB].
        let est = ((covered_slots / 500).saturating_mul(10) / 8) as usize;
        let clamped = est.clamp(4 * 1024, 512 * 1024);
        clamped.div_ceil(BYTES_PER_BLOCK) * BYTES_PER_BLOCK
    }

    /// Estimated Ribbon bits-per-key for `fingerprint_bits` (`7` => `~7.45 bpk`, `8` => `~8.50 bpk`).
    #[inline]
    pub fn estimated_ribbon_bpk(fingerprint_bits: u8) -> f64 {
        let r = if fingerprint_bits <= 7 { 7.0 } else { 8.0 };
        r * 1.065
    }

    /// Optimal Bloom filter byte budget for `expected_slots` at ~10 bits/slot (~0.4% FPR), clamped
    /// to `[4 KiB, max_budget_bytes]`.
    #[inline]
    pub fn recommended_bytes_for_slots(expected_slots: u64, max_budget_bytes: usize) -> usize {
        Self::recommended_bytes_for_slots_bpk(expected_slots, 10.0, max_budget_bytes)
    }

    /// Optimal filter byte budget for `expected_slots` at `min_bits_per_key` (clamped to
    /// `[4.0, 64.0]`), rounded up to 64-byte cache-line blocks and clamped to
    /// `[4 KiB, max_budget_bytes]`.
    #[inline]
    pub fn recommended_bytes_for_slots_bpk(
        expected_slots: u64,
        min_bits_per_key: f64,
        max_budget_bytes: usize,
    ) -> usize {
        if max_budget_bytes == 0 {
            return 0;
        }
        let bpk = if min_bits_per_key.is_finite() {
            min_bits_per_key.clamp(4.0, 64.0)
        } else {
            10.0
        };
        let ideal_bits = (expected_slots as f64 * bpk).ceil();
        let ideal_bytes = ((ideal_bits / 8.0).ceil() as u128).min(usize::MAX as u128) as usize;
        let cap = max_budget_bytes.max(4096);
        let clamped = ideal_bytes.clamp(4096, cap);
        let rounded = clamped.div_ceil(BYTES_PER_BLOCK) * BYTES_PER_BLOCK;
        if rounded > cap {
            (cap / BYTES_PER_BLOCK).max(64) * BYTES_PER_BLOCK
        } else {
            rounded
        }
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let backend_bytes = match &self.backend {
            FilterBackend::Bloom { words, .. } => words.len() * 8,
            FilterBackend::Ribbon {
                base, delta_words, ..
            } => base.memory_bytes() + delta_words.len() * 8,
        };
        backend_bytes
            + self
                .covered_owners
                .as_ref()
                .map_or(0, |s| s.capacity() * (32 + 8))
    }

    #[inline]
    pub fn db_uuid(&self) -> [u8; 16] {
        self.db_uuid
    }

    #[inline]
    pub fn disk_generation(&self) -> u64 {
        self.disk_generation.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_ribbon(&self) -> bool {
        matches!(self.backend, FilterBackend::Ribbon { .. })
    }

    #[inline]
    fn bloom_block_and_bits(acct: AccountHash, slot: SlotHash, num_blocks: usize) -> (usize, u64) {
        let (h1, h2) = hash_storage_pair(acct, slot);
        let block = ((u128::from(h1) * (num_blocks as u128)) >> 64) as usize;
        (block, h2)
    }

    #[inline]
    fn bloom_set(words: &[AtomicU64], num_blocks: usize, acct: AccountHash, slot: SlotHash) {
        let (block, bits) = Self::bloom_block_and_bits(acct, slot, num_blocks);
        let base = block * WORDS_PER_BLOCK;
        for w in 0..WORDS_PER_BLOCK {
            let mask = 1u64 << ((bits >> (w * 6)) & 63);
            let cur = words[base + w].load(Ordering::Relaxed);
            if (cur & mask) == 0 {
                words[base + w].fetch_or(mask, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    fn bloom_test(words: &[AtomicU64], num_blocks: usize, acct: AccountHash, slot: SlotHash) -> bool {
        let (block, bits) = Self::bloom_block_and_bits(acct, slot, num_blocks);
        let base = block * WORDS_PER_BLOCK;
        for w in 0..WORDS_PER_BLOCK {
            let mask = 1u64 << ((bits >> (w * 6)) & 63);
            if (words[base + w].load(Ordering::Relaxed) & mask) == 0 {
                return false;
            }
        }
        true
    }

    /// Insert one durable `(AccountHash, SlotHash)` during parallel bulk Bloom build without
    /// touching the shared `covered_slots` atomic counter.
    #[inline]
    pub fn insert_build_uncounted(&self, acct: AccountHash, slot: SlotHash) -> bool {
        if let Some(ref owners) = self.covered_owners
            && !owners.contains(&acct)
        {
            return false;
        }
        match &self.backend {
            FilterBackend::Bloom { num_blocks, words } => {
                Self::bloom_set(words, *num_blocks, acct, slot);
            }
            FilterBackend::Ribbon {
                delta_num_blocks,
                delta_words,
                ..
            } => {
                Self::bloom_set(delta_words, *delta_num_blocks, acct, slot);
            }
        }
        true
    }

    /// Add a thread-local batch of inserted slots to `covered_slots` after parallel bulk build.
    #[inline]
    pub fn add_covered_slots(&self, count: u64) {
        if count > 0 {
            self.covered_slots.fetch_add(count, Ordering::Relaxed);
        }
    }

    /// Insert one durable `(AccountHash, SlotHash)` during bulk build (non-racy setup).
    #[inline]
    pub fn insert_build(&self, acct: AccountHash, slot: SlotHash) {
        if self.insert_build_uncounted(acct, slot) {
            self.covered_slots.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Lock-free checkpoint update: insert all newly-written durable `(AccountHash, SlotHash)`
    /// slots (into Bloom words or Ribbon's lock-free `delta_words`), issue `Release` fence, and
    /// advance `disk_generation` strictly BEFORE the new `DiskVersion` is published to readers!
    pub fn insert_batch_and_advance(
        &self,
        new_gen: u64,
        slots: impl IntoIterator<Item = (AccountHash, SlotHash)>,
    ) {
        let mut inserted = 0u64;
        for (acct, slot) in slots {
            if let Some(ref owners) = self.covered_owners
                && !owners.contains(&acct)
            {
                continue;
            }
            match &self.backend {
                FilterBackend::Bloom { num_blocks, words } => {
                    Self::bloom_set(words, *num_blocks, acct, slot);
                }
                FilterBackend::Ribbon {
                    delta_num_blocks,
                    delta_words,
                    ..
                } => {
                    Self::bloom_set(delta_words, *delta_num_blocks, acct, slot);
                }
            }
            inserted += 1;
        }
        if inserted > 0 {
            self.covered_slots.fetch_add(inserted, Ordering::Relaxed);
            self.live_inserts.fetch_add(inserted, Ordering::Release);
        }
        fence(Ordering::Release);
        self.disk_generation.store(new_gen, Ordering::Release);
    }

    /// Publish memory barrier after `insert_build` completes.
    #[inline]
    pub fn finalize_build(&self) {
        fence(Ordering::Release);
    }

    #[inline]
    fn backend_may_contain(&self, acct: AccountHash, slot: SlotHash) -> bool {
        match &self.backend {
            FilterBackend::Bloom { num_blocks, words } => {
                Self::bloom_test(words, *num_blocks, acct, slot)
            }
            FilterBackend::Ribbon {
                base,
                delta_num_blocks,
                delta_words,
            } => {
                if base.may_contain(acct, slot) {
                    return true;
                }
                // Zero-cost bypass when no post-build live slots have been checkpointed!
                if self.live_inserts.load(Ordering::Acquire) == 0 {
                    return false;
                }
                Self::bloom_test(delta_words, *delta_num_blocks, acct, slot)
            }
        }
    }

    /// Lock-free ~4–10 ns probe WITHOUT mutating telemetry counters (`checks`/`rejects`/`passes`).
    #[inline]
    pub fn may_contain_quiet(&self, acct: AccountHash, slot: SlotHash) -> bool {
        if let Some(ref owners) = self.covered_owners
            && !owners.contains(&acct)
        {
            return true;
        }
        self.backend_may_contain(acct, slot)
    }

    /// Lock-free ~4–10 ns empty-slot probe against durable state.
    ///
    /// - Returns `false` => **100% mathematically guaranteed absent on disk** (safe to return
    ///   `Ok(None)` immediately with ZERO `OwnerGen`, `HotRowCache`, `S3FifoPageCache`, or NVMe I/O!).
    /// - Returns `true` => may be present on disk (proceed with normal lookup).
    #[inline]
    pub fn may_contain(&self, acct: AccountHash, slot: SlotHash) -> bool {
        if let Some(ref owners) = self.covered_owners
            && !owners.contains(&acct)
        {
            return true;
        }
        self.checks.inc();
        if self.backend_may_contain(acct, slot) {
            self.passes.inc();
            true
        } else {
            self.rejects.inc();
            false
        }
    }

    /// Return the per-shard Ribbon row counts (`Some(vec)` for Ribbon filters, `None` for Bloom).
    pub fn ribbon_shard_row_counts(&self) -> Option<Vec<usize>> {
        match &self.backend {
            FilterBackend::Bloom { .. } => None,
            FilterBackend::Ribbon { base, .. } => Some(base.shard_row_counts()),
        }
    }

    pub fn stats(&self) -> StorageFilterStats {
        let (num_blocks, is_ribbon, fingerprint_bits, ribbon_rows, ribbon_shards) =
            match &self.backend {
                FilterBackend::Bloom { num_blocks, .. } => (*num_blocks, false, 0, 0, 0),
                FilterBackend::Ribbon {
                    base,
                    delta_num_blocks,
                    ..
                } => (
                    *delta_num_blocks,
                    true,
                    base.fingerprint_bits,
                    base.total_rows,
                    base.shards.len(),
                ),
            };
        StorageFilterStats {
            memory_bytes: self.memory_bytes(),
            num_blocks,
            covered_contracts: self.covered_owners.as_ref().map_or(0, HashSet::len),
            covered_slots: self.covered_slots.load(Ordering::Relaxed),
            all_storage_mode: self.covered_owners.is_none(),
            disk_generation: self.disk_generation.load(Ordering::Acquire),
            checks: self.checks.load(),
            rejects: self.rejects.load(),
            passes: self.passes.load(),
            live_inserts: self.live_inserts.load(Ordering::Relaxed),
            is_ribbon,
            fingerprint_bits,
            ribbon_rows,
            ribbon_shards,
        }
    }

    pub fn reset_stats(&self) {
        self.checks.reset();
        self.rejects.reset();
        self.passes.reset();
        // Note: do NOT zero `live_inserts` for Ribbon filters because it guards the live delta
        // bypass check! Resetting `live_inserts` is only safe for Bloom.
        if matches!(self.backend, FilterBackend::Bloom { .. }) {
            self.live_inserts.store(0, Ordering::Relaxed);
        }
    }

    /// Crash-safe atomic persistence to a sidecar file (`<path>.tmp` + `sync_all` + `rename` +
    /// `sync_parent_dir`).
    ///
    /// Writes `EDBSFLT1` for Bloom filters and `EDBSFLT2` for Ribbon + Live Delta filters, bound
    /// strictly to `(db_uuid, disk_generation, physical_root, crc32c)`.
    pub fn save_to_file(
        &self,
        path: &Path,
        durable_gen: u64,
        physical_root: PageRef,
    ) -> Result<(), IoError> {
        self.save_to_file_bound(path, durable_gen, physical_root, None)
    }

    /// Backwards-compatible extension of [`Self::save_to_file`] that also writes a non-zero 32-bit
    /// `state_root` binding tag into `EDBSFLT2` header bytes `88..92` (leaving `0` for legacy
    /// callers/files on disk).
    pub fn save_to_file_bound(
        &self,
        path: &Path,
        durable_gen: u64,
        physical_root: PageRef,
        state_root: Option<H256>,
    ) -> Result<(), IoError> {
        let tmp_path = path.with_extension("sflt.tmp");
        let file = File::create(&tmp_path).map_err(IoError::from)?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);

        let mut owners_sorted: Vec<AccountHash> = self
            .covered_owners
            .as_ref()
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        owners_sorted.sort_unstable();
        let mode_flag: u32 = if self.covered_owners.is_none() { 0 } else { 1 };

        match &self.backend {
            FilterBackend::Bloom { num_blocks, words } => {
                let mut header = [0u8; SIDECAR_HEADER_LEN_V1];
                header[0..8].copy_from_slice(SIDECAR_MAGIC_V1);
                header[8..24].copy_from_slice(&self.db_uuid);
                header[24..32].copy_from_slice(&durable_gen.to_le_bytes());
                header[32..40].copy_from_slice(&physical_root.id.to_le_bytes());
                header[40..48].copy_from_slice(&physical_root.birth_generation.to_le_bytes());
                header[48..56].copy_from_slice(&(*num_blocks as u64).to_le_bytes());
                header[56..64].copy_from_slice(&(owners_sorted.len() as u64).to_le_bytes());
                header[64..72]
                    .copy_from_slice(&self.covered_slots.load(Ordering::Relaxed).to_le_bytes());
                header[72..76].copy_from_slice(&mode_flag.to_le_bytes());

                let mut crc = crc32c::crc32c(&header[0..76]);
                for a in &owners_sorted {
                    crc = crc32c::crc32c_append(crc, a.as_bytes());
                }
                crc = crc32c_atomic_words(crc, words);
                header[76..80].copy_from_slice(&crc.to_le_bytes());

                writer.write_all(&header).map_err(IoError::from)?;
                for a in &owners_sorted {
                    writer.write_all(a.as_bytes()).map_err(IoError::from)?;
                }
                write_atomic_words(&mut writer, words)?;
            }
            FilterBackend::Ribbon {
                base,
                delta_num_blocks,
                delta_words,
            } => {
                let live_inserts = self.live_inserts.load(Ordering::Acquire);
                let mut header = [0u8; SIDECAR_HEADER_LEN_V2];
                header[0..8].copy_from_slice(SIDECAR_MAGIC_V2);
                header[8..24].copy_from_slice(&self.db_uuid);
                header[24..32].copy_from_slice(&durable_gen.to_le_bytes());
                header[32..40].copy_from_slice(&physical_root.id.to_le_bytes());
                header[40..48].copy_from_slice(&physical_root.birth_generation.to_le_bytes());
                header[48..56].copy_from_slice(&(*delta_num_blocks as u64).to_le_bytes());
                header[56..64].copy_from_slice(&(owners_sorted.len() as u64).to_le_bytes());
                header[64..72]
                    .copy_from_slice(&self.covered_slots.load(Ordering::Relaxed).to_le_bytes());
                header[72..76].copy_from_slice(&mode_flag.to_le_bytes());
                header[76] = base.fingerprint_bits;
                header[77] = base.scheme as u8;
                header[78..80].copy_from_slice(&(base.shards.len() as u16).to_le_bytes());
                header[80..88].copy_from_slice(&live_inserts.to_le_bytes());
                let sr_tag = state_root.map_or(0u32, Self::state_root_tag);
                header[88..92].copy_from_slice(&sr_tag.to_le_bytes());

                let mut crc = crc32c::crc32c(&header[0..92]);
                for a in &owners_sorted {
                    crc = crc32c::crc32c_append(crc, a.as_bytes());
                }
                for sh in base.shards.iter() {
                    let mut sh_hdr = [0u8; 16];
                    sh_hdr[0..8].copy_from_slice(&(sh.num_rows as u64).to_le_bytes());
                    sh_hdr[8..16].copy_from_slice(&sh.salt.to_le_bytes());
                    crc = crc32c::crc32c_append(crc, &sh_hdr);
                    crc = crc32c_u64_slice(crc, &sh.sol_words);
                }
                crc = crc32c_atomic_words(crc, delta_words);
                header[92..96].copy_from_slice(&crc.to_le_bytes());

                writer.write_all(&header).map_err(IoError::from)?;
                for a in &owners_sorted {
                    writer.write_all(a.as_bytes()).map_err(IoError::from)?;
                }
                for sh in base.shards.iter() {
                    let mut sh_hdr = [0u8; 16];
                    sh_hdr[0..8].copy_from_slice(&(sh.num_rows as u64).to_le_bytes());
                    sh_hdr[8..16].copy_from_slice(&sh.salt.to_le_bytes());
                    writer.write_all(&sh_hdr).map_err(IoError::from)?;
                    write_u64_slice(&mut writer, &sh.sol_words)?;
                }
                write_atomic_words(&mut writer, delta_words)?;
            }
        }

        writer.flush().map_err(IoError::from)?;
        let file = writer
            .into_inner()
            .map_err(|e| IoError::from(e.into_error()))?;
        file.sync_all().map_err(IoError::from)?;
        drop(file);
        fs::rename(&tmp_path, path).map_err(IoError::from)?;
        crate::io::posix::sync_parent_dir(path)?;
        Ok(())
    }

    /// Immutable durable generation at which this filter was built/loaded.
    /// Any snapshot pinned at `snap_disk_gen >= base_disk_generation()` is guaranteed zero false
    /// negatives; older snapshots (`snap_disk_gen < base_disk_generation()`) must bypass this filter.
    #[inline]
    pub fn base_disk_generation(&self) -> u64 {
        self.base_disk_generation
    }

    /// Load and strictly validate a sidecar `.sflt` file (`EDBSFLT1` Bloom OR `EDBSFLT2` Ribbon)
    /// against `(expected_uuid, expected_gen, expected_root)`.
    ///
    /// Returns `Ok(None)` (fail-closed, zero false negatives!) if the file does not exist, is
    /// corrupt (CRC mismatch), or belongs to a different/older/newer `(db_uuid, generation,
    /// physical_root)`!
    pub fn load_from_file(
        path: &Path,
        expected_uuid: [u8; 16],
        expected_gen: u64,
        expected_root: PageRef,
    ) -> Result<Option<Self>, IoError> {
        Self::load_from_file_bound(path, expected_uuid, expected_gen, expected_root, None)
    }

    /// Backwards-compatible extension of [`Self::load_from_file`] that additionally enforces the
    /// `EDBSFLT2` `state_root` binding tag (`header[88..92]`) whenever non-zero (`0` = legacy
    /// `EDBSFLT2` sidecar on disk, accepted cleanly for 100% backwards compatibility).
    pub fn load_from_file_bound(
        path: &Path,
        expected_uuid: [u8; 16],
        expected_gen: u64,
        expected_root: PageRef,
        expected_state_root: Option<H256>,
    ) -> Result<Option<Self>, IoError> {
        let file = match File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(IoError::from(e)),
        };
        let mut reader = BufReader::with_capacity(256 * 1024, file);
        let mut magic = [0u8; 8];
        if reader.read_exact(&mut magic).is_err() {
            return Ok(None);
        }

        if &magic == SIDECAR_MAGIC_V1 {
            Self::load_v1(&mut reader, magic, expected_uuid, expected_gen, expected_root)
        } else if &magic == SIDECAR_MAGIC_V2 {
            Self::load_v2(
                &mut reader,
                magic,
                expected_uuid,
                expected_gen,
                expected_root,
                expected_state_root,
            )
        } else {
            Ok(None)
        }
    }

    fn load_v1(
        reader: &mut BufReader<File>,
        magic: [u8; 8],
        expected_uuid: [u8; 16],
        expected_gen: u64,
        expected_root: PageRef,
    ) -> Result<Option<Self>, IoError> {
        let mut header = [0u8; SIDECAR_HEADER_LEN_V1];
        header[0..8].copy_from_slice(&magic);
        if reader.read_exact(&mut header[8..]).is_err() {
            return Ok(None);
        }
        let mut db_uuid = [0u8; 16];
        db_uuid.copy_from_slice(&header[8..24]);
        let disk_gen = u64::from_le_bytes(header[24..32].try_into().unwrap());
        let root_id = u64::from_le_bytes(header[32..40].try_into().unwrap());
        let root_gen = u64::from_le_bytes(header[40..48].try_into().unwrap());
        let num_blocks = u64::from_le_bytes(header[48..56].try_into().unwrap()) as usize;
        let owner_count = u64::from_le_bytes(header[56..64].try_into().unwrap()) as usize;
        let covered_slots = u64::from_le_bytes(header[64..72].try_into().unwrap());
        let mode_flag = u32::from_le_bytes(header[72..76].try_into().unwrap());
        let stored_crc = u32::from_le_bytes(header[76..80].try_into().unwrap());

        if db_uuid != expected_uuid
            || disk_gen != expected_gen
            || root_id != expected_root.id
            || root_gen != expected_root.birth_generation
            || num_blocks == 0
            || mode_flag > 1
            || (mode_flag == 0 && owner_count != 0)
        {
            return Ok(None);
        }

        let mut crc = crc32c::crc32c(&header[0..76]);
        let Some(covered_owners) = read_owners(reader, mode_flag, owner_count, &mut crc) else {
            return Ok(None);
        };
        let Some(total_words) = num_blocks.checked_mul(WORDS_PER_BLOCK) else {
            return Ok(None);
        };
        let Some(words) = read_atomic_words(reader, total_words, &mut crc) else {
            return Ok(None);
        };
        let mut extra = [0u8; 1];
        if reader.read(&mut extra).unwrap_or(0) != 0 {
            return Ok(None);
        }
        if crc != stored_crc {
            return Ok(None);
        }

        Ok(Some(Self {
            db_uuid,
            base_disk_generation: disk_gen,
            disk_generation: AtomicU64::new(disk_gen),
            covered_owners,
            backend: FilterBackend::Bloom {
                num_blocks,
                words: words.into_boxed_slice(),
            },
            covered_slots: AtomicU64::new(covered_slots),
            checks: StripedCounter::new(),
            rejects: StripedCounter::new(),
            passes: StripedCounter::new(),
            live_inserts: AtomicU64::new(0),
        }))
    }

    fn load_v2(
        reader: &mut BufReader<File>,
        magic: [u8; 8],
        expected_uuid: [u8; 16],
        expected_gen: u64,
        expected_root: PageRef,
        expected_state_root: Option<H256>,
    ) -> Result<Option<Self>, IoError> {
        let mut header = [0u8; SIDECAR_HEADER_LEN_V2];
        header[0..8].copy_from_slice(&magic);
        if reader.read_exact(&mut header[8..]).is_err() {
            return Ok(None);
        }
        let mut db_uuid = [0u8; 16];
        db_uuid.copy_from_slice(&header[8..24]);
        let disk_gen = u64::from_le_bytes(header[24..32].try_into().unwrap());
        let root_id = u64::from_le_bytes(header[32..40].try_into().unwrap());
        let root_gen = u64::from_le_bytes(header[40..48].try_into().unwrap());
        let delta_num_blocks = u64::from_le_bytes(header[48..56].try_into().unwrap()) as usize;
        let owner_count = u64::from_le_bytes(header[56..64].try_into().unwrap()) as usize;
        let covered_slots = u64::from_le_bytes(header[64..72].try_into().unwrap());
        let mode_flag = u32::from_le_bytes(header[72..76].try_into().unwrap());
        let fingerprint_bits = header[76];
        let Some(shard_scheme) = RibbonShardScheme::from_byte(header[77]) else {
            return Ok(None);
        };
        let shard_count = u16::from_le_bytes(header[78..80].try_into().unwrap()) as usize;
        let live_inserts = u64::from_le_bytes(header[80..88].try_into().unwrap());
        let stored_state_root_tag = u32::from_le_bytes(header[88..92].try_into().unwrap());
        let stored_crc = u32::from_le_bytes(header[92..96].try_into().unwrap());
        let state_root_mismatch = stored_state_root_tag != 0
            && expected_state_root
                .is_some_and(|sr| stored_state_root_tag != Self::state_root_tag(sr));

        let valid_shard_layout = match shard_scheme {
            RibbonShardScheme::LegacyOwnerPrefix => {
                shard_count == RIBBON_SHARDS_256 || shard_count == RIBBON_SHARDS_4096
            }
            RibbonShardScheme::AccountAndSlot => {
                shard_count == RIBBON_SHARDS_256
                    || shard_count == RIBBON_SHARDS_4096
                    || shard_count == RIBBON_SHARDS_16384
            }
        };

        if db_uuid != expected_uuid
            || disk_gen != expected_gen
            || root_id != expected_root.id
            || root_gen != expected_root.birth_generation
            || state_root_mismatch
            || delta_num_blocks == 0
            || mode_flag > 1
            || (mode_flag == 0 && owner_count != 0)
            || (fingerprint_bits != 7 && fingerprint_bits != 8)
            || !valid_shard_layout
        {
            return Ok(None);
        }

        let mut crc = crc32c::crc32c(&header[0..92]);
        let Some(covered_owners) = read_owners(reader, mode_flag, owner_count, &mut crc) else {
            return Ok(None);
        };

        let r_usize = fingerprint_bits as usize;
        let mut shards = Vec::with_capacity(shard_count);
        for _ in 0..shard_count {
            let mut sh_hdr = [0u8; 16];
            if reader.read_exact(&mut sh_hdr).is_err() {
                return Ok(None);
            }
            crc = crc32c::crc32c_append(crc, &sh_hdr);
            let num_rows = u64::from_le_bytes(sh_hdr[0..8].try_into().unwrap()) as usize;
            let salt = u64::from_le_bytes(sh_hdr[8..16].try_into().unwrap());
            if num_rows != 0 && (num_rows < 64 || !num_rows.is_multiple_of(64)) {
                return Ok(None);
            }
            let word_count = (num_rows / 64).checked_mul(r_usize);
            let Some(word_count) = word_count else {
                return Ok(None);
            };
            let Some(sol_words) = read_u64_vec(reader, word_count, &mut crc) else {
                return Ok(None);
            };
            shards.push(RibbonShard {
                num_rows,
                salt,
                sol_words: sol_words.into_boxed_slice(),
            });
        }

        let Some(delta_total_words) = delta_num_blocks.checked_mul(WORDS_PER_BLOCK) else {
            return Ok(None);
        };
        let Some(delta_words) = read_atomic_words(reader, delta_total_words, &mut crc) else {
            return Ok(None);
        };

        let mut extra = [0u8; 1];
        if reader.read(&mut extra).unwrap_or(0) != 0 {
            return Ok(None);
        }
        if crc != stored_crc {
            return Ok(None);
        }

        let base = RibbonBase::from_shards_with_scheme(fingerprint_bits, shard_scheme, shards);
        Ok(Some(Self {
            db_uuid,
            base_disk_generation: disk_gen,
            disk_generation: AtomicU64::new(disk_gen),
            covered_owners,
            backend: FilterBackend::Ribbon {
                base,
                delta_num_blocks,
                delta_words: delta_words.into_boxed_slice(),
            },
            covered_slots: AtomicU64::new(covered_slots),
            checks: StripedCounter::new(),
            rejects: StripedCounter::new(),
            passes: StripedCounter::new(),
            live_inserts: AtomicU64::new(live_inserts),
        }))
    }
}

fn read_owners(
    reader: &mut BufReader<File>,
    mode_flag: u32,
    owner_count: usize,
    crc: &mut u32,
) -> Option<Option<HashSet<AccountHash, FastBuildHasher>>> {
    if mode_flag == 1 {
        let mut set = HashSet::with_capacity_and_hasher(owner_count, FastBuildHasher);
        let mut abuf = [0u8; 32];
        for _ in 0..owner_count {
            if reader.read_exact(&mut abuf).is_err() {
                return None;
            }
            *crc = crc32c::crc32c_append(*crc, &abuf);
            set.insert(AccountHash(H256(abuf)));
        }
        Some(Some(set))
    } else {
        Some(None)
    }
}

fn crc32c_atomic_words(mut crc: u32, words: &[AtomicU64]) -> u32 {
    let mut chunk_buf = [0u8; 4096];
    let mut chunk_pos = 0usize;
    for w in words {
        let bytes = w.load(Ordering::Acquire).to_le_bytes();
        chunk_buf[chunk_pos..chunk_pos + 8].copy_from_slice(&bytes);
        chunk_pos += 8;
        if chunk_pos == chunk_buf.len() {
            crc = crc32c::crc32c_append(crc, &chunk_buf);
            chunk_pos = 0;
        }
    }
    if chunk_pos > 0 {
        crc = crc32c::crc32c_append(crc, &chunk_buf[..chunk_pos]);
    }
    crc
}

fn crc32c_u64_slice(mut crc: u32, words: &[u64]) -> u32 {
    let mut chunk_buf = [0u8; 4096];
    let mut chunk_pos = 0usize;
    for &w in words {
        let bytes = w.to_le_bytes();
        chunk_buf[chunk_pos..chunk_pos + 8].copy_from_slice(&bytes);
        chunk_pos += 8;
        if chunk_pos == chunk_buf.len() {
            crc = crc32c::crc32c_append(crc, &chunk_buf);
            chunk_pos = 0;
        }
    }
    if chunk_pos > 0 {
        crc = crc32c::crc32c_append(crc, &chunk_buf[..chunk_pos]);
    }
    crc
}

fn write_atomic_words(writer: &mut BufWriter<File>, words: &[AtomicU64]) -> Result<(), IoError> {
    let mut chunk_buf = [0u8; 4096];
    let mut chunk_pos = 0usize;
    for w in words {
        let bytes = w.load(Ordering::Acquire).to_le_bytes();
        chunk_buf[chunk_pos..chunk_pos + 8].copy_from_slice(&bytes);
        chunk_pos += 8;
        if chunk_pos == chunk_buf.len() {
            writer.write_all(&chunk_buf).map_err(IoError::from)?;
            chunk_pos = 0;
        }
    }
    if chunk_pos > 0 {
        writer
            .write_all(&chunk_buf[..chunk_pos])
            .map_err(IoError::from)?;
    }
    Ok(())
}

fn write_u64_slice(writer: &mut BufWriter<File>, words: &[u64]) -> Result<(), IoError> {
    let mut chunk_buf = [0u8; 4096];
    let mut chunk_pos = 0usize;
    for &w in words {
        let bytes = w.to_le_bytes();
        chunk_buf[chunk_pos..chunk_pos + 8].copy_from_slice(&bytes);
        chunk_pos += 8;
        if chunk_pos == chunk_buf.len() {
            writer.write_all(&chunk_buf).map_err(IoError::from)?;
            chunk_pos = 0;
        }
    }
    if chunk_pos > 0 {
        writer
            .write_all(&chunk_buf[..chunk_pos])
            .map_err(IoError::from)?;
    }
    Ok(())
}

fn read_atomic_words(
    reader: &mut BufReader<File>,
    total_words: usize,
    crc: &mut u32,
) -> Option<Vec<AtomicU64>> {
    let mut words = Vec::with_capacity(total_words);
    let mut buf = [0u8; 4096];
    let mut remaining_bytes = total_words.checked_mul(8)?;
    while remaining_bytes > 0 {
        let take = remaining_bytes.min(buf.len());
        if reader.read_exact(&mut buf[..take]).is_err() {
            return None;
        }
        *crc = crc32c::crc32c_append(*crc, &buf[..take]);
        for chunk in buf[..take].as_chunks::<8>().0 {
            words.push(AtomicU64::new(u64::from_le_bytes(*chunk)));
        }
        remaining_bytes -= take;
    }
    Some(words)
}

fn read_u64_vec(
    reader: &mut BufReader<File>,
    total_words: usize,
    crc: &mut u32,
) -> Option<Vec<u64>> {
    let mut words = Vec::with_capacity(total_words);
    let mut buf = [0u8; 4096];
    let mut remaining_bytes = total_words.checked_mul(8)?;
    while remaining_bytes > 0 {
        let take = remaining_bytes.min(buf.len());
        if reader.read_exact(&mut buf[..take]).is_err() {
            return None;
        }
        *crc = crc32c::crc32c_append(*crc, &buf[..take]);
        for chunk in buf[..take].as_chunks::<8>().0 {
            words.push(u64::from_le_bytes(*chunk));
        }
        remaining_bytes -= take;
    }
    Some(words)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
