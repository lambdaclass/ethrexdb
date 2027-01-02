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
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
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
/// Bit flag in `mode_flag` (`header[72..76]`) marking sidecars that carry a per-filter 128-bit
/// OS-CSPRNG hash seed immediately after the fixed header (covered by CRC32C). Legacy unkeyed
/// sidecars (`mode_flag & MODE_FLAG_KEYED_SEED == 0`) fail closed (`Ok(None)`) on load.
const MODE_FLAG_KEYED_SEED: u32 = 1 << 1;
/// Hard cumulative sidecar load ceiling (4 GiB) preventing sparse/corrupt files from exhausting
/// memory under Linux overcommit before CRC validation rejects them.
const MAX_SIDECAR_LOAD_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const WORDS_PER_BLOCK: usize = 8; // 8 * 8 B = 64 B = 1 L1 cache line (512 bits)
const BYTES_PER_BLOCK: usize = WORDS_PER_BLOCK * 8;

/// Fallibly acquire a full-entropy non-zero 128-bit (`[u64; 2]`) OS-CSPRNG seed without ever
/// panicking (reads `/dev/urandom` on Unix; returns `Err` instead of unwinding if OS entropy is
/// unavailable so callers holding locks never poison them).
pub(crate) fn try_os_random_seed_pair() -> Result<[u64; 2], std::io::Error> {
    #[cfg(unix)]
    {
        let mut f = File::open("/dev/urandom")?;
        let mut buf = [0u8; 16];
        f.read_exact(&mut buf)?;
        let k0 = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let k1 = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        Ok(if k0 == 0 && k1 == 0 {
            [0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9]
        } else {
            [k0, k1]
        })
    }
    #[cfg(not(unix))]
    {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};

        let mut h0 = RandomState::new().build_hasher();
        h0.write_u64(0x9e37_79b9_7f4a_7c15);
        let k0 = h0.finish();
        let mut h1 = RandomState::new().build_hasher();
        h1.write_u64(0xbf58_476d_1ce4_e5b9);
        let k1 = h1.finish();
        Ok(if k0 == 0 && k1 == 0 {
            [0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9]
        } else {
            [k0, k1]
        })
    }
}

/// Non-panicking OS-CSPRNG seed helper for process-wide [`FastBuildHasher`] initialization.
/// Uses `/dev/urandom` via [`try_os_random_seed_pair`] and falls back to non-panicking
/// process-local entropy only if `/dev/urandom` is unavailable.
pub(crate) fn os_random_seed_pair() -> [u64; 2] {
    if let Ok(pair) = try_os_random_seed_pair() {
        return pair;
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0x243f_6a88_85a3_08d3u64, |d| d.as_nanos() as u64);
    let pid = u64::from(std::process::id());
    let stack_ent = (&nanos as *const u64) as usize as u64;
    let k0 = splitmix64(nanos ^ pid.rotate_left(17) ^ stack_ent);
    let k1 = splitmix64(stack_ent.rotate_left(29) ^ nanos.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    if k0 == 0 && k1 == 0 {
        [0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9]
    } else {
        [k0, k1]
    }
}

/// Recoverable failure returned when Ribbon GF(2) linear solving exhausts its explicit row-op
/// budget or all overhead/salt attempts (never panics or hangs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RibbonSolveError {
    BudgetExhausted { row_ops: u64, budget: u64 },
    Unsolvable { keys: usize },
}

impl std::fmt::Display for RibbonSolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BudgetExhausted { row_ops, budget } => {
                write!(
                    f,
                    "ribbon GF(2) solver row-op budget exhausted ({row_ops} > {budget})"
                )
            }
            Self::Unsolvable { keys } => {
                write!(
                    f,
                    "ribbon GF(2) solver failed across all overhead tiers for {keys} keys"
                )
            }
        }
    }
}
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

/// The slots of the largest contract, for [`choose_ribbon_shard_count`] when all storage is covered.
/// `largest_candidate` leaves out a contract of more than `max_selected` slots. If there is one, all
/// others together have fewer slots than `total_slots - max_selected`.
pub(crate) fn largest_contract_slots(
    total_slots: u64,
    max_selected: u64,
    largest_candidate: u64,
) -> u64 {
    if largest_candidate < total_slots.saturating_sub(max_selected) {
        total_slots
    } else {
        largest_candidate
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
    /// pairs using on-the-fly GF(2) Gaussian elimination + sliding-window back-substitution,
    /// bounded by both the 80-attempt cap (5 overhead tiers × 16 salts) and an explicit row-op
    /// budget so solver construction can never hang or panic.
    pub(crate) fn build_from_hashes_with_scratch(
        hashes: &[(u64, u64)],
        r: u8,
        seed: [u64; 2],
        scratch: &mut RibbonSolverScratch,
    ) -> Result<Self, RibbonSolveError> {
        let default_budget = (hashes.len() as u64).saturating_mul(512).max(131_072);
        Self::build_from_hashes_with_scratch_budget(hashes, r, seed, default_budget, scratch)
    }

    pub(crate) fn build_from_hashes_with_scratch_budget(
        hashes: &[(u64, u64)],
        r: u8,
        seed: [u64; 2],
        max_row_ops: u64,
        scratch: &mut RibbonSolverScratch,
    ) -> Result<Self, RibbonSolveError> {
        debug_assert!(r == 7 || r == 8);
        if hashes.is_empty() {
            return Ok(Self::empty());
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

        let mut row_ops: u64 = 0;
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
                        ribbon_row_params(h1, h2, seed, salt, num_starts, fp_mask);
                    while coeff != 0 {
                        row_ops = row_ops.saturating_add(1);
                        if row_ops > max_row_ops {
                            return Err(RibbonSolveError::BudgetExhausted {
                                row_ops,
                                budget: max_row_ops,
                            });
                        }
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
                            // Fill free variables with keyed pseudo-random bits so boundary
                            // rows remain uniformly 50/50 random (exact theoretical 2^-r FPR!).
                            let free_bits = splitmix64(
                                (row as u64) ^ seed[0] ^ salt.wrapping_mul(0x517c_c1b7_2722_0a95),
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

                    return Ok(Self {
                        num_rows,
                        salt,
                        sol_words: sol_words.into_boxed_slice(),
                    });
                }
            }
        }

        Err(RibbonSolveError::Unsolvable { keys: n })
    }

    /// ~4–6 ns bit-transposed L3 query (`r` `POPCNT` instructions, zero loops over bits!).
    #[inline]
    fn may_contain(&self, h1: u64, h2: u64, seed: [u64; 2], r: u8) -> bool {
        if self.num_rows == 0 {
            return false;
        }
        let r_usize = r as usize;
        let fp_mask: u8 = ((1u16 << r) - 1) as u8;
        let num_starts = self.num_rows - 63;
        let (start_row, coeff, expected_fp) =
            ribbon_row_params(h1, h2, seed, self.salt, num_starts, fp_mask);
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

#[inline(always)]
fn wymix(a: u64, b: u64) -> u64 {
    let r = u128::from(a).wrapping_mul(u128::from(b));
    (r as u64) ^ ((r >> 64) as u64)
}

#[inline]
fn ribbon_row_params(
    h1: u64,
    h2: u64,
    seed: [u64; 2],
    salt: u64,
    num_starts: usize,
    fp_mask: u8,
) -> (usize, u64, u8) {
    let s1 = salt.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let s2 = salt.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let m1 = wymix(h1 ^ seed[0] ^ s1, 0x9e37_79b9_7f4a_7c15 ^ seed[1] ^ s2);
    let m2 = wymix(h2 ^ seed[1] ^ s2, 0xbf58_476d_1ce4_e5b9 ^ seed[0] ^ s1);
    let m3 = wymix(m1 ^ seed[0], m2 ^ 0x94d0_49bb_1331_11eb);
    let start = ((u128::from(m1) * (num_starts as u128)) >> 64) as usize;
    let coeff = m2 | 1u64;
    let rhs = (m3 as u8) & fp_mask;
    (start, coeff, rhs)
}

/// Keyed wyhash/foldhash-style 128-bit folded-multiply mixer over the complete 64-byte canonical
/// `(AccountHash, SlotHash)` pair and per-filter 128-bit OS-CSPRNG `seed`.
///
/// Every input word enters a keyed 128-bit non-linear `wymix` step and both output lanes (`h1`,
/// `h2`) depend non-linearly on all 8 canonical words and both seed halves, eliminating
/// seed-independent linear cancellations and fixed-account clustering.
#[inline]
pub(crate) fn hash_storage_pair(acct: AccountHash, slot: SlotHash, seed: [u64; 2]) -> (u64, u64) {
    let ab = acct.as_bytes();
    let sb = slot.as_bytes();
    let a0 = u64::from_le_bytes(ab[0..8].try_into().unwrap());
    let a1 = u64::from_le_bytes(ab[8..16].try_into().unwrap());
    let a2 = u64::from_le_bytes(ab[16..24].try_into().unwrap());
    let a3 = u64::from_le_bytes(ab[24..32].try_into().unwrap());
    let s0 = u64::from_le_bytes(sb[0..8].try_into().unwrap());
    let s1 = u64::from_le_bytes(sb[8..16].try_into().unwrap());
    let s2 = u64::from_le_bytes(sb[16..24].try_into().unwrap());
    let s3 = u64::from_le_bytes(sb[24..32].try_into().unwrap());

    let k0 = seed[0];
    let k1 = seed[1];
    let acc0 = wymix(a0 ^ k0, s0 ^ k1);
    let acc1 = wymix(a1 ^ k1, s1 ^ k0);
    let acc0 = wymix(acc0 ^ a2 ^ k0.wrapping_add(0x9e37_79b9_7f4a_7c15), s2 ^ k1);
    let acc1 = wymix(acc1 ^ a3 ^ k1.wrapping_add(0xbf58_476d_1ce4_e5b9), s3 ^ k0);
    let h1 = wymix(acc0 ^ k0, acc1 ^ 0x94d0_49bb_1331_11eb);
    let h2 = wymix(acc1 ^ k1, acc0 ^ 0xd6e8_feb8_6659_fd93);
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
    hash_seed: [u64; 2],
    total_rows: usize,
    shards: Box<[RibbonShard]>,
}

impl RibbonBase {
    pub(crate) fn from_shards_with_scheme(
        fingerprint_bits: u8,
        scheme: RibbonShardScheme,
        hash_seed: [u64; 2],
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
            hash_seed,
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
        let (h1, h2) = hash_storage_pair(acct, slot, self.hash_seed);
        shard.may_contain(h1, h2, self.hash_seed, self.fingerprint_bits)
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
    /// Per-filter 128-bit OS-CSPRNG hash seed mixed into every Bloom/Ribbon lookup and persisted
    /// inside `.sflt` sidecars so external adversaries cannot precompute filter collisions.
    hash_seed: [u64; 2],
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
    ) -> Result<Self, std::io::Error> {
        let hash_seed = try_os_random_seed_pair()?;
        let num_blocks = (budget_bytes / BYTES_PER_BLOCK).max(64);
        let words: Vec<AtomicU64> = (0..num_blocks * WORDS_PER_BLOCK)
            .map(|_| AtomicU64::new(0))
            .collect();
        Ok(Self {
            db_uuid,
            hash_seed,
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
        })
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
        let hash_seed = base.hash_seed;
        fence(Ordering::Release);
        Self {
            db_uuid,
            hash_seed,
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

    /// Recommended live-delta size for a Ribbon filter (`4 KiB` .. `2 MiB`): about 1/45th of the
    /// covered slots at 10 bits per slot. The delta takes every new slot until the next build, so
    /// its size decides how long the filter stays useful (see [`Self::wear`]).
    #[inline]
    pub fn recommended_ribbon_delta_bytes(covered_slots: u64) -> usize {
        let est = (covered_slots / 36) as usize;
        let clamped = est.clamp(4 * 1024, 2 * 1024 * 1024);
        clamped.div_ceil(BYTES_PER_BLOCK) * BYTES_PER_BLOCK
    }

    /// Estimated bytes of a Ribbon base for `slots` and its live delta. The base can be larger,
    /// because each of its shards is rounded up: a few percent for large filters, more for small ones.
    pub(crate) fn estimated_ribbon_bytes(slots: u64, fingerprint_bits: u8) -> usize {
        let base = (slots as f64 * Self::estimated_ribbon_bpk(fingerprint_bits) / 8.0).ceil();
        (base as usize).saturating_add(Self::recommended_ribbon_delta_bytes(slots))
    }

    /// The most slots whose [`Self::estimated_ribbon_bytes`] fit in `budget_bytes`.
    pub(crate) fn max_ribbon_slots(budget_bytes: usize, fingerprint_bits: u8) -> u64 {
        // The estimate grows with the slots, and every slot takes more than a bit.
        let (mut fits, mut too_many) = (0, (budget_bytes as u64).saturating_mul(8));
        while too_many - fits > 1 {
            let slots = fits + (too_many - fits) / 2;
            if Self::estimated_ribbon_bytes(slots, fingerprint_bits) <= budget_bytes {
                fits = slots;
            } else {
                too_many = slots;
            }
        }
        fits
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
    fn bloom_block_and_bits(
        acct: AccountHash,
        slot: SlotHash,
        num_blocks: usize,
        hash_seed: [u64; 2],
    ) -> (usize, u64) {
        let (h1, h2) = hash_storage_pair(acct, slot, hash_seed);
        let block = ((u128::from(h1) * (num_blocks as u128)) >> 64) as usize;
        (block, h2)
    }

    #[inline]
    fn bloom_set(
        words: &[AtomicU64],
        num_blocks: usize,
        acct: AccountHash,
        slot: SlotHash,
        hash_seed: [u64; 2],
    ) {
        let (block, bits) = Self::bloom_block_and_bits(acct, slot, num_blocks, hash_seed);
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
    fn bloom_test(
        words: &[AtomicU64],
        num_blocks: usize,
        acct: AccountHash,
        slot: SlotHash,
        hash_seed: [u64; 2],
    ) -> bool {
        let (block, bits) = Self::bloom_block_and_bits(acct, slot, num_blocks, hash_seed);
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
                Self::bloom_set(words, *num_blocks, acct, slot, self.hash_seed);
            }
            FilterBackend::Ribbon {
                base,
                delta_num_blocks,
                delta_words,
            } => {
                if base.may_contain(acct, slot) {
                    return false;
                }
                Self::bloom_set(delta_words, *delta_num_blocks, acct, slot, self.hash_seed);
                self.live_inserts.fetch_add(1, Ordering::Release);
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
                    Self::bloom_set(words, *num_blocks, acct, slot, self.hash_seed);
                }
                FilterBackend::Ribbon {
                    base,
                    delta_num_blocks,
                    delta_words,
                } => {
                    // The base never changes and is always asked first, so a slot it already lets
                    // through needs no bit here. Most writes change a slot that existed at the
                    // build, and each bit they don't take keeps the filter useful for longer.
                    if base.may_contain(acct, slot) {
                        continue;
                    }
                    Self::bloom_set(delta_words, *delta_num_blocks, acct, slot, self.hash_seed);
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
                Self::bloom_test(words, *num_blocks, acct, slot, self.hash_seed)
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
                Self::bloom_test(delta_words, *delta_num_blocks, acct, slot, self.hash_seed)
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

    /// How worn the filter is: an estimate (`0.0..=1.0`) of the share of absent slots that the bits
    /// set by writes let through, if every absent slot of the covered contracts is equally likely to
    /// be read. Leaves out what the Ribbon base lets through by chance and contracts that the filter
    /// does not cover. It only grows, because bits are never cleared; a new build is the only way
    /// back. Reads all of the words, so ask now and then, not per block.
    pub fn wear(&self) -> f64 {
        let words = match &self.backend {
            FilterBackend::Bloom { words, .. } => words,
            FilterBackend::Ribbon { delta_words, .. } => delta_words,
        };
        // A probe takes one block and one bit in each of its words.
        let blocks = words.as_chunks::<WORDS_PER_BLOCK>().0.iter();
        let count = blocks.len().max(1) as f64;
        let passes: f64 = blocks
            .map(|block| {
                block
                    .iter()
                    .map(|w| f64::from(w.load(Ordering::Relaxed).count_ones()) / 64.0)
                    .product::<f64>()
            })
            .sum();
        passes / count
    }

    /// Return the per-shard Ribbon row counts (`Some(vec)` for Ribbon filters, `None` for Bloom).
    pub fn ribbon_shard_row_counts(&self) -> Option<Vec<usize>> {
        match &self.backend {
            FilterBackend::Bloom { .. } => None,
            FilterBackend::Ribbon { base, .. } => Some(base.shard_row_counts()),
        }
    }

    /// `None` if the filter covers all storage.
    pub fn covered_contracts(&self) -> Option<Vec<AccountHash>> {
        let owners = self.covered_owners.as_ref()?;
        Some(owners.iter().copied().collect())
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

    /// Crash-safe atomic persistence to a sidecar file (unique temporary file + `sync_all` + `rename` +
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
        // Multiple handles may persist different sidecars in the same directory.
        // Never truncate another writer's staging file.
        let tmp_path = path.with_file_name(format!(".{}.sflt.tmp", uuid::Uuid::new_v4()));
        let file = File::create_new(&tmp_path)?;
        let result = (|| {
            self.write_sidecar(file, durable_gen, physical_root, state_root)?;
            fs::rename(&tmp_path, path)?;
            Ok::<_, IoError>(())
        })();
        if let Err(err) = result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
        crate::io::posix::sync_parent_dir(path)
    }

    fn write_sidecar(
        &self,
        file: File,
        durable_gen: u64,
        physical_root: PageRef,
        state_root: Option<H256>,
    ) -> Result<(), IoError> {
        let mut writer = BufWriter::with_capacity(256 * 1024, file);

        let mut owners_sorted: Vec<AccountHash> = self
            .covered_owners
            .as_ref()
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        owners_sorted.sort_unstable();
        let mode_flag: u32 =
            (if self.covered_owners.is_none() { 0 } else { 1 }) | MODE_FLAG_KEYED_SEED;
        let mut seed_bytes = [0u8; 16];
        seed_bytes[0..8].copy_from_slice(&self.hash_seed[0].to_le_bytes());
        seed_bytes[8..16].copy_from_slice(&self.hash_seed[1].to_le_bytes());

        let mut header = [0u8; SIDECAR_HEADER_LEN_V2];
        let (header_len, blocks, words) = match &self.backend {
            FilterBackend::Bloom { num_blocks, words } => {
                header[..8].copy_from_slice(SIDECAR_MAGIC_V1);
                (SIDECAR_HEADER_LEN_V1, num_blocks, words)
            }
            FilterBackend::Ribbon { base, delta_num_blocks, delta_words } => {
                header[..8].copy_from_slice(SIDECAR_MAGIC_V2);
                header[76] = base.fingerprint_bits;
                header[77] = base.scheme as u8;
                header[78..80].copy_from_slice(&(base.shards.len() as u16).to_le_bytes());
                header[80..88].copy_from_slice(&self.live_inserts.load(Ordering::Acquire).to_le_bytes());
                header[88..92].copy_from_slice(&state_root.map_or(0, Self::state_root_tag).to_le_bytes());
                (SIDECAR_HEADER_LEN_V2, delta_num_blocks, delta_words)
            }
        };
        header[8..24].copy_from_slice(&self.db_uuid);
        header[24..32].copy_from_slice(&durable_gen.to_le_bytes());
        header[32..40].copy_from_slice(&physical_root.id.to_le_bytes());
        header[40..48].copy_from_slice(&physical_root.birth_generation.to_le_bytes());
        header[48..56].copy_from_slice(&(*blocks as u64).to_le_bytes());
        header[56..64].copy_from_slice(&(owners_sorted.len() as u64).to_le_bytes());
        header[64..72].copy_from_slice(&self.covered_slots.load(Ordering::Relaxed).to_le_bytes());
        header[72..76].copy_from_slice(&mode_flag.to_le_bytes());
        let mut sr_ext = [0u8; 33];
        if let Some(sr) = state_root {
            sr_ext[0] = 1;
            sr_ext[1..].copy_from_slice(sr.as_bytes());
        }

        // Checkpoint writes only set bits. A later generation can add false
        // positives for the captured generation, never remove one of its bits.
        // Hash exactly the bytes written, including a single load of each live
        // word. A separate checksum pass could race a checkpoint.
        let crc_offset = header_len - 4;
        writer.write_all(&header[..header_len])?;
        let mut crc = crc32c::crc32c(&header[..crc_offset]);
        let mut emit = |bytes: &[u8]| -> Result<(), IoError> {
            writer.write_all(bytes)?;
            crc = crc32c::crc32c_append(crc, bytes);
            Ok(())
        };
        emit(&seed_bytes)?;
        emit(&sr_ext)?;
        for a in &owners_sorted {
            emit(a.as_bytes())?;
        }
        if let FilterBackend::Ribbon { base, .. } = &self.backend {
            for sh in base.shards.iter() {
                emit(&(sh.num_rows as u64).to_le_bytes())?;
                emit(&sh.salt.to_le_bytes())?;
                emit_words(&mut emit, &sh.sol_words, |w| *w)?;
            }
        }
        emit_words(&mut emit, words, |w| w.load(Ordering::Acquire))?;

        writer.seek(SeekFrom::Start(crc_offset as u64))?;
        writer.write_all(&crc.to_le_bytes())?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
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
        let file_len = file.metadata().map_err(IoError::from)?.len();
        if file_len > MAX_SIDECAR_LOAD_BYTES {
            return Ok(None);
        }
        let mut reader = BufReader::with_capacity(256 * 1024, file);
        let mut magic = [0u8; 8];
        if reader.read_exact(&mut magic).is_err() {
            return Ok(None);
        }

        if &magic == SIDECAR_MAGIC_V1 {
            Self::load_v1(
                &mut reader,
                file_len,
                magic,
                expected_uuid,
                expected_gen,
                expected_root,
                expected_state_root,
            )
        } else if &magic == SIDECAR_MAGIC_V2 {
            Self::load_v2(
                &mut reader,
                file_len,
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
        file_len: u64,
        magic: [u8; 8],
        expected_uuid: [u8; 16],
        expected_gen: u64,
        expected_root: PageRef,
        expected_state_root: Option<H256>,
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
        let num_blocks_u64 = u64::from_le_bytes(header[48..56].try_into().unwrap());
        let owner_count_u64 = u64::from_le_bytes(header[56..64].try_into().unwrap());
        let covered_slots = u64::from_le_bytes(header[64..72].try_into().unwrap());
        let mode_flag = u32::from_le_bytes(header[72..76].try_into().unwrap());
        let stored_crc = u32::from_le_bytes(header[76..80].try_into().unwrap());

        let selective_mode = mode_flag & 1;
        let Ok(num_blocks) = usize::try_from(num_blocks_u64) else {
            return Ok(None);
        };
        let Ok(owner_count) = usize::try_from(owner_count_u64) else {
            return Ok(None);
        };
        if db_uuid != expected_uuid
            || disk_gen != expected_gen
            || root_id != expected_root.id
            || root_gen != expected_root.birth_generation
            || num_blocks == 0
            || (mode_flag & MODE_FLAG_KEYED_SEED) == 0
            || (mode_flag & !(1 | MODE_FLAG_KEYED_SEED)) != 0
            || (selective_mode == 0 && owner_count != 0)
        {
            return Ok(None);
        }

        let mut seed_bytes = [0u8; 16];
        if reader.read_exact(&mut seed_bytes).is_err() {
            return Ok(None);
        }
        let hash_seed = [
            u64::from_le_bytes(seed_bytes[0..8].try_into().unwrap()),
            u64::from_le_bytes(seed_bytes[8..16].try_into().unwrap()),
        ];
        if hash_seed == [0, 0] {
            return Ok(None);
        }
        let mut sr_ext = [0u8; 33];
        if reader.read_exact(&mut sr_ext).is_err() {
            return Ok(None);
        }
        if sr_ext[0] > 1 {
            return Ok(None);
        }
        if let Some(exp_sr) = expected_state_root
            && (sr_ext[0] != 1 || &sr_ext[1..33] != exp_sr.as_bytes())
        {
            return Ok(None);
        }

        let Some(mut remaining_bytes) =
            file_len.checked_sub((SIDECAR_HEADER_LEN_V1 + 16 + 33) as u64)
        else {
            return Ok(None);
        };
        let Some(owner_bytes) = owner_count_u64.checked_mul(32) else {
            return Ok(None);
        };
        let Some(total_words) = num_blocks.checked_mul(WORDS_PER_BLOCK) else {
            return Ok(None);
        };
        let Some(word_bytes) = (total_words as u64).checked_mul(8) else {
            return Ok(None);
        };
        if owner_bytes.checked_add(word_bytes) != Some(remaining_bytes) {
            return Ok(None);
        }

        let mut crc = crc32c::crc32c(&header[0..76]);
        crc = crc32c::crc32c_append(crc, &seed_bytes);
        crc = crc32c::crc32c_append(crc, &sr_ext);
        let Some(covered_owners) =
            read_owners(reader, selective_mode, owner_count, &mut remaining_bytes, &mut crc)
        else {
            return Ok(None);
        };
        let Some(words) = read_atomic_words(reader, total_words, &mut remaining_bytes, &mut crc)
        else {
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
            hash_seed,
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
        file_len: u64,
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
        let delta_num_blocks_u64 = u64::from_le_bytes(header[48..56].try_into().unwrap());
        let owner_count_u64 = u64::from_le_bytes(header[56..64].try_into().unwrap());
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

        let selective_mode = mode_flag & 1;
        let Ok(delta_num_blocks) = usize::try_from(delta_num_blocks_u64) else {
            return Ok(None);
        };
        let Ok(owner_count) = usize::try_from(owner_count_u64) else {
            return Ok(None);
        };
        if db_uuid != expected_uuid
            || disk_gen != expected_gen
            || root_id != expected_root.id
            || root_gen != expected_root.birth_generation
            || state_root_mismatch
            || delta_num_blocks == 0
            || (mode_flag & MODE_FLAG_KEYED_SEED) == 0
            || (mode_flag & !(1 | MODE_FLAG_KEYED_SEED)) != 0
            || (selective_mode == 0 && owner_count != 0)
            || (fingerprint_bits != 7 && fingerprint_bits != 8)
            || !valid_shard_layout
        {
            return Ok(None);
        }

        let mut seed_bytes = [0u8; 16];
        if reader.read_exact(&mut seed_bytes).is_err() {
            return Ok(None);
        }
        let hash_seed = [
            u64::from_le_bytes(seed_bytes[0..8].try_into().unwrap()),
            u64::from_le_bytes(seed_bytes[8..16].try_into().unwrap()),
        ];
        if hash_seed == [0, 0] {
            return Ok(None);
        }
        let mut sr_ext = [0u8; 33];
        if reader.read_exact(&mut sr_ext).is_err() {
            return Ok(None);
        }
        if sr_ext[0] > 1 {
            return Ok(None);
        }
        if let Some(exp_sr) = expected_state_root
            && (sr_ext[0] != 1 || &sr_ext[1..33] != exp_sr.as_bytes())
        {
            return Ok(None);
        }

        let Some(mut remaining_bytes) =
            file_len.checked_sub((SIDECAR_HEADER_LEN_V2 + 16 + 33) as u64)
        else {
            return Ok(None);
        };
        let Some(delta_total_words) = delta_num_blocks.checked_mul(WORDS_PER_BLOCK) else {
            return Ok(None);
        };
        let Some(delta_bytes) = (delta_total_words as u64).checked_mul(8) else {
            return Ok(None);
        };
        let Some(min_shard_hdr_bytes) = (shard_count as u64).checked_mul(16) else {
            return Ok(None);
        };
        let Some(owner_bytes) = owner_count_u64.checked_mul(32) else {
            return Ok(None);
        };
        let Some(min_needed) = owner_bytes
            .checked_add(min_shard_hdr_bytes)
            .and_then(|v| v.checked_add(delta_bytes))
        else {
            return Ok(None);
        };
        if min_needed > remaining_bytes {
            return Ok(None);
        }

        let mut crc = crc32c::crc32c(&header[0..92]);
        crc = crc32c::crc32c_append(crc, &seed_bytes);
        crc = crc32c::crc32c_append(crc, &sr_ext);
        let Some(covered_owners) =
            read_owners(reader, selective_mode, owner_count, &mut remaining_bytes, &mut crc)
        else {
            return Ok(None);
        };

        let r_usize = fingerprint_bits as usize;
        let mut shards = Vec::with_capacity(shard_count);
        for _ in 0..shard_count {
            if remaining_bytes < 16 {
                return Ok(None);
            }
            let mut sh_hdr = [0u8; 16];
            if reader.read_exact(&mut sh_hdr).is_err() {
                return Ok(None);
            }
            remaining_bytes -= 16;
            crc = crc32c::crc32c_append(crc, &sh_hdr);
            let Ok(num_rows) = usize::try_from(u64::from_le_bytes(sh_hdr[0..8].try_into().unwrap()))
            else {
                return Ok(None);
            };
            let salt = u64::from_le_bytes(sh_hdr[8..16].try_into().unwrap());
            if num_rows != 0 && (num_rows < 64 || !num_rows.is_multiple_of(64)) {
                return Ok(None);
            }
            let Some(word_count) = (num_rows / 64).checked_mul(r_usize) else {
                return Ok(None);
            };
            let Some(sol_words) =
                read_u64_vec(reader, word_count, &mut remaining_bytes, &mut crc)
            else {
                return Ok(None);
            };
            shards.push(RibbonShard {
                num_rows,
                salt,
                sol_words: sol_words.into_boxed_slice(),
            });
        }

        if delta_bytes != remaining_bytes {
            return Ok(None);
        }
        let Some(delta_words) =
            read_atomic_words(reader, delta_total_words, &mut remaining_bytes, &mut crc)
        else {
            return Ok(None);
        };

        let mut extra = [0u8; 1];
        if reader.read(&mut extra).unwrap_or(0) != 0 {
            return Ok(None);
        }
        if crc != stored_crc {
            return Ok(None);
        }

        let base =
            RibbonBase::from_shards_with_scheme(fingerprint_bits, shard_scheme, hash_seed, shards);
        Ok(Some(Self {
            db_uuid,
            hash_seed,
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
    remaining_bytes: &mut u64,
    crc: &mut u32,
) -> Option<Option<HashSet<AccountHash, FastBuildHasher>>> {
    if mode_flag == 1 {
        let needed = (owner_count as u64).checked_mul(32)?;
        if needed > *remaining_bytes {
            return None;
        }
        let mut set = HashSet::with_hasher(FastBuildHasher);
        set.try_reserve(owner_count).ok()?;
        let mut abuf = [0u8; 32];
        for _ in 0..owner_count {
            if reader.read_exact(&mut abuf).is_err() {
                return None;
            }
            *crc = crc32c::crc32c_append(*crc, &abuf);
            set.insert(AccountHash(H256(abuf)));
        }
        *remaining_bytes -= needed;
        Some(Some(set))
    } else {
        Some(None)
    }
}

fn emit_words<T>(
    emit: &mut impl FnMut(&[u8]) -> Result<(), IoError>,
    words: &[T],
    load: impl Fn(&T) -> u64,
) -> Result<(), IoError> {
    let mut buf = [0u8; 4096];
    for chunk in words.chunks(buf.len() / 8) {
        for (word, bytes) in chunk.iter().zip(buf.as_chunks_mut::<8>().0) {
            bytes.copy_from_slice(&load(word).to_le_bytes());
        }
        emit(&buf[..chunk.len() * 8])?;
    }
    Ok(())
}

fn read_atomic_words(
    reader: &mut BufReader<File>,
    total_words: usize,
    remaining_bytes: &mut u64,
    crc: &mut u32,
) -> Option<Vec<AtomicU64>> {
    let needed_u64 = (total_words as u64).checked_mul(8)?;
    if needed_u64 > *remaining_bytes {
        return None;
    }
    let mut words = Vec::new();
    words.try_reserve_exact(total_words).ok()?;
    let mut buf = [0u8; 4096];
    let mut left = total_words.checked_mul(8)?;
    while left > 0 {
        let take = left.min(buf.len());
        if reader.read_exact(&mut buf[..take]).is_err() {
            return None;
        }
        *crc = crc32c::crc32c_append(*crc, &buf[..take]);
        for chunk in buf[..take].as_chunks::<8>().0 {
            words.push(AtomicU64::new(u64::from_le_bytes(*chunk)));
        }
        left -= take;
    }
    *remaining_bytes -= needed_u64;
    Some(words)
}

fn read_u64_vec(
    reader: &mut BufReader<File>,
    total_words: usize,
    remaining_bytes: &mut u64,
    crc: &mut u32,
) -> Option<Vec<u64>> {
    let needed_u64 = (total_words as u64).checked_mul(8)?;
    if needed_u64 > *remaining_bytes {
        return None;
    }
    let mut words = Vec::new();
    words.try_reserve_exact(total_words).ok()?;
    let mut buf = [0u8; 4096];
    let mut left = total_words.checked_mul(8)?;
    while left > 0 {
        let take = left.min(buf.len());
        if reader.read_exact(&mut buf[..take]).is_err() {
            return None;
        }
        *crc = crc32c::crc32c_append(*crc, &buf[..take]);
        for chunk in buf[..take].as_chunks::<8>().0 {
            words.push(u64::from_le_bytes(*chunk));
        }
        left -= take;
    }
    *remaining_bytes -= needed_u64;
    Some(words)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::{BuildHasher, Hasher};

    #[test]
    fn fast_build_hasher_uses_os_seeded_consistent_within_process() {
        let [s0, s1] = crate::cache::fast_hasher_seeds();
        assert_ne!(s0, 0);
        assert_ne!(s1, 0);
        let mut h1 = FastBuildHasher.build_hasher();
        let mut h2 = FastBuildHasher.build_hasher();
        h1.write_u64(0x1234_5678_9abc_def0);
        h2.write_u64(0x1234_5678_9abc_def0);
        assert_eq!(h1.finish(), h2.finish());

        // High-bit multiword cancellation attack MUST NOT collide under 128-bit folded_mul!
        let mut ha = FastBuildHasher.build_hasher();
        ha.write_u64(0x1111_2222_3333_4444);
        ha.write_u64(0x5555_6666_7777_8888);
        let mut hb = FastBuildHasher.build_hasher();
        hb.write_u64(0x1111_2222_3333_4444 ^ (1u64 << 63));
        hb.write_u64(0x5555_6666_7777_8888 ^ (1u64 << 63));
        assert_ne!(ha.finish(), hb.finish());
    }

    #[test]
    fn hash_storage_pair_mixes_full_canonical_key_and_seed() {
        let s1 = os_random_seed_pair();
        let s2 = os_random_seed_pair();
        assert_ne!(s1, [0, 0]);
        assert_ne!(s2, [0, 0]);
        assert_ne!(s1, s2);

        let base_acct = AccountHash(H256([0x11; 32]));
        let base_slot = SlotHash(H256([0x22; 32]));
        let base_h = hash_storage_pair(base_acct, base_slot, s1);

        // Changing seed changes BOTH lanes.
        let diff_seed_h = hash_storage_pair(base_acct, base_slot, s2);
        assert_ne!(base_h.0, diff_seed_h.0);
        assert_ne!(base_h.1, diff_seed_h.1);

        // Changing ANY of the 8 words (including s1 and s3 with fixed account!) changes BOTH h1 and h2!
        for word_idx in 0..4 {
            let mut a_mod = [0x11u8; 32];
            a_mod[word_idx * 8] ^= 0x01;
            let ha = hash_storage_pair(AccountHash(H256(a_mod)), base_slot, s1);
            assert_ne!(base_h.0, ha.0, "acct word {word_idx} must affect h1");
            assert_ne!(base_h.1, ha.1, "acct word {word_idx} must affect h2");

            let mut s_mod = [0x22u8; 32];
            s_mod[word_idx * 8] ^= 0x01;
            let hs = hash_storage_pair(base_acct, SlotHash(H256(s_mod)), s1);
            assert_ne!(base_h.0, hs.0, "slot word {word_idx} must affect h1");
            assert_ne!(base_h.1, hs.1, "slot word {word_idx} must affect h2");
        }
    }

    #[test]
    fn a_contract_too_large_to_be_a_candidate_still_counts_as_the_largest() {
        // Below the limit for candidates, the largest candidate is the largest contract.
        assert_eq!(largest_contract_slots(900, 1_000, 300), 300);
        // 1,020 of 1,030 slots in one contract, which is no candidate.
        assert_eq!(largest_contract_slots(1_030, 1_000, 10), 1_030);
        assert_eq!(largest_contract_slots(1_030, 1_000, 0), 1_030);
        // The same total without such a contract.
        assert_eq!(largest_contract_slots(1_030, 1_000, 600), 600);
    }

    #[test]
    fn a_ribbon_base_leaves_room_for_its_delta() {
        for budget in [8 << 10, 100_000, 1 << 20, 16 << 20, 64 << 20, 256 << 20] {
            for bits in [7, 8] {
                let size = |slots| StorageSlotFilter::estimated_ribbon_bytes(slots, bits);
                let slots = StorageSlotFilter::max_ribbon_slots(budget, bits);
                assert!(size(slots) <= budget, "{budget} {bits} {slots}");
                assert!(size(slots + 1) > budget, "{budget} {bits} {slots}");
            }
        }
    }

    #[test]
    fn ribbon_solver_enforces_row_op_budget_and_never_panics() {
        let seed = os_random_seed_pair();
        let mut scratch = RibbonSolverScratch::default();
        let hashes: Vec<(u64, u64)> = (0u64..128)
            .map(|i| (splitmix64(i ^ seed[0]), splitmix64(i ^ seed[1])))
            .collect();

        // Exhausting the explicit row-op budget returns a clean recoverable error.
        let err =
            RibbonShard::build_from_hashes_with_scratch_budget(&hashes, 7, seed, 10, &mut scratch)
                .err()
                .expect("tiny row-op budget must return BudgetExhausted");
        assert!(matches!(err, RibbonSolveError::BudgetExhausted { .. }));

        // Normal budget solves cleanly and has zero false negatives.
        let shard = RibbonShard::build_from_hashes_with_scratch(&hashes, 7, seed, &mut scratch)
            .expect("normal hashes must solve");
        for &(h1, h2) in &hashes {
            assert!(shard.may_contain(h1, h2, seed, 7));
        }

        // Provably unsolvable system (identical row parameters can't conflict with themselves,
        // so construct 3 linear-dependent rows with odd-parity RHS? Instead test budget on many
        // repeated collisions and verify generous budget either solves or returns recoverable Err).
        let many_dups: Vec<(u64, u64)> = (0..200).map(|i| (i & 3, i & 3)).collect();
        let _ = RibbonShard::build_from_hashes_with_scratch(&many_dups, 7, seed, &mut scratch);
    }

    #[test]
    fn sflt_sidecar_persists_seed_and_rejects_legacy_unkeyed_or_corrupt_seed() {
        let dir = tempfile::tempdir().unwrap();
        let uuid = [0x42u8; 16];
        let root = PageRef {
            id: 7,
            birth_generation: 3,
        };
        let state_root = H256([0xAB; 32]);

        let acct = AccountHash(H256([0x10; 32]));
        let slots: Vec<SlotHash> = (0u8..32)
            .map(|i| {
                let mut b = [0u8; 32];
                b[0] = i;
                b[31] = i.wrapping_mul(7);
                SlotHash(H256(b))
            })
            .collect();

        // 1. Bloom (EDBSFLT1) round-trip + legacy/corrupt rejection
        let bloom = StorageSlotFilter::new(uuid, 3, 4096, None).unwrap();
        for &s in &slots {
            bloom.insert_build(acct, s);
        }
        bloom.finalize_build();
        let bloom_path = dir.path().join("bloom.sflt");
        bloom
            .save_to_file_bound(&bloom_path, 3, root, Some(state_root))
            .unwrap();
        let loaded =
            StorageSlotFilter::load_from_file_bound(&bloom_path, uuid, 3, root, Some(state_root))
                .unwrap()
                .expect("keyed EDBSFLT1 must load cleanly");
        assert_eq!(loaded.hash_seed, bloom.hash_seed);
        for &s in &slots {
            assert!(loaded.may_contain_quiet(acct, s));
        }

        // Keyed EDBSFLT1 with wrong state_root MUST fail closed (divergent DB copy protection)!
        assert!(
            StorageSlotFilter::load_from_file_bound(
                &bloom_path,
                uuid,
                3,
                root,
                Some(H256([0xCD; 32])),
            )
            .unwrap()
            .is_none(),
            "keyed EDBSFLT1 with mismatched state_root must fail closed!"
        );

        // Corrupt huge num_blocks / owner_count MUST fail closed without OOM/panic!
        let mut huge = fs::read(&bloom_path).unwrap();
        huge[48..56].copy_from_slice(&(u64::MAX / 16).to_le_bytes());
        let huge_path = dir.path().join("bloom_huge_count.sflt");
        fs::write(&huge_path, &huge).unwrap();
        assert!(
            StorageSlotFilter::load_from_file_bound(&huge_path, uuid, 3, root, Some(state_root))
                .unwrap()
                .is_none(),
            "oversized num_blocks in corrupt EDBSFLT1 must fail closed without OOM!"
        );

        // Flip seed byte -> CRC mismatch -> Ok(None)
        let mut raw = fs::read(&bloom_path).unwrap();
        raw[SIDECAR_HEADER_LEN_V1] ^= 0x01;
        let bad_seed_path = dir.path().join("bloom_bad_seed.sflt");
        fs::write(&bad_seed_path, &raw).unwrap();
        assert!(
            StorageSlotFilter::load_from_file_bound(
                &bad_seed_path,
                uuid,
                3,
                root,
                Some(state_root),
            )
            .unwrap()
            .is_none()
        );

        // Legacy unkeyed sidecar (clear MODE_FLAG_KEYED_SEED bit & recompute CRC) -> Ok(None)
        let mut legacy = fs::read(&bloom_path).unwrap();
        let legacy_mode = 0u32;
        legacy[72..76].copy_from_slice(&legacy_mode.to_le_bytes());
        let mut legacy_no_seed = Vec::with_capacity(legacy.len() - 16);
        legacy_no_seed.extend_from_slice(&legacy[..SIDECAR_HEADER_LEN_V1]);
        legacy_no_seed.extend_from_slice(&legacy[SIDECAR_HEADER_LEN_V1 + 16..]);
        let mut crc = crc32c::crc32c(&legacy_no_seed[0..76]);
        crc = crc32c::crc32c_append(crc, &legacy_no_seed[SIDECAR_HEADER_LEN_V1..]);
        legacy_no_seed[76..80].copy_from_slice(&crc.to_le_bytes());
        let legacy_path = dir.path().join("bloom_legacy.sflt");
        fs::write(&legacy_path, &legacy_no_seed).unwrap();
        assert!(
            StorageSlotFilter::load_from_file_bound(
                &legacy_path,
                uuid,
                3,
                root,
                Some(state_root),
            )
            .unwrap()
            .is_none(),
            "legacy unkeyed EDBSFLT1 sidecar must fail closed!"
        );

        // Zeroed seed [0, 0] with recomputed CRC -> Ok(None)
        let mut zero_seed = fs::read(&bloom_path).unwrap();
        zero_seed[SIDECAR_HEADER_LEN_V1..SIDECAR_HEADER_LEN_V1 + 16].fill(0);
        let mut zcrc = crc32c::crc32c(&zero_seed[0..76]);
        zcrc = crc32c::crc32c_append(zcrc, &zero_seed[SIDECAR_HEADER_LEN_V1..]);
        zero_seed[76..80].copy_from_slice(&zcrc.to_le_bytes());
        let zero_seed_path = dir.path().join("bloom_zero_seed.sflt");
        fs::write(&zero_seed_path, &zero_seed).unwrap();
        assert!(
            StorageSlotFilter::load_from_file_bound(
                &zero_seed_path,
                uuid,
                3,
                root,
                Some(state_root),
            )
            .unwrap()
            .is_none(),
            "zero-seed EDBSFLT1 sidecar must fail closed!"
        );

        // 2. Ribbon (EDBSFLT2) round-trip + legacy/zero-seed rejection
        let seed = os_random_seed_pair();
        let mut scratch = RibbonSolverScratch::default();
        let mut shards: Vec<RibbonShard> = (0..RIBBON_SHARDS_256)
            .map(|_| RibbonShard::empty())
            .collect();
        let hashes: Vec<(u64, u64)> = slots
            .iter()
            .map(|&s| hash_storage_pair(acct, s, seed))
            .collect();
        shards[acct.as_bytes()[0] as usize] =
            RibbonShard::build_from_hashes_with_scratch(&hashes, 7, seed, &mut scratch).unwrap();
        let base = RibbonBase::from_shards_with_scheme(
            7,
            RibbonShardScheme::AccountAndSlot,
            seed,
            shards,
        );
        let ribbon = StorageSlotFilter::from_ribbon(
            uuid,
            3,
            base,
            slots.len() as u64,
            None,
            4096,
        );
        let ribbon_path = dir.path().join("ribbon.sflt");
        ribbon
            .save_to_file_bound(&ribbon_path, 3, root, Some(state_root))
            .unwrap();
        let loaded_r =
            StorageSlotFilter::load_from_file_bound(&ribbon_path, uuid, 3, root, Some(state_root))
                .unwrap()
                .expect("keyed EDBSFLT2 must load cleanly");
        assert_eq!(loaded_r.hash_seed, seed);
        for &s in &slots {
            assert!(loaded_r.may_contain_quiet(acct, s));
        }

        // Unbound EDBSFLT2 saved via `save_to_file` (state_root = None) MUST fail closed when
        // loaded with `expected_state_root = Some(...)`!
        let unbound_r_path = dir.path().join("ribbon_unbound.sflt");
        ribbon.save_to_file(&unbound_r_path, 3, root).unwrap();
        assert!(
            StorageSlotFilter::load_from_file_bound(
                &unbound_r_path,
                uuid,
                3,
                root,
                Some(state_root),
            )
            .unwrap()
            .is_none(),
            "unbound EDBSFLT2 must fail closed when expected_state_root is supplied!"
        );
        // Divergent 256-bit state_root MUST fail closed even if header tag is zeroed!
        let mut wrong_sr_r = fs::read(&ribbon_path).unwrap();
        wrong_sr_r[88..92].copy_from_slice(&0u32.to_le_bytes());
        wrong_sr_r[SIDECAR_HEADER_LEN_V2 + 17] ^= 0x01;
        let mut wcrc = crc32c::crc32c(&wrong_sr_r[0..92]);
        wcrc = crc32c::crc32c_append(wcrc, &wrong_sr_r[SIDECAR_HEADER_LEN_V2..]);
        wrong_sr_r[92..96].copy_from_slice(&wcrc.to_le_bytes());
        let wrong_sr_r_path = dir.path().join("ribbon_wrong_sr.sflt");
        fs::write(&wrong_sr_r_path, &wrong_sr_r).unwrap();
        assert!(
            StorageSlotFilter::load_from_file_bound(
                &wrong_sr_r_path,
                uuid,
                3,
                root,
                Some(state_root),
            )
            .unwrap()
            .is_none(),
            "EDBSFLT2 with mismatched 32-byte state_root must fail closed even if tag == 0!"
        );

        // Legacy unkeyed EDBSFLT2 (clear MODE_FLAG_KEYED_SEED bit) -> Ok(None)
        let mut legacy_r = fs::read(&ribbon_path).unwrap();
        legacy_r[72..76].copy_from_slice(&0u32.to_le_bytes());
        let mut legacy_r_no_seed = Vec::with_capacity(legacy_r.len() - 16);
        legacy_r_no_seed.extend_from_slice(&legacy_r[..SIDECAR_HEADER_LEN_V2]);
        legacy_r_no_seed.extend_from_slice(&legacy_r[SIDECAR_HEADER_LEN_V2 + 16..]);
        let mut rcrc = crc32c::crc32c(&legacy_r_no_seed[0..92]);
        rcrc = crc32c::crc32c_append(rcrc, &legacy_r_no_seed[SIDECAR_HEADER_LEN_V2..]);
        legacy_r_no_seed[92..96].copy_from_slice(&rcrc.to_le_bytes());
        let legacy_r_path = dir.path().join("ribbon_legacy.sflt");
        fs::write(&legacy_r_path, &legacy_r_no_seed).unwrap();
        assert!(
            StorageSlotFilter::load_from_file_bound(
                &legacy_r_path,
                uuid,
                3,
                root,
                Some(state_root),
            )
            .unwrap()
            .is_none(),
            "legacy unkeyed EDBSFLT2 sidecar must fail closed!"
        );
    }
}
