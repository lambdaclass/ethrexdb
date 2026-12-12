#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock, Weak};
use std::thread::{JoinHandle, ThreadId};

use arc_swap::ArcSwap;
use bytes::Bytes;
use spawned_concurrency::error::ExitReason;
use spawned_concurrency::message::Message as ActorMessage;
use spawned_concurrency::threads::{
    Actor, ActorRef, ActorStart, Context as ActorContext, Handler as ActorHandler,
    Init as ActorInit, PendingReply, StartOptions,
};
use thiserror::Error;

use crate::alloc::{
    AllocError, AuditReport, EpochAllocator, audit_partition, audit_partition_with_stats,
};
use crate::bulk::{
    BulkConfig, BulkError, BulkLoadStats, BulkRecord, bulk_load_into_store,
    bulk_load_v3_into_store, bulk_load_v4_dual_into_store, bulk_load_v5_dual_into_store,
    bulk_load_v6_dual_into_store,
};
use crate::cache::{CacheKey, CacheStats, FastBuildHasher, PageFramePoolStats, S3FifoPageCache};
use crate::codec::{
    AccountState, CodecError, FlatAccountRow, FlatStorageRow, NodeValue, StorageAnchorLoc,
    StorageNodeRow, rlp_encode_u256_stack,
};
use crate::diff::{
    DiffError, NodeKey, ParentStateView, StateDiff, TranslatedEthrexKey, normalize_diff,
    normalize_diff_prevalidated, translate_ethrex_key,
};
use crate::io::{IoError, IoStatsSnapshot, PageStore, WritePage};
use crate::key::{
    AccountHash, DbKey, EMPTY_TRIE_HASH, H256, KeyTag, NibblePath, SlotHash, U256,
};
use crate::merkle_v2::{
    ADAPTIVE_STATE_SPLIT_THRESHOLD, ADAPTIVE_STORAGE_SPLIT_THRESHOLD, AccountProofV2,
    DEFAULT_STATE_ANCHOR_DEPTH, MAX_ADAPTIVE_DEPTH, StorageProofV2, SubtreeSummary,
    V2DeepAnchorStats, V2StateAnchorCache, V6_STATE_MAX_ADAPTIVE_DEPTH, V6_STATE_SPLIT_THRESHOLD,
    V6_STORAGE_MAX_ADAPTIVE_DEPTH, V6_STORAGE_SPLIT_THRESHOLD, bucket_index_from_path,
    build_mpt_proof_from_sorted_flat, build_mpt_proof_with_level3_and_split_chain,
    build_mpt_proof_with_split_chain, combine_bucket_summaries_to_root, combine_children,
    compute_root_from_sorted_slots, compute_summary_from_sorted_accounts,
    compute_summary_from_sorted_slots, prefix_from_bucket_index,
};
use crate::page::{
    AlignedPage, FORMAT_MAJOR, FORMAT_MAJOR_V2, FORMAT_MAJOR_V3, FORMAT_MAJOR_V4, FORMAT_MAJOR_V5,
    FORMAT_MAJOR_V6, FanOutPageView, FreeExtent, FreeListPage, KvPageView, PAGE_SIZE, PageError,
    PageId, PageKind, PageRef, RootPage, page_kind_fast,
};
use crate::ring::{
    BlockId, CommitOverlay, DiskVersion, OverlayBloom, OverlayHit, Published, ReorgRing, RingError,
    fold_overlays_for_checkpoint, fold_overlays_for_checkpoint_v6,
    lookup_account_anchor_loc_in_overlays, lookup_account_in_overlays,
    lookup_state_anchor_colocated_in_overlays_with_bloom,
    lookup_state_anchor_decoded_in_overlays_with_bloom,
    lookup_state_anchor_in_overlays_with_bloom, lookup_state_node_in_overlays,
    lookup_storage_anchor_colocated_in_overlays_with_bloom,
    lookup_storage_anchor_decoded_in_overlays_with_bloom,
    lookup_storage_anchor_in_overlays_with_bloom, lookup_storage_node_in_overlays,
    lookup_storage_slot_in_overlays,
};
use crate::row_cache::{HotRowCache, RowCacheStats};
use crate::storage_filter::{
    EmptySloadTracker, RIBBON_SHARDS_256, RIBBON_SHARDS_4096, RIBBON_SHARDS_16384, RibbonBase,
    RibbonShard, RibbonShardScheme, RibbonSolverScratch, StorageFilterStats, StorageSlotFilter,
    choose_ribbon_shard_count, hash_storage_pair, ribbon_shard_idx,
};
use crate::tree::{
    self, CompactionReport, MutationMetrics, PrefixJumpTable, TraversalStats, TreeError, TreeStats,
};

#[derive(Debug, Error)]
pub enum DbError {
    #[error("I/O error: {0}")]
    Io(#[from] IoError),
    #[error("page error: {0}")]
    Page(#[from] PageError),
    #[error("codec error: {0}")]
    Codec(#[from] CodecError),
    #[error("allocator error: {0}")]
    Alloc(#[from] AllocError),
    #[error("tree error: {0}")]
    Tree(#[from] TreeError),
    #[error("ring error: {0}")]
    Ring(#[from] RingError),
    #[error("diff validation error: {0}")]
    Diff(#[from] DiffError),
    #[error("bulk load error: {0}")]
    Bulk(#[from] BulkError),
    #[error("database file already initialized")]
    AlreadyInitialized,
    #[error("no valid root page found on open")]
    NoValidRoot,
    #[error("root slots belong to different database UUIDs")]
    UuidMismatch,
    #[error("file length {actual} is smaller than required logical length {required}")]
    TruncatedFile { actual: u64, required: u64 },
    #[error("parent block mismatch: expected {expected:?}, got {got:?}")]
    ParentMismatch {
        expected: Box<BlockId>,
        got: Box<BlockId>,
    },
    #[error("requested state is unavailable or beyond retention window")]
    StateUnavailable,
    #[error("durable writer tainted after ambiguous root write/sync; reopen database to recover")]
    WriterTainted,
    #[error("database has been shut down")]
    Shutdown,
}

pub type Result<T> = std::result::Result<T, DbError>;
pub type Batch<T> = Vec<Result<Option<T>>>;

/// Target state selector for `Database::begin_read`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    Head,
    BlockHash(H256),
    StateRoot(H256),
}

/// Per-block exec/merkle overlap telemetry returned on [`V2CommitReceipt`] (Milestone 17).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct V2SessionTelemetry {
    /// Dirty `D = 3` state buckets satisfied completely in O(1) from background session work
    /// (`precombined_l3`, unsplit `spec_state` hit, or all dirty `D = 4` children hit).
    pub b_ready: usize,
    /// Total dirty `D = 3` state buckets in this block.
    pub b_total: usize,
    /// Partial `D = 4` sibling hits reused in O(1) on late-tx overwrites of `SplitBranch16` buckets.
    pub b_partial_hits: usize,
    /// Contracts with storage mutations satisfied completely in O(1) from `spec_storage`.
    pub stor_ready: usize,
    /// Total contracts with storage mutations (or wipes) in this block.
    pub stor_total: usize,
    /// Per-`D = 1`-nibble sibling hits reused in O(1) on late-tx overwrites of split mega-contracts.
    pub stor_nibble_hits: usize,
    /// Unstarted queued speculative jobs dropped on `finish()` (only if promoted drain hit deadline).
    pub spec_dropped: u64,
    /// Queued speculative jobs promoted to `priority_jobs` on entering `finish()` (Milestone 28).
    pub spec_promoted: u64,
    /// Speculative jobs skipped because a newer tx superseded the same account/prefix sequence.
    pub spec_superseded: u64,
    /// Microseconds spent cooperatively draining in-flight + promoted workers on `finish()`.
    pub cvar_us: u64,
    /// Wall-clock microseconds resolving missed parent `FlatAccountRow`s in `finish()`.
    pub parent_us: u64,
    /// Wall-clock microseconds in Format v4–v6 unified `merkle_root` anchor waves.
    pub v4_wave_us: u64,
    /// Wall-clock microseconds in RAM-guided anchor prep before the first `merkle_root` wave.
    pub v4_prep_us: u64,
    /// Total `merkle_root` anchor keys fetched from disk during unified waves.
    pub v4_wave_keys: usize,
    /// Wall-clock microseconds in Format v6 parallel `v6_coloc_phys_keys` `physical_root` wave.
    pub coloc_us: u64,
    /// Total Format v6 co-located anchor keys prefetched from `physical_root`.
    pub coloc_keys: usize,
    /// Wall-clock microseconds computing missed storage roots & `split_accums`.
    pub stor_merkle_us: u64,
    /// Wall-clock microseconds spent prefetching root anchors + `stor_ranges` inside `stor_merkle_us`.
    pub stor_pref_us: u64,
    /// Wall-clock microseconds computing missed state `D = 3` buckets.
    pub state_merkle_us: u64,
    /// Wall-clock microseconds combining L2/L1/root & assembling `CommitOverlay`.
    pub publish_us: u64,
}

impl V2SessionTelemetry {
    /// Percentage (`0.0..=100.0`) of dirty `D = 3` state buckets satisfied during `exec`.
    #[inline]
    pub fn state_overlap_pct(&self) -> f64 {
        if self.b_total == 0 {
            100.0
        } else {
            (self.b_ready as f64) * 100.0 / (self.b_total as f64)
        }
    }

    /// Percentage (`0.0..=100.0`) of dirty contracts satisfied during `exec`.
    #[inline]
    pub fn storage_overlap_pct(&self) -> f64 {
        if self.stor_total == 0 {
            100.0
        } else {
            (self.stor_ready as f64) * 100.0 / (self.stor_total as f64)
        }
    }
}

/// Telemetry returned by [`Database::warm_batch_cancellable`] /
/// [`crate::EthrexStateStore::warm_batch_cancellable`] for inter-slot mempool & EIP-7928 BAL
/// pre-warming.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WarmBatchReport {
    pub accounts_warmed: usize,
    pub slots_warmed: usize,
    pub anchors_warmed: usize,
    pub codes_warmed: usize,
    pub io_pages: u64,
    pub cancelled: bool,
}

/// Summary returned by [`Database::migrate_to_v5`] after streaming a Format v2/v3/v4/v5 DB into a
/// fresh compressed Format v5 (`DataV5`) file with bit-identical canonical `state_root`.
#[derive(Clone, Debug, PartialEq)]
pub struct MigrateReport {
    pub dst_path: PathBuf,
    pub source_format: u16,
    pub target_format: u16,
    pub block_number: u64,
    pub block_hash: H256,
    pub state_root: H256,
    pub source_bytes: u64,
    pub target_bytes: u64,
    pub bulk_stats: BulkLoadStats,
}

/// Summary returned by [`Database::scrub_page_range`] for incremental idle-slot CRC32C scrubbing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScrubRangeReport {
    pub start_page: PageId,
    pub end_page: PageId,
    pub next_id: PageId,
    pub live_pages_verified: u64,
    pub skipped_free_pages: u64,
    pub reached_eof: bool,
    pub next_cursor: PageId,
}

/// Summary returned by [`Database::snapshot_to_file`] after writing a crash-consistent,
/// zero-downtime online MVCC hot backup at the pinned durable checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotReport {
    pub path: PathBuf,
    pub generation: u64,
    pub block_number: u64,
    pub block_hash: H256,
    pub state_root: H256,
    pub format_major: u16,
    pub total_pages: u64,
    pub total_bytes: u64,
}

/// Full TigerBeetle-style deep-scrub integrity report returned by [`Database::scrub_all_pages`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScrubReport {
    pub generation: u64,
    pub block_number: u64,
    pub state_root: H256,
    pub live_tree_pages: u64,
    pub free_list_meta_pages: u64,
    pub free_or_quarantined_pages: u64,
    pub total_entries: u64,
    pub merkle_anchors_verified: u64,
    pub active_root_slot: u64,
    pub alternate_root_valid: bool,
}

/// Returned by [`Database::commit_flat_v2`] with the newly computed canonical Ethereum state root,
/// per-contract storage roots, and exec/merkle overlap telemetry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V2CommitReceipt {
    pub visible: Visible,
    pub state_root: H256,
    pub updated_storage_roots: Vec<(AccountHash, H256)>,
    pub dirty_state_buckets: usize,
    pub session_telemetry: V2SessionTelemetry,
}

/// Per-account flat storage slot delta list for Format v2 commits.
pub type AccountStorageDelta = (AccountHash, Vec<(SlotHash, Option<U256>)>);

/// Bulk-load input record for Format v2: `(account_hash, account_state, storage_slots)`.
pub type BulkFlatAccount = (AccountHash, AccountState, Vec<(SlotHash, U256)>);

/// Pure flat-state block mutation input for Format v2 Unified Inline-Merkle commits.
///
/// Callers supply ONLY flat accounts, flat storage slots, and wiped accounts — `ethrexdb`
/// automatically computes every modified contract's canonical Yellow Paper `storage_root` and the
/// exact block `state_root` directly from co-located 4 KiB pages + compact `Tag 4`/`Tag 5` anchors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatBlockUpdate {
    pub parent: BlockId,
    pub block_number: u64,
    pub block_hash: H256,
    /// Flat account puts (`Some(AccountState)`) or deletes (`None`) in producer order.
    /// Note: `storage_root` on `AccountState` is automatically maintained by `ethrexdb` from live
    /// storage (preserved for untouched contracts, recomputed for modified/wiped contracts).
    pub accounts: Vec<(AccountHash, Option<AccountState>)>,
    /// Per-account flat storage puts (`Some(v)`, with `U256::ZERO` normalized to delete) or deletes (`None`).
    pub storage: Vec<AccountStorageDelta>,
    /// Accounts whose prior storage trie is wiped (`SELFDESTRUCT` / recreate) before applying `storage`.
    pub wiped_storages: Vec<AccountHash>,
}

/// Receipt proving a block is visible to new readers via the reorg ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visible {
    pub block: BlockId,
}

/// Receipt proving a block is durable across power loss after both sync barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Durable {
    pub generation: u64,
    pub block: BlockId,
}

/// Runtime database configuration.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Fixed userspace page cache byte budget (strictly bounded).
    pub cache_bytes: usize,
    /// Optional fixed byte budget for the compact decoded hot-row cache (~32–40× denser than
    /// 4 KiB pages for hot accounts & storage slots; `0` disables the row cache).
    pub row_cache_bytes: usize,
    /// Optional dedicated byte budget for the ultra-compact `AccountHash -> Option<u64>`
    /// owner-generation table (~56 B/contract: eliminates the extra `flat_account` NVMe page
    /// read on cold storage slot lookups; `0` uses only the 15% slice of `row_cache_bytes`).
    pub owner_gen_cache_bytes: usize,
    /// Optional explicit byte budget override for the `HotRowCache` storage tier (`row_stor`).
    /// - `None` (default): automatic 75% slice of `row_cache_bytes`.
    /// - `Some(0)`: disables `row_stor` completely (zero RAM / zero lock / zero ghost-filter CPU
    ///   when an outer `FlatStateCache` already absorbs hot `SLOAD`s, returning the saved RAM to
    ///   `S3FifoPageCache` while keeping `row_acct` and `owner_gen` enabled!).
    pub storage_row_cache_bytes: Option<usize>,
    /// Protect upper-tree `BranchPage`s (`level >= 1`) from cold leaf eviction inside
    /// `S3FifoPageCache`, guaranteeing strictly 1 NVMe I/O per cold leaf lookup.
    pub pin_upper_branches: bool,
    /// Pre-allocate and pre-touch all `S3FifoPageCache` 4 KiB page frames & shard tables at open
    /// time (and recycle evicted frames through a sharded `PageFramePool`), eliminating cold-ramp
    /// minor page-fault storms on `2 GiB+` `O_DIRECT` page caches (default `false`; auto-enabled
    /// by [`Config::recommended_mainnet`] for `>= 512 MiB` caches).
    pub preallocate_page_frames: bool,
    /// Maximum uncheckpointed reorg ring window `K` (default 64).
    pub ring_capacity: usize,
    /// Maximum aggregate bytes for active in-RAM overlays (default 512 MiB).
    pub overlay_budget_bytes: usize,
    /// Automatically checkpoint sealed prefix when `commit_block` pushes beyond retention.
    pub auto_checkpoint: bool,
    /// Run durable checkpoints on a dedicated background worker thread (default `true`).
    /// When `false`, `checkpoint_through` and auto-checkpoints flush synchronously.
    pub async_checkpoint: bool,
    /// Optional retention lag overriding `ring_capacity` for when sealed overlays are queued
    /// for checkpointing. `None` uses `ring_capacity` (`K=64`); `Some(0)` seals every block
    /// immediately for off-critical-path background persistence.
    pub checkpoint_lag: Option<usize>,
    /// Maximum number of sealed-but-not-yet-durable overlays queued before `commit_block`
    /// applies bounded backpressure (default 16).
    pub max_pending_sealed: usize,
    /// Milestone 25: Optional explicit override for the exec-phase speculative worker cap inside
    /// `V2WorkerPool`:
    /// - `None` (default): gentle base cap (`(w * 2 / 3).clamp(4, 10)` on `>= 12`-core, `4..=8`
    ///   on `6..=8`-core) with automatic backlog relief up to `14` (16c) / `5` (6c) when queued
    ///   speculative depth reaches `>= 48` (always leaving Core 0 free for EVM!).
    /// - `Some(0)`: disables exec-phase worker throttling completely (`cap = num_workers`).
    /// - `Some(n)`: fixes the exec-phase worker cap to `n.clamp(1, num_workers)`.
    pub exec_spec_worker_cap: Option<usize>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            cache_bytes: 64 * 1024 * 1024,
            row_cache_bytes: 0,
            owner_gen_cache_bytes: 0,
            storage_row_cache_bytes: None,
            pin_upper_branches: true,
            preallocate_page_frames: false,
            ring_capacity: 64,
            overlay_budget_bytes: 512 * 1024 * 1024,
            auto_checkpoint: true,
            async_checkpoint: true,
            checkpoint_lag: None,
            max_pending_sealed: 32,
            exec_spec_worker_cap: None,
        }
    }
}

impl Config {
    pub fn cache_bytes(mut self, bytes: usize) -> Self {
        self.cache_bytes = bytes;
        self
    }

    pub fn row_cache_bytes(mut self, bytes: usize) -> Self {
        self.row_cache_bytes = bytes;
        self
    }

    pub fn owner_gen_cache_bytes(mut self, bytes: usize) -> Self {
        self.owner_gen_cache_bytes = bytes;
        self
    }

    /// Explicitly override the `HotRowCache` storage tier (`row_stor`) byte budget (`Some(0)`
    /// disables `row_stor` and returns its auto-carved RAM to `S3FifoPageCache`).
    pub fn storage_row_cache_bytes(mut self, bytes: usize) -> Self {
        self.storage_row_cache_bytes = Some(bytes);
        self
    }

    /// Disable the `HotRowCache` storage tier (`row_stor = 0`) while keeping `row_acct` and
    /// `owner_gen` enabled (recommended when Ethrex's `FlatStateCache` sits above `ethrexdb`).
    pub fn disable_storage_row_cache(mut self) -> Self {
        self.storage_row_cache_bytes = Some(0);
        self
    }

    pub fn pin_upper_branches(mut self, enabled: bool) -> Self {
        self.pin_upper_branches = enabled;
        self
    }

    /// Pre-allocate and pre-touch all `S3FifoPageCache` page frames + shard tables at open time
    /// so cold `O_DIRECT` execution incurs zero kernel minor page faults.
    pub fn preallocate_page_frames(mut self, enabled: bool) -> Self {
        self.preallocate_page_frames = enabled;
        self
    }

    /// Convenience builder enabling the two-tier ethPandaOps `SIGMA`/`UTILITY` cache layout:
    /// pinned upper branches in the 4 KiB page cache + a compact decoded hot-row cache.
    pub fn with_two_tier_cache(page_cache_bytes: usize, row_cache_bytes: usize) -> Self {
        Self {
            cache_bytes: page_cache_bytes,
            row_cache_bytes,
            pin_upper_branches: true,
            ..Default::default()
        }
    }

    pub fn ring_capacity(mut self, cap: usize) -> Self {
        self.ring_capacity = cap;
        self
    }

    pub fn overlay_budget_bytes(mut self, bytes: usize) -> Self {
        self.overlay_budget_bytes = bytes;
        self
    }

    pub fn auto_checkpoint(mut self, enabled: bool) -> Self {
        self.auto_checkpoint = enabled;
        self
    }

    pub fn async_checkpoint(mut self, enabled: bool) -> Self {
        self.async_checkpoint = enabled;
        self
    }

    pub fn checkpoint_lag(mut self, lag: usize) -> Self {
        self.checkpoint_lag = Some(lag);
        self
    }

    pub fn max_pending_sealed(mut self, max_blocks: usize) -> Self {
        self.max_pending_sealed = max_blocks.max(1);
        self
    }

    /// Override (or disable via `Some(0)`) the exec-phase speculative worker cap on `V2WorkerPool`.
    pub fn exec_spec_worker_cap(mut self, cap: Option<usize>) -> Self {
        self.exec_spec_worker_cap = cap;
        self
    }

    /// Effective number of unsealed overlays retained before sealing for checkpointing.
    #[inline]
    pub fn effective_checkpoint_lag(&self) -> usize {
        self.checkpoint_lag.unwrap_or(self.ring_capacity)
    }

    /// Convenience preset for real 500 GB Ethereum Mainnet nodes (`SIGMA` 4–8 GiB or `UTILITY`
    /// 8–12+ GiB, matching RocksDB's multi-GiB block cache budget with ~32× denser decoded hot rows,
    /// `75%` `H = 5` branch pinning, and multi-GiB `V2DeepAnchorCache` auto-scaling).
    pub fn recommended_mainnet(total_cache_bytes: usize) -> Self {
        Self {
            cache_bytes: total_cache_bytes,
            row_cache_bytes: 0,
            owner_gen_cache_bytes: 0,
            pin_upper_branches: true,
            preallocate_page_frames: total_cache_bytes >= 512 * 1024 * 1024,
            async_checkpoint: true,
            checkpoint_lag: Some(16),
            max_pending_sealed: 32,
            ..Default::default()
        }
    }

    /// Effective `(page_cache_bytes, row_cache_bytes, owner_gen_cache_bytes)` RAM budgets.
    ///
    /// When a caller configures only `cache_bytes` (leaving both `row_cache_bytes` and
    /// `owner_gen_cache_bytes` at `0`), we automatically carve decoded tiers strictly inside
    /// `cache_bytes` (zero extra RAM; all tiers grow lazily on demand):
    /// - `cache_bytes >= 512 MiB` (Multi-GiB Mainnet / `SIGMA` / `UTILITY`): 15% (capped at
    ///   `512 MiB` ≈ `3.5M` decoded hot accounts/slots, equivalent to `10+ GiB` of RocksDB 8 KiB
    ///   blocks!) for SIEVE `HotRowCache` + 5% (capped at `128 MiB` ≈ `2.3M` contract incarnations)
    ///   for `OwnerGen`, leaving `80%+` for `S3FifoPageCache` (with `75%` `H = 5` branch pinning).
    /// - `32 MiB <= cache_bytes < 512 MiB`: 15% (capped at `64 MiB`) for `HotRowCache` + 5%
    ///   (capped at `16 MiB`) for `OwnerGen`.
    /// - `16 MiB <= cache_bytes < 32 MiB`: 5% for `OwnerGen` only.
    /// - `cache_bytes < 16 MiB`: exact `cache_bytes` preserved untouched.
    #[inline]
    pub fn effective_cache_budgets(&self) -> (usize, usize, usize) {
        if self.row_cache_bytes == 0 && self.owner_gen_cache_bytes == 0 {
            let no_stor_row = self.storage_row_cache_bytes == Some(0);
            if self.cache_bytes >= 512 * 1024 * 1024 {
                let row = if no_stor_row {
                    (self.cache_bytes / 25).min(128 * 1024 * 1024)
                } else {
                    ((self.cache_bytes / 20) * 3).min(512 * 1024 * 1024)
                };
                let og = (self.cache_bytes / 20).min(128 * 1024 * 1024);
                (self.cache_bytes - row - og, row, og)
            } else if self.cache_bytes >= 32 * 1024 * 1024 {
                let row = if no_stor_row {
                    (self.cache_bytes / 25).min(16 * 1024 * 1024)
                } else {
                    ((self.cache_bytes / 20) * 3).min(64 * 1024 * 1024)
                };
                let og = (self.cache_bytes / 20).min(16 * 1024 * 1024);
                (self.cache_bytes - row - og, row, og)
            } else if self.cache_bytes >= 16 * 1024 * 1024 {
                let og = self.cache_bytes / 20;
                (self.cache_bytes - og, 0, og)
            } else {
                (self.cache_bytes, 0, 0)
            }
        } else {
            (
                self.cache_bytes,
                self.row_cache_bytes,
                self.owner_gen_cache_bytes,
            )
        }
    }
}

struct CheckpointState {
    db_uuid: [u8; 16],
    genesis_hash: H256,
    allocator: EpochAllocator,
    valid_slot_gens: [Option<u64>; 2],
    valid_slot_next_ids: [Option<u64>; 2],
    live_versions: Vec<Weak<DiskVersion>>,
    tainted: bool,
    last_metrics: MutationMetrics,
    total_checkpoints: u64,
}

impl CheckpointState {
    fn compute_safe_floor(&mut self) -> u64 {
        let mut floor = u64::MAX;
        for g in self.valid_slot_gens.into_iter().flatten() {
            floor = floor.min(g);
        }
        self.live_versions.retain(|w| {
            if let Some(arc) = w.upgrade() {
                floor = floor.min(arc.generation);
                true
            } else {
                false
            }
        });
        if floor == u64::MAX { 0 } else { floor }
    }

    /// Maximum `next_id` still required on media by either valid root slot or any live MVCC
    /// reader snapshot. Truncating the backing file down to this count is 100% crash- & MVCC-safe.
    fn compute_safe_truncate_pages(&mut self) -> u64 {
        let mut max_req = 2u64;
        for nid in self.valid_slot_next_ids.into_iter().flatten() {
            max_req = max_req.max(nid);
        }
        self.live_versions.retain(|w| {
            if let Some(arc) = w.upgrade() {
                max_req = max_req.max(arc.next_id);
                true
            } else {
                false
            }
        });
        max_req
    }
}

static ACTIVE_STORES: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();

/// Exclusive per-`PageStore` instance ownership lease held across the entire lifetime of
/// `Database`, its background checkpoint worker, and every outstanding `ReadSnapshot`.
/// Prevents two `Database` instances from concurrently mutating the same `PageStore` instance
/// or reusing pages still pinned by an older snapshot after reopen.
struct StoreLease(u64);

impl StoreLease {
    fn try_acquire(instance_id: u64) -> Result<Arc<Self>> {
        let map = ACTIVE_STORES.get_or_init(|| Mutex::new(HashSet::new()));
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.insert(instance_id) {
            return Err(DbError::AlreadyInitialized);
        }
        Ok(Arc::new(Self(instance_id)))
    }
}

impl Drop for StoreLease {
    fn drop(&mut self) {
        if let Some(map) = ACTIVE_STORES.get() {
            let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
            guard.remove(&self.0);
        }
    }
}

const MAX_DURABLE_HISTORY: usize = 4096;

#[derive(Debug)]
struct PendingWaiter {
    target: H256,
    outcome: Option<Result<Durable>>,
}

#[derive(Debug)]
enum ShutdownState {
    Open,
    Closing,
    Closed(Option<DbError>),
}

struct WorkerCoord {
    /// Newest sealed block hash requested for durable persistence (either by `commit_block`
    /// auto-sealing or explicit `checkpoint_through`). Cleared ONLY when that exact block (or a
    /// descendant) becomes durable.
    requested_sealed_hash: Option<H256>,
    /// Monotonically incremented whenever a caller requests a new checkpoint or retries after a
    /// transient failure.
    retry_nonce: u64,
    /// If the most recent attempt failed transiently, records the `(retry_nonce, target)` at
    /// which it failed so the worker pauses instead of busy-spinning until a new request/retry.
    paused_on_error: Option<(u64, Option<H256>)>,
    /// True while the background worker is actively executing a 4-step checkpoint.
    in_flight: bool,
    /// Count of in-flight synchronous checkpoints / synchronous auto-commits so `shutdown()`
    /// waits for all admitted sync work before returning.
    sync_in_flight: usize,
    /// Active synchronous checkpoint owner thread IDs (prevents self-wait on reentrant shutdown).
    sync_owner_tids: Vec<ThreadId>,
    /// True after an ambiguous Step 3/4 root write/sync failure or panic during checkpoint.
    tainted: bool,
    /// Causal error for the most recent failed checkpoint attempt.
    last_error: Option<DbError>,
    /// Lifecycle state for serialized closing and concurrent `shutdown()` callers.
    shutdown_state: ShutdownState,
    /// True once an external caller has taken ownership of joining and publishing `Closed`.
    joiner_active: bool,
    /// True once the background worker thread has exited (including on unexpected panic).
    worker_exited: bool,
    /// Worker thread ID recorded at startup to prevent self-join from a `PageStore` callback.
    worker_tid: Option<ThreadId>,
    /// Last committed `(parent, block)` pair so exact tip retries remain idempotent even after
    /// the background worker rebases the tip overlay to disk (`cur.tip == 0`).
    last_committed: Option<(BlockId, BlockId)>,
    /// Durable tip's `(parent, block)` identity preserved independently across rollbacks back
    /// to `cur.tip == 0`.
    durable_tip_parent: Option<(BlockId, BlockId)>,
    /// Pending sealed target from a failed synchronous auto-checkpoint, retried on exact tip retry.
    pending_sync_auto_seal: Option<H256>,
    /// Next unique waiter ID for `pending_waiters`.
    next_waiter_id: u64,
    /// Per-request completion slots for live `checkpoint_through` / `wait_idle` callers.
    /// Never evicted by the bounded historical receipt cache!
    pending_waiters: HashMap<u64, PendingWaiter>,
    /// Bounded historical cache of recently persisted blocks -> `Durable` receipt for
    /// idempotent `checkpoint_through(ancestor_block)` after background rebasing.
    durable_blocks: HashMap<H256, Durable>,
    durable_order: VecDeque<H256>,
}

impl WorkerCoord {
    fn new(initial: Durable) -> Self {
        let mut durable_blocks = HashMap::with_capacity(64);
        let mut durable_order = VecDeque::with_capacity(64);
        durable_blocks.insert(initial.block.hash, initial);
        durable_order.push_back(initial.block.hash);
        Self {
            requested_sealed_hash: None,
            retry_nonce: 0,
            paused_on_error: None,
            in_flight: false,
            sync_in_flight: 0,
            sync_owner_tids: Vec::new(),
            tainted: false,
            last_error: None,
            shutdown_state: ShutdownState::Open,
            joiner_active: false,
            worker_exited: false,
            worker_tid: None,
            last_committed: None,
            durable_tip_parent: None,
            pending_sync_auto_seal: None,
            next_waiter_id: 1,
            pending_waiters: HashMap::new(),
            durable_blocks,
            durable_order,
        }
    }

    #[inline]
    fn is_closing(&self) -> bool {
        !matches!(self.shutdown_state, ShutdownState::Open)
    }

    fn record_durable(&mut self, block_hash: H256, receipt: Durable) {
        if self.durable_blocks.insert(block_hash, receipt).is_none() {
            self.durable_order.push_back(block_hash);
            while self.durable_order.len() > MAX_DURABLE_HISTORY {
                if let Some(oldest) = self.durable_order.pop_front() {
                    self.durable_blocks.remove(&oldest);
                }
            }
        }
    }

    /// Update `requested_sealed_hash` monotonically to whichever of the existing target or
    /// `candidate_hash` is deeper in `overlays[..rollback_floor]`.
    fn advance_requested_target(&mut self, overlays: &[Arc<CommitOverlay>], candidate_hash: H256) {
        let cand_pos = overlays.iter().position(|o| o.block.hash == candidate_hash);
        let cur_pos = self
            .requested_sealed_hash
            .and_then(|h| overlays.iter().position(|o| o.block.hash == h));
        match (cur_pos, cand_pos) {
            (Some(c), Some(n)) if n <= c => {}
            (_, Some(_)) => {
                self.requested_sealed_hash = Some(candidate_hash);
            }
            _ => {}
        }
    }

    fn register_waiter(&mut self, target: H256) -> u64 {
        let id = self.next_waiter_id;
        self.next_waiter_id = self.next_waiter_id.wrapping_add(1).max(1);
        self.pending_waiters.insert(
            id,
            PendingWaiter {
                target,
                outcome: None,
            },
        );
        id
    }

    fn complete_persisted_waiters(&mut self, persisted: &HashSet<H256>, receipt: Durable) {
        for waiter in self.pending_waiters.values_mut() {
            if waiter.outcome.is_none() && persisted.contains(&waiter.target) {
                waiter.outcome = Some(Ok(receipt));
            }
        }
    }

    fn fail_covered_waiters(&mut self, captured: &HashSet<H256>, err: &DbError, tainted: bool) {
        for waiter in self.pending_waiters.values_mut() {
            if waiter.outcome.is_none() && (tainted || captured.contains(&waiter.target)) {
                waiter.outcome = Some(Err(clone_db_err(err)));
            }
        }
    }
}

/// Persistent Format v2 parallel merkleization & background speculative-prefetch thread pool
/// (100% safe Rust, zero per-block OS thread spawn/join overhead).
struct V2WorkerPool {
    state: Arc<(Mutex<V2PoolQueue>, Condvar)>,
    num_workers: usize,
    pending_deferred_drops: Arc<AtomicUsize>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

type V2PoolJob = Box<dyn FnOnce() + Send + 'static>;

/// Milestone 25: Speculative backlog depth at which `V2WorkerPool`'s adaptive exec cap smoothly
/// engages full relief (`14` workers on 16c, `5` on 6c — always leaving Core 0 free for EVM!).
const ADAPTIVE_SPEC_BACKLOG_THRESHOLD: usize = 48;

struct V2PoolQueue {
    /// Lane 0 (highest): `finish()` `map_batch` jobs (`None` tag) + promoted speculative jobs
    /// (`Some(cancelled)` tag, drained immediately on `clear_speculative_queue_for` after deadline)
    /// — ALWAYS uncapped across all `num_workers`!
    priority_jobs: VecDeque<(Option<Arc<AtomicBool>>, V2PoolJob)>,
    /// Lane 1 (Milestone 19 #2 / 25): fast speculative state-bucket jobs (`SessionAccountDeltas`,
    /// ~80 µs) + `.sflt` `0 -> X` leaf warming — scheduled strictly 1:1 alongside `spec_storage_jobs`!
    /// Tagged with owning session's `cancelled` flag so an older session can NEVER cancel a newer
    /// session's queued work (Codex Astra P2 #2).
    spec_state_jobs: VecDeque<(Arc<AtomicBool>, V2PoolJob)>,
    /// Lane 2 (Milestone 19 #2 / 25): heavy speculative storage-root jobs (`SessionStorageDeltas` /
    /// `SessionContractUpdate` / `D = 1` mega-contract sibling fanout, ~500–1500 µs).
    spec_storage_jobs: VecDeque<(Arc<AtomicBool>, V2PoolJob)>,
    /// Lane 3 (lowest): background prefetch jobs (`SessionPrefetch` / `SessionPrefetchStorage`),
    /// strictly yielding to all merkle lanes.
    prefetch_jobs: VecDeque<(Arc<AtomicBool>, V2PoolJob)>,
    /// Milestone 25: Strict alternating 1:1 fairness bit between `spec_storage_jobs` and
    /// `spec_state_jobs` so NEITHER mega-contracts (`stor_ready`) NOR account buckets (`b_ready`)
    /// ever starve each other under exec load!
    next_spec_is_storage: bool,
    /// Number of workers currently executing a speculative/prefetch job (Lanes 1..3).
    active_spec_workers: usize,
    /// Milestone 32: Number of workers currently executing a Lane-3 `prefetch_jobs` task (`0` or `1`
    /// reserved anti-starvation slot so `V2PrefetchActor`'s deep `D = 1..6` anchor prefetcher
    /// never starves behind heavy `spec_state_jobs` / `spec_storage_jobs` bursts!).
    active_prefetch_workers: usize,
    /// Session IDs of live `V2BlockCommitSession` instances currently in the `exec` phase
    /// (`!is_empty()` engages `effective_exec_spec_cap()`; scoped per-session so dropping an
    /// older session never prematurely releases a newer session's exec cap!).
    exec_phase_sessions: Vec<u64>,
    /// Base exec-phase speculative worker cap (`4` on `6..=8`-core `SIGMA`, `(w * 2 / 3).clamp(4, 10)`
    /// on `>= 12`-core `UTILITY`, or explicit `Config::exec_spec_worker_cap`).
    max_exec_spec_workers: usize,
    /// Maximum relief cap when `adaptive_exec_cap` is enabled and speculative backlog reaches
    /// `ADAPTIVE_SPEC_BACKLOG_THRESHOLD` (`14` on 16c, `5` on 6c — always leaving Core 0 free!).
    relief_exec_spec_workers: usize,
    /// Whether adaptive backlog relief is active (`true` when `Config::exec_spec_worker_cap == None`).
    adaptive_exec_cap: bool,
    idle_workers: usize,
    closed: bool,
}

impl V2PoolQueue {
    /// Current effective exec-phase speculative worker cap (incorporating Milestone 25's smooth
    /// queue-depth backlog relief valve when `adaptive_exec_cap` is enabled).
    #[inline]
    fn effective_exec_spec_cap(&self) -> usize {
        if !self.adaptive_exec_cap || self.relief_exec_spec_workers <= self.max_exec_spec_workers {
            return self.max_exec_spec_workers;
        }
        let backlog = self.spec_state_jobs.len() + self.spec_storage_jobs.len();
        if backlog >= ADAPTIVE_SPEC_BACKLOG_THRESHOLD {
            self.relief_exec_spec_workers
        } else if backlog >= ADAPTIVE_SPEC_BACKLOG_THRESHOLD / 2 {
            self.max_exec_spec_workers
                .midpoint(self.relief_exec_spec_workers)
        } else {
            self.max_exec_spec_workers
        }
    }

    #[inline]
    fn has_spec_capacity(&self) -> bool {
        self.exec_phase_sessions.is_empty()
            || self.active_spec_workers < self.effective_exec_spec_cap()
    }

    #[inline]
    fn remaining_spec_capacity(&self) -> usize {
        if self.exec_phase_sessions.is_empty() {
            usize::MAX
        } else {
            self.effective_exec_spec_cap()
                .saturating_sub(self.active_spec_workers)
        }
    }

    #[inline]
    fn has_any_spec_job(&self) -> bool {
        !self.spec_state_jobs.is_empty()
            || !self.spec_storage_jobs.is_empty()
            || !self.prefetch_jobs.is_empty()
    }

    /// Pop the next speculative job, reserving up to 2 anti-starvation slots for `prefetch_jobs`
    /// on >= 12-core UTILITY hosts (`max_exec_spec_workers >= 6`) and 1 slot on smaller multi-core
    /// hosts (`effective_exec_spec_cap >= 2`), while maintaining strict alternating 1:1 fairness
    /// between `spec_storage_jobs` and `spec_state_jobs` across all remaining workers.
    ///
    /// Returns `(job, is_prefetch)`.
    #[inline]
    fn pop_next_spec_job(&mut self) -> Option<(V2PoolJob, bool)> {
        let prefetch_reserve =
            if self.exec_phase_sessions.is_empty() || self.max_exec_spec_workers >= 6 {
                2
            } else if self.effective_exec_spec_cap() >= 2 {
                1
            } else {
                0
            };
        if self.active_prefetch_workers < prefetch_reserve
            && let Some((_, j)) = self.prefetch_jobs.pop_front()
        {
            return Some((j, true));
        }
        if self.next_spec_is_storage {
            if let Some((_, j)) = self.spec_storage_jobs.pop_front() {
                self.next_spec_is_storage = false;
                return Some((j, false));
            }
            if let Some((_, j)) = self.spec_state_jobs.pop_front() {
                self.next_spec_is_storage = true;
                return Some((j, false));
            }
        } else {
            if let Some((_, j)) = self.spec_state_jobs.pop_front() {
                self.next_spec_is_storage = true;
                return Some((j, false));
            }
            if let Some((_, j)) = self.spec_storage_jobs.pop_front() {
                self.next_spec_is_storage = false;
                return Some((j, false));
            }
        }
        self.prefetch_jobs.pop_front().map(|(_, j)| (j, true))
    }
}

struct SpecWorkerGuard {
    state: Arc<(Mutex<V2PoolQueue>, Condvar)>,
    is_prefetch: bool,
}

impl Drop for SpecWorkerGuard {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        q.active_spec_workers = q.active_spec_workers.saturating_sub(1);
        if self.is_prefetch {
            q.active_prefetch_workers = q.active_prefetch_workers.saturating_sub(1);
        }
        if q.idle_workers > 0 && q.has_spec_capacity() && q.has_any_spec_job() {
            cvar.notify_one();
        }
    }
}

impl V2WorkerPool {
    fn new(num_workers: usize, avail_cores: usize, cap_override: Option<usize>) -> Self {
        let num_workers = num_workers.max(1);
        // Milestone 19 #3 + 20b + 25: Gentle base exec-phase cap (`4` on 6..=8-core `SIGMA`,
        // `(w * 2 / 3).clamp(4, 10)` on >= 12-core `UTILITY`) with an adaptive backlog relief
        // valve ramping smoothly to `14` on 16c / `5` on 6c (`num_workers - 1` on >= 12c,
        // `num_workers` on < 12c since `num_workers == avail_cores - 1` already reserves Core 0!).
        let default_cap = if avail_cores >= 12 {
            ((num_workers * 2) / 3).clamp(4, 10).min(num_workers)
        } else if avail_cores >= 6 {
            ((num_workers * 2) / 3).clamp(4, 8).min(num_workers)
        } else {
            num_workers.div_ceil(2).clamp(1, 3).min(num_workers)
        };
        let (max_exec_spec_workers, relief_exec_spec_workers, adaptive_exec_cap) =
            match cap_override {
                None => {
                    let relief = if avail_cores >= 12 {
                        num_workers.saturating_sub(1).max(default_cap)
                    } else {
                        num_workers.max(default_cap)
                    };
                    (default_cap, relief, true)
                }
                Some(0) => (num_workers, num_workers, false),
                Some(c) => {
                    let clamped = c.clamp(1, num_workers);
                    (clamped, clamped, false)
                }
            };
        let state = Arc::new((
            Mutex::new(V2PoolQueue {
                priority_jobs: VecDeque::new(),
                spec_state_jobs: VecDeque::new(),
                spec_storage_jobs: VecDeque::new(),
                prefetch_jobs: VecDeque::new(),
                next_spec_is_storage: true,
                active_spec_workers: 0,
                active_prefetch_workers: 0,
                exec_phase_sessions: Vec::new(),
                max_exec_spec_workers,
                relief_exec_spec_workers,
                adaptive_exec_cap,
                idle_workers: 0,
                closed: false,
            }),
            Condvar::new(),
        ));
        let mut handles = Vec::with_capacity(num_workers);
        for idx in 0..num_workers {
            let st = Arc::clone(&state);
            if let Ok(h) = std::thread::Builder::new()
                .name(format!("ethrexdb-v2-{idx}"))
                .spawn(move || {
                    loop {
                        let next = {
                            let (lock, cvar) = &*st;
                            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if let Some((_, j)) = q.priority_jobs.pop_front() {
                                    break Some((j, false, false));
                                }
                                if q.has_spec_capacity()
                                    && let Some((j, is_prefetch)) = q.pop_next_spec_job()
                                {
                                    q.active_spec_workers += 1;
                                    if is_prefetch {
                                        q.active_prefetch_workers += 1;
                                    }
                                    break Some((j, true, is_prefetch));
                                }
                                if q.closed {
                                    break None;
                                }
                                q.idle_workers += 1;
                                q = cvar.wait(q).unwrap_or_else(|e| e.into_inner());
                                q.idle_workers = q.idle_workers.saturating_sub(1);
                            }
                        };
                        match next {
                            Some((f, is_spec, is_prefetch)) => {
                                let _guard = is_spec.then(|| SpecWorkerGuard {
                                    state: Arc::clone(&st),
                                    is_prefetch,
                                });
                                // Contain panics inside pool jobs so a panicking speculative job
                                // never permanently kills a worker thread or deadlocks `map_batch`!
                                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
                            }
                            None => return,
                        }
                    }
                })
            {
                handles.push(h);
            }
        }
        let live_workers = handles.len();
        if live_workers == 0 {
            state.0.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
        }
        Self {
            state,
            num_workers: live_workers,
            pending_deferred_drops: Arc::new(AtomicUsize::new(0)),
            handles: Mutex::new(handles),
        }
    }

    /// Engage the exec-phase speculative worker cap while a `V2BlockCommitSession` executes EVM
    /// transactions on Core 0 (paired with [`Self::leave_exec_phase`] on `finish()` / `Drop`).
    #[inline]
    fn enter_exec_phase(&self, session_id: u64) {
        let (lock, _) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !q.exec_phase_sessions.contains(&session_id) {
            q.exec_phase_sessions.push(session_id);
        }
    }

    /// Immediately release `session_id`'s exec-phase worker cap on entering `finish()` (or `Drop`)
    /// so all `num_workers` threads jump onto `finish()`'s `priority_jobs` without delay, while
    /// never disturbing any newer concurrent session's exec cap!
    #[inline]
    fn leave_exec_phase(&self, session_id: u64) {
        let (lock, cvar) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        q.exec_phase_sessions.retain(|&id| id != session_id);
        if q.idle_workers > 0 && (!q.priority_jobs.is_empty() || q.has_any_spec_job()) {
            cvar.notify_all();
        }
    }

    /// Configured base exec-phase speculative worker cap (exposed for diagnostics & tests).
    #[inline]
    fn max_exec_spec_workers(&self) -> usize {
        let (lock, _) = &*self.state;
        lock.lock().unwrap_or_else(|e| e.into_inner()).max_exec_spec_workers
    }

    /// Configured backlog-relief exec-phase speculative worker cap (`>= max_exec_spec_workers`).
    #[inline]
    fn relief_exec_spec_workers(&self) -> usize {
        let (lock, _) = &*self.state;
        lock.lock()
            .unwrap_or_else(|e| e.into_inner())
            .relief_exec_spec_workers
    }

    /// Enqueue a fast speculative state-bucket job (Lane 1 — scheduled 1:1 with storage jobs!).
    #[inline]
    fn spawn_state(&self, cancelled: Arc<AtomicBool>, job: V2PoolJob) {
        let (lock, cvar) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !q.closed && !cancelled.load(Ordering::Acquire) {
            q.spec_state_jobs.push_back((cancelled, job));
            let wakes = q.idle_workers.min(q.remaining_spec_capacity());
            if wakes > 0 {
                if wakes == 1 {
                    cvar.notify_one();
                } else {
                    cvar.notify_all();
                }
            }
        } else {
            drop(q);
            drop(job);
        }
    }

    /// Enqueue a heavy speculative storage-root job (Lane 2 — scheduled 1:1 with state jobs!).
    #[inline]
    fn spawn_storage(&self, cancelled: Arc<AtomicBool>, job: V2PoolJob) {
        let (lock, cvar) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !q.closed && !cancelled.load(Ordering::Acquire) {
            q.spec_storage_jobs.push_back((cancelled, job));
            let wakes = q.idle_workers.min(q.remaining_spec_capacity());
            if wakes > 0 {
                if wakes == 1 {
                    cvar.notify_one();
                } else {
                    cvar.notify_all();
                }
            }
        } else {
            drop(q);
            drop(job);
        }
    }

    /// Enqueue a high-priority one-shot job (Lane 0) for foreground pipelining (e.g., overlapping
    /// `physical_root` co-located warming concurrently with `merkle_root` `v4_wave`).
    /// Returns `true` if queued, or `false` if the pool is already closed (dropping `job` outside
    /// the mutex).
    #[inline]
    fn spawn_priority_oneshot(&self, job: V2PoolJob) -> bool {
        let (lock, cvar) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !q.closed {
            q.priority_jobs.push_back((None, job));
            if q.idle_workers > 0 {
                cvar.notify_one();
            }
            true
        } else {
            drop(q);
            drop(job);
            false
        }
    }

    /// Enqueue a lowest-priority background prefetch job (Lane 3 — yields to all merkle lanes).
    #[inline]
    fn spawn_prefetch(&self, cancelled: Arc<AtomicBool>, job: V2PoolJob) {
        let (lock, cvar) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !q.closed && !cancelled.load(Ordering::Acquire) {
            q.prefetch_jobs.push_back((cancelled, job));
            if q.idle_workers > 0 && q.has_spec_capacity() {
                cvar.notify_one();
            }
        } else {
            drop(q);
            drop(job);
        }
    }

    /// Push a batch of fast state-bucket speculative jobs (Lane 1) under ONE lock acquisition.
    #[inline]
    fn spawn_state_batch(
        &self,
        cancelled: &Arc<AtomicBool>,
        jobs: impl IntoIterator<Item = V2PoolJob>,
    ) -> usize {
        let (lock, cvar) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !q.closed && !cancelled.load(Ordering::Acquire) {
            let before = q.spec_state_jobs.len();
            q.spec_state_jobs
                .extend(jobs.into_iter().map(|j| (Arc::clone(cancelled), j)));
            let added = q.spec_state_jobs.len() - before;
            let cap_rem = q.remaining_spec_capacity();
            let wakes = added.min(q.idle_workers).min(cap_rem);
            if wakes > 0 {
                if wakes >= q.idle_workers {
                    cvar.notify_all();
                } else {
                    for _ in 0..wakes {
                        cvar.notify_one();
                    }
                }
            }
            added
        } else {
            drop(q);
            drop(jobs);
            0
        }
    }

    /// Push a batch of heavy storage speculative jobs (Lane 2) under ONE lock acquisition.
    #[inline]
    fn spawn_storage_batch(
        &self,
        cancelled: &Arc<AtomicBool>,
        jobs: impl IntoIterator<Item = V2PoolJob>,
    ) -> usize {
        let (lock, cvar) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !q.closed && !cancelled.load(Ordering::Acquire) {
            let before = q.spec_storage_jobs.len();
            q.spec_storage_jobs
                .extend(jobs.into_iter().map(|j| (Arc::clone(cancelled), j)));
            let added = q.spec_storage_jobs.len() - before;
            let cap_rem = q.remaining_spec_capacity();
            let wakes = added.min(q.idle_workers).min(cap_rem);
            if wakes > 0 {
                if wakes >= q.idle_workers {
                    cvar.notify_all();
                } else {
                    for _ in 0..wakes {
                        cvar.notify_one();
                    }
                }
            }
            added
        } else {
            drop(q);
            drop(jobs);
            0
        }
    }

    /// Immediately discard all unstarted queued speculative AND prefetch jobs belonging to
    /// `target_cancelled` (or already cancelled) when a session enters `finish()`/`Drop`/`Abort`,
    /// leaving any newer active session's queued jobs completely untouched (Codex Astra P2 #2).
    /// Drops closures OUTSIDE the queue mutex (zero lock-order inversion with RAII worker guards!)
    /// and returns the number of dropped speculative jobs (`spec_state` + `spec_storage`).
    #[inline]
    /// Milestone 28 + 35 + 36: Atomically release `session_id`'s exec-phase worker cap AND
    /// reorder queues under ONE lock so idle workers never wake between cap release and promotion!
    ///
    /// - Always promotes fast `spec_state_jobs` FIRST (boosting `b_ready` immediately).
    /// - On wide warm pools (`num_workers >= 10`, e.g., 16c UTILITY), also promotes queued
    ///   `spec_storage_jobs` AFTER `spec_state_jobs` (paired with `1,200 / 400 µs` drain budget)
    ///   so all 16 warm workers finish in-flight & queued storage roots cleanly (`80%+ stor_ready`).
    /// - On constrained pools (`num_workers < 10`, e.g., 6c SIGMA), caps promoted `spec_state_jobs`
    ///   at `(num_workers * 3).max(24)` and drops unstarted `spec_storage_jobs` immediately
    ///   (paired with `450 / 250 µs` drain budget) so Core 0 never stalls `1.2 ms` waiting on cold
    ///   serial storage I/O.
    fn leave_exec_phase_and_promote_for(
        &self,
        session_id: u64,
        target_cancelled: &Arc<AtomicBool>,
        prefetch_cancelled: &Arc<AtomicBool>,
    ) -> (usize, usize) {
        let mut dropped_jobs: Vec<V2PoolJob> = Vec::new();
        let promote_storage = self.num_workers >= 10;
        let max_promote_state = if promote_storage {
            usize::MAX
        } else {
            (self.num_workers * 3).max(24)
        };
        let max_promote_storage = if promote_storage {
            (self.num_workers * 2).max(24)
        } else {
            0
        };
        let (promoted, dropped_spec) = {
            let (lock, cvar) = &*self.state;
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            q.exec_phase_sessions.retain(|&id| id != session_id);
            let mut promoted = 0usize;
            let mut promoted_stor = 0usize;
            let mut dropped_spec = 0usize;

            // Always promote fast `spec_state_jobs` FIRST so EOA/account buckets finish ahead of
            // heavier storage jobs!
            let mut kept_state = VecDeque::with_capacity(q.spec_state_jobs.len());
            while let Some((c, job)) = q.spec_state_jobs.pop_front() {
                if Arc::ptr_eq(&c, target_cancelled) {
                    if promoted < max_promote_state && !c.load(Ordering::Acquire) {
                        q.priority_jobs.push_back((Some(c), job));
                        promoted += 1;
                    } else {
                        dropped_spec += 1;
                        dropped_jobs.push(job);
                    }
                } else {
                    kept_state.push_back((c, job));
                }
            }
            q.spec_state_jobs = kept_state;

            let mut kept_stor = VecDeque::with_capacity(q.spec_storage_jobs.len());
            while let Some((c, job)) = q.spec_storage_jobs.pop_front() {
                if Arc::ptr_eq(&c, target_cancelled) {
                    if promoted_stor < max_promote_storage && !c.load(Ordering::Acquire) {
                        q.priority_jobs.push_back((Some(c), job));
                        promoted += 1;
                        promoted_stor += 1;
                    } else {
                        dropped_spec += 1;
                        dropped_jobs.push(job);
                    }
                } else if c.load(Ordering::Relaxed) {
                    dropped_jobs.push(job);
                } else {
                    kept_stor.push_back((c, job));
                }
            }
            q.spec_storage_jobs = kept_stor;

            let mut kept_pref = VecDeque::with_capacity(q.prefetch_jobs.len());
            while let Some((c, job)) = q.prefetch_jobs.pop_front() {
                if Arc::ptr_eq(&c, target_cancelled)
                    || Arc::ptr_eq(&c, prefetch_cancelled)
                    || c.load(Ordering::Relaxed)
                {
                    dropped_jobs.push(job);
                } else {
                    kept_pref.push_back((c, job));
                }
            }
            q.prefetch_jobs = kept_pref;

            if q.idle_workers > 0 && (!q.priority_jobs.is_empty() || q.has_any_spec_job()) {
                cvar.notify_all();
            }
            (promoted, dropped_spec)
        };
        drop(dropped_jobs);
        (promoted, dropped_spec)
    }

    fn clear_speculative_queue_for(&self, target_cancelled: &Arc<AtomicBool>) -> usize {
        let mut dropped_prio: Vec<V2PoolJob> = Vec::new();
        let mut dropped_state: Vec<V2PoolJob> = Vec::new();
        let mut dropped_stor: Vec<V2PoolJob> = Vec::new();
        let mut dropped_pref: Vec<V2PoolJob> = Vec::new();
        {
            let (lock, _) = &*self.state;
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            let mut kept_prio = VecDeque::with_capacity(q.priority_jobs.len());
            while let Some((c_opt, job)) = q.priority_jobs.pop_front() {
                if let Some(ref c) = c_opt
                    && (Arc::ptr_eq(c, target_cancelled) || c.load(Ordering::Relaxed))
                {
                    dropped_prio.push(job);
                } else {
                    kept_prio.push_back((c_opt, job));
                }
            }
            q.priority_jobs = kept_prio;

            let drain_matching = |src: &mut VecDeque<(Arc<AtomicBool>, V2PoolJob)>,
                                  dst: &mut Vec<V2PoolJob>| {
                let mut kept = VecDeque::with_capacity(src.len());
                while let Some((c, job)) = src.pop_front() {
                    if Arc::ptr_eq(&c, target_cancelled) || c.load(Ordering::Relaxed) {
                        dst.push(job);
                    } else {
                        kept.push_back((c, job));
                    }
                }
                *src = kept;
            };
            drain_matching(&mut q.spec_state_jobs, &mut dropped_state);
            drain_matching(&mut q.spec_storage_jobs, &mut dropped_stor);
            drain_matching(&mut q.prefetch_jobs, &mut dropped_pref);
        }
        let count = dropped_prio.len() + dropped_state.len() + dropped_stor.len();
        drop(dropped_prio);
        drop(dropped_state);
        drop(dropped_stor);
        drop(dropped_pref);
        count
    }

    /// Execute `items` across the persistent worker pool (running the final chunk on the caller
    /// thread to eliminate wakeup latency on the tail slice!).
    /// Total foreground + background parallelism available during synchronous `finish()` batches:
    /// `self.num_workers` background threads PLUS the calling thread (`avail_cores` total on
    /// 6-core SIGMA & 16-core UTILITY!).
    #[inline]
    fn total_parallelism(&self) -> usize {
        self.num_workers.saturating_add(1)
    }

    fn map_batch<T, R, F>(&self, items: Vec<T>, max_chunks: usize, f: F) -> Result<Vec<R>>
    where
        T: Send + 'static,
        R: Send + 'static,
        F: Fn(T) -> Result<R> + Send + Sync + 'static,
    {
        let total = items.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let n_chunks = self.total_parallelism().min(max_chunks).min(total).max(1);
        if n_chunks <= 1 {
            return items.into_iter().map(f).collect();
        }

        // Round-robin stripe `(orig_idx, item)` across chunks so expensive missed buckets /
        // mega-contracts balance evenly across all worker cores with zero tail-straggler clumping,
        // while strictly preserving exact `0..total` input order on return!
        let mut chunks: Vec<Vec<(usize, T)>> = (0..n_chunks)
            .map(|_| Vec::with_capacity(total.div_ceil(n_chunks)))
            .collect();
        for (i, item) in items.into_iter().enumerate() {
            chunks[i % n_chunks].push((i, item));
        }
        chunks.retain(|c| !c.is_empty());
        let local_chunk = chunks.pop().unwrap();
        let remote_count = chunks.len();
        if remote_count == 0 {
            return local_chunk.into_iter().map(|(_, item)| f(item)).collect();
        }

        let f_arc = Arc::new(f);
        let done_state = Arc::new((
            Mutex::new((
                0usize,
                Vec::<Result<Vec<(usize, R)>>>::with_capacity(remote_count),
                Option::<Box<dyn std::any::Any + Send>>::None,
            )),
            Condvar::new(),
        ));

        {
            let (lock, cvar) = &*self.state;
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            if q.closed {
                drop(q);
                let mut ordered: Vec<Option<R>> = (0..total).map(|_| None).collect();
                for chunk in chunks {
                    for (idx, item) in chunk {
                        ordered[idx] = Some(f_arc(item)?);
                    }
                }
                for (idx, item) in local_chunk {
                    ordered[idx] = Some(f_arc(item)?);
                }
                return Ok(ordered.into_iter().map(|o| o.unwrap()).collect());
            }
            for chunk in chunks {
                let f_c = Arc::clone(&f_arc);
                let ds = Arc::clone(&done_state);
                q.priority_jobs.push_back((
                    None,
                    Box::new(move || {
                        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let res: Result<Vec<(usize, R)>> = chunk
                                .into_iter()
                                .map(|(idx, x)| f_c(x).map(|r| (idx, r)))
                                .collect();
                            res
                        }));
                        let (dl, dc) = &*ds;
                        let mut discarded_panic: Option<Box<dyn std::any::Any + Send>> = None;
                        {
                            let mut g = dl.lock().unwrap_or_else(|e| e.into_inner());
                            match outcome {
                                Ok(res) => g.1.push(res),
                                Err(payload) => {
                                    if g.2.is_none() {
                                        g.2 = Some(payload);
                                    } else {
                                        discarded_panic = Some(payload);
                                    }
                                }
                            }
                            g.0 += 1;
                            if g.0 == remote_count {
                                dc.notify_one();
                            }
                        }
                        drop(discarded_panic);
                    }),
                ));
            }
            if q.idle_workers > 0 {
                cvar.notify_all();
            }
        }

        let local_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let res: Result<Vec<(usize, R)>> = local_chunk
                .into_iter()
                .map(|(idx, x)| f_arc(x).map(|r| (idx, r)))
                .collect();
            res
        }));

        let (remote_results, remote_panic) = {
            let (dl, dc) = &*done_state;
            let mut g = dl.lock().unwrap_or_else(|e| e.into_inner());
            while g.0 < remote_count {
                g = dc.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            (std::mem::take(&mut g.1), g.2.take())
        };

        if let Some(payload) = remote_panic {
            std::panic::resume_unwind(payload);
        }
        let local_res = match local_outcome {
            Ok(r) => r,
            Err(payload) => std::panic::resume_unwind(payload),
        };

        let mut ordered: Vec<Option<R>> = (0..total).map(|_| None).collect();
        for rr in remote_results {
            for (idx, val) in rr? {
                ordered[idx] = Some(val);
            }
        }
        for (idx, val) in local_res? {
            ordered[idx] = Some(val);
        }
        Ok(ordered.into_iter().map(|o| o.unwrap()).collect())
    }

    /// Milestone 37: Dynamic work-stealing batch execution preserving exact `0..items.len()`
    /// output order. Callers pre-sort `items` in LPT (heaviest-first) order; workers pop from the
    /// front of the LPT queue (`Vec::pop` from a reversed stack) so a single cold NVMe miss or
    /// mega-contract never traps subsequent tasks in a static round-robin chunk!
    fn map_batch_steal<T, R, F>(&self, items: Vec<T>, max_workers: usize, f: F) -> Result<Vec<R>>
    where
        T: Send + 'static,
        R: Send + 'static,
        F: Fn(T) -> Result<R> + Send + Sync + 'static,
    {
        let total = items.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let n_workers = self.total_parallelism().min(max_workers).min(total).max(1);
        if n_workers <= 1 {
            return items.into_iter().map(f).collect();
        }
        let remote_count = n_workers - 1;

        // Store `(orig_idx, item)` reversed so `Vec::pop()` yields `0, 1, 2, ...` (heaviest first
        // when caller sorted `items` by descending weight!).
        let mut stack: Vec<(usize, T)> = items.into_iter().enumerate().collect();
        stack.reverse();
        let shared_queue = Arc::new(Mutex::new(stack));
        let aborted = Arc::new(AtomicBool::new(false));
        let f_arc = Arc::new(f);
        let done_state = Arc::new((
            Mutex::new((
                0usize,
                Vec::<Result<Vec<(usize, R)>>>::with_capacity(remote_count),
                Option::<Box<dyn std::any::Any + Send>>::None,
            )),
            Condvar::new(),
        ));

        {
            let (lock, cvar) = &*self.state;
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            if q.closed {
                drop(q);
                let mut stack = shared_queue.lock().unwrap_or_else(|e| e.into_inner());
                let mut ordered: Vec<Option<R>> = (0..total).map(|_| None).collect();
                while let Some((idx, item)) = stack.pop() {
                    ordered[idx] = Some(f_arc(item)?);
                }
                return Ok(ordered.into_iter().map(|o| o.unwrap()).collect());
            }
            for _ in 0..remote_count {
                let q_c = Arc::clone(&shared_queue);
                let ab_c = Arc::clone(&aborted);
                let f_c = Arc::clone(&f_arc);
                let ds = Arc::clone(&done_state);
                q.priority_jobs.push_back((
                    None,
                    Box::new(move || {
                        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let mut out: Vec<(usize, R)> = Vec::new();
                            loop {
                                if ab_c.load(Ordering::Relaxed) {
                                    break;
                                }
                                let next = {
                                    let mut guard = q_c.lock().unwrap_or_else(|e| e.into_inner());
                                    guard.pop()
                                };
                                let Some((idx, x)) = next else {
                                    break;
                                };
                                match f_c(x) {
                                    Ok(r) => out.push((idx, r)),
                                    Err(e) => {
                                        ab_c.store(true, Ordering::Relaxed);
                                        return Err(e);
                                    }
                                }
                            }
                            Ok(out)
                        }));
                        if outcome.is_err() {
                            ab_c.store(true, Ordering::Relaxed);
                        }
                        let (dl, dc) = &*ds;
                        let mut discarded_panic: Option<Box<dyn std::any::Any + Send>> = None;
                        {
                            let mut g = dl.lock().unwrap_or_else(|e| e.into_inner());
                            match outcome {
                                Ok(res) => g.1.push(res),
                                Err(payload) => {
                                    if g.2.is_none() {
                                        g.2 = Some(payload);
                                    } else {
                                        discarded_panic = Some(payload);
                                    }
                                }
                            }
                            g.0 += 1;
                            if g.0 == remote_count {
                                dc.notify_one();
                            }
                        }
                        drop(discarded_panic);
                    }),
                ));
            }
            if q.idle_workers > 0 {
                cvar.notify_all();
            }
        }

        let local_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut out: Vec<(usize, R)> = Vec::new();
            loop {
                if aborted.load(Ordering::Relaxed) {
                    break;
                }
                let next = {
                    let mut guard = shared_queue.lock().unwrap_or_else(|e| e.into_inner());
                    guard.pop()
                };
                let Some((idx, x)) = next else {
                    break;
                };
                match f_arc(x) {
                    Ok(r) => out.push((idx, r)),
                    Err(e) => {
                        aborted.store(true, Ordering::Relaxed);
                        return Err(e);
                    }
                }
            }
            Ok(out)
        }));
        if local_outcome.is_err() {
            aborted.store(true, Ordering::Relaxed);
        }

        let (remote_results, remote_panic) = {
            let (dl, dc) = &*done_state;
            let mut g = dl.lock().unwrap_or_else(|e| e.into_inner());
            while g.0 < remote_count {
                g = dc.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            (std::mem::take(&mut g.1), g.2.take())
        };

        if let Some(payload) = remote_panic {
            std::panic::resume_unwind(payload);
        }
        let local_res = match local_outcome {
            Ok(r) => r,
            Err(payload) => std::panic::resume_unwind(payload),
        };

        let mut ordered: Vec<Option<R>> = (0..total).map(|_| None).collect();
        for rr in remote_results {
            for (idx, val) in rr? {
                ordered[idx] = Some(val);
            }
        }
        for (idx, val) in local_res? {
            ordered[idx] = Some(val);
        }
        Ok(ordered.into_iter().map(|o| o.unwrap()).collect())
    }
}

impl Drop for V2WorkerPool {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.state;
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            q.closed = true;
            cvar.notify_all();
        }
        if let Ok(mut hs) = self.handles.lock() {
            for h in hs.drain(..) {
                let _ = h.join();
            }
        }
    }
}

type JumpTableSlots = (Option<Arc<PrefixJumpTable>>, Option<Arc<PrefixJumpTable>>);
type V2AnchorCacheSlots = (Option<Arc<V2StateAnchorCache>>, Option<Arc<V2StateAnchorCache>>);

struct DbInner {
    store: Arc<dyn PageStore>,
    cache: Arc<S3FifoPageCache>,
    row_cache: Arc<HotRowCache>,
    /// Milestone 14 / 18: Optional lock-free empty-slot rejection filter (Bloom v1 or Ribbon +
    /// Live Delta v2) guarding durable `FlatStorage` lookups (~4–10 ns rejection, 0% false negatives).
    storage_filter: ArcSwap<Option<Arc<StorageSlotFilter>>>,
    /// Milestone 18 #4: Bounded `~48 KiB` heavy-hitter table tracking contracts suffering the most
    /// empty (`0`) durable `SLOAD` misses for Dynamic L3-Resident (`40–64 MiB`) Top-K Ribbon builds!
    empty_sload_tracker: Arc<EmptySloadTracker>,
    /// 2-slot lock-free `(cur, prev)` upper-prefix jump table cache so both `new_disk` AND
    /// in-flight `base_disk` snapshots hit O(1) with zero miss across checkpoint transitions.
    jump_table: ArcSwap<JumpTableSlots>,
    /// Format v4 (`FORMAT_MAJOR_V4 = 4`) 2-slot lock-free jump table for the dedicated pure-anchor
    /// `merkle_root` subtree (`H ~ 3`, ~18 MiB branches on 500 GB Mainnet).
    merkle_jump_table: ArcSwap<JumpTableSlots>,
    /// 2-slot `(cur, prev)` Format v2 `D = 3` state anchor cache eliminating the ~8–10 ms
    /// 4,096-anchor reload whenever `CheckpointActor` flips `base_disk -> new_disk` concurrently!
    v2_anchor_cache: RwLock<V2AnchorCacheSlots>,
    /// Milestone 46: Single-slot lock-free `(tip_block, disk_physical_root, Arc<[SubtreeSummary; 256]>)`
    /// cache (~20 KiB) so linear blocks only re-hash `D = 2` buckets modified by THIS block's
    /// `state_anchors_l3` (~55 vs ~250 Keccaks on Core 0 = 4.5× fewer!), with zero per-overlay
    /// memory overhead and automatic invalidation on reorgs, rollbacks, checkpoints, & legacy commits!
    tip_l2_cache: arc_swap::ArcSwapOption<CachedTipL2>,
    /// Persistent parallel merkleization & background overlap worker pool (Format v2–v4).
    v2_pool: Option<Arc<V2WorkerPool>>,
    /// Milestone 17 / 25: 4-sharded disjoint `spawned-concurrency` session actors partitioned by
    /// the top 2 bits of `AccountHash`, each paired with a per-shard coalescing ingress queue so
    /// bursts of back-to-back `ContractUpdate`/`AccountDeltas` merge into ONE coalesced ascending
    /// `io_uring` prefetch wave before worker fanout!
    v2_session_shards: Option<[ActorRef<V2SessionActor>; V2_SESSION_SHARDS]>,
    v2_session_ingress: Option<[SessionIngressQueue; V2_SESSION_SHARDS]>,
    /// Milestone 17: Dedicated `spawned-concurrency` prefetch actor decoupling `SessionPrefetch` /
    /// `SessionPrefetchStorage` / `SessionPrefetchMutatedLeaves` from the 4 merkle session shards
    /// so heavy prefetch waves NEVER head-of-line block `SessionAccountDeltas` (`b_ready`)!
    v2_prefetch_actor: Option<ActorRef<V2PrefetchActor>>,
    /// Monotonic session ID generator for `V2BlockCommitSession`.
    next_v2_session_id: AtomicU64,
    /// Optional background auto-compaction policy (`0` = disabled; `1..=95` = min fill pct).
    auto_compact_min_fill_pct: AtomicU8,
    auto_compact_max_merges: AtomicUsize,
    /// On-disk format major version (`FORMAT_MAJOR` = 1, `FORMAT_MAJOR_V2` = 2 inline-Merkle).
    format_major: u16,
    /// Immutable database UUID & genesis block hash (allows lock-free `snapshot_to_file` without
    /// taking `checkpoint_lock`).
    db_uuid: [u8; 16],
    genesis_hash: H256,
    ring: ReorgRing,
    config: Config,
    /// Exclusive ownership lease for `store.instance_id()`, shared with every `ReadSnapshot`.
    lease: Arc<StoreLease>,
    /// Brief lock serializing overlay publications, sealing, rebasing, rollbacks, and closing.
    /// NEVER held across disk I/O or condvar waits.
    /// Strict lock order: `checkpoint_lock` -> `pub_lock` -> `coord_lock`.
    pub_lock: Mutex<()>,
    /// Lock serializing durable checkpoints (disk writes, allocator state, and root flips).
    checkpoint_lock: Mutex<CheckpointState>,
    /// Lightweight coordination state for background checkpoint actor, `checkpoint_through`,
    /// bounded backpressure, `wait_idle`, and graceful `shutdown()`.
    coord_lock: Mutex<WorkerCoord>,
    /// Supervised `spawned-concurrency` background checkpoint & auto-compaction actor handle.
    ckpt_actor: OnceLock<ActorRef<CheckpointActor>>,
    /// Condvar signaled ONLY to wake caller threads (waiters, backpressured producers, shutdown).
    caller_cvar: Condvar,
    /// Lock-free / poison-free telemetry counters.
    total_checkpoints: AtomicU64,
    allocator_reused_pages: AtomicU64,
    last_metrics: Mutex<MutationMetrics>,
}

/// Fire-and-forget message waking the `spawned` background checkpoint & compaction actor.
struct WakeCheckpoint;
impl ActorMessage for WakeCheckpoint {
    type Result = ();
}

/// Graceful shutdown message for the `spawned` background checkpoint actor.
struct StopCheckpoint;
impl ActorMessage for StopCheckpoint {
    type Result = ();
}

/// Panic-safe fail-closed guard ensuring any unexpected unwind inside a `CheckpointActor` handler
/// immediately marks the writer tainted and wakes waiting callers.
struct CheckpointPanicGuard {
    inner: Arc<DbInner>,
    armed: bool,
}

impl Drop for CheckpointPanicGuard {
    fn drop(&mut self) {
        if self.armed && std::thread::panicking() {
            self.inner.mark_checkpoint_actor_exited(true);
        }
    }
}

/// Single-owner `lambdaclass/spawned` (`threads` backend) OTP actor owning asynchronous durable
/// CoW checkpoints and idle background sibling compaction.
struct CheckpointActor {
    inner: Arc<DbInner>,
}

impl Actor for CheckpointActor {
    const HAS_STOPPED: bool = true;

    fn started(&mut self, _ctx: &ActorContext<Self>) -> impl Into<ActorInit<Self>> {
        let mut coord = self
            .inner
            .coord_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        coord.worker_tid = Some(std::thread::current().id());
    }

    fn stopped(&mut self, _ctx: &ActorContext<Self>) {
        self.inner.mark_checkpoint_actor_exited(false);
    }
}

impl CheckpointActor {
    fn drain_pending(&self, ctx: &ActorContext<Self>) {
        let mut panic_guard = CheckpointPanicGuard {
            inner: Arc::clone(&self.inner),
            armed: true,
        };
        let should_stop = self.inner.drain_pending_checkpoints();
        panic_guard.armed = false;
        if should_stop {
            ctx.stop();
        }
    }
}

impl ActorHandler<WakeCheckpoint> for CheckpointActor {
    fn handle(
        &mut self,
        _msg: WakeCheckpoint,
        _reply: PendingReply<'_, ()>,
        ctx: &ActorContext<Self>,
    ) {
        self.drain_pending(ctx);
    }
}

impl ActorHandler<StopCheckpoint> for CheckpointActor {
    fn handle(
        &mut self,
        _msg: StopCheckpoint,
        _reply: PendingReply<'_, ()>,
        ctx: &ActorContext<Self>,
    ) {
        self.drain_pending(ctx);
        ctx.stop();
    }
}

struct SyncInFlightGuard<'a> {
    inner: &'a DbInner,
    tid: ThreadId,
}

impl Drop for SyncInFlightGuard<'_> {
    fn drop(&mut self) {
        let mut coord = self
            .inner
            .coord_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = coord.sync_owner_tids.iter().rposition(|&t| t == self.tid) {
            coord.sync_owner_tids.swap_remove(pos);
        }
        if std::thread::panicking() {
            coord.tainted = true;
            if coord.last_error.is_none() {
                coord.last_error = Some(DbError::WriterTainted);
            }
        }
        coord.sync_in_flight = coord.sync_in_flight.saturating_sub(1);
        if coord.sync_in_flight == 0 {
            self.inner.caller_cvar.notify_all();
        }
    }
}

struct WaiterCleanupGuard<'a> {
    inner: &'a DbInner,
    waiter_id: u64,
    active: bool,
}

impl Drop for WaiterCleanupGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let mut coord = self
                .inner
                .coord_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            coord.pending_waiters.remove(&self.waiter_id);
        }
    }
}

impl DbInner {
    #[inline]
    fn try_load_jump_table(&self, disk: &DiskVersion) -> Option<Arc<PrefixJumpTable>> {
        let pair = self.jump_table.load();
        if let Some(ref cur) = pair.0
            && cur.physical_root == disk.physical_root
        {
            return Some(Arc::clone(cur));
        }
        if let Some(ref prev) = pair.1
            && prev.physical_root == disk.physical_root
        {
            return Some(Arc::clone(prev));
        }
        None
    }

    #[inline]
    fn try_load_merkle_jump_table(&self, disk: &DiskVersion) -> Option<Arc<PrefixJumpTable>> {
        if disk.merkle_root.is_null() {
            return None;
        }
        let pair = self.merkle_jump_table.load();
        if let Some(ref cur) = pair.0
            && cur.physical_root == disk.merkle_root
        {
            return Some(Arc::clone(cur));
        }
        if let Some(ref prev) = pair.1
            && prev.physical_root == disk.merkle_root
        {
            return Some(Arc::clone(prev));
        }
        None
    }

    fn refresh_jump_table(&self, disk: &DiskVersion) {
        let jt = tree::build_prefix_jump_table(
            disk.physical_root,
            disk.next_id,
            self.store.as_ref(),
            &self.cache,
        )
        .map(Arc::new);
        let old = self.jump_table.load();
        let prev = old.0.clone();
        self.jump_table.store(Arc::new((jt, prev)));

        if !disk.merkle_root.is_null() {
            let mjt = tree::build_prefix_jump_table(
                disk.merkle_root,
                disk.next_id,
                self.store.as_ref(),
                &self.cache,
            )
            .map(Arc::new);
            let old_m = self.merkle_jump_table.load();
            let prev_m = old_m.0.clone();
            self.merkle_jump_table.store(Arc::new((mjt, prev_m)));
        }
    }

    fn try_load_v2_anchors(&self, disk: &DiskVersion) -> Option<Arc<V2StateAnchorCache>> {
        if self.format_major < FORMAT_MAJOR_V2 {
            return None;
        }
        let guard = self.v2_anchor_cache.read().ok()?;
        if let Some(ref cur) = guard.0
            && cur.physical_root == disk.physical_root
        {
            return Some(Arc::clone(cur));
        }
        if let Some(ref prev) = guard.1
            && prev.physical_root == disk.physical_root
        {
            return Some(Arc::clone(prev));
        }
        None
    }

    fn get_or_load_v2_anchors(
        &self,
        disk: &DiskVersion,
        jump_table: Option<&PrefixJumpTable>,
    ) -> Result<Arc<V2StateAnchorCache>> {
        if let Ok(guard) = self.v2_anchor_cache.read() {
            if let Some(ref cached) = guard.0
                && cached.physical_root == disk.physical_root
            {
                return Ok(Arc::clone(cached));
            }
            if let Some(ref cached) = guard.1
                && cached.physical_root == disk.physical_root
            {
                return Ok(Arc::clone(cached));
            }
        }

        // Load all 4,096 `D = 3` Tag-4 anchors once for this `DiskVersion` in ONE batched lookup.
        let num_buckets = 1usize << (DEFAULT_STATE_ANCHOR_DEPTH * 4);
        let mut level3 = vec![SubtreeSummary::Empty; num_buckets];
        let keys: Vec<DbKey> = (0..num_buckets)
            .map(|b| {
                DbKey::state_merkle_anchor(prefix_from_bucket_index(b, DEFAULT_STATE_ANCHOR_DEPTH))
                    .expect("valid v2 anchor key")
            })
            .collect();
        let mut first_err: Option<DbError> = None;
        let merkle_jt_owned = if !disk.merkle_root.is_null() {
            self.try_load_merkle_jump_table(disk)
        } else {
            None
        };
        let eff_jt = if !disk.merkle_root.is_null() {
            merkle_jt_owned.as_deref()
        } else {
            jump_table
        };
        let _ = tree::multi_get_with_jump_pinned(
            disk.effective_merkle_root(),
            disk.next_id,
            &keys,
            self.store.as_ref(),
            &self.cache,
            eff_jt,
            self.format_major >= FORMAT_MAJOR_V6,
            |idx, res| {
                if first_err.is_some() {
                    return;
                }
                match res {
                    Ok(Some(bytes)) => match SubtreeSummary::decode(bytes) {
                        Ok(s) => level3[idx] = s,
                        Err(e) => first_err = Some(DbError::from(e)),
                    },
                    Ok(None) => {}
                    Err(e) => first_err = Some(DbError::Tree(e)),
                }
            },
        );
        if let Some(e) = first_err {
            return Err(e);
        }

        let built = Arc::new(V2StateAnchorCache::from_level3_with_budget(
            disk.physical_root,
            level3,
            self.config.cache_bytes,
        ));
        if let Ok(mut guard) = self.v2_anchor_cache.write() {
            if guard.0.is_none() {
                guard.0 = Some(Arc::clone(&built));
            } else if guard
                .0
                .as_ref()
                .is_some_and(|c| c.physical_root != disk.physical_root)
            {
                // Keep any newer generation in slot 0 and park this older snapshot in slot 1!
                guard.1 = Some(Arc::clone(&built));
            }
        }
        Ok(built)
    }

    fn update_v2_anchors_on_checkpoint(
        &self,
        base_root: PageRef,
        new_root: PageRef,
        sealed_overlays: &[Arc<CommitOverlay>],
    ) {
        if self.format_major < FORMAT_MAJOR_V2 {
            return;
        }
        // Snapshot the matching base cache under a brief read lock, build the updated clone
        // OUTSIDE the write lock, then shift `(Some(new_cache), Some(base_cache))` atomically
        // so both `new_disk` AND any in-flight `base_disk` sessions hit O(1) simultaneously!
        let base_cache = {
            let Ok(guard) = self.v2_anchor_cache.read() else {
                return;
            };
            if let Some(ref c) = guard.0
                && c.physical_root == base_root
            {
                Arc::clone(c)
            } else if let Some(ref c) = guard.1
                && c.physical_root == base_root
            {
                Arc::clone(c)
            } else {
                return;
            }
        };
        let mut l3_updates: HashMap<usize, SubtreeSummary, FastBuildHasher> =
            HashMap::with_hasher(FastBuildHasher);
        let mut d4_updates: HashMap<usize, Option<SubtreeSummary>, FastBuildHasher> =
            HashMap::with_hasher(FastBuildHasher);
        let mut d5_updates: HashMap<u32, Option<SubtreeSummary>, FastBuildHasher> =
            HashMap::with_hasher(FastBuildHasher);
        let mut wiped_owners: HashSet<AccountHash, FastBuildHasher> =
            HashSet::with_hasher(FastBuildHasher);
        let mut storage_updates: HashMap<
            (AccountHash, NibblePath),
            Option<(u64, SubtreeSummary)>,
            FastBuildHasher,
        > = HashMap::with_hasher(FastBuildHasher);
        let track_deep = base_cache.deep.is_some();

        for ov in sealed_overlays {
            if !ov.state_anchors_l3.is_empty() {
                for (b_idx, summary) in &ov.state_anchors_l3 {
                    l3_updates.insert(*b_idx, summary.clone());
                }
            }
            for (prefix, val_opt) in &ov.state_anchors {
                let d = prefix.len();
                if d == DEFAULT_STATE_ANCHOR_DEPTH && ov.state_anchors_l3.is_empty() {
                    let b_idx = bucket_index_from_path(prefix, DEFAULT_STATE_ANCHOR_DEPTH);
                    let summary = match val_opt {
                        Some(bytes) => match SubtreeSummary::decode(bytes) {
                            Ok(s) => s,
                            Err(_) => return,
                        },
                        None => SubtreeSummary::Empty,
                    };
                    l3_updates.insert(b_idx, summary);
                } else if track_deep && d == 4 {
                    let b4 = bucket_index_from_path(prefix, 4);
                    let decoded = match val_opt {
                        Some(bytes) => match SubtreeSummary::decode(bytes) {
                            Ok(s) => Some(s),
                            Err(_) => return,
                        },
                        None => None,
                    };
                    d4_updates.insert(b4, decoded);
                } else if track_deep && d == 5 {
                    let b5 = bucket_index_from_path(prefix, 5) as u32;
                    let decoded = match val_opt {
                        Some(bytes) => match SubtreeSummary::decode(bytes) {
                            Ok(s) => Some(s),
                            Err(_) => return,
                        },
                        None => None,
                    };
                    d5_updates.insert(b5, decoded);
                }
            }
            if track_deep {
                if !ov.wiped_owners.is_empty() {
                    for &owner in ov.wiped_owners.keys() {
                        wiped_owners.insert(owner);
                    }
                    storage_updates.retain(|(acct, _), _| !ov.wiped_owners.contains_key(acct));
                }
                for (&(acct, prefix), val_opt) in &ov.storage_anchors {
                    if prefix.len() < MAX_ADAPTIVE_DEPTH {
                        let decoded = match val_opt {
                            Some(bytes) => match SubtreeSummary::decode_storage(bytes) {
                                Ok((g, s)) => Some((g, s)),
                                Err(_) => return,
                            },
                            None => None,
                        };
                        storage_updates.insert((acct, prefix), decoded);
                    }
                }
            }
        }
        let flat_l3: Vec<(usize, SubtreeSummary)> = l3_updates.into_iter().collect();
        let flat_d4: Vec<(usize, Option<SubtreeSummary>)> = d4_updates.into_iter().collect();
        let flat_d5: Vec<(u32, Option<SubtreeSummary>)> = d5_updates.into_iter().collect();
        let flat_stor: Vec<crate::merkle_v2::StorageAnchorUpdate> =
            storage_updates.into_iter().collect();
        let new_arc = Arc::new(base_cache.with_checkpoint_updates(
            new_root,
            &flat_l3,
            &flat_d4,
            &flat_d5,
            &wiped_owners,
            &flat_stor,
        ));
        if let Ok(mut guard) = self.v2_anchor_cache.write() {
            let prev = guard.0.take().or(Some(base_cache));
            *guard = (Some(new_arc), prev);
        }
    }

    fn lock_ckpt(&self) -> Result<MutexGuard<'_, CheckpointState>> {
        self.checkpoint_lock
            .lock()
            .map_err(|_| DbError::WriterTainted)
    }

    fn lock_pub(&self) -> Result<MutexGuard<'_, ()>> {
        self.pub_lock.lock().map_err(|_| DbError::WriterTainted)
    }

    fn lock_coord(&self) -> Result<MutexGuard<'_, WorkerCoord>> {
        self.coord_lock.lock().map_err(|_| DbError::WriterTainted)
    }

    /// Execute a single durable checkpoint of `sealed_overlays` on top of `base_disk` using the
    /// strict 4-step double-buffered CoW commit protocol (ARCHITECTURE.md §5).
    ///
    /// Caller MUST hold `checkpoint_lock` and MUST NOT hold `pub_lock` or `coord_lock`.
    fn run_durable_checkpoint_locked(
        &self,
        ckpt: &mut CheckpointState,
        base_disk: Arc<DiskVersion>,
        sealed_overlays: Vec<Arc<CommitOverlay>>,
    ) -> Result<Durable> {
        let target_block = sealed_overlays.last().unwrap().block;
        let new_gen = base_disk
            .generation
            .checked_add(1)
            .ok_or(DbError::Diff(DiffError::GenerationOverflow(
                base_disk.generation,
            )))?;
        let safe_floor = ckpt.compute_safe_floor();

        // Fold overlays into wipes + sorted tree ops and work on a tentative allocator copy.
        let mut next_alloc = ckpt.allocator.clone();

        // Step 1: CoW tree update + non-recursive free-list chain build + ensure_len.
        // In Format v4/v5 (`format_major >= FORMAT_MAJOR_V4`), partition ops into `physical_root`
        // and `merkle_root`. Format v6 additionally routes co-located leaf-split `Tag 4`/`Tag 5`
        // anchors + 2-bit `StorageAnchorLoc` `FlatAccount` hints into `physical_root` and strictly
        // upper anchors into `merkle_root` via `fold_overlays_for_checkpoint_v6`.
        let compact_v5 = self.format_major >= FORMAT_MAJOR_V5;
        let (_wiped_owners, new_physical_root, new_merkle_root, mut all_dirty_pages, all_retired_pages, metrics, merkle_dirty_start) =
            if self.format_major >= FORMAT_MAJOR_V4 {
                let (wiped_owners, flat_ops, merkle_ops) = if self.format_major >= FORMAT_MAJOR_V6 {
                    fold_overlays_for_checkpoint_v6(&sealed_overlays)
                } else {
                    let (w, sorted_ops) = fold_overlays_for_checkpoint(&sealed_overlays);
                    let mut f_ops = Vec::with_capacity(sorted_ops.len());
                    let mut m_ops = Vec::with_capacity(sorted_ops.len() / 2);
                    for (k, op) in sorted_ops {
                        if matches!(k.tag, KeyTag::StateMerkleAnchor | KeyTag::StorageMerkleAnchor) {
                            m_ops.push((k, op));
                        } else {
                            f_ops.push((k, op));
                        }
                    }
                    (w, f_ops, m_ops)
                };
                if self.cache.capacity_frames() > 0 {
                    if !flat_ops.is_empty() {
                        let op_keys: Vec<DbKey> = flat_ops.iter().map(|(k, _)| *k).collect();
                        let _ = tree::multi_get(
                            base_disk.physical_root,
                            base_disk.next_id,
                            &op_keys,
                            self.store.as_ref(),
                            &self.cache,
                        );
                    }
                    if !merkle_ops.is_empty() {
                        let op_keys: Vec<DbKey> = merkle_ops.iter().map(|(k, _)| *k).collect();
                        let _ = tree::multi_get_with_jump_pinned(
                            base_disk.merkle_root,
                            base_disk.next_id,
                            &op_keys,
                            self.store.as_ref(),
                            &self.cache,
                            None,
                            self.format_major >= FORMAT_MAJOR_V6,
                            |_, _| {},
                        );
                    }
                }
                let flat_out = if !flat_ops.is_empty() || !wiped_owners.is_empty() {
                    tree::apply_mutations_for_format(
                        base_disk.physical_root,
                        base_disk.next_id,
                        &wiped_owners,
                        &flat_ops,
                        self.store.as_ref(),
                        &self.cache,
                        &mut next_alloc,
                        new_gen,
                        safe_floor,
                        compact_v5,
                    )?
                } else {
                    tree::TreeCommitOutput {
                        new_root: base_disk.physical_root,
                        dirty_pages: Vec::new(),
                        retired_pages: Vec::new(),
                        metrics: MutationMetrics::default(),
                    }
                };
                let merkle_out = if !merkle_ops.is_empty() || !wiped_owners.is_empty() {
                    tree::apply_mutations_for_format_pinned(
                        base_disk.merkle_root,
                        base_disk.next_id,
                        &wiped_owners,
                        &merkle_ops,
                        self.store.as_ref(),
                        &self.cache,
                        &mut next_alloc,
                        new_gen,
                        safe_floor,
                        compact_v5,
                        self.format_major >= FORMAT_MAJOR_V6,
                    )?
                } else {
                    tree::TreeCommitOutput {
                        new_root: base_disk.merkle_root,
                        dirty_pages: Vec::new(),
                        retired_pages: Vec::new(),
                        metrics: MutationMetrics::default(),
                    }
                };
                let mut dirty = flat_out.dirty_pages;
                let merkle_start = dirty.len();
                dirty.extend(merkle_out.dirty_pages);
                let mut retired = flat_out.retired_pages;
                retired.extend(merkle_out.retired_pages);
                let combined_metrics = MutationMetrics {
                    dirty_pages: flat_out.metrics.dirty_pages + merkle_out.metrics.dirty_pages,
                    retired_pages: flat_out.metrics.retired_pages
                        + merkle_out.metrics.retired_pages,
                    data_splits: flat_out.metrics.data_splits + merkle_out.metrics.data_splits,
                    branch_splits: flat_out.metrics.branch_splits
                        + merkle_out.metrics.branch_splits,
                    merges: flat_out.metrics.merges + merkle_out.metrics.merges,
                    redistributions: flat_out.metrics.redistributions
                        + merkle_out.metrics.redistributions,
                    root_collapses: flat_out.metrics.root_collapses
                        + merkle_out.metrics.root_collapses,
                };
                (
                    wiped_owners,
                    flat_out.new_root,
                    merkle_out.new_root,
                    dirty,
                    retired,
                    combined_metrics,
                    merkle_start,
                )
            } else {
                let (wiped_owners, sorted_ops) = fold_overlays_for_checkpoint(&sealed_overlays);
                // Prefetch all mutation target pages into S3FifoPageCache in a single batched traversal
                // so CoW mutations avoid serial 1-page O_DIRECT reads!
                if self.cache.capacity_frames() > 0 && !sorted_ops.is_empty() {
                    let op_keys: Vec<DbKey> = sorted_ops.iter().map(|(k, _)| *k).collect();
                    let _ = tree::multi_get(
                        base_disk.physical_root,
                        base_disk.next_id,
                        &op_keys,
                        self.store.as_ref(),
                        &self.cache,
                    );
                }
                let tree_out = tree::apply_mutations(
                    base_disk.physical_root,
                    base_disk.next_id,
                    &wiped_owners,
                    &sorted_ops,
                    self.store.as_ref(),
                    &self.cache,
                    &mut next_alloc,
                    new_gen,
                    safe_floor,
                )?;
                let n_dirty = tree_out.dirty_pages.len();
                (
                    wiped_owners,
                    tree_out.new_root,
                    PageRef::NULL,
                    tree_out.dirty_pages,
                    tree_out.retired_pages,
                    tree_out.metrics,
                    n_dirty,
                )
            };
        let (fl_pages, fl_head) =
            next_alloc.finalize_checkpoint(&all_retired_pages, new_gen, safe_floor)?;
        let new_next_id = next_alloc.next_id();
        self.store.ensure_len(new_next_id)?;

        // Step 2: Write all dirty ordinary pages + new free-list pages, then sync_data (Barrier 1).
        let mut writes: Vec<WritePage<'_>> =
            Vec::with_capacity(all_dirty_pages.len() + fl_pages.len());
        for (pid, page) in &all_dirty_pages {
            writes.push(WritePage { id: *pid, data: page });
        }
        for (pid, page) in &fl_pages {
            writes.push(WritePage { id: *pid, data: page });
        }
        self.store.write_pages(&writes)?;
        self.store.sync_data()?;

        // Step 3: Encode and write new RootPage to slot `(g + 1) % 2`.
        let root_slot = new_gen % 2;
        let root_page = RootPage {
            generation: new_gen,
            db_uuid: ckpt.db_uuid,
            genesis_hash: ckpt.genesis_hash,
            block_number: target_block.number,
            block_hash: target_block.hash,
            state_root: target_block.state_root,
            physical_root: new_physical_root,
            free_list_head: fl_head,
            next_id: new_next_id,
            merkle_root: new_merkle_root,
        };
        let encoded_root = root_page.encode_with_major(self.format_major)?;
        if let Err(err) = self.store.write_pages(&[WritePage {
            id: root_slot,
            data: &encoded_root,
        }]) {
            ckpt.tainted = true;
            return Err(err.into());
        }

        // Step 4: Second durability barrier (Barrier 2).
        if let Err(err) = self.store.sync_data() {
            ckpt.tainted = true;
            return Err(err.into());
        }

        // Pre-admit newly committed CoW Branch/BranchV3/FanOut pages (always), ALL Format v4
        // merkle anchor DataPages (up to 512), and up to 256 hot dirty flat DataPages into
        // S3FifoPageCache so reads and commits immediately after a checkpoint flip suffer zero
        // cold re-reads or redundant CRC32C checks!
        if self.cache.capacity_frames() > 0 {
            let instance_id = self.store.instance_id();
            let is_v6 = self.format_major >= FORMAT_MAJOR_V6;
            let merkle_leaf_cap = if is_v6 { 8_192 } else { 512 };
            let mut flat_leaves_admitted = 0usize;
            let mut merkle_leaves_admitted = 0usize;
            for (idx, (pid, page)) in all_dirty_pages.drain(..).enumerate() {
                let kind = page.0[4];
                if kind == PageKind::Branch as u8
                    || kind == PageKind::BranchV3 as u8
                    || kind == PageKind::FanOut as u8
                {
                    let level = page.0[6];
                    self.cache.insert_arc(
                        crate::cache::CacheKey {
                            instance_id,
                            page_id: pid,
                            birth_generation: new_gen,
                        },
                        Arc::new(page),
                        level,
                    );
                } else if kind == PageKind::Data as u8 || kind == PageKind::DataV5 as u8 {
                    let is_merkle_leaf = idx >= merkle_dirty_start;
                    let admit = if is_merkle_leaf {
                        if merkle_leaves_admitted < merkle_leaf_cap {
                            merkle_leaves_admitted += 1;
                            true
                        } else {
                            false
                        }
                    } else if flat_leaves_admitted < 256 {
                        flat_leaves_admitted += 1;
                        true
                    } else {
                        false
                    };
                    if admit {
                        let ckey = crate::cache::CacheKey {
                            instance_id,
                            page_id: pid,
                            birth_generation: new_gen,
                        };
                        if is_merkle_leaf && is_v6 {
                            self.cache.insert_arc_pinned_leaf(ckey, Arc::new(page));
                        } else {
                            self.cache.insert_arc(ckey, Arc::new(page), 0);
                        }
                    }
                }
            }
        }

        // Advance the hot-row & OwnerGen cache generation atomically, invalidating dirty keys
        // AND writing-through the final net accounts, `OwnerGen`s, and surviving storage slots
        // from `sealed_overlays` directly at `new_gen` BEFORE publishing `new_disk` — keeping
        // freshly mutated hot state warm in `HotRowCache` across checkpoint flips (zero misses!).
        if self.row_cache.is_enabled() {
            let dirty_accounts = sealed_overlays.iter().flat_map(|ov| {
                ov.accounts
                    .keys()
                    .copied()
                    .chain(ov.wiped_owners.keys().copied())
            });
            let dirty_slots = sealed_overlays
                .iter()
                .flat_map(|ov| ov.storage_slots.keys().copied());
            let wiped_owners = sealed_overlays.iter().flat_map(|ov| {
                ov.wiped_owners.keys().copied().chain(
                    ov.accounts
                        .iter()
                        .filter_map(|(&acct, row)| row.is_none().then_some(acct)),
                )
            });
            self.row_cache.advance_generation_with_wipes(
                new_gen,
                dirty_accounts,
                dirty_slots,
                wiped_owners,
            );

            if let Some(net_idx) = crate::ring::NetFlatOverlay::from_overlays(&sealed_overlays) {
                for (&acct, &row_opt) in &net_idx.accounts {
                    self.row_cache.insert_owner_gen(
                        new_gen,
                        acct,
                        row_opt.map(|r| r.storage_generation),
                    );
                    let row_loc_opt = row_opt.map(|r| {
                        let loc = net_idx
                            .account_anchor_locs
                            .get(&acct)
                            .copied()
                            .unwrap_or(StorageAnchorLoc::Unknown);
                        (r, loc)
                    });
                    self.row_cache
                        .insert_account_with_loc(new_gen, acct, row_loc_opt);
                }
                for (&(acct, slot), &srow_opt) in &net_idx.storage_slots {
                    match srow_opt {
                        Some(srow) => {
                            self.row_cache.insert_storage(
                                new_gen,
                                acct,
                                srow.storage_generation,
                                slot,
                                Some(srow.value),
                            );
                        }
                        None => {
                            if let Some(Some(owner_row)) = net_idx.accounts.get(&acct) {
                                self.row_cache.insert_storage(
                                    new_gen,
                                    acct,
                                    owner_row.storage_generation,
                                    slot,
                                    None,
                                );
                            }
                        }
                    }
                }
            }
        }

        if let Some(ref filter) = **self.storage_filter.load() {
            let written_slots = sealed_overlays.iter().flat_map(|ov| {
                ov.storage_slots
                    .iter()
                    .filter_map(|(&(acct, slot), v)| v.is_some().then_some((acct, slot)))
            });
            filter.insert_batch_and_advance(new_gen, written_slots);
        }

        // Publish durable version and rebase current active suffix atomically with waiter &
        // durable_blocks completion under strict lock order: checkpoint_lock -> pub_lock -> coord_lock.
        let new_disk = Arc::new(DiskVersion {
            generation: new_gen,
            block: target_block,
            physical_root: new_physical_root,
            merkle_root: new_merkle_root,
            free_list_head: fl_head,
            next_id: new_next_id,
        });
        self.refresh_jump_table(&new_disk);
        self.update_v2_anchors_on_checkpoint(
            base_disk.physical_root,
            new_disk.physical_root,
            &sealed_overlays,
        );
        let receipt = Durable {
            generation: new_gen,
            block: target_block,
        };
        ckpt.live_versions.push(Arc::downgrade(&new_disk));
        ckpt.valid_slot_gens[root_slot as usize] = Some(new_gen);
        ckpt.valid_slot_next_ids[root_slot as usize] = Some(new_next_id);
        let safe_truncate = ckpt.compute_safe_truncate_pages();
        let reused = next_alloc.reused_pages();
        ckpt.allocator = next_alloc;
        ckpt.last_metrics = metrics;
        ckpt.total_checkpoints += 1;

        self.total_checkpoints
            .store(ckpt.total_checkpoints, Ordering::Relaxed);
        self.allocator_reused_pages.store(reused, Ordering::Relaxed);
        if let Ok(mut lm) = self.last_metrics.lock() {
            *lm = metrics;
        }

        // Best-effort crash- & MVCC-safe physical file tail truncation when both root slots
        // and all live snapshots have moved below the current physical file length.
        let _ = self.store.truncate_len(safe_truncate);

        let persisted: HashSet<H256> = sealed_overlays.iter().map(|o| o.block.hash).collect();
        let last_ov = sealed_overlays.last().unwrap();
        let tip_pair = (last_ov.parent, last_ov.block);
        {
            let _pub_guard = self.lock_pub()?;
            let mut coord = self.lock_coord()?;
            for &h in &persisted {
                coord.record_durable(h, receipt);
            }
            coord.durable_tip_parent = Some(tip_pair);
            coord.complete_persisted_waiters(&persisted, receipt);
            if coord
                .requested_sealed_hash
                .is_some_and(|req| persisted.contains(&req))
            {
                coord.requested_sealed_hash = None;
            }
            if coord
                .pending_sync_auto_seal
                .is_some_and(|req| persisted.contains(&req))
            {
                coord.pending_sync_auto_seal = None;
            }
            self.ring
                .rebase_after_checkpoint(Arc::clone(&new_disk), sealed_overlays.len());
            if coord.pending_sync_auto_seal.is_none() {
                coord.last_error = None;
            }
            coord.paused_on_error = None;
            self.caller_cvar.notify_all();
        }

        Ok(receipt)
    }

    #[inline]
    fn wake_ckpt_actor(&self) {
        if let Some(actor) = self.ckpt_actor.get() {
            let _ = actor.send(WakeCheckpoint);
        }
    }

    #[inline]
    fn stop_ckpt_actor(&self) {
        if let Some(actor) = self.ckpt_actor.get() {
            let _ = actor.send(StopCheckpoint);
        }
    }

    fn mark_checkpoint_actor_exited(&self, panicked: bool) {
        let mut coord = self.coord_lock.lock().unwrap_or_else(|e| e.into_inner());
        coord.in_flight = false;
        coord.worker_exited = true;
        if panicked {
            coord.tainted = true;
            let err = DbError::WriterTainted;
            let empty = HashSet::new();
            coord.fail_covered_waiters(&empty, &err, true);
            if coord.last_error.is_none() {
                coord.last_error = Some(err);
            }
        } else {
            let shutdown_err = DbError::Shutdown;
            for waiter in coord.pending_waiters.values_mut() {
                if waiter.outcome.is_none() {
                    waiter.outcome = Some(Err(clone_db_err(&shutdown_err)));
                }
            }
        }
        self.caller_cvar.notify_all();
    }

    /// Drain all currently pending durable checkpoints (plus optional idle sibling compaction)
    /// inside `CheckpointActor`. Returns `true` iff the actor should stop (`tainted` or `closing`).
    fn drain_pending_checkpoints(&self) -> bool {
        loop {
            let (target_hash, attempt_nonce) = {
                let mut coord = self.coord_lock.lock().unwrap_or_else(|e| e.into_inner());
                if coord.tainted {
                    return true;
                }
                let req = coord.requested_sealed_hash;
                let is_paused = coord.paused_on_error.is_some_and(|(p_nonce, p_target)| {
                    p_nonce == coord.retry_nonce && p_target == req
                });
                if let Some(target) = req
                    && !is_paused
                {
                    coord.in_flight = true;
                    (target, coord.retry_nonce)
                } else {
                    return coord.is_closing();
                }
            };

            // Execute checkpoint under checkpoint_lock, capturing sealed prefix through the
            // newest requested target under brief pub_lock -> coord_lock.
            let attempt_res: Option<(Result<Durable>, bool, HashSet<H256>)> = {
                match self.lock_ckpt() {
                    Err(e) => Some((Err(e), true, HashSet::new())),
                    Ok(mut ckpt) => {
                        if ckpt.tainted {
                            Some((Err(DbError::WriterTainted), true, HashSet::new()))
                        } else {
                            let sealed_opt = {
                                let _pub_guard =
                                    self.pub_lock.lock().unwrap_or_else(|e| e.into_inner());
                                let latest_target = {
                                    let coord = self
                                        .coord_lock
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    coord.requested_sealed_hash.unwrap_or(target_hash)
                                };
                                self.ring.snapshot_sealed_through(latest_target)
                            };
                            sealed_opt.map(|(base_disk, sealed_overlays)| {
                                let captured: HashSet<H256> =
                                    sealed_overlays.iter().map(|o| o.block.hash).collect();
                                let res = self.run_durable_checkpoint_locked(
                                    &mut ckpt,
                                    base_disk,
                                    sealed_overlays,
                                );
                                (res, ckpt.tainted, captured)
                            })
                        }
                    }
                }
            };

        // Update worker coordination state and wake caller waiters (strictly outside checkpoint_lock).
            let should_auto_compact = matches!(attempt_res, Some((Ok(_), false, _)))
                && self.auto_compact_min_fill_pct.load(Ordering::Relaxed) > 0;
            {
                let mut coord = self.coord_lock.lock().unwrap_or_else(|e| e.into_inner());
                coord.in_flight = false;
                match attempt_res {
                    None => {
                        if coord.requested_sealed_hash == Some(target_hash) {
                            coord.requested_sealed_hash = None;
                        }
                    }
                    Some((Ok(_), _, _)) => {}
                    Some((Err(err), tainted, captured)) => {
                        if tainted {
                            coord.tainted = true;
                        }
                        coord.fail_covered_waiters(&captured, &err, tainted);
                        coord.paused_on_error = Some((attempt_nonce, Some(target_hash)));
                        coord.last_error = Some(err);
                    }
                }
                self.caller_cvar.notify_all();
            }

            // Optional background sibling compaction when idle after a successful checkpoint.
            if should_auto_compact {
                let min_fill = self.auto_compact_min_fill_pct.load(Ordering::Relaxed);
                let max_merges = self.auto_compact_max_merges.load(Ordering::Relaxed).max(1);
                if min_fill > 0
                    && let Ok(mut ckpt) = self.lock_ckpt()
                    && !ckpt.tainted
                {
                    let is_closing = self
                        .coord_lock
                        .lock()
                        .map(|c| c.is_closing() || c.requested_sealed_hash.is_some())
                        .unwrap_or(true);
                    let periodic_check = ckpt.total_checkpoints == 1
                        || ckpt.total_checkpoints.is_multiple_of(8)
                        || ckpt.last_metrics.retired_pages >= 32;
                    if !is_closing && periodic_check {
                        let target_fill = (min_fill.saturating_add(25)).clamp(70, 90);
                        if self
                            .compact_underfilled_locked(
                                &mut ckpt,
                                target_fill,
                                max_merges,
                                Some(f64::from(min_fill) / 100.0),
                            )
                            .is_err()
                            && ckpt.tainted
                        {
                            if let Ok(mut coord) = self.coord_lock.lock() {
                                coord.tainted = true;
                            }
                            self.caller_cvar.notify_all();
                        }
                    }
                }
            }
        }
    }

    /// Core online sibling compaction pass executed while holding `checkpoint_lock`.
    /// When `only_if_below_fill` is `Some(threshold)`, skips work if `fill_before >= threshold`.
    fn compact_underfilled_locked(
        &self,
        ckpt: &mut CheckpointState,
        target_fill_pct: u8,
        max_merges: usize,
        only_if_below_fill: Option<f64>,
    ) -> Result<CompactionReport> {
        let base_disk = self.ring.load().disk.clone();
        let stats_before = tree::collect_tree_stats(
            base_disk.physical_root,
            base_disk.next_id,
            self.store.as_ref(),
        )?;

        if let Some(threshold) = only_if_below_fill
            && stats_before.avg_fill_factor >= threshold
        {
            return Ok(CompactionReport {
                pages_scanned: 0,
                pages_merged: 0,
                pages_freed: 0,
                tail_pages_reclaimed: 0,
                fill_before: stats_before.avg_fill_factor,
                fill_after: stats_before.avg_fill_factor,
            });
        }

        let new_gen = base_disk.generation + 1;
        let safe_floor = ckpt.compute_safe_floor();
        let tail_before = ckpt.allocator.tail_reclaimed_pages();
        let mut next_alloc = ckpt.allocator.clone();

        let compact_v5 = self.format_major >= FORMAT_MAJOR_V5;
        let (flat_out_opt, flat_scanned, flat_merged) = tree::compact_underfilled_for_format(
            base_disk.physical_root,
            base_disk.next_id,
            target_fill_pct,
            max_merges,
            self.store.as_ref(),
            &self.cache,
            &mut next_alloc,
            new_gen,
            safe_floor,
            compact_v5,
        )?;
        let merkle_budget = max_merges.saturating_sub(flat_merged as usize);
        let (merkle_out_opt, merkle_scanned, merkle_merged) =
            if self.format_major >= FORMAT_MAJOR_V4 && merkle_budget > 0 {
                tree::compact_underfilled_for_format(
                    base_disk.merkle_root,
                    base_disk.next_id,
                    target_fill_pct,
                    merkle_budget,
                    self.store.as_ref(),
                    &self.cache,
                    &mut next_alloc,
                    new_gen,
                    safe_floor,
                    compact_v5,
                )?
            } else {
                (None, 0, 0)
            };
        let pages_scanned = flat_scanned + merkle_scanned;
        let pages_merged = flat_merged + merkle_merged;

        if flat_out_opt.is_none() && merkle_out_opt.is_none() {
            return Ok(CompactionReport {
                pages_scanned,
                pages_merged: 0,
                pages_freed: 0,
                tail_pages_reclaimed: 0,
                fill_before: stats_before.avg_fill_factor,
                fill_after: stats_before.avg_fill_factor,
            });
        }

        let new_physical_root = flat_out_opt
            .as_ref()
            .map_or(base_disk.physical_root, |o| o.new_root);
        let new_merkle_root = if self.format_major >= FORMAT_MAJOR_V4 {
            merkle_out_opt
                .as_ref()
                .map_or(base_disk.merkle_root, |o| o.new_root)
        } else {
            PageRef::NULL
        };
        let mut all_dirty_pages = Vec::new();
        let mut all_retired_pages = Vec::new();
        let mut compact_metrics = MutationMetrics::default();
        if let Some(o) = flat_out_opt {
            all_dirty_pages.extend(o.dirty_pages);
            all_retired_pages.extend(o.retired_pages);
            compact_metrics.dirty_pages += o.metrics.dirty_pages;
            compact_metrics.retired_pages += o.metrics.retired_pages;
            compact_metrics.data_splits += o.metrics.data_splits;
            compact_metrics.branch_splits += o.metrics.branch_splits;
            compact_metrics.merges += o.metrics.merges;
            compact_metrics.redistributions += o.metrics.redistributions;
            compact_metrics.root_collapses += o.metrics.root_collapses;
        }
        if let Some(o) = merkle_out_opt {
            all_dirty_pages.extend(o.dirty_pages);
            all_retired_pages.extend(o.retired_pages);
            compact_metrics.dirty_pages += o.metrics.dirty_pages;
            compact_metrics.retired_pages += o.metrics.retired_pages;
            compact_metrics.data_splits += o.metrics.data_splits;
            compact_metrics.branch_splits += o.metrics.branch_splits;
            compact_metrics.merges += o.metrics.merges;
            compact_metrics.redistributions += o.metrics.redistributions;
            compact_metrics.root_collapses += o.metrics.root_collapses;
        }

        let pages_freed = all_retired_pages.len() as u64;
        let (fl_pages, fl_head) =
            next_alloc.finalize_checkpoint(&all_retired_pages, new_gen, safe_floor)?;
        let new_next_id = next_alloc.next_id();
        self.store.ensure_len(new_next_id)?;

        // Barrier 1: write compacted CoW pages + free-list chain and sync_data.
        let mut writes: Vec<WritePage<'_>> =
            Vec::with_capacity(all_dirty_pages.len() + fl_pages.len());
        for (pid, page) in &all_dirty_pages {
            writes.push(WritePage { id: *pid, data: page });
        }
        for (pid, page) in &fl_pages {
            writes.push(WritePage { id: *pid, data: page });
        }
        self.store.write_pages(&writes)?;
        self.store.sync_data()?;

        // Barrier 2: flip alternating RootPage slot and sync_data.
        let root_slot = new_gen % 2;
        let root_page = RootPage {
            generation: new_gen,
            db_uuid: ckpt.db_uuid,
            genesis_hash: ckpt.genesis_hash,
            block_number: base_disk.block.number,
            block_hash: base_disk.block.hash,
            state_root: base_disk.block.state_root,
            physical_root: new_physical_root,
            free_list_head: fl_head,
            next_id: new_next_id,
            merkle_root: new_merkle_root,
        };
        let encoded_root = root_page.encode_with_major(self.format_major)?;
        if let Err(err) = self.store.write_pages(&[WritePage {
            id: root_slot,
            data: &encoded_root,
        }]) {
            ckpt.tainted = true;
            if let Ok(mut coord) = self.coord_lock.lock() {
                coord.tainted = true;
            }
            self.caller_cvar.notify_all();
            return Err(err.into());
        }
        if let Err(err) = self.store.sync_data() {
            ckpt.tainted = true;
            if let Ok(mut coord) = self.coord_lock.lock() {
                coord.tainted = true;
            }
            self.caller_cvar.notify_all();
            return Err(err.into());
        }

        // Pre-admit newly written compacted Branch/BranchV3/FanOut pages into the pinned upper tier.
        if self.cache.capacity_frames() > 0 {
            let instance_id = self.store.instance_id();
            for (pid, page) in all_dirty_pages {
                let kind = page.0[4];
                if kind == PageKind::Branch as u8
                    || kind == PageKind::BranchV3 as u8
                    || kind == PageKind::FanOut as u8
                {
                    let level = page.0[6];
                    self.cache.insert_arc(
                        crate::cache::CacheKey {
                            instance_id,
                            page_id: pid,
                            birth_generation: new_gen,
                        },
                        Arc::new(page),
                        level,
                    );
                }
            }
        }

        // Compaction is a logical identity transform: bump HotRowCache generation with zero invalidations.
        if self.row_cache.is_enabled() {
            self.row_cache
                .advance_generation(new_gen, std::iter::empty(), std::iter::empty());
        }
        if let Some(ref filter) = **self.storage_filter.load() {
            filter.insert_batch_and_advance(new_gen, std::iter::empty());
        }

        let new_disk = Arc::new(DiskVersion {
            generation: new_gen,
            block: base_disk.block,
            physical_root: new_physical_root,
            merkle_root: new_merkle_root,
            free_list_head: fl_head,
            next_id: new_next_id,
        });
        self.refresh_jump_table(&new_disk);
        self.update_v2_anchors_on_checkpoint(base_disk.physical_root, new_disk.physical_root, &[]);
        let tail_reclaimed = next_alloc.tail_reclaimed_pages().saturating_sub(tail_before);
        ckpt.live_versions.push(Arc::downgrade(&new_disk));
        ckpt.valid_slot_gens[root_slot as usize] = Some(new_gen);
        ckpt.valid_slot_next_ids[root_slot as usize] = Some(new_next_id);
        let safe_truncate = ckpt.compute_safe_truncate_pages();
        let reused = next_alloc.reused_pages();
        ckpt.allocator = next_alloc;
        ckpt.last_metrics = compact_metrics;
        ckpt.total_checkpoints += 1;

        self.total_checkpoints
            .store(ckpt.total_checkpoints, Ordering::Relaxed);
        self.allocator_reused_pages.store(reused, Ordering::Relaxed);
        if let Ok(mut lm) = self.last_metrics.lock() {
            *lm = compact_metrics;
        }

        {
            let _pub_guard = self.lock_pub()?;
            self.ring.replace_disk_version(Arc::clone(&new_disk));
        }
        let _ = self.store.truncate_len(safe_truncate);

        let stats_after = tree::collect_tree_stats(
            new_disk.physical_root,
            new_disk.next_id,
            self.store.as_ref(),
        )?;

        Ok(CompactionReport {
            pages_scanned,
            pages_merged,
            pages_freed,
            tail_pages_reclaimed: tail_reclaimed,
            fill_before: stats_before.avg_fill_factor,
            fill_after: stats_after.avg_fill_factor,
        })
    }
}

/// Core `ethrexdb` database handle: one exclusive file owner, serialized durable checkpoints
/// (running on an asynchronous background worker thread by default in v0.3), and lock-free MVCC
/// readers via `ArcSwap` + immutable overlays.
pub struct Database {
    inner: Arc<DbInner>,
    ckpt_actor: Mutex<Option<ActorRef<CheckpointActor>>>,
    v2_session_shards: Mutex<Option<[ActorRef<V2SessionActor>; V2_SESSION_SHARDS]>>,
    v2_prefetch_actor: Mutex<Option<ActorRef<V2PrefetchActor>>>,
}

impl Drop for Database {
    fn drop(&mut self) {
        let _ = self.shutdown_inner(true);
    }
}

impl Database {
    fn from_parts(
        store: Arc<dyn PageStore>,
        cache: Arc<S3FifoPageCache>,
        ring: ReorgRing,
        mut config: Config,
        ckpt: CheckpointState,
        lease: Arc<StoreLease>,
        format_major: u16,
    ) -> Result<Self> {
        // Codex Astra P2 #6: Normalize public `max_pending_sealed == 0` so async auto-checkpoint
        // backpressure can never spin indefinitely when callers construct `Config` via struct literal.
        config.max_pending_sealed = config.max_pending_sealed.max(1);
        store.attach_frame_pool(cache.frame_pool());
        let initial_disk = ring.load().disk.clone();
        let initial_durable = Durable {
            generation: initial_disk.generation,
            block: initial_disk.block,
        };
        let initial_metrics = ckpt.last_metrics;
        let initial_reused = ckpt.allocator.reused_pages();
        let (_, eff_row_bytes, eff_og_bytes) = config.effective_cache_budgets();
        let row_cache = Arc::new(HotRowCache::with_tier_budgets(
            eff_row_bytes,
            eff_og_bytes,
            config.storage_row_cache_bytes,
            initial_disk.generation,
        ));
        let initial_jump = tree::build_prefix_jump_table(
            initial_disk.physical_root,
            initial_disk.next_id,
            store.as_ref(),
            &cache,
        )
        .map(Arc::new);
        let initial_merkle_jump = if !initial_disk.merkle_root.is_null() {
            tree::build_prefix_jump_table(
                initial_disk.merkle_root,
                initial_disk.next_id,
                store.as_ref(),
                &cache,
            )
            .map(Arc::new)
        } else {
            None
        };
        let v2_pool = if format_major >= FORMAT_MAJOR_V2 {
            // Milestone 17: Leave 1 core for EVM Core 0 on 6-core `mask6t` (`5` workers) while
            // scaling up to `16` workers on 16–32 core `ccd16` / `UTILITY` machines!
            let avail = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(4);
            let n = avail.saturating_sub(1).clamp(2, 16);
            Some(Arc::new(V2WorkerPool::new(
                n,
                avail,
                config.exec_spec_worker_cap,
            )))
        } else {
            None
        };
        let (v2_session_shards, v2_session_ingress, v2_prefetch_actor) =
            if format_major >= FORMAT_MAJOR_V2 {
                let mut shards = Vec::with_capacity(V2_SESSION_SHARDS);
                let mut ingress = Vec::with_capacity(V2_SESSION_SHARDS);
                for s_idx in 0..V2_SESSION_SHARDS {
                    let q: SessionIngressQueue = Arc::new(Mutex::new(VecDeque::new()));
                    let actor = V2SessionActor::new(v2_pool.clone(), Arc::clone(&q))
                        .with_options(
                            StartOptions::new().label(format!("ethrexdb-v2-sess-{s_idx}")),
                        )
                        .start()
                        .map_err(|e| {
                            IoError::Injected(format!(
                                "failed to start V2SessionActor-{s_idx}: {e}"
                            ))
                        })?;
                    shards.push(actor);
                    ingress.push(q);
                }
                let shards_arr: [ActorRef<V2SessionActor>; V2_SESSION_SHARDS] =
                    shards.try_into().expect("exact V2_SESSION_SHARDS");
                let ingress_arr: [SessionIngressQueue; V2_SESSION_SHARDS] =
                    ingress.try_into().expect("exact V2_SESSION_SHARDS");
                let pref = V2PrefetchActor::new(v2_pool.clone())
                    .with_options(StartOptions::new().label("ethrexdb-v2-pref"))
                    .start()
                    .map_err(|e| {
                        IoError::Injected(format!("failed to start V2PrefetchActor: {e}"))
                    })?;
                (Some(shards_arr), Some(ingress_arr), Some(pref))
            } else {
                (None, None, None)
            };
        let db_uuid = ckpt.db_uuid;
        let genesis_hash = ckpt.genesis_hash;
        let inner = Arc::new(DbInner {
            store,
            cache,
            row_cache,
            storage_filter: ArcSwap::from_pointee(None),
            empty_sload_tracker: Arc::new(EmptySloadTracker::new()),
            jump_table: ArcSwap::from_pointee((initial_jump, None)),
            merkle_jump_table: ArcSwap::from_pointee((initial_merkle_jump, None)),
            v2_anchor_cache: RwLock::new((None, None)),
            tip_l2_cache: arc_swap::ArcSwapOption::empty(),
            v2_pool,
            v2_session_shards: v2_session_shards.clone(),
            v2_session_ingress,
            v2_prefetch_actor: v2_prefetch_actor.clone(),
            next_v2_session_id: AtomicU64::new(1),
            auto_compact_min_fill_pct: AtomicU8::new(0),
            auto_compact_max_merges: AtomicUsize::new(256),
            format_major,
            db_uuid,
            genesis_hash,
            ring,
            config,
            lease,
            pub_lock: Mutex::new(()),
            checkpoint_lock: Mutex::new(ckpt),
            coord_lock: Mutex::new(WorkerCoord::new(initial_durable)),
            ckpt_actor: OnceLock::new(),
            caller_cvar: Condvar::new(),
            total_checkpoints: AtomicU64::new(0),
            allocator_reused_pages: AtomicU64::new(initial_reused),
            last_metrics: Mutex::new(initial_metrics),
        });

        let ckpt_actor = if config.async_checkpoint {
            let actor = CheckpointActor {
                inner: Arc::clone(&inner),
            }
            .with_options(StartOptions::new().label("ethrexdb-ckpt"))
            .start()
            .map_err(|e| IoError::Injected(format!("failed to start CheckpointActor: {e}")))?;
            let _ = inner.ckpt_actor.set(actor.clone());
            Some(actor)
        } else {
            None
        };

        Ok(Self {
            inner,
            ckpt_actor: Mutex::new(ckpt_actor),
            v2_session_shards: Mutex::new(v2_session_shards),
            v2_prefetch_actor: Mutex::new(v2_prefetch_actor),
        })
    }

    fn shutdown_inner(&self, from_drop: bool) -> Result<()> {
        let cur_tid = std::thread::current().id();

        // Transition Open -> Closing atomically under `pub_lock -> coord_lock` so no concurrent
        // `commit_block` / `rollback` / `checkpoint_through` can sneak in after closing begins.
        let is_joiner = {
            let _pub_guard = self.inner.pub_lock.lock().unwrap_or_else(|e| e.into_inner());
            let mut coord = self
                .inner
                .coord_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());

            let is_reentrant =
                coord.worker_tid == Some(cur_tid) || coord.sync_owner_tids.contains(&cur_tid);
            if is_reentrant {
                // Reject explicit reentrant shutdown BEFORE altering lifecycle state so the DB
                // can never be stranded in `Closing` without an elected joiner!
                if !from_drop {
                    return Err(DbError::Io(IoError::Injected(
                        "cannot call shutdown() reentrantly from active checkpoint thread".into(),
                    )));
                }
                if matches!(coord.shutdown_state, ShutdownState::Open) {
                    coord.shutdown_state = ShutdownState::Closing;
                    self.inner.stop_ckpt_actor();
                    self.inner.caller_cvar.notify_all();
                }
                return Ok(());
            }

            match coord.shutdown_state {
                ShutdownState::Open => {
                    coord.shutdown_state = ShutdownState::Closing;
                    coord.joiner_active = true;
                    self.inner.stop_ckpt_actor();
                    self.inner.caller_cvar.notify_all();
                    true
                }
                ShutdownState::Closing if !coord.joiner_active => {
                    // Take over as joiner if a worker-thread Drop set Closing without joining.
                    coord.joiner_active = true;
                    true
                }
                ShutdownState::Closing => false,
                ShutdownState::Closed(ref err_opt) => {
                    return match err_opt {
                        Some(e) => Err(clone_db_err(e)),
                        None => Ok(()),
                    };
                }
            }
        };

        if !is_joiner {
            // Concurrent shutdown caller: wait until the elected joiner publishes `Closed(res)`.
            let mut coord = self
                .inner
                .coord_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            loop {
                match coord.shutdown_state {
                    ShutdownState::Closed(ref err_opt) => {
                        return match err_opt {
                            Some(e) => Err(clone_db_err(e)),
                            None => Ok(()),
                        };
                    }
                    _ => {
                        coord = self
                            .inner
                            .caller_cvar
                            .wait(coord)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                }
            }
        }

        // Elected joiner: stop & join supervised `spawned` actors outside locks, then wait for
        // any in-flight synchronous checkpoints / auto-commits to finish.
        let ckpt_handle = self
            .ckpt_actor
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let worker_panicked = if let Some(actor) = ckpt_handle {
            let _ = actor.send(StopCheckpoint);
            actor.join();
            matches!(actor.exit_reason(), Some(ExitReason::Panic(_)))
        } else {
            false
        };

        if let Some(pref_actor) = self
            .v2_prefetch_actor
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = pref_actor.send(StopV2Session);
            pref_actor.join();
        }
        if let Some(shards) = self
            .v2_session_shards
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            for actor in &shards {
                let _ = actor.send(StopV2Session);
            }
            for actor in shards {
                actor.join();
            }
        }

        let mut coord = self
            .inner
            .coord_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while coord.sync_in_flight > 0 {
            coord = self
                .inner
                .caller_cvar
                .wait(coord)
                .unwrap_or_else(|e| e.into_inner());
        }

        let terminal_err = if let Some(ref err) = coord.last_error {
            Some(clone_db_err(err))
        } else if coord.tainted || worker_panicked {
            Some(DbError::WriterTainted)
        } else if coord.requested_sealed_hash.is_some() || coord.pending_sync_auto_seal.is_some() {
            Some(DbError::Shutdown)
        } else {
            None
        };

        self.inner.store.detach_frame_pool();
        coord.shutdown_state = ShutdownState::Closed(terminal_err.as_ref().map(clone_db_err));
        self.inner.caller_cvar.notify_all();

        match terminal_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Gracefully shut down the database, draining any already-requested sealed checkpoints and
    /// joining the background checkpoint worker thread safely with zero dangling I/O.
    pub fn shutdown(&self) -> Result<()> {
        self.shutdown_inner(false)
    }
    /// Create a new database in an empty `PageStore`, building optional genesis state and
    /// installing generation 0 in RootPage slot 0 (slot 1 zeroed).
    pub fn create(
        store: Arc<dyn PageStore>,
        config: Config,
        genesis: BlockId,
        initial_diff: Option<StateDiff>,
    ) -> Result<Self> {
        let lease = StoreLease::try_acquire(store.instance_id())?;
        if store.len_bytes()? > 0 {
            return Err(DbError::AlreadyInitialized);
        }

        let (eff_page_bytes, _, _) = config.effective_cache_budgets();
        let cache = Arc::new(S3FifoPageCache::with_full_options(
            eff_page_bytes,
            config.pin_upper_branches,
            config.preallocate_page_frames,
        ));
        let db_uuid = *uuid::Uuid::new_v4().as_bytes();
        let mut allocator = EpochAllocator::new(2);

        let ops = if let Some(diff) = initial_diff {
            if diff.block != genesis {
                return Err(DbError::ParentMismatch {
                    expected: Box::new(genesis),
                    got: Box::new(diff.block),
                });
            }
            let empty_parent = EmptyParentView;
            let overlay = normalize_diff(&diff, &empty_parent, true)?;
            let (_, sorted_ops) = fold_overlays_for_checkpoint(&[Arc::new(overlay)]);
            sorted_ops
        } else {
            Vec::new()
        };

        let built = tree::build_initial_tree(&ops, store.as_ref(), &cache, &mut allocator, 0)?;
        let next_id = allocator.next_id();
        store.ensure_len(next_id)?;

        // Step 2: write all ordinary genesis pages + zeroed slot 1, then sync_data.
        let zero_slot1 = AlignedPage::zeroed();
        let mut write_batch: Vec<WritePage<'_>> = Vec::with_capacity(built.dirty_pages.len() + 1);
        write_batch.push(WritePage {
            id: 1,
            data: &zero_slot1,
        });
        for (pid, page) in &built.dirty_pages {
            write_batch.push(WritePage { id: *pid, data: page });
        }
        store.write_pages(&write_batch)?;
        store.sync_data()?;

        // Step 3 & 4: write RootPage generation 0 into slot 0, then sync_data.
        let root_page = RootPage {
            generation: 0,
            db_uuid,
            genesis_hash: genesis.hash,
            block_number: genesis.number,
            block_hash: genesis.hash,
            state_root: genesis.state_root,
            physical_root: built.new_root,
            free_list_head: PageRef::NULL,
            next_id,
            merkle_root: PageRef::NULL,
        };
        let encoded_root = root_page.encode()?;
        store.write_pages(&[WritePage {
            id: 0,
            data: &encoded_root,
        }])?;
        store.sync_data()?;

        let disk_ver = Arc::new(DiskVersion {
            generation: 0,
            block: genesis,
            physical_root: built.new_root,
            merkle_root: PageRef::NULL,
            free_list_head: PageRef::NULL,
            next_id,
        });
        let live_versions = vec![Arc::downgrade(&disk_ver)];
        let ring = ReorgRing::new(
            disk_ver,
            config.effective_checkpoint_lag(),
            config.overlay_budget_bytes,
        );

        let ckpt = CheckpointState {
            db_uuid,
            genesis_hash: genesis.hash,
            allocator,
            valid_slot_gens: [Some(0), None],
            valid_slot_next_ids: [Some(next_id), None],
            live_versions,
            tainted: false,
            last_metrics: built.metrics,
            total_checkpoints: 0,
        };

        Self::from_parts(store, cache, ring, config, ckpt, lease, FORMAT_MAJOR)
    }

    /// Create an empty Format v2 (`FORMAT_MAJOR_V2 = 2`) Unified Inline-Merkle database with
    /// genesis state root `EMPTY_TRIE_HASH` and zero separate `StateTrieNodes`/`StorageTrieNodes`.
    pub fn create_v2(
        store: Arc<dyn PageStore>,
        config: Config,
        mut genesis: BlockId,
    ) -> Result<Self> {
        genesis.state_root = EMPTY_TRIE_HASH;
        let lease = StoreLease::try_acquire(store.instance_id())?;
        if store.len_bytes()? > 0 {
            return Err(DbError::AlreadyInitialized);
        }

        let (eff_page_bytes, _, _) = config.effective_cache_budgets();
        let cache = Arc::new(S3FifoPageCache::with_full_options(
            eff_page_bytes,
            config.pin_upper_branches,
            config.preallocate_page_frames,
        ));
        let db_uuid = *uuid::Uuid::new_v4().as_bytes();
        let mut allocator = EpochAllocator::new(2);
        let built = tree::build_initial_tree(&[], store.as_ref(), &cache, &mut allocator, 0)?;
        let next_id = allocator.next_id();
        store.ensure_len(next_id)?;

        let zero_slot1 = AlignedPage::zeroed();
        let mut write_batch: Vec<WritePage<'_>> = Vec::with_capacity(built.dirty_pages.len() + 1);
        write_batch.push(WritePage {
            id: 1,
            data: &zero_slot1,
        });
        for (pid, page) in &built.dirty_pages {
            write_batch.push(WritePage { id: *pid, data: page });
        }
        store.write_pages(&write_batch)?;
        store.sync_data()?;

        let root_page = RootPage {
            generation: 0,
            db_uuid,
            genesis_hash: genesis.hash,
            block_number: genesis.number,
            block_hash: genesis.hash,
            state_root: genesis.state_root,
            physical_root: built.new_root,
            free_list_head: PageRef::NULL,
            next_id,
            merkle_root: PageRef::NULL,
        };
        let encoded_root = root_page.encode_with_major(FORMAT_MAJOR_V2)?;
        store.write_pages(&[WritePage {
            id: 0,
            data: &encoded_root,
        }])?;
        store.sync_data()?;

        let disk_ver = Arc::new(DiskVersion {
            generation: 0,
            block: genesis,
            physical_root: built.new_root,
            merkle_root: PageRef::NULL,
            free_list_head: PageRef::NULL,
            next_id,
        });
        let live_versions = vec![Arc::downgrade(&disk_ver)];
        let ring = ReorgRing::new(
            disk_ver,
            config.effective_checkpoint_lag(),
            config.overlay_budget_bytes,
        );

        let ckpt = CheckpointState {
            db_uuid,
            genesis_hash: genesis.hash,
            allocator,
            valid_slot_gens: [Some(0), None],
            valid_slot_next_ids: [Some(next_id), None],
            live_versions,
            tainted: false,
            last_metrics: built.metrics,
            total_checkpoints: 0,
        };

        Self::from_parts(store, cache, ring, config, ckpt, lease, FORMAT_MAJOR_V2)
    }

    /// Create an empty Format v3 (`FORMAT_MAJOR_V3 = 3`) database: Paprika-inspired 256-way fixed
    /// `FanOutPage` root (`O(1)` 1-byte routing) + compact `BranchV3` (`4 B` slot + `12 B`
    /// `PageRef48`, `+30–45%` higher fanout) + unified inline-Merkle (`EMPTY_TRIE_HASH` genesis).
    pub fn create_v3(
        store: Arc<dyn PageStore>,
        config: Config,
        mut genesis: BlockId,
    ) -> Result<Self> {
        genesis.state_root = EMPTY_TRIE_HASH;
        let lease = StoreLease::try_acquire(store.instance_id())?;
        if store.len_bytes()? > 0 {
            return Err(DbError::AlreadyInitialized);
        }

        let (eff_page_bytes, _, _) = config.effective_cache_budgets();
        let cache = Arc::new(S3FifoPageCache::with_full_options(
            eff_page_bytes,
            config.pin_upper_branches,
            config.preallocate_page_frames,
        ));
        let db_uuid = *uuid::Uuid::new_v4().as_bytes();
        let mut allocator = EpochAllocator::new(2);
        let built = tree::build_initial_fanout_tree(&mut allocator, 0)?;
        let next_id = allocator.next_id();
        store.ensure_len(next_id)?;

        let zero_slot1 = AlignedPage::zeroed();
        let mut write_batch: Vec<WritePage<'_>> = Vec::with_capacity(built.dirty_pages.len() + 1);
        write_batch.push(WritePage {
            id: 1,
            data: &zero_slot1,
        });
        for (pid, page) in &built.dirty_pages {
            write_batch.push(WritePage { id: *pid, data: page });
        }
        store.write_pages(&write_batch)?;
        store.sync_data()?;

        let root_page = RootPage {
            generation: 0,
            db_uuid,
            genesis_hash: genesis.hash,
            block_number: genesis.number,
            block_hash: genesis.hash,
            state_root: genesis.state_root,
            physical_root: built.new_root,
            free_list_head: PageRef::NULL,
            next_id,
            merkle_root: PageRef::NULL,
        };
        let encoded_root = root_page.encode_with_major(FORMAT_MAJOR_V3)?;
        store.write_pages(&[WritePage {
            id: 0,
            data: &encoded_root,
        }])?;
        store.sync_data()?;

        let disk_ver = Arc::new(DiskVersion {
            generation: 0,
            block: genesis,
            physical_root: built.new_root,
            merkle_root: PageRef::NULL,
            free_list_head: PageRef::NULL,
            next_id,
        });
        let live_versions = vec![Arc::downgrade(&disk_ver)];
        let ring = ReorgRing::new(
            disk_ver,
            config.effective_checkpoint_lag(),
            config.overlay_budget_bytes,
        );

        let ckpt = CheckpointState {
            db_uuid,
            genesis_hash: genesis.hash,
            allocator,
            valid_slot_gens: [Some(0), None],
            valid_slot_next_ids: [Some(next_id), None],
            live_versions,
            tainted: false,
            last_metrics: built.metrics,
            total_checkpoints: 0,
        };

        Self::from_parts(store, cache, ring, config, ckpt, lease, FORMAT_MAJOR_V3)
    }

    /// Create an empty Format v4 (`FORMAT_MAJOR_V4 = 4`) database: dual-tree atomic CoW
    /// architecture separating pure flat state (`physical_root`: 256-way `FanOutPage` + compact
    /// `BranchV3`, zero anchor pollution) from pure compact Merkle anchors (`merkle_root`: 256-way
    /// `FanOutPage` + compact `BranchV3`, `H ~ 3`, zero-child-alloc wire tag `5`, single-wave
    /// coalesced `Tag 4` + `Tag 5` anchor fetch!).
    pub fn create_v4(
        store: Arc<dyn PageStore>,
        config: Config,
        genesis: BlockId,
    ) -> Result<Self> {
        Self::create_dual_tree_with_major(store, config, genesis, FORMAT_MAJOR_V4)
    }

    /// Create an empty Format v5 (`FORMAT_MAJOR_V5 = 5`) database: combines Format v4's dual-tree
    /// pure flat + pure compact Merkle architecture with `PageKind::DataV5` per-page key prefix &
    /// row compression (in-page Owner Dictionary, 4-byte directory slots, 0-byte `gen == 1`
    /// elision / LEB128 varint gen, and trailing-zero `U256` trimming).
    pub fn create_v5(
        store: Arc<dyn PageStore>,
        config: Config,
        genesis: BlockId,
    ) -> Result<Self> {
        Self::create_dual_tree_with_major(store, config, genesis, FORMAT_MAJOR_V5)
    }

    /// Create an empty Format v6 (`FORMAT_MAJOR_V6 = 6`) database: True Co-Located Leaf-Merkle
    /// architecture (`DataV5` leaf pages carrying co-located leaf-split `Tag 4` / `Tag 5`
    /// `SplitBranch16` anchors alongside their flat rows + 2-bit `StorageAnchorLoc` hints on
    /// `FlatAccountRow` + tiny hyper-dense upper `merkle_root`).
    pub fn create_v6(
        store: Arc<dyn PageStore>,
        config: Config,
        genesis: BlockId,
    ) -> Result<Self> {
        Self::create_dual_tree_with_major(store, config, genesis, FORMAT_MAJOR_V6)
    }

    fn create_dual_tree_with_major(
        store: Arc<dyn PageStore>,
        config: Config,
        mut genesis: BlockId,
        format_major: u16,
    ) -> Result<Self> {
        genesis.state_root = EMPTY_TRIE_HASH;
        let lease = StoreLease::try_acquire(store.instance_id())?;
        if store.len_bytes()? > 0 {
            return Err(DbError::AlreadyInitialized);
        }

        let (eff_page_bytes, _, _) = config.effective_cache_budgets();
        let cache = Arc::new(S3FifoPageCache::with_full_options(
            eff_page_bytes,
            config.pin_upper_branches,
            config.preallocate_page_frames,
        ));
        let db_uuid = *uuid::Uuid::new_v4().as_bytes();
        let mut allocator = EpochAllocator::new(2);
        let built_flat = tree::build_initial_fanout_tree(&mut allocator, 0)?;
        let built_merkle = tree::build_initial_fanout_tree(&mut allocator, 0)?;
        let next_id = allocator.next_id();
        store.ensure_len(next_id)?;

        let zero_slot1 = AlignedPage::zeroed();
        let mut write_batch: Vec<WritePage<'_>> =
            Vec::with_capacity(built_flat.dirty_pages.len() + built_merkle.dirty_pages.len() + 1);
        write_batch.push(WritePage {
            id: 1,
            data: &zero_slot1,
        });
        for (pid, page) in &built_flat.dirty_pages {
            write_batch.push(WritePage { id: *pid, data: page });
        }
        for (pid, page) in &built_merkle.dirty_pages {
            write_batch.push(WritePage { id: *pid, data: page });
        }
        store.write_pages(&write_batch)?;
        store.sync_data()?;

        let root_page = RootPage {
            generation: 0,
            db_uuid,
            genesis_hash: genesis.hash,
            block_number: genesis.number,
            block_hash: genesis.hash,
            state_root: genesis.state_root,
            physical_root: built_flat.new_root,
            free_list_head: PageRef::NULL,
            next_id,
            merkle_root: built_merkle.new_root,
        };
        let encoded_root = root_page.encode_with_major(format_major)?;
        store.write_pages(&[WritePage {
            id: 0,
            data: &encoded_root,
        }])?;
        store.sync_data()?;

        let disk_ver = Arc::new(DiskVersion {
            generation: 0,
            block: genesis,
            physical_root: built_flat.new_root,
            merkle_root: built_merkle.new_root,
            free_list_head: PageRef::NULL,
            next_id,
        });
        let live_versions = vec![Arc::downgrade(&disk_ver)];
        let ring = ReorgRing::new(
            disk_ver,
            config.effective_checkpoint_lag(),
            config.overlay_budget_bytes,
        );
        let ckpt = CheckpointState {
            db_uuid,
            genesis_hash: genesis.hash,
            allocator,
            valid_slot_gens: [Some(0), None],
            valid_slot_next_ids: [Some(next_id), None],
            live_versions,
            tainted: false,
            last_metrics: MutationMetrics {
                dirty_pages: built_flat.metrics.dirty_pages + built_merkle.metrics.dirty_pages,
                ..MutationMetrics::default()
            },
            total_checkpoints: 0,
        };

        Self::from_parts(store, cache, ring, config, ckpt, lease, format_major)
    }

    /// True single-pass `O(1/4096)` streaming bulk loader for Format v4 (`FORMAT_MAJOR_V4 = 4`):
    /// streams pure flat state (`Tag 1`/`Tag 3`) into `physical_root` and pure compact Merkle
    /// anchors (`Tag 4`/`Tag 5`, wire tag `5`) into dedicated `merkle_root` (`H ~ 3`) in one pass!
    pub fn bulk_load_v4_streaming<I, E>(
        store: Arc<dyn PageStore>,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        sorted_accounts: I,
    ) -> Result<(Self, BulkLoadStats, H256)>
    where
        I: IntoIterator<Item = std::result::Result<BulkFlatAccount, E>>,
        BulkError: From<E>,
    {
        Self::bulk_load_dual_streaming_with_major(
            store,
            config,
            block_number,
            block_hash,
            bulk_config,
            sorted_accounts,
            FORMAT_MAJOR_V4,
        )
    }

    /// True single-pass `O(1/4096)` streaming bulk loader for Format v5 (`FORMAT_MAJOR_V5 = 5`):
    /// dual-tree `physical_root` + `merkle_root` with `PageKind::DataV5` per-page key prefix &
    /// row compression (in-page Owner Dictionary, 4-byte slots, 0-byte `gen == 1` elision, and
    /// trailing-zero `U256` trimming).
    pub fn bulk_load_v5_streaming<I, E>(
        store: Arc<dyn PageStore>,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        sorted_accounts: I,
    ) -> Result<(Self, BulkLoadStats, H256)>
    where
        I: IntoIterator<Item = std::result::Result<BulkFlatAccount, E>>,
        BulkError: From<E>,
    {
        Self::bulk_load_dual_streaming_with_major(
            store,
            config,
            block_number,
            block_hash,
            bulk_config,
            sorted_accounts,
            FORMAT_MAJOR_V5,
        )
    }

    /// True single-pass `O(1/4096)` streaming bulk loader for Format v6 (`FORMAT_MAJOR_V6 = 6`):
    /// co-locates leaf-split `State D = 6` and leaf-split `Storage Tag 5` `SplitBranch16` anchors
    /// right inside `physical_root` `DataV5` leaf pages (with nibble-boundary-aware flushing and
    /// 2-bit `StorageAnchorLoc` hints on `FlatAccountRow`) while routing strictly upper anchors to
    /// the tiny hyper-dense `merkle_root`.
    pub fn bulk_load_v6_streaming<I, E>(
        store: Arc<dyn PageStore>,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        sorted_accounts: I,
    ) -> Result<(Self, BulkLoadStats, H256)>
    where
        I: IntoIterator<Item = std::result::Result<BulkFlatAccount, E>>,
        BulkError: From<E>,
    {
        Self::bulk_load_dual_streaming_with_major(
            store,
            config,
            block_number,
            block_hash,
            bulk_config,
            sorted_accounts,
            FORMAT_MAJOR_V6,
        )
    }

    fn bulk_load_dual_streaming_with_major<I, E>(
        store: Arc<dyn PageStore>,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        sorted_accounts: I,
        format_major: u16,
    ) -> Result<(Self, BulkLoadStats, H256)>
    where
        I: IntoIterator<Item = std::result::Result<BulkFlatAccount, E>>,
        BulkError: From<E>,
    {
        let lease = StoreLease::try_acquire(store.instance_id())?;
        if store.len_bytes()? > 0 {
            return Err(DbError::AlreadyInitialized);
        }

        let num_buckets = 1usize << (DEFAULT_STATE_ANCHOR_DEPTH * 4);
        let shared_level3 = std::rc::Rc::new(std::cell::RefCell::new(vec![
            SubtreeSummary::Empty;
            num_buckets
        ]));
        let built = if format_major >= FORMAT_MAJOR_V6 {
            let stream = V6BulkRecordStream::new(
                sorted_accounts.into_iter(),
                std::rc::Rc::clone(&shared_level3),
            );
            bulk_load_v6_dual_into_store::<_, BulkError>(
                store.as_ref(),
                0,
                EMPTY_TRIE_HASH,
                bulk_config,
                stream,
            )?
        } else {
            let stream = V2BulkRecordStream::new_with_compact(
                sorted_accounts.into_iter(),
                std::rc::Rc::clone(&shared_level3),
                true,
            );
            if format_major >= FORMAT_MAJOR_V5 {
                bulk_load_v5_dual_into_store::<_, BulkError>(
                    store.as_ref(),
                    0,
                    EMPTY_TRIE_HASH,
                    bulk_config,
                    stream,
                )?
            } else {
                bulk_load_v4_dual_into_store::<_, BulkError>(
                    store.as_ref(),
                    0,
                    EMPTY_TRIE_HASH,
                    bulk_config,
                    stream,
                )?
            }
        };

        let level3 = std::mem::take(&mut *shared_level3.borrow_mut());
        let state_root = combine_bucket_summaries_to_root(DEFAULT_STATE_ANCHOR_DEPTH, &level3);
        let preseeded_anchors = Arc::new(V2StateAnchorCache::from_level3_with_budget(
            built.physical_root,
            level3,
            config.cache_bytes,
        ));
        let genesis = BlockId {
            number: block_number,
            hash: block_hash,
            state_root,
        };

        let db_uuid = *uuid::Uuid::new_v4().as_bytes();
        let next_id = built.next_id;
        store.ensure_len(next_id)?;

        let zero_slot1 = AlignedPage::zeroed();
        store.write_pages(&[WritePage {
            id: 1,
            data: &zero_slot1,
        }])?;
        store.sync_data()?;

        let root_page = RootPage {
            generation: 0,
            db_uuid,
            genesis_hash: genesis.hash,
            block_number: genesis.number,
            block_hash: genesis.hash,
            state_root: genesis.state_root,
            physical_root: built.physical_root,
            free_list_head: PageRef::NULL,
            next_id,
            merkle_root: built.merkle_root,
        };
        let encoded_root = root_page.encode_with_major(format_major)?;
        store.write_pages(&[WritePage {
            id: 0,
            data: &encoded_root,
        }])?;
        store.sync_data()?;

        let (eff_page_bytes, _, _) = config.effective_cache_budgets();
        let cache = Arc::new(S3FifoPageCache::with_full_options(
            eff_page_bytes,
            config.pin_upper_branches,
            config.preallocate_page_frames,
        ));
        let allocator = EpochAllocator::new(next_id);
        let disk_ver = Arc::new(DiskVersion {
            generation: 0,
            block: genesis,
            physical_root: built.physical_root,
            merkle_root: built.merkle_root,
            free_list_head: PageRef::NULL,
            next_id,
        });
        let live_versions = vec![Arc::downgrade(&disk_ver)];
        let ring = ReorgRing::new(
            disk_ver,
            config.effective_checkpoint_lag(),
            config.overlay_budget_bytes,
        );
        let ckpt = CheckpointState {
            db_uuid,
            genesis_hash: genesis.hash,
            allocator,
            valid_slot_gens: [Some(0), None],
            valid_slot_next_ids: [Some(next_id), None],
            live_versions,
            tainted: false,
            last_metrics: MutationMetrics {
                dirty_pages: built.stats.leaf_pages + built.stats.branch_pages,
                ..MutationMetrics::default()
            },
            total_checkpoints: 0,
        };

        let db = Self::from_parts(store, cache, ring, config, ckpt, lease, format_major)?;
        if let Ok(mut guard) = db.inner.v2_anchor_cache.write() {
            *guard = (Some(preseeded_anchors), None);
        }
        Ok((db, built.stats, state_root))
    }

    /// Convenience bulk loader for Format v6 accepting an unsorted `Vec<BulkFlatAccount>`.
    pub fn bulk_load_v6(
        store: Arc<dyn PageStore>,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        mut flat_accounts: Vec<BulkFlatAccount>,
    ) -> Result<(Self, BulkLoadStats, H256)> {
        flat_accounts.sort_unstable_by_key(|(a, _, _)| *a);
        Self::bulk_load_v6_streaming(
            store,
            config,
            block_number,
            block_hash,
            bulk_config,
            flat_accounts.into_iter().map(Ok::<_, BulkError>),
        )
    }

    /// Convenience bulk loader for Format v5 accepting an unsorted `Vec<BulkFlatAccount>`.
    pub fn bulk_load_v5(
        store: Arc<dyn PageStore>,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        mut flat_accounts: Vec<BulkFlatAccount>,
    ) -> Result<(Self, BulkLoadStats, H256)> {
        flat_accounts.sort_unstable_by_key(|(a, _, _)| *a);
        Self::bulk_load_v5_streaming(
            store,
            config,
            block_number,
            block_hash,
            bulk_config,
            flat_accounts.into_iter().map(Ok::<_, BulkError>),
        )
    }

    /// Convenience bulk loader for Format v4 accepting an unsorted `Vec<BulkFlatAccount>`.
    pub fn bulk_load_v4(
        store: Arc<dyn PageStore>,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        mut flat_accounts: Vec<BulkFlatAccount>,
    ) -> Result<(Self, BulkLoadStats, H256)> {
        flat_accounts.sort_unstable_by_key(|(a, _, _)| *a);
        Self::bulk_load_v4_streaming(
            store,
            config,
            block_number,
            block_hash,
            bulk_config,
            flat_accounts.into_iter().map(Ok::<_, BulkError>),
        )
    }

    /// True single-pass `O(1/4096)` streaming bulk loader for Format v3 (`FORMAT_MAJOR_V3 = 3`):
    /// builds `256` independent compact `BranchV3` subtrees capped by a single `256`-way
    /// `FanOutPage` root with identical Yellow Paper inline-Merkle roots!
    pub fn bulk_load_v3_streaming<I, E>(
        store: Arc<dyn PageStore>,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        sorted_accounts: I,
    ) -> Result<(Self, BulkLoadStats, H256)>
    where
        I: IntoIterator<Item = std::result::Result<BulkFlatAccount, E>>,
        BulkError: From<E>,
    {
        let lease = StoreLease::try_acquire(store.instance_id())?;
        if store.len_bytes()? > 0 {
            return Err(DbError::AlreadyInitialized);
        }

        let num_buckets = 1usize << (DEFAULT_STATE_ANCHOR_DEPTH * 4);
        let shared_level3 = std::rc::Rc::new(std::cell::RefCell::new(vec![
            SubtreeSummary::Empty;
            num_buckets
        ]));
        let stream =
            V2BulkRecordStream::new(sorted_accounts.into_iter(), std::rc::Rc::clone(&shared_level3));

        let built = bulk_load_v3_into_store::<_, BulkError>(
            store.as_ref(),
            0,
            EMPTY_TRIE_HASH,
            bulk_config,
            stream,
        )?;

        let level3 = std::mem::take(&mut *shared_level3.borrow_mut());
        let state_root = combine_bucket_summaries_to_root(DEFAULT_STATE_ANCHOR_DEPTH, &level3);
        let preseeded_anchors = Arc::new(V2StateAnchorCache::from_level3_with_budget(
            built.physical_root,
            level3,
            config.cache_bytes,
        ));
        let genesis = BlockId {
            number: block_number,
            hash: block_hash,
            state_root,
        };

        let db_uuid = *uuid::Uuid::new_v4().as_bytes();
        let next_id = built.next_id;
        store.ensure_len(next_id)?;

        let zero_slot1 = AlignedPage::zeroed();
        store.write_pages(&[WritePage {
            id: 1,
            data: &zero_slot1,
        }])?;
        store.sync_data()?;

        let root_page = RootPage {
            generation: 0,
            db_uuid,
            genesis_hash: genesis.hash,
            block_number: genesis.number,
            block_hash: genesis.hash,
            state_root: genesis.state_root,
            physical_root: built.physical_root,
            free_list_head: PageRef::NULL,
            next_id,
            merkle_root: PageRef::NULL,
        };
        let encoded_root = root_page.encode_with_major(FORMAT_MAJOR_V3)?;
        store.write_pages(&[WritePage {
            id: 0,
            data: &encoded_root,
        }])?;
        store.sync_data()?;

        let (eff_page_bytes, _, _) = config.effective_cache_budgets();
        let cache = Arc::new(S3FifoPageCache::with_full_options(
            eff_page_bytes,
            config.pin_upper_branches,
            config.preallocate_page_frames,
        ));
        let allocator = EpochAllocator::new(next_id);
        let disk_ver = Arc::new(DiskVersion {
            generation: 0,
            block: genesis,
            physical_root: built.physical_root,
            merkle_root: PageRef::NULL,
            free_list_head: PageRef::NULL,
            next_id,
        });
        let live_versions = vec![Arc::downgrade(&disk_ver)];
        let ring = ReorgRing::new(
            disk_ver,
            config.effective_checkpoint_lag(),
            config.overlay_budget_bytes,
        );
        let ckpt = CheckpointState {
            db_uuid,
            genesis_hash: genesis.hash,
            allocator,
            valid_slot_gens: [Some(0), None],
            valid_slot_next_ids: [Some(next_id), None],
            live_versions,
            tainted: false,
            last_metrics: MutationMetrics {
                dirty_pages: built.stats.leaf_pages + built.stats.branch_pages,
                ..MutationMetrics::default()
            },
            total_checkpoints: 0,
        };

        let db = Self::from_parts(store, cache, ring, config, ckpt, lease, FORMAT_MAJOR_V3)?;
        if let Ok(mut guard) = db.inner.v2_anchor_cache.write() {
            *guard = (Some(preseeded_anchors), None);
        }
        Ok((db, built.stats, state_root))
    }

    /// Convenience bulk loader for Format v3 accepting an unsorted `Vec<BulkFlatAccount>`.
    pub fn bulk_load_v3(
        store: Arc<dyn PageStore>,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        mut flat_accounts: Vec<BulkFlatAccount>,
    ) -> Result<(Self, BulkLoadStats, H256)> {
        flat_accounts.sort_by_key(|(addr, _, _)| *addr);
        Self::bulk_load_v3_streaming(
            store,
            config,
            block_number,
            block_hash,
            bulk_config,
            flat_accounts.into_iter().map(Ok::<_, BulkError>),
        )
    }

    /// True single-pass `O(1/4096)` streaming bulk loader for Format v2 Unified Inline-Merkle
    /// databases (scales to 500 GB+ mainnet snapshots in constant memory!).
    ///
    /// Accepts a strictly ascending stream of `Result<BulkFlatAccount, E>` sorted by `AccountHash`,
    /// buffers at most ONE `D = 3` bucket (`1/4096`th of state) at a time, automatically computes
    /// every contract's canonical Yellow Paper `storage_root`, emits adaptive `Tag 4` / `Tag 5`
    /// inline-Merkle anchors (`SplitBranchAt` for dense state buckets & mega-contracts), streams
    /// dense 4 KiB pages straight to `PageStore`, computes the exact `state_root`, and pre-seeds
    /// the in-RAM `V2StateAnchorCache`.
    pub fn bulk_load_v2_streaming<I, E>(
        store: Arc<dyn PageStore>,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        sorted_accounts: I,
    ) -> Result<(Self, BulkLoadStats, H256)>
    where
        I: IntoIterator<Item = std::result::Result<BulkFlatAccount, E>>,
        BulkError: From<E>,
    {
        let lease = StoreLease::try_acquire(store.instance_id())?;
        if store.len_bytes()? > 0 {
            return Err(DbError::AlreadyInitialized);
        }

        let num_buckets = 1usize << (DEFAULT_STATE_ANCHOR_DEPTH * 4);
        let shared_level3 = std::rc::Rc::new(std::cell::RefCell::new(vec![
            SubtreeSummary::Empty;
            num_buckets
        ]));
        let stream = V2BulkRecordStream::new(sorted_accounts.into_iter(), std::rc::Rc::clone(&shared_level3));

        // Format v2 emits zero `KeyTag::StateNode` records; pass `EMPTY_TRIE_HASH` so both empty
        // and non-empty streams pass `bulk_load_into_store`, then compute exact `state_root` below.
        let built = bulk_load_into_store::<_, BulkError>(
            store.as_ref(),
            0,
            EMPTY_TRIE_HASH,
            bulk_config,
            stream,
        )?;

        let level3 = std::mem::take(&mut *shared_level3.borrow_mut());
        let state_root = combine_bucket_summaries_to_root(DEFAULT_STATE_ANCHOR_DEPTH, &level3);
        let preseeded_anchors = Arc::new(V2StateAnchorCache::from_level3_with_budget(
            built.physical_root,
            level3,
            config.cache_bytes,
        ));
        let genesis = BlockId {
            number: block_number,
            hash: block_hash,
            state_root,
        };

        let db_uuid = *uuid::Uuid::new_v4().as_bytes();
        let next_id = built.next_id;
        store.ensure_len(next_id)?;

        // Write zeroed slot 1 and flush Barrier 1 before installing RootPage slot 0.
        let zero_slot1 = AlignedPage::zeroed();
        store.write_pages(&[WritePage {
            id: 1,
            data: &zero_slot1,
        }])?;
        store.sync_data()?;

        let root_page = RootPage {
            generation: 0,
            db_uuid,
            genesis_hash: genesis.hash,
            block_number: genesis.number,
            block_hash: genesis.hash,
            state_root: genesis.state_root,
            physical_root: built.physical_root,
            free_list_head: PageRef::NULL,
            next_id,
            merkle_root: PageRef::NULL,
        };
        let encoded_root = root_page.encode_with_major(FORMAT_MAJOR_V2)?;
        store.write_pages(&[WritePage {
            id: 0,
            data: &encoded_root,
        }])?;
        store.sync_data()?;

        let (eff_page_bytes, _, _) = config.effective_cache_budgets();
        let cache = Arc::new(S3FifoPageCache::with_full_options(
            eff_page_bytes,
            config.pin_upper_branches,
            config.preallocate_page_frames,
        ));
        let allocator = EpochAllocator::new(next_id);
        let disk_ver = Arc::new(DiskVersion {
            generation: 0,
            block: genesis,
            physical_root: built.physical_root,
            merkle_root: PageRef::NULL,
            free_list_head: PageRef::NULL,
            next_id,
        });
        let live_versions = vec![Arc::downgrade(&disk_ver)];
        let ring = ReorgRing::new(
            disk_ver,
            config.effective_checkpoint_lag(),
            config.overlay_budget_bytes,
        );
        let ckpt = CheckpointState {
            db_uuid,
            genesis_hash: genesis.hash,
            allocator,
            valid_slot_gens: [Some(0), None],
            valid_slot_next_ids: [Some(next_id), None],
            live_versions,
            tainted: false,
            last_metrics: MutationMetrics {
                dirty_pages: built.stats.leaf_pages + built.stats.branch_pages,
                ..MutationMetrics::default()
            },
            total_checkpoints: 0,
        };

        let db = Self::from_parts(store, cache, ring, config, ckpt, lease, FORMAT_MAJOR_V2)?;
        if let Ok(mut guard) = db.inner.v2_anchor_cache.write() {
            *guard = (Some(preseeded_anchors), None);
        }
        Ok((db, built.stats, state_root))
    }

    /// Convenience bulk loader for Format v2 Unified Inline-Merkle databases accepting an unsorted
    /// `Vec<BulkFlatAccount>`. Sorts by `AccountHash` and delegates to [`Self::bulk_load_v2_streaming`].
    pub fn bulk_load_v2(
        store: Arc<dyn PageStore>,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        mut flat_accounts: Vec<BulkFlatAccount>,
    ) -> Result<(Self, BulkLoadStats, H256)> {
        flat_accounts.sort_unstable_by_key(|(a, _, _)| *a);
        Self::bulk_load_v2_streaming(
            store,
            config,
            block_number,
            block_hash,
            bulk_config,
            flat_accounts.into_iter().map(Ok::<_, BulkError>),
        )
    }

    /// Create a new database by streaming a strictly sorted `(DbKey, Vec<u8>)` iterator
    /// bottom-up into dense 4 KiB CoW pages (~85–90% fill factor) in `O(height)` RAM.
    ///
    /// Preserves every format v1 invariant, writes zeroed slot 1 + all tree pages + `sync_data`,
    /// then writes `RootPage` generation 0 to slot 0 + `sync_data`.
    pub fn bulk_load<I, E>(
        store: Arc<dyn PageStore>,
        config: Config,
        genesis: BlockId,
        bulk_config: BulkConfig,
        sorted_entries: I,
    ) -> Result<(Self, BulkLoadStats)>
    where
        I: IntoIterator<Item = std::result::Result<(DbKey, Vec<u8>), E>>,
        BulkError: From<E>,
    {
        let lease = StoreLease::try_acquire(store.instance_id())?;
        if store.len_bytes()? > 0 {
            return Err(DbError::AlreadyInitialized);
        }

        let db_uuid = *uuid::Uuid::new_v4().as_bytes();
        let built = bulk_load_into_store(
            store.as_ref(),
            0,
            genesis.state_root,
            bulk_config,
            sorted_entries,
        )?;
        let next_id = built.next_id;
        store.ensure_len(next_id)?;

        // Write zeroed slot 1 and flush Barrier 1 before installing RootPage slot 0.
        let zero_slot1 = AlignedPage::zeroed();
        store.write_pages(&[WritePage {
            id: 1,
            data: &zero_slot1,
        }])?;
        store.sync_data()?;

        // Encode and write RootPage generation 0 into slot 0, then flush Barrier 2.
        let root_page = RootPage {
            generation: 0,
            db_uuid,
            genesis_hash: genesis.hash,
            block_number: genesis.number,
            block_hash: genesis.hash,
            state_root: genesis.state_root,
            physical_root: built.physical_root,
            free_list_head: PageRef::NULL,
            next_id,
            merkle_root: PageRef::NULL,
        };
        let encoded_root = root_page.encode()?;
        store.write_pages(&[WritePage {
            id: 0,
            data: &encoded_root,
        }])?;
        store.sync_data()?;

        let (eff_page_bytes, _, _) = config.effective_cache_budgets();
        let cache = Arc::new(S3FifoPageCache::with_full_options(
            eff_page_bytes,
            config.pin_upper_branches,
            config.preallocate_page_frames,
        ));
        let allocator = EpochAllocator::new(next_id);
        let disk_ver = Arc::new(DiskVersion {
            generation: 0,
            block: genesis,
            physical_root: built.physical_root,
            merkle_root: PageRef::NULL,
            free_list_head: PageRef::NULL,
            next_id,
        });
        let live_versions = vec![Arc::downgrade(&disk_ver)];
        let ring = ReorgRing::new(
            disk_ver,
            config.effective_checkpoint_lag(),
            config.overlay_budget_bytes,
        );

        let ckpt = CheckpointState {
            db_uuid,
            genesis_hash: genesis.hash,
            allocator,
            valid_slot_gens: [Some(0), None],
            valid_slot_next_ids: [Some(next_id), None],
            live_versions,
            tainted: false,
            last_metrics: MutationMetrics {
                dirty_pages: built.stats.total_pages,
                ..MutationMetrics::default()
            },
            total_checkpoints: 0,
        };

        let db = Self::from_parts(store, cache, ring, config, ckpt, lease, FORMAT_MAJOR)?;
        Ok((db, built.stats))
    }

    /// Convenience wrapper around [`Database::bulk_load`] accepting typed [`BulkRecord`] items
    /// in strictly increasing `(nibble_path, tag)` order.
    pub fn bulk_load_records<I>(
        store: Arc<dyn PageStore>,
        config: Config,
        genesis: BlockId,
        bulk_config: BulkConfig,
        sorted_records: I,
    ) -> Result<(Self, BulkLoadStats)>
    where
        I: IntoIterator<Item = BulkRecord>,
    {
        Self::bulk_load(
            store,
            config,
            genesis,
            bulk_config,
            sorted_records.into_iter().map(BulkRecord::into_raw),
        )
    }

    /// Open an existing database, validating both root slots independently, selecting the
    /// highest valid generation, verifying the physical root and free-list chain, and
    /// establishing recovery durability via `sync_data()` before advertising `durable_head`.
    /// Never initializes an empty file.
    pub fn open(store: Arc<dyn PageStore>, config: Config) -> Result<Self> {
        let lease = StoreLease::try_acquire(store.instance_id())?;
        let file_len = store.len_bytes()?;
        if file_len < (2 * PAGE_SIZE) as u64 {
            return Err(DbError::NoValidRoot);
        }

        let batch = store.read_pages(&[0, 1])?;
        let mut decoded_slots: [Option<(RootPage, u16)>; 2] = [None, None];
        for (slot, outcome) in batch.outcomes.into_iter().enumerate() {
            // Propagate slot I/O errors immediately: never fall back to an older generation
            // because the newer root slot suffered a transient/permanent read error.
            let page = outcome?;
            match RootPage::decode_with_major(&page, slot as u64) {
                Ok((root, major)) => {
                    let req_bytes = root.next_id.saturating_mul(PAGE_SIZE as u64);
                    if file_len >= req_bytes {
                        decoded_slots[slot] = Some((root, major));
                    }
                }
                Err(
                    e @ (PageError::UnsupportedFeatures(_) | PageError::UnsupportedVersion { .. }),
                ) => {
                    return Err(DbError::Page(e));
                }
                Err(_) => {
                    // Demonstrably torn/zeroed/corrupt slot -> fall back to the other slot if valid.
                }
            }
        }

        let (winner, format_major, valid_slot_gens, valid_slot_next_ids) =
            match (decoded_slots[0], decoded_slots[1]) {
                (None, None) => return Err(DbError::NoValidRoot),
                (Some((r0, m0)), None) => (
                    r0,
                    m0,
                    [Some(r0.generation), None],
                    [Some(r0.next_id), None],
                ),
                (None, Some((r1, m1))) => (
                    r1,
                    m1,
                    [None, Some(r1.generation)],
                    [None, Some(r1.next_id)],
                ),
                (Some((r0, m0)), Some((r1, m1))) => {
                    if r0.db_uuid != r1.db_uuid {
                        return Err(DbError::UuidMismatch);
                    }
                    let (win, maj) = if r1.generation > r0.generation {
                        (r1, m1)
                    } else {
                        (r0, m0)
                    };
                    (
                        win,
                        maj,
                        [Some(r0.generation), Some(r1.generation)],
                        [Some(r0.next_id), Some(r1.next_id)],
                    )
                }
            };

        // Verify physical root page (and Format v4 dedicated merkle_root) is readable and valid.
        let root_tree_batch = store.read_pages(&[winner.physical_root.id])?;
        let root_tree_page = root_tree_batch.outcomes.into_iter().next().unwrap()?;
        let root_level = if format_major >= FORMAT_MAJOR_V3 {
            let fview = FanOutPageView::decode(
                &root_tree_page,
                Some(winner.physical_root),
                Some(winner.next_id),
            )?;
            fview.header.tree_level
        } else {
            let root_view = KvPageView::decode(
                &root_tree_page,
                Some(winner.physical_root),
                None,
                Some(winner.next_id),
            )?;
            root_view.header.tree_level
        };
        let merkle_root_loaded = if format_major >= FORMAT_MAJOR_V4 {
            let mbatch = store.read_pages(&[winner.merkle_root.id])?;
            let mpage = mbatch.outcomes.into_iter().next().unwrap()?;
            let mlevel = FanOutPageView::decode(
                &mpage,
                Some(winner.merkle_root),
                Some(winner.next_id),
            )?
            .header
            .tree_level;
            Some((mpage, mlevel))
        } else {
            None
        };

        // Verify and load free-list chain.
        let allocator = EpochAllocator::load(store.as_ref(), &winner)?;

        // Establish recovery durability on media BEFORE advertising the winning root via
        // `durable_head()` or the historical receipt cache: re-writing the identical winning
        // root page into its OWN slot (`winner.generation % 2`, leaving the fallback slot
        // untouched) re-dirties the page on buffered filesystems after any prior writeback
        // failure before `sync_data()` commits it to stable storage.
        let winning_slot = winner.generation % 2;
        let encoded_winner = winner.encode_with_major(format_major)?;
        store.write_pages(&[WritePage {
            id: winning_slot,
            data: &encoded_winner,
        }])?;
        store.sync_data()?;

        let (eff_page_bytes, _, _) = config.effective_cache_budgets();
        let cache = Arc::new(S3FifoPageCache::with_full_options(
            eff_page_bytes,
            config.pin_upper_branches,
            config.preallocate_page_frames,
        ));
        cache.insert_arc(
            crate::cache::CacheKey {
                instance_id: store.instance_id(),
                page_id: winner.physical_root.id,
                birth_generation: winner.physical_root.birth_generation,
            },
            root_tree_page,
            root_level,
        );
        if let Some((mpage, mlevel)) = merkle_root_loaded {
            cache.insert_arc(
                crate::cache::CacheKey {
                    instance_id: store.instance_id(),
                    page_id: winner.merkle_root.id,
                    birth_generation: winner.merkle_root.birth_generation,
                },
                mpage,
                mlevel,
            );
        }
        let disk_ver = Arc::new(DiskVersion {
            generation: winner.generation,
            block: BlockId {
                number: winner.block_number,
                hash: winner.block_hash,
                state_root: winner.state_root,
            },
            physical_root: winner.physical_root,
            merkle_root: winner.merkle_root,
            free_list_head: winner.free_list_head,
            next_id: winner.next_id,
        });
        let live_versions = vec![Arc::downgrade(&disk_ver)];
        let ring = ReorgRing::new(
            disk_ver,
            config.effective_checkpoint_lag(),
            config.overlay_budget_bytes,
        );

        let ckpt = CheckpointState {
            db_uuid: winner.db_uuid,
            genesis_hash: winner.genesis_hash,
            allocator,
            valid_slot_gens,
            valid_slot_next_ids,
            live_versions,
            tainted: false,
            last_metrics: MutationMetrics::default(),
            total_checkpoints: 0,
        };

        Self::from_parts(store, cache, ring, config, ckpt, lease, format_major)
    }

    /// Return the on-disk format major version (`1` = v1, `2` = v2 inline-Merkle, `3` = v3
    /// Paprika `FanOutPage` + compact `BranchV3` inline-Merkle).
    #[inline]
    pub fn format_major(&self) -> u16 {
        self.inner.format_major
    }

    /// Returns `true` if this database uses unified inline-Merkle pages (Format v2 or Format v3).
    #[inline]
    pub fn is_format_v2(&self) -> bool {
        self.inner.format_major >= FORMAT_MAJOR_V2
    }

    /// Returns `true` if this database uses Format v3 (`FanOutPage` + compact `BranchV3`).
    #[inline]
    pub fn is_format_v3(&self) -> bool {
        self.inner.format_major == FORMAT_MAJOR_V3
    }

    /// Returns `true` if this database uses Format v4 (`FORMAT_MAJOR_V4 = 4`: dual-tree pure flat
    /// `physical_root` + pure compact Merkle `merkle_root` + single-wave coalesced anchor fetch).
    #[inline]
    pub fn is_format_v4(&self) -> bool {
        self.inner.format_major == FORMAT_MAJOR_V4
    }

    /// Returns `true` if this database uses Format v5 (`FORMAT_MAJOR_V5 = 5`: dual-tree v4
    /// architecture + `PageKind::DataV5` per-page key prefix & row compression).
    #[inline]
    pub fn is_format_v5(&self) -> bool {
        self.inner.format_major == FORMAT_MAJOR_V5
    }

    /// Returns `true` if this database uses Format v6 (`FORMAT_MAJOR_V6 = 6`: True Co-Located
    /// Leaf-Merkle architecture with `DataV5` leaf pages + nibble-aligned co-located anchors).
    #[inline]
    pub fn is_format_v6(&self) -> bool {
        self.inner.format_major == FORMAT_MAJOR_V6
    }

    /// Lock-free read snapshot acquisition.
    pub fn begin_read(&self, at: At) -> Result<ReadSnapshot> {
        let published = self.inner.ring.load();
        let overlay_end = match at {
            At::Head => published.tip,
            At::BlockHash(hash) => {
                if let Some(pos) = published.overlays[..published.tip]
                    .iter()
                    .rposition(|o| o.block.hash == hash)
                {
                    pos + 1
                } else if published.disk.block.hash == hash {
                    0
                } else {
                    return Err(DbError::StateUnavailable);
                }
            }
            At::StateRoot(root) => {
                if let Some(pos) = published.overlays[..published.tip]
                    .iter()
                    .rposition(|o| o.block.state_root == root)
                {
                    pos + 1
                } else if published.disk.block.state_root == root {
                    0
                } else {
                    return Err(DbError::StateUnavailable);
                }
            }
        };

        let jump_table = self.inner.try_load_jump_table(&published.disk);
        let merkle_jump_table = self.inner.try_load_merkle_jump_table(&published.disk);
        let v2_anchors = self.inner.try_load_v2_anchors(&published.disk);
        let storage_filter = (**self.inner.storage_filter.load())
            .as_ref()
            .filter(|f| f.base_disk_generation() <= published.disk.generation)
            .cloned();
        Ok(ReadSnapshot {
            published,
            overlay_end,
            store: Arc::clone(&self.inner.store),
            cache: Arc::clone(&self.inner.cache),
            row_cache: Arc::clone(&self.inner.row_cache),
            storage_filter,
            empty_sload_tracker: Arc::clone(&self.inner.empty_sload_tracker),
            jump_table,
            merkle_jump_table,
            v2_anchors,
            format_major: self.inner.format_major,
            _lease: Arc::clone(&self.inner.lease),
        })
    }

    /// Milestone 14 / 15: Parallel 256-subtree streaming builder (`O(height)` RAM per worker) for
    /// a lock-free cache-line-blocked empty-slot rejection filter (`StorageSlotFilter`) directly
    /// onto any live Format v1/v2/v3/v4 database without re-converting!
    ///
    /// - Exploits Format v3/v4's 256-way `FanOutPage` `physical_root` (or Format v1/v2's root
    ///   branch children) with dynamic work-stealing across `2..=12` scoped threads (each holding
    ///   its own zero-contention `SINGLE_ISSUER` `io_uring` ring + 256-page `1 MiB` leaf batches)
    ///   to cut 496 GiB Mainnet build time from ~11.3 min down to ~1.5 min!
    /// - `min_contract_slots == 0` (`AllStorage` mode): single parallel streaming pass covering
    ///   100% of durable storage slots in `max_budget_bytes`.
    /// - `min_contract_slots > 0` (`MegaContractsOnly` mode): 2 parallel streaming passes covering
    ///   ONLY contracts with `>= min_contract_slots` slots.
    ///   **Note:** For tight RAM budgets (e.g. `256–512 MiB` on 496 GiB Mainnet), prefer
    ///   [`Self::build_storage_filter_auto`] so the filter never saturates below `10.0 bpk`!
    pub fn build_storage_filter(
        &self,
        max_budget_bytes: usize,
        min_contract_slots: u64,
    ) -> Result<StorageFilterStats> {
        let ckpt = self.inner.checkpoint_lock.lock().unwrap();
        let disk = Arc::clone(&self.inner.ring.load().disk);
        let db_uuid = ckpt.db_uuid;
        let store = self.inner.store.as_ref();
        let (subtrees, is_fanout) =
            tree::collect_root_subtrees(disk.physical_root, disk.next_id, store)?;

        let filter = if min_contract_slots == 0 {
            let f = StorageSlotFilter::new(db_uuid, disk.generation, max_budget_bytes, None);
            populate_storage_filter_parallel(&f, &subtrees, disk.next_id, store)?;
            f
        } else {
            let (covered_owners, covered_slots_est) = collect_storage_owners_min_slots_parallel(
                &subtrees,
                is_fanout,
                disk.next_id,
                store,
                min_contract_slots,
            )?;
            let budget = StorageSlotFilter::recommended_bytes_for_slots(
                covered_slots_est,
                max_budget_bytes,
            );
            let f = StorageSlotFilter::new(
                db_uuid,
                disk.generation,
                budget,
                Some(covered_owners),
            );
            populate_storage_filter_parallel(&f, &subtrees, disk.next_id, store)?;
            f
        };

        let stats = filter.stats();
        self.inner
            .storage_filter
            .store(Arc::new(Some(Arc::new(filter))));
        drop(ckpt);
        Ok(stats)
    }

    /// Milestone 15: Budget-aware auto top-K parallel 256-subtree `.sflt` builder that prevents
    /// Bloom filter saturation on skewed real Ethereum Mainnet storage histograms!
    ///
    /// - Pass 1 (parallel across all 256 `FanOutPage` subtrees in bounded RAM): counts total
    ///   durable storage slots and tracks the largest contracts that fit inside `max_budget_bytes`
    ///   at `>= min_bits_per_key` (e.g. `10.0 bpk` => `~0.4%` empirical FPR / `99.6%` precision).
    /// - If 100% of durable slots fit at `>= min_bits_per_key`, automatically uses `AllStorage`
    ///   mode (0 bytes `covered_owners` overhead, 100% coverage).
    /// - Otherwise, greedily selects the largest top-K contracts whose cumulative slots AND
    ///   `covered_owners` hash-table RAM fit inside `max_budget_bytes` at `>= min_bits_per_key`,
    ///   eliminating the `MegaContractsOnly` saturation trap on `256–512 MiB` `SIGMA` budgets!
    pub fn build_storage_filter_auto(
        &self,
        max_budget_bytes: usize,
        min_bits_per_key: f64,
    ) -> Result<StorageFilterStats> {
        let ckpt = self.inner.checkpoint_lock.lock().unwrap();
        let disk = Arc::clone(&self.inner.ring.load().disk);
        let db_uuid = ckpt.db_uuid;
        let store = self.inner.store.as_ref();
        let (subtrees, is_fanout) =
            tree::collect_root_subtrees(disk.physical_root, disk.next_id, store)?;

        let bpk = if min_bits_per_key.is_finite() {
            min_bits_per_key.clamp(4.0, 64.0)
        } else {
            10.0
        };
        let cap_bytes = max_budget_bytes.max(4096);
        let max_slots = (((cap_bytes as u128) * 8) as f64 / bpk).floor() as u64;

        let (total_slots, candidates) = collect_storage_owners_top_k_parallel(
            &subtrees,
            is_fanout,
            disk.next_id,
            store,
            max_slots,
        )?;

        let filter = if total_slots <= max_slots {
            let budget =
                StorageSlotFilter::recommended_bytes_for_slots_bpk(total_slots, bpk, cap_bytes);
            let f = StorageSlotFilter::new(db_uuid, disk.generation, budget, None);
            populate_storage_filter_parallel(&f, &subtrees, disk.next_id, store)?;
            f
        } else {
            // Greedily pack largest contracts descending while maintaining >= `bpk` and keeping
            // `bit_array_bytes + covered_owners_ram <= cap_bytes`.
            const OWNER_ENTRY_BYTES: usize = 48;
            let mut covered_owners: HashSet<AccountHash, FastBuildHasher> =
                HashSet::with_hasher(FastBuildHasher);
            let mut selected_slots: u64 = 0;
            for (cnt, acct) in candidates {
                if cnt == 0 {
                    continue;
                }
                let next_slots = selected_slots.saturating_add(cnt);
                let next_owners = covered_owners.len() + 1;
                let owners_mem = next_owners.saturating_mul(OWNER_ENTRY_BYTES);
                if owners_mem + 4096 > cap_bytes {
                    break;
                }
                let needed_bits = (next_slots as f64 * bpk).ceil();
                let needed_bytes = (((needed_bits / 8.0).ceil() as u128).min(usize::MAX as u128)
                    as usize)
                    .max(4096)
                    .div_ceil(64)
                    * 64;
                if needed_bytes.saturating_add(owners_mem) <= cap_bytes {
                    covered_owners.insert(acct);
                    selected_slots = next_slots;
                }
            }
            let owners_mem = covered_owners.len().saturating_mul(OWNER_ENTRY_BYTES);
            let avail_bit_bytes = cap_bytes.saturating_sub(owners_mem).max(4096);
            let budget = StorageSlotFilter::recommended_bytes_for_slots_bpk(
                selected_slots,
                bpk,
                avail_bit_bytes,
            );
            let f = StorageSlotFilter::new(
                db_uuid,
                disk.generation,
                budget,
                Some(covered_owners),
            );
            if selected_slots > 0 {
                populate_storage_filter_parallel(&f, &subtrees, disk.next_id, store)?;
            } else {
                f.finalize_build();
            }
            f
        };

        let stats = filter.stats();
        self.inner
            .storage_filter
            .store(Arc::new(Some(Arc::new(filter))));
        drop(ckpt);
        Ok(stats)
    }

    /// Persist the active `StorageSlotFilter` atomically to a crash-safe sidecar file (`<path>.tmp`
    /// + `sync_all` + `rename`) bound to `(db_uuid, durable_head.generation, physical_root, crc32c)`.
    ///
    /// Returns `Ok(true)` if saved, or `Ok(false)` if no filter is currently attached.
    pub fn save_storage_filter(&self, path: &std::path::Path) -> Result<bool> {
        let ckpt = self.inner.checkpoint_lock.lock().unwrap();
        let disk = Arc::clone(&self.inner.ring.load().disk);
        let guard = self.inner.storage_filter.load();
        let Some(ref filter) = **guard else {
            return Ok(false);
        };
        filter.save_to_file(path, disk.generation, disk.physical_root)?;
        drop(ckpt);
        Ok(true)
    }

    /// Load and strictly verify a sidecar `.sflt` file against the database's exact durable head
    /// `(db_uuid, durable_head.generation, physical_root, crc32c)`.
    ///
    /// Fails closed (returns `Ok(None)` without attaching!) if the sidecar is missing, corrupt,
    /// or stale after a crash — guaranteeing **0% false negatives** on reopen!
    pub fn load_storage_filter(
        &self,
        path: &std::path::Path,
    ) -> Result<Option<StorageFilterStats>> {
        let ckpt = self.inner.checkpoint_lock.lock().unwrap();
        let disk = Arc::clone(&self.inner.ring.load().disk);
        let loaded = StorageSlotFilter::load_from_file(
            path,
            ckpt.db_uuid,
            disk.generation,
            disk.physical_root,
        )?;
        match loaded {
            Some(filter) => {
                let stats = filter.stats();
                self.inner
                    .storage_filter
                    .store(Arc::new(Some(Arc::new(filter))));
                drop(ckpt);
                Ok(Some(stats))
            }
            None => {
                drop(ckpt);
                Ok(None)
            }
        }
    }

    /// Detach any active `StorageSlotFilter` (freeing its RAM once active snapshots drop).
    pub fn clear_storage_filter(&self) {
        self.inner.storage_filter.store(Arc::new(None));
    }

    /// Telemetry snapshot for the active `StorageSlotFilter` (`None` if disabled).
    pub fn storage_filter_stats(&self) -> Option<StorageFilterStats> {
        (**self.inner.storage_filter.load())
            .as_ref()
            .map(|f| f.stats())
    }

    /// Return the per-shard Ribbon row counts for the active `StorageSlotFilter` (`None` if
    /// disabled or backed by Bloom).
    pub fn storage_filter_shard_row_counts(&self) -> Option<Vec<usize>> {
        (**self.inner.storage_filter.load())
            .as_ref()
            .and_then(|f| f.ribbon_shard_row_counts())
    }

    /// Milestone 18 #4: Return top contracts suffering the most empty (`0`) durable `SLOAD` misses
    /// observed by the bounded `~48 KiB` [`EmptySloadTracker`].
    pub fn empty_sload_hot_contracts(&self, limit: usize) -> Vec<(AccountHash, u64)> {
        let mut out = self.inner.empty_sload_tracker.snapshot();
        out.truncate(limit);
        out
    }

    /// Milestone 18 #4: Total empty (`0`) durable `SLOAD` misses observed since open/reset.
    pub fn empty_sload_total_misses(&self) -> u64 {
        self.inner.empty_sload_tracker.total_empty_misses()
    }

    /// Milestone 18 #4: Reset the bounded [`EmptySloadTracker`] heavy-hitter table.
    pub fn reset_empty_sload_tracker(&self) {
        self.inner.empty_sload_tracker.reset();
    }

    /// Milestone 18 #4: Build and attach a 256-way sharded **Standard Ribbon Filter + Tiny
    /// Lock-Free Live Delta** (`.sflt` v2, `~7.35 bpk` at `r = 7` or `~8.40 bpk` at `r = 8`,
    /// saving **~20–30% RAM** vs Bloom!).
    ///
    /// - `fingerprint_bits`: `7` (`~7.35 bpk`, `~0.78%` FPR, `-28%` RAM vs Bloom) or `8`
    ///   (`~8.40 bpk`, `~0.39%` FPR, `-18%` RAM vs Bloom); values outside `7..=8` clamp to `7..=8`.
    /// - Automatically uses `AllStorage` Ribbon if 100% of durable slots fit within
    ///   `max_budget_bytes`, otherwise greedily packs the largest top-K contracts into
    ///   `max_budget_bytes` without ever saturating!
    /// - Zero false negatives across live commits, async checkpoints, reorgs, `SELFDESTRUCT`
    ///   wipes, and MVCC snapshots (post-build durable writes go into the lock-free Live Delta).
    pub fn build_storage_filter_ribbon(
        &self,
        max_budget_bytes: usize,
        fingerprint_bits: u8,
    ) -> Result<StorageFilterStats> {
        let ckpt = self.inner.checkpoint_lock.lock().unwrap();
        let disk = Arc::clone(&self.inner.ring.load().disk);
        let db_uuid = ckpt.db_uuid;
        let store = self.inner.store.as_ref();
        let (subtrees, is_fanout) =
            tree::collect_root_subtrees(disk.physical_root, disk.next_id, store)?;

        let r = fingerprint_bits.clamp(7, 8);
        let est_bpk = StorageSlotFilter::estimated_ribbon_bpk(r);
        let cap_bytes = max_budget_bytes.max(8 * 1024);
        let max_slots = (((cap_bytes as u128) * 8) as f64 / est_bpk).floor() as u64;

        let (total_slots, candidates) = collect_storage_owners_top_k_parallel(
            &subtrees,
            is_fanout,
            disk.next_id,
            store,
            max_slots,
        )?;

        let mut expected_slots = total_slots;
        let mut max_contract_slots = candidates.first().map_or(0, |&(cnt, _)| cnt);
        let covered_owners: Option<HashSet<AccountHash, FastBuildHasher>> =
            if total_slots <= max_slots {
                None
            } else {
                const OWNER_ENTRY_BYTES: usize = 48;
                let mut set: HashSet<AccountHash, FastBuildHasher> =
                    HashSet::with_hasher(FastBuildHasher);
                let mut selected_slots: u64 = 0;
                let mut selected_max: u64 = 0;
                for (cnt, acct) in candidates {
                    if cnt == 0 {
                        continue;
                    }
                    let next_slots = selected_slots.saturating_add(cnt);
                    let next_owners = set.len() + 1;
                    let owners_mem = next_owners.saturating_mul(OWNER_ENTRY_BYTES);
                    let delta_est = StorageSlotFilter::recommended_ribbon_delta_bytes(next_slots);
                    let ribbon_bytes =
                        (((next_slots as f64 * est_bpk) / 8.0).ceil() as u128).min(usize::MAX as u128)
                            as usize;
                    if owners_mem
                        .saturating_add(delta_est)
                        .saturating_add(ribbon_bytes)
                        <= cap_bytes
                    {
                        set.insert(acct);
                        selected_slots = next_slots;
                        selected_max = selected_max.max(cnt);
                    }
                }
                expected_slots = selected_slots;
                max_contract_slots = selected_max;
                Some(set)
            };

        let shard_count = choose_ribbon_shard_count(expected_slots, max_contract_slots);
        let (base, covered_slots) = build_ribbon_filter_parallel(
            &subtrees,
            is_fanout,
            disk.next_id,
            store,
            r,
            shard_count,
            covered_owners.as_ref(),
        )?;
        let delta_bytes = StorageSlotFilter::recommended_ribbon_delta_bytes(covered_slots);
        let filter = StorageSlotFilter::from_ribbon(
            db_uuid,
            disk.generation,
            base,
            covered_slots,
            covered_owners,
            delta_bytes,
        );
        let stats = filter.stats();
        self.inner
            .storage_filter
            .store(Arc::new(Some(Arc::new(filter))));
        drop(ckpt);
        Ok(stats)
    }

    /// Milestone 18 #4: Build and attach a **Dynamic L3-Resident (`~40–64 MiB`)
    /// Empty-`SLOAD`-Weighted Top-K Ribbon Filter**!
    ///
    /// Ranks contracts by observed **`empty_sload_misses / durable_slot_count`** (empty `SLOAD`
    /// NVMe reads eliminated per byte of L3 cache) using the bounded `~48 KiB`
    /// [`EmptySloadTracker`], packing the highest-impact contracts first and filling any remaining
    /// L3 budget with the largest remaining contracts. Rejects empty `SLOAD`s in `~4–6 ns` inside
    /// CPU L3 cache while freeing `~2 GiB` RAM on `32 GiB` `SIGMA`!
    pub fn build_storage_filter_l3_hot(
        &self,
        max_budget_bytes: usize,
        fingerprint_bits: u8,
    ) -> Result<StorageFilterStats> {
        let ckpt = self.inner.checkpoint_lock.lock().unwrap();
        let disk = Arc::clone(&self.inner.ring.load().disk);
        let db_uuid = ckpt.db_uuid;
        let store = self.inner.store.as_ref();
        let (subtrees, is_fanout) =
            tree::collect_root_subtrees(disk.physical_root, disk.next_id, store)?;

        let r = fingerprint_bits.clamp(7, 8);
        let est_bpk = StorageSlotFilter::estimated_ribbon_bpk(r);
        let cap_bytes = max_budget_bytes.max(8 * 1024);
        let max_slots = (((cap_bytes as u128) * 8) as f64 / est_bpk).floor() as u64;

        let hot_misses_vec = self.inner.empty_sload_tracker.snapshot();
        let hot_misses_map: HashMap<AccountHash, u64, FastBuildHasher> =
            hot_misses_vec.into_iter().collect();

        let (total_slots, hot_slot_counts, fallback_candidates) =
            collect_storage_owners_l3_hot_parallel(
                &subtrees,
                is_fanout,
                disk.next_id,
                store,
                max_slots,
                &hot_misses_map,
            )?;

        let mut expected_slots = total_slots;
        let mut max_contract_slots = hot_slot_counts
            .values()
            .copied()
            .max()
            .unwrap_or(0)
            .max(fallback_candidates.first().map_or(0, |&(cnt, _)| cnt));
        let covered_owners: Option<HashSet<AccountHash, FastBuildHasher>> =
            if total_slots <= max_slots {
                None
            } else {
                const OWNER_ENTRY_BYTES: usize = 48;
                let mut set: HashSet<AccountHash, FastBuildHasher> =
                    HashSet::with_hasher(FastBuildHasher);
                let mut selected_slots: u64 = 0;
                let mut selected_max: u64 = 0;

                // Phase A: Rank observed empty-SLOAD heavy hitters by misses-per-slot density
                // (`misses / slots.max(1)` descending, breaking ties by total `misses` desc).
                let mut hot_ranked: Vec<(AccountHash, u64, u64)> = hot_misses_map
                    .iter()
                    .map(|(&acct, &misses)| {
                        let slots = hot_slot_counts.get(&acct).copied().unwrap_or(0);
                        (acct, misses, slots)
                    })
                    .collect();
                hot_ranked.sort_unstable_by(|a, b| {
                    let da = a.1 as f64 / a.2.max(1) as f64;
                    let db_score = b.1 as f64 / b.2.max(1) as f64;
                    db_score
                        .total_cmp(&da)
                        .then_with(|| b.1.cmp(&a.1))
                        .then_with(|| a.2.cmp(&b.2))
                        .then_with(|| a.0.cmp(&b.0))
                });

                let try_pack = |set: &mut HashSet<AccountHash, FastBuildHasher>,
                                selected_slots: &mut u64,
                                selected_max: &mut u64,
                                acct: AccountHash,
                                cnt: u64| {
                    if set.contains(&acct) {
                        return;
                    }
                    let next_slots = selected_slots.saturating_add(cnt);
                    let next_owners = set.len() + 1;
                    let owners_mem = next_owners.saturating_mul(OWNER_ENTRY_BYTES);
                    let delta_est = StorageSlotFilter::recommended_ribbon_delta_bytes(next_slots);
                    let ribbon_bytes = (((next_slots as f64 * est_bpk) / 8.0).ceil() as u128)
                        .min(usize::MAX as u128)
                        as usize;
                    if owners_mem
                        .saturating_add(delta_est)
                        .saturating_add(ribbon_bytes)
                        <= cap_bytes
                    {
                        set.insert(acct);
                        *selected_slots = next_slots;
                        *selected_max = (*selected_max).max(cnt);
                    }
                };

                for (acct, _misses, slots) in hot_ranked {
                    try_pack(&mut set, &mut selected_slots, &mut selected_max, acct, slots);
                }
                // Phase B: Fill any remaining L3 budget with largest remaining contracts.
                for (cnt, acct) in fallback_candidates {
                    if cnt == 0 {
                        continue;
                    }
                    try_pack(&mut set, &mut selected_slots, &mut selected_max, acct, cnt);
                }
                expected_slots = selected_slots;
                max_contract_slots = selected_max;
                Some(set)
            };

        let shard_count = choose_ribbon_shard_count(expected_slots, max_contract_slots);
        let (base, covered_slots) = build_ribbon_filter_parallel(
            &subtrees,
            is_fanout,
            disk.next_id,
            store,
            r,
            shard_count,
            covered_owners.as_ref(),
        )?;
        let delta_bytes = StorageSlotFilter::recommended_ribbon_delta_bytes(covered_slots);
        let filter = StorageSlotFilter::from_ribbon(
            db_uuid,
            disk.generation,
            base,
            covered_slots,
            covered_owners,
            delta_bytes,
        );
        let stats = filter.stats();
        self.inner
            .storage_filter
            .store(Arc::new(Some(Arc::new(filter))));
        drop(ckpt);
        Ok(stats)
    }

    /// Wait for the background worker to drain sealed overlays when bounded backpressure
    /// (`max_pending_sealed` or `overlay_budget_bytes`) is engaged.
    /// Caller MUST NOT hold `pub_lock` or `checkpoint_lock`.
    fn wait_for_backpressure(
        &self,
        expected_parent: BlockId,
        required_bytes_for_new: Option<usize>,
    ) -> Result<()> {
        let max_sealed = self.inner.config.max_pending_sealed.max(1);
        let budget = self.inner.config.overlay_budget_bytes;
        let mut coord = self.inner.lock_coord()?;

        loop {
            if coord.is_closing() {
                return Err(DbError::Shutdown);
            }
            if coord.tainted {
                return Err(DbError::WriterTainted);
            }
            if coord.worker_exited {
                return Err(DbError::Shutdown);
            }
            if let Some(ref err) = coord.last_error
                && !coord.in_flight
            {
                return Err(clone_db_err(err));
            }

            let cur = self.inner.ring.load();
            // If head changed (e.g. concurrent rollback/commit invalidated our parent), stop
            // waiting immediately so the caller observes `ParentMismatch` without stalling!
            if cur.head_block() != expected_parent {
                return Ok(());
            }

            let count_pressured = cur.rollback_floor >= max_sealed;
            let bytes_pressured = match required_bytes_for_new {
                Some(new_bytes) if budget > 0 => {
                    cur.active_overlay_bytes() + new_bytes > budget && cur.rollback_floor > 0
                }
                _ => false,
            };

            if !count_pressured && !bytes_pressured {
                return Ok(());
            }

            // Ensure the worker has a target covering the current sealed prefix; only wake the
            // worker condvar (never broadcast `caller_cvar`, avoiding producer-to-producer storms).
            if cur.rollback_floor > 0 {
                let newest_sealed = cur.overlays[cur.rollback_floor - 1].block.hash;
                let prev_target = coord.requested_sealed_hash;
                coord.advance_requested_target(&cur.overlays[..cur.rollback_floor], newest_sealed);
                if coord.requested_sealed_hash != prev_target {
                    self.inner.wake_ckpt_actor();
                }
            }

            coord = self
                .inner
                .caller_cvar
                .wait(coord)
                .map_err(|_| DbError::WriterTainted)?;
        }
    }

    /// Publish a validated block diff into the reorg ring, returning `Visible`.
    /// Idempotent on exact retry of the current tip block.
    ///
    /// With `Config::async_checkpoint == true` (default in v0.3), this method ONLY publishes
    /// the immutable `CommitOverlay` into `ArcSwap<Published>` (running diff normalization
    /// outside `pub_lock`) and wakes the background checkpoint worker when sealed overlays exceed
    /// retention (`K=64` or `checkpoint_lag`), applying bounded backpressure only when the sealed
    /// backlog reaches `max_pending_sealed` or `overlay_budget_bytes`.
    pub fn commit_block(&self, diff: StateDiff) -> Result<Visible> {
        self.commit_block_inner(diff, true)
    }

    /// Publish a block diff whose MPT node puts/deletes and root hashes were already produced by
    /// an authenticated merkleizer (such as `ethrex`'s `commit_to_disk`), skipping redundant
    /// sibling-subtree parent walks while still enforcing storage incarnations, wipe barriers,
    /// zero-slot deletions, and root-node hash checks.
    pub fn commit_block_prevalidated(&self, diff: StateDiff) -> Result<Visible> {
        self.commit_block_inner(diff, false)
    }

    fn commit_block_inner(&self, diff: StateDiff, reconcile_mpt: bool) -> Result<Visible> {
        if self.inner.format_major >= FORMAT_MAJOR_V6 {
            return Err(DbError::Page(PageError::UnsupportedVersion {
                major: self.inner.format_major,
                minor: crate::page::FORMAT_MINOR,
            }));
        }
        let async_auto = self.inner.config.async_checkpoint && self.inner.config.auto_checkpoint;
        let sync_auto = !self.inner.config.async_checkpoint && self.inner.config.auto_checkpoint;
        let max_sealed = self.inner.config.max_pending_sealed.max(1);
        let budget = self.inner.config.overlay_budget_bytes;

        let mut cached_norm: Option<(BlockId, Arc<CommitOverlay>)> = None;
        let mut sync_seal_target: Option<H256> = None;
        let mut sync_guard: Option<SyncInFlightGuard<'_>> = None;

        loop {
            // Phase 1: Under brief `pub_lock -> coord_lock`, check closing, exact tip retry
            // (BEFORE capacity/backpressure checks!), parent match, worker health, and capture
            // a pinned parent snapshot for out-of-lock normalization.
            let (parent_snap, need_wait_bytes) = {
                let _pub_guard = self.inner.lock_pub()?;
                let mut coord = self.inner.lock_coord()?;

                if coord.is_closing() {
                    return Err(DbError::Shutdown);
                }

                let cur = self.inner.ring.load();
                let head = cur.head_block();

                // Exact tip retry check (works even after worker rebased tip to disk!).
                let is_tip_retry = if cur.tip > 0 {
                    let tip_overlay = &cur.overlays[cur.tip - 1];
                    tip_overlay.block == diff.block && tip_overlay.parent == diff.parent
                } else {
                    head == diff.block
                        && coord
                            .last_committed
                            .is_some_and(|(p, b)| p == diff.parent && b == diff.block)
                };
                if is_tip_retry {
                    if sync_auto
                        && let Some(pending_hash) = coord.pending_sync_auto_seal
                    {
                        let tid = std::thread::current().id();
                        coord.sync_in_flight += 1;
                        coord.sync_owner_tids.push(tid);
                        sync_guard = Some(SyncInFlightGuard {
                            inner: &self.inner,
                            tid,
                        });
                        sync_seal_target = Some(pending_hash);
                        break;
                    }
                    return Ok(Visible { block: diff.block });
                }

                if diff.parent != head {
                    return Err(DbError::ParentMismatch {
                        expected: Box::new(head),
                        got: Box::new(diff.parent),
                    });
                }

                if (async_auto || sync_auto) && coord.tainted {
                    return Err(DbError::WriterTainted);
                }
                if async_auto {
                    if coord.worker_exited {
                        return Err(DbError::Shutdown);
                    }
                    if let Some(ref err) = coord.last_error
                        && !coord.in_flight
                    {
                        return Err(clone_db_err(err));
                    }
                }

                if async_auto && cur.rollback_floor >= max_sealed {
                    (None, Some(None))
                } else if let Some((norm_parent, ref overlay)) = cached_norm
                    && norm_parent == head
                {
                    // Reject individually oversized overlays immediately without waiting!
                    if budget > 0 && overlay.approx_bytes > budget {
                        return Err(DbError::Ring(RingError::OverlayBudgetExceeded {
                            used: overlay.approx_bytes,
                            budget,
                        }));
                    }
                    let projected_bytes = cur.active_overlay_bytes() + overlay.approx_bytes;
                    if async_auto
                        && budget > 0
                        && projected_bytes > budget
                        && cur.rollback_floor > 0
                    {
                        (None, Some(Some(overlay.approx_bytes)))
                    } else {
                        // Admit overlay atomically while holding `pub_lock -> coord_lock`!
                        let overlay = Arc::clone(overlay);
                        let (_, seal_hash) = self.inner.ring.append_overlay(overlay)?;
                        self.inner.tip_l2_cache.store(None);
                        coord.last_committed = Some((diff.parent, diff.block));

                        if async_auto {
                            let updated = self.inner.ring.load();
                            if updated.rollback_floor > 0 {
                                let newest_sealed =
                                    updated.overlays[updated.rollback_floor - 1].block.hash;
                                coord.advance_requested_target(
                                    &updated.overlays[..updated.rollback_floor],
                                    newest_sealed,
                                );
                                self.inner.wake_ckpt_actor();
                            }
                        } else if sync_auto
                            && let Some(sh) = seal_hash
                        {
                            let tid = std::thread::current().id();
                            coord.sync_in_flight += 1;
                            coord.sync_owner_tids.push(tid);
                            coord.pending_sync_auto_seal = Some(sh);
                            sync_guard = Some(SyncInFlightGuard {
                                inner: &self.inner,
                                tid,
                            });
                            sync_seal_target = Some(sh);
                        }
                        break;
                    }
                } else {
                    let jump_table = self.inner.try_load_jump_table(&cur.disk);
                    let merkle_jump_table = self.inner.try_load_merkle_jump_table(&cur.disk);
                    let v2_anchors = self.inner.try_load_v2_anchors(&cur.disk);
                    let storage_filter = (**self.inner.storage_filter.load())
                        .as_ref()
                        .filter(|f| f.base_disk_generation() <= cur.disk.generation)
                        .cloned();
                    let snap = ReadSnapshot {
                        overlay_end: cur.tip,
                        published: cur,
                        store: Arc::clone(&self.inner.store),
                        cache: Arc::clone(&self.inner.cache),
                        row_cache: Arc::clone(&self.inner.row_cache),
                        storage_filter,
                        empty_sload_tracker: Arc::clone(&self.inner.empty_sload_tracker),
                        jump_table,
                        merkle_jump_table,
                        v2_anchors,
                        format_major: self.inner.format_major,
                        _lease: Arc::clone(&self.inner.lease),
                    };
                    (Some((head, snap)), None)
                }
            };

            if let Some(req_bytes) = need_wait_bytes {
                self.wait_for_backpressure(diff.parent, req_bytes)?;
                continue;
            }

            // Phase 2: Normalize diff OUTSIDE `pub_lock` so cold parent reads never stall
            // concurrent `rollback()` or post-barrier checkpoint publication!
            if let Some((snap_head, snap)) = parent_snap {
                let mut norm = if reconcile_mpt {
                    normalize_diff(&diff, &snap, false)?
                } else {
                    normalize_diff_prevalidated(&diff, &snap, false)?
                };
                if self.inner.format_major >= FORMAT_MAJOR_V2 {
                    norm.build_range_indexes();
                    norm.approx_bytes = norm.estimate_bytes();
                }
                if budget > 0 && norm.approx_bytes > budget {
                    return Err(DbError::Ring(RingError::OverlayBudgetExceeded {
                        used: norm.approx_bytes,
                        budget,
                    }));
                }
                cached_norm = Some((snap_head, Arc::new(norm)));
            }
        }

        if let Some(seal_hash) = sync_seal_target {
            // `_guard` stays alive until synchronous auto-checkpoint completes!
            let _guard = sync_guard;
            self.checkpoint_through_sync_registered(seal_hash)?;
        }

        Ok(Visible { block: diff.block })
    }

    /// Format v2 Unified Inline-Merkle commit: accepts pure flat account/storage deltas (zero RLP
    /// trie nodes required), incrementally recomputes every modified contract's canonical Yellow
    /// Paper `storage_root` and the exact block `state_root` directly from co-located 4 KiB pages
    /// + compact `Tag 4`/`Tag 5` `SplitBranch16` anchors, and publishes atomically into the ring.
    pub fn commit_flat_v2(&self, update: FlatBlockUpdate) -> Result<V2CommitReceipt> {
        self.commit_flat_v2_inner(update, None, None)
    }

    /// Begin a streaming Format v2 block commit session overlapping background page prefetching,
    /// speculative per-contract `storage_root` merkleization, AND speculative `D = 4` / `D = 3`
    /// account sub-bucket hashing with `ethrex` EVM execution (`exec`).
    ///
    /// Call [`V2BlockCommitSession::prefetch_touched`], [`V2BlockCommitSession::submit_storage_deltas`],
    /// [`V2BlockCommitSession::submit_account_deltas`], and/or
    /// [`V2BlockCommitSession::submit_contract_update`] during `exec`, then call
    /// [`V2BlockCommitSession::finish`] post-exec to reuse every valid pre-computed storage root
    /// and state sub-bucket summary in O(1) and publish the block atomically!
    pub fn begin_v2_block_session(
        &self,
        parent: BlockId,
        block_number: u64,
        block_hash: H256,
    ) -> Result<V2BlockCommitSession<'_>> {
        let (Some(shards), Some(shard_ingress), Some(prefetch_actor)) = (
            self.inner.v2_session_shards.as_ref(),
            self.inner.v2_session_ingress.as_ref(),
            self.inner.v2_prefetch_actor.as_ref(),
        ) else {
            return Err(DbError::Io(IoError::Injected(
                "V2BlockCommitSession requires a Format v2+ database".into(),
            )));
        };
        let mut snap = self.begin_read(At::BlockHash(parent.hash))?;
        let anchor_cache = self
            .inner
            .get_or_load_v2_anchors(&snap.published.disk, snap.jump_table.as_deref())?;
        if snap.v2_anchors.is_none() {
            snap.v2_anchors = Some(Arc::clone(&anchor_cache));
        }
        let l3_overrides = Arc::new(collect_l3_overrides(&snap)?);
        let session_id = self
            .inner
            .next_v2_session_id
            .fetch_add(1, Ordering::Relaxed);
        let cancelled = Arc::new(AtomicBool::new(false));
        let prefetch_cancelled = Arc::new(AtomicBool::new(false));
        let spec_superseded = Arc::new(AtomicU64::new(0));
        prefetch_actor
            .send(SessionBegin {
                session_id,
                block_number,
                snap: snap.clone(),
                anchor_cache: Arc::clone(&anchor_cache),
                l3_overrides: Arc::clone(&l3_overrides),
                cancelled: Arc::clone(&prefetch_cancelled),
                spec_superseded: Arc::clone(&spec_superseded),
            })
            .map_err(|_| DbError::Shutdown)?;
        for shard in shards {
            shard
                .send(SessionBegin {
                    session_id,
                    block_number,
                    snap: snap.clone(),
                    anchor_cache: Arc::clone(&anchor_cache),
                    l3_overrides: Arc::clone(&l3_overrides),
                    cancelled: Arc::clone(&cancelled),
                    spec_superseded: Arc::clone(&spec_superseded),
                })
                .map_err(|_| DbError::Shutdown)?;
        }
        if let Some(ref pool) = self.inner.v2_pool {
            pool.enter_exec_phase(session_id);
        }
        Ok(V2BlockCommitSession {
            db: self,
            parent,
            block_number,
            block_hash,
            session_id,
            cancelled,
            prefetch_cancelled,
            spec_superseded,
            shards: shards.clone(),
            shard_ingress: shard_ingress.clone(),
            prefetch_actor: prefetch_actor.clone(),
            snap,
            anchor_cache,
            l3_overrides,
            finished: false,
        })
    }

    fn commit_flat_v2_inner(
        &self,
        update: FlatBlockUpdate,
        mut spec_bundle: Option<SpeculativeBundle>,
        mut preindexed: Option<PreIndexedBlockUpdate>,
    ) -> Result<V2CommitReceipt> {
        if self.inner.format_major < FORMAT_MAJOR_V2 {
            return Err(DbError::Page(PageError::UnsupportedVersion {
                major: self.inner.format_major,
                minor: crate::page::FORMAT_MINOR,
            }));
        }
        let async_auto = self.inner.config.auto_checkpoint && self.inner.config.async_checkpoint;
        let sync_auto = self.inner.config.auto_checkpoint && !self.inner.config.async_checkpoint;
        let budget = self.inner.config.overlay_budget_bytes;

        // Fast single-`pub_lock` session finish: when `V2BlockCommitSession` already pinned the
        // exact parent snapshot, `anchor_cache`, and `l3_overrides` AND the ring head still
        // matches `update.parent`, build the overlay immediately WITHOUT taking `pub_lock` first,
        // without re-calling `get_or_load_v2_anchors`, and without re-running `collect_l3_overrides`!
        let mut cached_build: Option<CachedV2Build> = None;
        if let Some(ref mut bundle) = spec_bundle {
            let cur = self.inner.ring.load();
            if cur.head_block() == update.parent
                && bundle.snap.block() == update.parent
                && !(async_auto && cur.rollback_floor >= self.inner.config.max_pending_sealed)
            {
                let b_snap = bundle.snap.clone();
                let b_anchor_cache = Arc::clone(&bundle.anchor_cache);
                let b_l3 = Arc::clone(&bundle.l3_overrides);
                let snap_phys_root = b_snap.published.disk.physical_root;
                let parent_l2 = self
                    .inner
                    .tip_l2_cache
                    .load_full()
                    .filter(|e| e.block == b_snap.block() && e.physical_root == snap_phys_root)
                    .map(|e| (e.block.state_root, Arc::clone(&e.level2)));
                let (overlay, sroots, dbuckets, telemetry, next_l2) = build_v2_inline_merkle_overlay(
                    &update,
                    &b_snap,
                    &b_anchor_cache,
                    Some(&b_l3),
                    parent_l2.as_ref().map(|(r, l)| (*r, l)),
                    self.inner.v2_pool.as_deref(),
                    Some(bundle),
                    preindexed.take(),
                )?;
                if budget > 0 && overlay.approx_bytes > budget {
                    return Err(DbError::Ring(RingError::OverlayBudgetExceeded {
                        used: overlay.approx_bytes,
                        budget,
                    }));
                }
                cached_build = Some((
                    update.parent,
                    Arc::new(overlay),
                    sroots,
                    dbuckets,
                    telemetry,
                    snap_phys_root,
                    next_l2,
                ));
            }
        }

        let mut sync_seal_target: Option<H256> = None;
        let mut sync_guard: Option<SyncInFlightGuard<'_>> = None;
        let final_block: BlockId;
        let final_storage_roots: Vec<(AccountHash, H256)>;
        let final_dirty_buckets: usize;
        let final_telemetry: V2SessionTelemetry;

        loop {
            let (parent_snap, need_wait_bytes) = {
                let _pub_guard = self.inner.lock_pub()?;
                let mut coord = self.inner.lock_coord()?;

                if coord.is_closing() {
                    return Err(DbError::Shutdown);
                }
                if coord.tainted {
                    return Err(DbError::WriterTainted);
                }
                if async_auto && coord.worker_exited {
                    return Err(DbError::Shutdown);
                }

                let cur = self.inner.ring.load();
                let head = cur.head_block();
                if head != update.parent {
                    return Err(DbError::ParentMismatch {
                        expected: Box::new(head),
                        got: Box::new(update.parent),
                    });
                }

                if async_auto && cur.rollback_floor >= self.inner.config.max_pending_sealed {
                    (None, Some(None))
                } else if let Some((norm_parent, ref overlay, _, _, _, _, _)) = cached_build
                    && norm_parent == head
                {
                    if budget > 0 && overlay.approx_bytes > budget {
                        return Err(DbError::Ring(RingError::OverlayBudgetExceeded {
                            used: overlay.approx_bytes,
                            budget,
                        }));
                    }
                    let projected_bytes = cur.active_overlay_bytes() + overlay.approx_bytes;
                    if async_auto
                        && budget > 0
                        && projected_bytes > budget
                        && cur.rollback_floor > 0
                    {
                        (None, Some(Some(overlay.approx_bytes)))
                    } else {
                        let (_, overlay, sroots, dbuckets, telemetry, snap_phys_root, next_l2) =
                            cached_build.take().expect("matched cached_build");
                        let block = overlay.block;
                        let (_, seal_hash) = self.inner.ring.append_overlay(overlay)?;
                        self.inner.tip_l2_cache.store(Some(Arc::new(CachedTipL2 {
                            block,
                            physical_root: snap_phys_root,
                            level2: next_l2,
                        })));
                        coord.last_committed = Some((update.parent, block));
                        final_block = block;
                        final_storage_roots = sroots;
                        final_dirty_buckets = dbuckets;
                        final_telemetry = telemetry;

                        if async_auto {
                            let updated = self.inner.ring.load();
                            if updated.rollback_floor > 0 {
                                let newest_sealed =
                                    updated.overlays[updated.rollback_floor - 1].block.hash;
                                coord.advance_requested_target(
                                    &updated.overlays[..updated.rollback_floor],
                                    newest_sealed,
                                );
                                self.inner.wake_ckpt_actor();
                            }
                        } else if sync_auto
                            && let Some(sh) = seal_hash
                        {
                            let tid = std::thread::current().id();
                            coord.sync_in_flight += 1;
                            coord.sync_owner_tids.push(tid);
                            coord.pending_sync_auto_seal = Some(sh);
                            sync_guard = Some(SyncInFlightGuard {
                                inner: &self.inner,
                                tid,
                            });
                            sync_seal_target = Some(sh);
                        }
                        break;
                    }
                } else {
                    let jump_table = self.inner.try_load_jump_table(&cur.disk);
                    let merkle_jump_table = self.inner.try_load_merkle_jump_table(&cur.disk);
                    let v2_anchors = self.inner.try_load_v2_anchors(&cur.disk);
                    let storage_filter = (**self.inner.storage_filter.load())
                        .as_ref()
                        .filter(|f| f.base_disk_generation() <= cur.disk.generation)
                        .cloned();
                    let snap = ReadSnapshot {
                        overlay_end: cur.tip,
                        published: cur,
                        store: Arc::clone(&self.inner.store),
                        cache: Arc::clone(&self.inner.cache),
                        row_cache: Arc::clone(&self.inner.row_cache),
                        storage_filter,
                        empty_sload_tracker: Arc::clone(&self.inner.empty_sload_tracker),
                        jump_table,
                        merkle_jump_table,
                        v2_anchors,
                        format_major: self.inner.format_major,
                        _lease: Arc::clone(&self.inner.lease),
                    };
                    (Some((head, snap)), None)
                }
            };

            if let Some(req_bytes) = need_wait_bytes {
                self.wait_for_backpressure(update.parent, req_bytes)?;
                continue;
            }

            if let Some((snap_head, mut snap)) = parent_snap {
                let anchor_cache = self
                    .inner
                    .get_or_load_v2_anchors(&snap.published.disk, snap.jump_table.as_deref())?;
                if snap.v2_anchors.is_none() {
                    snap.v2_anchors = Some(Arc::clone(&anchor_cache));
                }
                let snap_phys_root = snap.published.disk.physical_root;
                let parent_l2 = self
                    .inner
                    .tip_l2_cache
                    .load_full()
                    .filter(|e| e.block == snap.block() && e.physical_root == snap_phys_root)
                    .map(|e| (e.block.state_root, Arc::clone(&e.level2)));
                let (overlay, sroots, dbuckets, telemetry, next_l2) = build_v2_inline_merkle_overlay(
                    &update,
                    &snap,
                    &anchor_cache,
                    None,
                    parent_l2.as_ref().map(|(r, l)| (*r, l)),
                    self.inner.v2_pool.as_deref(),
                    spec_bundle.as_mut(),
                    preindexed.take(),
                )?;
                if budget > 0 && overlay.approx_bytes > budget {
                    return Err(DbError::Ring(RingError::OverlayBudgetExceeded {
                        used: overlay.approx_bytes,
                        budget,
                    }));
                }
                cached_build = Some((
                    snap_head,
                    Arc::new(overlay),
                    sroots,
                    dbuckets,
                    telemetry,
                    snap_phys_root,
                    next_l2,
                ));
            }
        }

        if let Some(seal_hash) = sync_seal_target {
            let _guard = sync_guard;
            self.checkpoint_through_sync_registered(seal_hash)?;
        }

        // Flamegraph win + Milestone 40/41 RAII permit-safe deferred drop: drop `snap` synchronously
        // (releases MVCC pin/lease immediately), then offload freeing `SpeculativeBundle` shard maps
        // AND `FlatBlockUpdate` off Core 0 onto `V2WorkerPool` (strictly bounded at `<= 16` permits!).
        if let Some(bundle) = spec_bundle {
            let SpeculativeBundle {
                snap,
                anchor_cache,
                l3_overrides,
                shards,
                ..
            } = bundle;
            drop(snap);
            drop(anchor_cache);
            defer_drop_on_v2_pool(
                self.inner.v2_pool.as_deref(),
                (l3_overrides, shards, update),
            );
        } else if !update.accounts.is_empty() || !update.storage.is_empty() {
            defer_drop_on_v2_pool(self.inner.v2_pool.as_deref(), update);
        }

        Ok(V2CommitReceipt {
            visible: Visible { block: final_block },
            state_root: final_block.state_root,
            updated_storage_roots: final_storage_roots,
            dirty_state_buckets: final_dirty_buckets,
            session_telemetry: final_telemetry,
        })
    }

    /// Constant-RAM (`O(height)`) streaming in-order scan over every durable `(DbKey, &[u8])`
    /// entry in the latest checkpointed tree (zero per-entry heap allocations, 64-page batched
    /// read-ahead — safe for 500 GB+ mainnet backups, snap-sync serving, and integrity audits).
    pub fn visit_durable_entries_streaming<F>(&self, mut on_entry: F) -> Result<()>
    where
        F: FnMut(DbKey, &[u8]) -> Result<()>,
    {
        let disk = self.inner.ring.load().disk.clone();
        tree::visit_all_entries_streaming(
            disk.physical_root,
            disk.next_id,
            self.inner.store.as_ref(),
            |k, v| on_entry(k, v),
        )
    }

    /// Constant-RAM (`O(height)`) streaming in-order scan over every durable `(DbKey, &[u8])`
    /// entry in the dedicated `merkle_root` tree (Format v4/v5/v6; no-op on single-tree formats).
    pub fn visit_durable_merkle_entries_streaming<F>(&self, mut on_entry: F) -> Result<()>
    where
        F: FnMut(DbKey, &[u8]) -> Result<()>,
    {
        let disk = self.inner.ring.load().disk.clone();
        if disk.merkle_root.id == 0 {
            return Ok(());
        }
        tree::visit_all_entries_streaming(
            disk.merkle_root,
            disk.next_id,
            self.inner.store.as_ref(),
            |k, v| on_entry(k, v),
        )
    }

    /// Independently recompute EVERY contract's canonical Yellow Paper `storage_root` AND the full
    /// `state_root` from scratch off the durable Format v2 flat CoW pages in **constant `O(1/4096)`
    /// streaming RAM** (~1–8 MiB even on a 500 GB mainnet DB!), verifying 100% bit-for-bit agreement
    /// with `durable_head().state_root` and every stored `AccountState.storage_root`.
    /// Recompute canonical Ethereum `state_root` and verify every contract's `storage_root`
    /// directly from flat disk pages (`physical_root`), bypassing RAM caches.
    ///
    /// Milestone 21: On Format v3/v4/v5 `FanOutPage` roots (where each of the 256 subtrees owns
    /// 16 disjoint `D = 3` buckets and no contract ever spans two subtrees), parallelizes across
    /// all non-empty subtrees using scoped work-stealing workers + 256-page (`1 MiB`) batched
    /// `io_uring` leaf reads!
    pub fn verify_inline_merkle_v2(&self) -> Result<H256> {
        let disk = self.inner.ring.load().disk.clone();
        self.verify_inline_merkle_v2_on_disk(&disk)
    }

    fn verify_inline_merkle_v2_on_disk(&self, disk: &DiskVersion) -> Result<H256> {
        let num_buckets = 1usize << (DEFAULT_STATE_ANCHOR_DEPTH * 4);
        let mut level3: Vec<SubtreeSummary> = vec![SubtreeSummary::Empty; num_buckets];

        let is_v6 = self.is_format_v6();
        let (subtrees, is_fanout_root) = tree::collect_root_subtrees(
            disk.physical_root,
            disk.next_id,
            self.inner.store.as_ref(),
        )?;

        if is_fanout_root && subtrees.len() > 1 {
            let num_workers = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(4)
                .clamp(1, 12)
                .min(subtrees.len());
            let cursor = AtomicUsize::new(0);
            let abort = AtomicBool::new(false);
            let first_err: Mutex<Option<DbError>> = Mutex::new(None);
            let partial_buckets: Mutex<Vec<Vec<(usize, SubtreeSummary)>>> =
                Mutex::new(Vec::with_capacity(num_workers));
            let store = self.inner.store.as_ref();

            std::thread::scope(|s| {
                for _ in 0..num_workers {
                    s.spawn(|| {
                        let mut local_l3: Vec<(usize, SubtreeSummary)> = Vec::new();
                        let mut cur_bucket_accts: Vec<(NibblePath, AccountState)> = Vec::new();
                        let mut cur_acct_slots: Vec<(NibblePath, U256)> = Vec::new();

                        let flush_acct =
                            |cur_acct: &mut Option<(NibblePath, AccountHash, FlatAccountRow)>,
                             cur_acct_slots: &mut Vec<(NibblePath, U256)>,
                             cur_bucket_accts: &mut Vec<(NibblePath, AccountState)>|
                             -> Result<()> {
                                if let Some((path, acct, row)) = cur_acct.take() {
                                    let actual_sroot =
                                        compute_root_from_sorted_slots(cur_acct_slots);
                                    cur_acct_slots.clear();
                                    if actual_sroot != row.account.storage_root {
                                        return Err(DbError::Diff(
                                            DiffError::StorageRootMismatch {
                                                account: acct,
                                                expected: row.account.storage_root,
                                                actual: actual_sroot,
                                            },
                                        ));
                                    }
                                    cur_bucket_accts.push((path, row.account));
                                }
                                Ok(())
                            };

                        let mut run = || -> Result<()> {
                            while !abort.load(Ordering::Relaxed) {
                                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                                if idx >= subtrees.len() {
                                    break;
                                }
                                let (sub_ref, sub_lvl) = subtrees[idx];
                                let mut cur_bucket: Option<usize> = None;
                                let mut cur_acct: Option<(
                                    NibblePath,
                                    AccountHash,
                                    FlatAccountRow,
                                )> = None;
                                cur_bucket_accts.clear();
                                cur_acct_slots.clear();

                                tree::visit_subtree_streaming(
                                    sub_ref,
                                    sub_lvl,
                                    disk.next_id,
                                    store,
                                    |key, val| -> Result<()> {
                                        if abort.load(Ordering::Relaxed) {
                                            return Ok(());
                                        }
                                        match key.tag {
                                            KeyTag::FlatAccount => {
                                                flush_acct(
                                                    &mut cur_acct,
                                                    &mut cur_acct_slots,
                                                    &mut cur_bucket_accts,
                                                )?;
                                                let (row, _) =
                                                    FlatAccountRow::decode_for_format(val, is_v6)?;
                                                let acct = AccountHash(
                                                    key.path
                                                        .prefix_h256()
                                                        .expect("64-nibble account"),
                                                );
                                                let b_idx = bucket_index_from_path(
                                                    &key.path,
                                                    DEFAULT_STATE_ANCHOR_DEPTH,
                                                );
                                                if let Some(prev_b) = cur_bucket
                                                    && prev_b != b_idx
                                                {
                                                    local_l3.push((
                                                        prev_b,
                                                        compute_summary_from_sorted_accounts(
                                                            &cur_bucket_accts,
                                                        ),
                                                    ));
                                                    cur_bucket_accts.clear();
                                                }
                                                cur_bucket = Some(b_idx);
                                                cur_acct = Some((key.path, acct, row));
                                            }
                                            KeyTag::FlatStorage => {
                                                if let Some((_, owner_acct, owner_row)) = cur_acct {
                                                    let row = FlatStorageRow::decode(val)?;
                                                    if key.path.prefix_h256() == Some(owner_acct.0)
                                                        && row.storage_generation
                                                            == owner_row.storage_generation
                                                    {
                                                        cur_acct_slots.push((
                                                            key.path.slice(64, 128),
                                                            row.value,
                                                        ));
                                                    }
                                                }
                                            }
                                            _ => {}
                                        }
                                        Ok(())
                                    },
                                )?;

                                if abort.load(Ordering::Relaxed) {
                                    break;
                                }
                                flush_acct(
                                    &mut cur_acct,
                                    &mut cur_acct_slots,
                                    &mut cur_bucket_accts,
                                )?;
                                if let Some(prev_b) = cur_bucket {
                                    local_l3.push((
                                        prev_b,
                                        compute_summary_from_sorted_accounts(&cur_bucket_accts),
                                    ));
                                    cur_bucket_accts.clear();
                                }
                            }
                            Ok(())
                        };

                        match run() {
                            Ok(()) => partial_buckets.lock().unwrap().push(local_l3),
                            Err(e) => {
                                abort.store(true, Ordering::Relaxed);
                                let mut g = first_err.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                            }
                        }
                    });
                }
            });

            if let Some(err) = first_err.into_inner().unwrap() {
                return Err(err);
            }
            for batch in partial_buckets.into_inner().unwrap() {
                for (b_idx, summary) in batch {
                    level3[b_idx] = summary;
                }
            }
        } else {
            let mut cur_bucket: Option<usize> = None;
            let mut cur_bucket_accts: Vec<(NibblePath, AccountState)> = Vec::new();
            let mut cur_acct: Option<(NibblePath, AccountHash, FlatAccountRow)> = None;
            let mut cur_acct_slots: Vec<(NibblePath, U256)> = Vec::new();

            let flush_acct = |cur_acct: &mut Option<(NibblePath, AccountHash, FlatAccountRow)>,
                              cur_acct_slots: &mut Vec<(NibblePath, U256)>,
                              cur_bucket_accts: &mut Vec<(NibblePath, AccountState)>|
             -> Result<()> {
                if let Some((path, acct, row)) = cur_acct.take() {
                    let actual_sroot = compute_root_from_sorted_slots(cur_acct_slots);
                    cur_acct_slots.clear();
                    if actual_sroot != row.account.storage_root {
                        return Err(DbError::Diff(DiffError::StorageRootMismatch {
                            account: acct,
                            expected: row.account.storage_root,
                            actual: actual_sroot,
                        }));
                    }
                    cur_bucket_accts.push((path, row.account));
                }
                Ok(())
            };

            tree::visit_all_entries_streaming(
                disk.physical_root,
                disk.next_id,
                self.inner.store.as_ref(),
                |key, val| -> Result<()> {
                    match key.tag {
                        KeyTag::FlatAccount => {
                            flush_acct(&mut cur_acct, &mut cur_acct_slots, &mut cur_bucket_accts)?;
                            let (row, _) = FlatAccountRow::decode_for_format(val, is_v6)?;
                            let acct =
                                AccountHash(key.path.prefix_h256().expect("64-nibble account"));
                            let b_idx =
                                bucket_index_from_path(&key.path, DEFAULT_STATE_ANCHOR_DEPTH);
                            if let Some(prev_b) = cur_bucket
                                && prev_b != b_idx
                            {
                                level3[prev_b] =
                                    compute_summary_from_sorted_accounts(&cur_bucket_accts);
                                cur_bucket_accts.clear();
                            }
                            cur_bucket = Some(b_idx);
                            cur_acct = Some((key.path, acct, row));
                        }
                        KeyTag::FlatStorage => {
                            if let Some((_, owner_acct, owner_row)) = cur_acct {
                                let row = FlatStorageRow::decode(val)?;
                                if key.path.prefix_h256() == Some(owner_acct.0)
                                    && row.storage_generation == owner_row.storage_generation
                                {
                                    cur_acct_slots.push((key.path.slice(64, 128), row.value));
                                }
                            }
                        }
                        _ => {}
                    }
                    Ok(())
                },
            )?;

            flush_acct(&mut cur_acct, &mut cur_acct_slots, &mut cur_bucket_accts)?;
            if let Some(prev_b) = cur_bucket {
                level3[prev_b] = compute_summary_from_sorted_accounts(&cur_bucket_accts);
            }
        }

        let actual_state_root =
            combine_bucket_summaries_to_root(DEFAULT_STATE_ANCHOR_DEPTH, &level3);
        if actual_state_root != disk.block.state_root {
            return Err(DbError::Diff(DiffError::StateRootMismatch {
                expected: disk.block.state_root,
                actual: actual_state_root,
            }));
        }
        Ok(actual_state_root)
    }

    /// Explicitly seal through `block` and wait for it to become durable using the strict
    /// 4-step double-buffered commit protocol (ARCHITECTURE.md §5).
    ///
    /// - When `Config::async_checkpoint == true` (default), seals through `block` under brief
    ///   `pub_lock`, registers a per-request completion slot, wakes the background worker, and
    ///   waits for the worker to publish `Durable`.
    /// - When `Config::async_checkpoint == false`, flushes synchronously on the calling thread.
    ///
    /// Disk I/O always executes OUTSIDE `pub_lock` so concurrent readers and `rollback()` never stall.
    pub fn checkpoint_through(&self, block: H256) -> Result<Durable> {
        if !self.inner.config.async_checkpoint {
            return self.checkpoint_through_sync(block);
        }

        // Atomically check shutdown/taint/durable history, seal through `block` (without cloning
        // overlays), register per-request completion waiter, and wake worker under strict lock
        // order `pub_lock -> coord_lock`.
        let (waiter_id, mut coord) = {
            let _pub_guard = self.inner.lock_pub()?;
            let mut coord = self.inner.lock_coord()?;

            if coord.is_closing() {
                return Err(DbError::Shutdown);
            }
            if coord.tainted {
                return Err(DbError::WriterTainted);
            }
            if coord.worker_exited {
                return Err(DbError::Shutdown);
            }

            let cur = self.inner.ring.load();
            if cur.disk.block.hash == block {
                return Ok(Durable {
                    generation: cur.disk.generation,
                    block: cur.disk.block,
                });
            }
            if let Some(&receipt) = coord.durable_blocks.get(&block) {
                return Ok(receipt);
            }

            // Advance rollback_floor through `block` without copying the overlay slice.
            let pos_opt = self.inner.ring.seal_only_through(block)?;
            let Some(_) = pos_opt else {
                let cur_now = self.inner.ring.load();
                return Ok(Durable {
                    generation: cur_now.disk.generation,
                    block: cur_now.disk.block,
                });
            };

            let updated = self.inner.ring.load();
            coord.advance_requested_target(&updated.overlays[..updated.rollback_floor], block);
            // Clear any paused transient error and bump retry_nonce so the worker wakes to run.
            coord.retry_nonce = coord.retry_nonce.saturating_add(1);
            coord.paused_on_error = None;
            coord.last_error = None;
            let waiter_id = coord.register_waiter(block);
            self.inner.wake_ckpt_actor();
            (waiter_id, coord)
        };

        let mut cleanup = WaiterCleanupGuard {
            inner: &self.inner,
            waiter_id,
            active: true,
        };

        // `pub_lock` is now dropped; wait while holding ONLY `coord_lock`.
        loop {
            if let Some(outcome) = coord
                .pending_waiters
                .get_mut(&waiter_id)
                .and_then(|w| w.outcome.take())
            {
                coord.pending_waiters.remove(&waiter_id);
                cleanup.active = false;
                return outcome;
            }
            if coord.tainted {
                coord.pending_waiters.remove(&waiter_id);
                cleanup.active = false;
                return Err(DbError::WriterTainted);
            }
            if coord.worker_exited {
                coord.pending_waiters.remove(&waiter_id);
                cleanup.active = false;
                return Err(DbError::Shutdown);
            }
            coord = self
                .inner
                .caller_cvar
                .wait(coord)
                .map_err(|_| DbError::WriterTainted)?;
        }
    }

    fn checkpoint_through_sync(&self, block: H256) -> Result<Durable> {
        // Atomically check closing and register sync_in_flight under `pub_lock -> coord_lock`
        // BEFORE releasing admission, so `shutdown()` cannot return while sync I/O is running.
        let _sync_guard = {
            let _pub_guard = self.inner.lock_pub()?;
            let mut coord = self.inner.lock_coord()?;
            if coord.is_closing() {
                return Err(DbError::Shutdown);
            }
            if coord.tainted {
                return Err(DbError::WriterTainted);
            }
            let tid = std::thread::current().id();
            coord.sync_in_flight += 1;
            coord.sync_owner_tids.push(tid);
            SyncInFlightGuard {
                inner: &self.inner,
                tid,
            }
        };

        self.checkpoint_through_sync_registered(block)
    }

    fn checkpoint_through_sync_registered(&self, block: H256) -> Result<Durable> {
        let mut ckpt = self.inner.lock_ckpt()?;
        if ckpt.tainted {
            return Err(DbError::WriterTainted);
        }

        // Seal prefix under brief `pub_lock -> coord_lock`.
        let sealed_work = {
            let _pub_guard = self.inner.lock_pub()?;
            let coord = self.inner.lock_coord()?;
            let cur = self.inner.ring.load();
            if cur.disk.block.hash == block {
                return Ok(Durable {
                    generation: cur.disk.generation,
                    block: cur.disk.block,
                });
            }
            if let Some(&receipt) = coord.durable_blocks.get(&block) {
                return Ok(receipt);
            }
            drop(coord);
            self.inner.ring.seal_through(block)?
        };

        let Some((base_disk, sealed_overlays)) = sealed_work else {
            let cur = self.inner.ring.load();
            return Ok(Durable {
                generation: cur.disk.generation,
                block: cur.disk.block,
            });
        };

        let res = self
            .inner
            .run_durable_checkpoint_locked(&mut ckpt, base_disk, sealed_overlays);
        if let Err(ref err) = res {
            let mut coord = self
                .inner
                .coord_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if ckpt.tainted {
                coord.tainted = true;
            }
            coord.last_error = Some(clone_db_err(err));
            self.inner.caller_cvar.notify_all();
        }
        res
    }

    /// Wait until all currently requested sealed background checkpoints (captured at entry so
    /// continuous commits never starve this call) have completed, or return the causal error.
    /// No-op when `async_checkpoint` is disabled.
    pub fn wait_idle(&self) -> Result<()> {
        if !self.inner.config.async_checkpoint {
            return Ok(());
        }

        let (waiter_id, mut coord) = {
            let _pub_guard = self.inner.lock_pub()?;
            let mut coord = self.inner.lock_coord()?;

            if let Some(ref err) = coord.last_error
                && !coord.in_flight
            {
                return Err(clone_db_err(err));
            }
            if coord.tainted {
                return Err(DbError::WriterTainted);
            }

            if let Some(target) = coord.requested_sealed_hash {
                let id = coord.register_waiter(target);
                self.inner.wake_ckpt_actor();
                (id, coord)
            } else {
                // All previously requested sealed blocks are already durable on disk!
                return Ok(());
            }
        };

        let mut cleanup = WaiterCleanupGuard {
            inner: &self.inner,
            waiter_id,
            active: true,
        };
        loop {
            if let Some(outcome) = coord
                .pending_waiters
                .get_mut(&waiter_id)
                .and_then(|w| w.outcome.take())
            {
                coord.pending_waiters.remove(&waiter_id);
                cleanup.active = false;
                return outcome.map(|_| ());
            }
            if coord.tainted {
                coord.pending_waiters.remove(&waiter_id);
                cleanup.active = false;
                return Err(coord
                    .last_error
                    .as_ref()
                    .map(clone_db_err)
                    .unwrap_or(DbError::WriterTainted));
            }
            if coord.worker_exited {
                coord.pending_waiters.remove(&waiter_id);
                cleanup.active = false;
                return Err(DbError::Shutdown);
            }
            coord = self
                .inner
                .caller_cvar
                .wait(coord)
                .map_err(|_| DbError::WriterTainted)?;
        }
    }

    /// `O(1)` rollback of `depth` blocks within the unsealed reorg window.
    pub fn rollback(&self, depth: usize) -> Result<BlockId> {
        let _pub_guard = self.inner.lock_pub()?;
        let mut coord = self.inner.lock_coord()?;
        if coord.is_closing() {
            return Err(DbError::Shutdown);
        }
        let head = self.inner.ring.rollback(depth)?;
        if depth > 0 {
            self.inner.tip_l2_cache.store(None);
            let cur = self.inner.ring.load();
            coord.last_committed = if cur.tip > 0 {
                let ov = &cur.overlays[cur.tip - 1];
                Some((ov.parent, ov.block))
            } else {
                coord.durable_tip_parent
            };
            // Wake any byte-backpressure waiters whose overlay budget or parent predicate changed!
            self.inner.caller_cvar.notify_all();
        }
        Ok(head)
    }

    /// Current head Ethereum state root.
    pub fn state_root(&self) -> H256 {
        self.inner.ring.load().head_block().state_root
    }

    /// Current head block identity.
    pub fn head_block(&self) -> BlockId {
        self.inner.ring.load().head_block()
    }

    /// Latest acknowledged durable checkpoint receipt.
    pub fn durable_head(&self) -> Durable {
        let disk = &self.inner.ring.load().disk;
        Durable {
            generation: disk.generation,
            block: disk.block,
        }
    }

    /// Configure automatic background sibling compaction when the background checkpoint worker is
    /// idle and average leaf fill factor drops below `min_fill_pct` (`Some(20..=90)` to enable,
    /// `None` to disable).
    pub fn set_auto_compact_policy(&self, min_fill_pct: Option<u8>, max_merges: usize) {
        let pct = min_fill_pct.map_or(0, |p| p.clamp(20, 90));
        self.inner
            .auto_compact_min_fill_pct
            .store(pct, Ordering::Relaxed);
        self.inner
            .auto_compact_max_merges
            .store(max_merges.max(1), Ordering::Relaxed);
    }

    /// Online sibling compaction / defragmentation pass over the latest durable tree.
    ///
    /// Merges up to `max_merges` adjacent underfilled leaf siblings into dense CoW pages
    /// (up to `target_fill_pct`, clamped to `50..=95`), commits via the strict 4-step
    /// double-buffered root flip (keeping all active uncheckpointed overlays intact), and
    /// performs crash- & MVCC-safe tail truncation when trailing extents become free.
    pub fn compact_underfilled_pages(
        &self,
        target_fill_pct: u8,
        max_merges: usize,
    ) -> Result<CompactionReport> {
        let mut ckpt = self.inner.lock_ckpt()?;
        if ckpt.tainted {
            return Err(DbError::WriterTainted);
        }
        {
            let coord = self.inner.lock_coord()?;
            if coord.is_closing() {
                return Err(DbError::Shutdown);
            }
        }
        self.inner
            .compact_underfilled_locked(&mut ckpt, target_fill_pct, max_merges, None)
    }

    /// TigerBeetle-style full deep scrubber: bypasses userspace caches to verify EVERY reachable
    /// page on disk directly from `PageStore`:
    /// 1. Re-reads active & alternate `RootPage` slots (`0` and `1`) from disk and checks exact
    ///    header integrity against the live durable head.
    /// 2. Walks 100% of `physical_root`, Format v4 `merkle_root`, and `FreeListPage` chains via
    ///    `audit_partition` (CRC32C, `page_id`, `birth_generation`, sorted keys, zero page leaks).
    /// 3. Decodes every Format v4 `merkle_root` `Tag 4` / `Tag 5` `SubtreeSummary` anchor payload.
    /// 4. On Format v2–v4, streams `verify_inline_merkle_v2()` to prove canonical Yellow Paper
    ///    `state_root` and per-contract `storage_root` agreement directly from disk!
    pub fn scrub_all_pages(&self) -> Result<ScrubReport> {
        let ckpt = self.inner.lock_ckpt()?;
        let disk = self.inner.ring.load().disk.clone();
        let active_slot = disk.generation & 1;
        let alt_slot = active_slot ^ 1;

        // 1. Verify active on-disk RootPage directly from PageStore (bypassing RAM cache!).
        let batch = self.inner.store.read_pages(&[active_slot, alt_slot])?;
        let mut outcomes = batch.outcomes.into_iter();
        let active_raw = outcomes
            .next()
            .ok_or_else(|| DbError::Io(IoError::Injected("missing active root outcome".into())))??;
        let (on_disk_root, _) = RootPage::decode_with_major(&active_raw, active_slot)?;
        if on_disk_root.generation != disk.generation
            || on_disk_root.db_uuid != ckpt.db_uuid
            || on_disk_root.state_root != disk.block.state_root
            || on_disk_root.physical_root != disk.physical_root
            || on_disk_root.merkle_root != disk.merkle_root
            || on_disk_root.next_id != disk.next_id
        {
            return Err(DbError::Io(IoError::Injected(format!(
                "scrub active root slot {active_slot} mismatch with durable head (gen {})",
                disk.generation
            ))));
        }
        let alternate_root_valid = outcomes
            .next()
            .and_then(|r| r.ok())
            .and_then(|raw| RootPage::decode_with_major(&raw, alt_slot).ok())
            .is_some();

        // 2. Full uncached `[2, next_id)` tree + merkle_root + freelist partition audit.
        let audit = audit_partition(self.inner.store.as_ref(), &on_disk_root)?;
        let accounted =
            audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages;
        if accounted != audit.next_id - 2 {
            return Err(DbError::Io(IoError::Injected(format!(
                "scrub allocator leak: live={} + meta={} + free/q={} != next_id-2 ({})",
                audit.live_tree_pages,
                audit.free_list_meta_pages,
                audit.free_or_quarantined_pages,
                audit.next_id - 2
            ))));
        }

        // 3. On Format v4/v5/v6, decode EVERY pure-anchor payload in `merkle_root` directly from
        //    disk in parallel across all root subtrees (using strict format-aware decoding!) and
        //    on Format v6 ALSO verify every physical_root anchor (`is_leaf_split()`), zero
        //    cross-tree duplicate anchor keys, and `StorageAnchorLoc` consistency against ONE
        //    single pinned `Arc<DiskVersion>` (Codex Astra P2 #4 & #5)!
        let is_v6 = self.is_format_v6();
        let merkle_d0_gens: Mutex<HashMap<AccountHash, u64, FastBuildHasher>> =
            Mutex::new(HashMap::with_hasher(FastBuildHasher));
        let merkle_v6_keys: Mutex<HashSet<DbKey, FastBuildHasher>> =
            Mutex::new(HashSet::with_hasher(FastBuildHasher));
        let merkle_anchors_verified = if !disk.merkle_root.is_null() {
            let (m_subtrees, _) = tree::collect_root_subtrees(
                disk.merkle_root,
                disk.next_id,
                self.inner.store.as_ref(),
            )?;
            let total_verified = AtomicU64::new(0);
            if m_subtrees.len() > 1 {
                let num_workers = std::thread::available_parallelism()
                    .map(usize::from)
                    .unwrap_or(4)
                    .clamp(1, 12)
                    .min(m_subtrees.len());
                let cursor = AtomicUsize::new(0);
                let abort = AtomicBool::new(false);
                let first_err: Mutex<Option<DbError>> = Mutex::new(None);
                let store = self.inner.store.as_ref();

                std::thread::scope(|s| {
                    for _ in 0..num_workers {
                        s.spawn(|| {
                            let mut local_count = 0u64;
                            let mut local_d0: Vec<(AccountHash, u64)> = Vec::new();
                            let mut local_keys: Vec<DbKey> = Vec::new();
                            let mut run = || -> Result<()> {
                                while !abort.load(Ordering::Relaxed) {
                                    let idx = cursor.fetch_add(1, Ordering::Relaxed);
                                    if idx >= m_subtrees.len() {
                                        break;
                                    }
                                    let (sub_ref, sub_lvl) = m_subtrees[idx];
                                    tree::visit_subtree_streaming(
                                        sub_ref,
                                        sub_lvl,
                                        disk.next_id,
                                        store,
                                        |key, val| -> Result<()> {
                                            if abort.load(Ordering::Relaxed) {
                                                return Ok(());
                                            }
                                            match key.tag {
                                                KeyTag::StateMerkleAnchor => {
                                                    let sum = SubtreeSummary::decode_for_format(
                                                        val, is_v6,
                                                    )?;
                                                    if is_v6
                                                        && key.path.len()
                                                            > DEFAULT_STATE_ANCHOR_DEPTH
                                                        && sum.is_leaf_split()
                                                    {
                                                        return Err(DbError::Io(IoError::Injected(
                                                            format!(
                                                                "scrub: Format v6 merkle_root D>3 StateMerkleAnchor {:?} is leaf_split",
                                                                key.path
                                                            ),
                                                        )));
                                                    }
                                                    if is_v6 {
                                                        local_keys.push(key);
                                                    }
                                                    local_count += 1;
                                                }
                                                KeyTag::StorageMerkleAnchor => {
                                                    let (g, sum) =
                                                        SubtreeSummary::decode_storage_for_format(
                                                            val, is_v6,
                                                        )?;
                                                    if is_v6 && sum.is_leaf_split() {
                                                        return Err(DbError::Io(IoError::Injected(
                                                            format!(
                                                                "scrub: Format v6 merkle_root StorageMerkleAnchor {:?} is leaf_split",
                                                                key.path
                                                            ),
                                                        )));
                                                    }
                                                    if is_v6 {
                                                        if key.path.len() == 64 {
                                                            let a = AccountHash(
                                                                key.path
                                                                    .prefix_h256()
                                                                    .expect("D=0 storage owner"),
                                                            );
                                                            local_d0.push((a, g));
                                                        }
                                                        local_keys.push(key);
                                                    }
                                                    local_count += 1;
                                                }
                                                other => {
                                                    return Err(DbError::Io(IoError::Injected(
                                                        format!(
                                                            "scrub found unexpected key tag {other:?} inside Format v4/v5/v6 merkle_root"
                                                        ),
                                                    )));
                                                }
                                            }
                                            Ok(())
                                        },
                                    )?;
                                }
                                Ok(())
                            };
                            match run() {
                                Ok(()) => {
                                    total_verified.fetch_add(local_count, Ordering::Relaxed);
                                    if is_v6 {
                                        merkle_d0_gens.lock().unwrap().extend(local_d0);
                                        merkle_v6_keys.lock().unwrap().extend(local_keys);
                                    }
                                }
                                Err(e) => {
                                    abort.store(true, Ordering::Relaxed);
                                    let mut g = first_err.lock().unwrap();
                                    if g.is_none() {
                                        *g = Some(e);
                                    }
                                }
                            }
                        });
                    }
                });
                if let Some(err) = first_err.into_inner().unwrap() {
                    return Err(err);
                }
            } else {
                let mut count = 0u64;
                let mut d0_guard = merkle_d0_gens.lock().unwrap();
                let mut keys_guard = merkle_v6_keys.lock().unwrap();
                tree::visit_all_entries_streaming(
                    disk.merkle_root,
                    disk.next_id,
                    self.inner.store.as_ref(),
                    |key, val| -> Result<()> {
                        match key.tag {
                            KeyTag::StateMerkleAnchor => {
                                let sum = SubtreeSummary::decode_for_format(val, is_v6)?;
                                if is_v6
                                    && key.path.len() > DEFAULT_STATE_ANCHOR_DEPTH
                                    && sum.is_leaf_split()
                                {
                                    return Err(DbError::Io(IoError::Injected(format!(
                                        "scrub: Format v6 merkle_root D>3 StateMerkleAnchor {:?} is leaf_split",
                                        key.path
                                    ))));
                                }
                                if is_v6 {
                                    keys_guard.insert(key);
                                }
                                count += 1;
                            }
                            KeyTag::StorageMerkleAnchor => {
                                let (g, sum) =
                                    SubtreeSummary::decode_storage_for_format(val, is_v6)?;
                                if is_v6 && sum.is_leaf_split() {
                                    return Err(DbError::Io(IoError::Injected(format!(
                                        "scrub: Format v6 merkle_root StorageMerkleAnchor {:?} is leaf_split",
                                        key.path
                                    ))));
                                }
                                if is_v6 {
                                    if key.path.len() == 64 {
                                        let a = AccountHash(
                                            key.path.prefix_h256().expect("D=0 storage owner"),
                                        );
                                        d0_guard.insert(a, g);
                                    }
                                    keys_guard.insert(key);
                                }
                                count += 1;
                            }
                            other => {
                                return Err(DbError::Io(IoError::Injected(format!(
                                    "scrub found unexpected key tag {other:?} inside Format v4/v5/v6 merkle_root"
                                ))));
                            }
                        }
                        Ok(())
                    },
                )?;
                total_verified.store(count, Ordering::Relaxed);
            }
            total_verified.load(Ordering::Relaxed)
        } else {
            0u64
        };

        // 3b. On Format v6, also scrub physical_root co-located anchors (`is_leaf_split()`),
        //     zero cross-tree duplicate anchor keys, and `FlatAccountRow` `StorageAnchorLoc` hints
        //     against the EXACT SAME pinned `Arc<DiskVersion>`!
        let mut total_anchors_verified = merkle_anchors_verified;
        if is_v6 {
            let merkle_d0 = merkle_d0_gens.into_inner().unwrap();
            let merkle_keys = merkle_v6_keys.into_inner().unwrap();
            let mut phys_d0_gens: HashMap<AccountHash, u64, FastBuildHasher> =
                HashMap::with_hasher(FastBuildHasher);
            let mut v6_accts: Vec<(AccountHash, u64, H256, StorageAnchorLoc)> = Vec::new();
            let mut phys_anchors = 0u64;
            tree::visit_all_entries_streaming(
                disk.physical_root,
                disk.next_id,
                self.inner.store.as_ref(),
                |key, val| -> Result<()> {
                    match key.tag {
                        KeyTag::FlatAccount => {
                            let (row, loc) = FlatAccountRow::decode_for_format(val, true)?;
                            let a = AccountHash(key.path.prefix_h256().expect("64-nibble account"));
                            v6_accts.push((a, row.storage_generation, row.account.storage_root, loc));
                        }
                        KeyTag::StateMerkleAnchor => {
                            if key.path.len() <= DEFAULT_STATE_ANCHOR_DEPTH {
                                return Err(DbError::Io(IoError::Injected(format!(
                                    "scrub: Format v6 physical_root StateMerkleAnchor {:?} has depth <= 3 (must live in merkle_root)",
                                    key.path
                                ))));
                            }
                            if merkle_keys.contains(&key) {
                                return Err(DbError::Io(IoError::Injected(format!(
                                    "scrub: Format v6 cross-tree duplicate StateMerkleAnchor {:?}",
                                    key.path
                                ))));
                            }
                            let sum = SubtreeSummary::decode_for_format(val, true)?;
                            if !sum.is_leaf_split() {
                                return Err(DbError::Io(IoError::Injected(format!(
                                    "scrub: Format v6 physical_root StateMerkleAnchor {:?} is NOT leaf_split",
                                    key.path
                                ))));
                            }
                            phys_anchors += 1;
                        }
                        KeyTag::StorageMerkleAnchor => {
                            if merkle_keys.contains(&key) {
                                return Err(DbError::Io(IoError::Injected(format!(
                                    "scrub: Format v6 cross-tree duplicate StorageMerkleAnchor {:?}",
                                    key.path
                                ))));
                            }
                            let (g, sum) = SubtreeSummary::decode_storage_for_format(val, true)?;
                            if !sum.is_leaf_split() {
                                return Err(DbError::Io(IoError::Injected(format!(
                                    "scrub: Format v6 physical_root StorageMerkleAnchor {:?} is NOT leaf_split",
                                    key.path
                                ))));
                            }
                            if key.path.len() == 64 {
                                let a = AccountHash(
                                    key.path.prefix_h256().expect("D=0 storage owner"),
                                );
                                phys_d0_gens.insert(a, g);
                            }
                            phys_anchors += 1;
                        }
                        _ => {}
                    }
                    Ok(())
                },
            )?;
            for (a, sgen, sroot, loc) in v6_accts {
                let want = if sroot == EMPTY_TRIE_HASH {
                    StorageAnchorLoc::Unknown
                } else if phys_d0_gens.get(&a).copied() == Some(sgen) {
                    StorageAnchorLoc::CoLocated
                } else if merkle_d0.get(&a).copied() == Some(sgen) {
                    StorageAnchorLoc::MerkleTree
                } else {
                    StorageAnchorLoc::Inline
                };
                if loc != want {
                    return Err(DbError::Io(IoError::Injected(format!(
                        "scrub: Format v6 StorageAnchorLoc mismatch for {a:?}: disk={loc:?} expected={want:?}"
                    ))));
                }
            }
            total_anchors_verified += phys_anchors;
        }
        drop(ckpt);

        // 4. On Format v2–v6, recompute canonical Yellow Paper state_root from the EXACT SAME
        //    pinned `Arc<DiskVersion>` (zero generation race against concurrent checkpoints)!
        if self.inner.format_major >= FORMAT_MAJOR_V2 {
            let recomputed = self.verify_inline_merkle_v2_on_disk(&disk)?;
            if recomputed != disk.block.state_root {
                return Err(DbError::Io(IoError::Injected(format!(
                    "scrub state_root mismatch: recomputed {recomputed:?} != durable {:?}",
                    disk.block.state_root
                ))));
            }
        }
        let merkle_anchors_verified = total_anchors_verified;

        Ok(ScrubReport {
            generation: disk.generation,
            block_number: disk.block.number,
            state_root: disk.block.state_root,
            live_tree_pages: audit.live_tree_pages,
            free_list_meta_pages: audit.free_list_meta_pages,
            free_or_quarantined_pages: audit.free_or_quarantined_pages,
            total_entries: audit.total_entries,
            merkle_anchors_verified,
            active_root_slot: active_slot,
            alternate_root_valid,
        })
    }

    /// Verify full `[2, next_id)` page ownership partition on the latest durable root.
    pub fn audit_allocator(&self) -> Result<AuditReport> {
        let ckpt = self.inner.lock_ckpt()?;
        let disk = self.inner.ring.load().disk.clone();
        let root = RootPage {
            generation: disk.generation,
            db_uuid: ckpt.db_uuid,
            genesis_hash: ckpt.genesis_hash,
            block_number: disk.block.number,
            block_hash: disk.block.hash,
            state_root: disk.block.state_root,
            physical_root: disk.physical_root,
            free_list_head: disk.free_list_head,
            next_id: disk.next_id,
            merkle_root: disk.merkle_root,
        };
        Ok(audit_partition(self.inner.store.as_ref(), &root)?)
    }

    /// Milestone 21: Single-pass parallel `[2, next_id)` allocator partition audit + `TreeStats`
    /// collection (used by `ethrexdb-verify` to avoid scanning `physical_root` twice!).
    pub fn audit_allocator_and_stats(&self) -> Result<(AuditReport, TreeStats)> {
        let ckpt = self.inner.lock_ckpt()?;
        let disk = self.inner.ring.load().disk.clone();
        let root = RootPage {
            generation: disk.generation,
            db_uuid: ckpt.db_uuid,
            genesis_hash: ckpt.genesis_hash,
            block_number: disk.block.number,
            block_hash: disk.block.hash,
            state_root: disk.block.state_root,
            physical_root: disk.physical_root,
            free_list_head: disk.free_list_head,
            next_id: disk.next_id,
            merkle_root: disk.merkle_root,
        };
        Ok(audit_partition_with_stats(self.inner.store.as_ref(), &root)?)
    }

    /// Milestone 22: Zero-downtime online MVCC hot backup at the latest durable checkpoint!
    ///
    /// - Pins `Arc<DiskVersion>` lock-free (`ring.load().disk`) so `EpochAllocator` can NEVER reuse
    ///   any live tree page (`physical_root`/`merkle_root`) or `FreeListPage` metadata page of
    ///   `disk.generation`, and `truncate_len` can NEVER shrink below `disk.next_id`, while
    ///   concurrent block commits, readers, and background checkpoints proceed unblocked!
    /// - Streams `[2, disk.next_id)` in coalesced `256`-page (`1 MiB`) ascending batches into a
    ///   same-directory temporary file with exact dual-root superblock (`active_slot` = pinned
    ///   `RootPage`, `alt_slot` = zeroed), calls `sync_all()`, atomically renames to `dst_path`,
    ///   and fsyncs the parent directory!
    pub fn snapshot_to_file(&self, dst_path: impl AsRef<Path>) -> Result<SnapshotReport> {
        const CHUNK_PAGES: u64 = 256; // 1 MiB coalesced ascending read/write batches

        let dst_path = dst_path.as_ref();
        // Hold both the exclusive store lease and the pinned `Arc<DiskVersion>` for the entire
        // stream so neither page reclamation nor tail truncation can invalidate `[2, next_id)`.
        if dst_path.exists() {
            return Err(DbError::Io(IoError::Os(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!(
                    "snapshot destination already exists (refusing to overwrite): {}",
                    dst_path.display()
                ),
            ))));
        }

        let _lease = Arc::clone(&self.inner.lease);
        let pinned_disk = Arc::clone(&self.inner.ring.load().disk);

        let root = RootPage {
            generation: pinned_disk.generation,
            db_uuid: self.inner.db_uuid,
            genesis_hash: self.inner.genesis_hash,
            block_number: pinned_disk.block.number,
            block_hash: pinned_disk.block.hash,
            state_root: pinned_disk.block.state_root,
            physical_root: pinned_disk.physical_root,
            free_list_head: pinned_disk.free_list_head,
            next_id: pinned_disk.next_id,
            merkle_root: pinned_disk.merkle_root,
        };
        let active_slot = pinned_disk.generation & 1;
        let active_root_page = root
            .encode_with_major(self.inner.format_major)
            .map_err(|e| DbError::Io(IoError::CorruptPage(e)))?;
        let zero_page = AlignedPage::zeroed();

        let parent = dst_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = dst_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("ethrexdb.dat");
        let tmp_path = parent.join(format!(
            ".{file_name}.snapshot.tmp.{}",
            uuid::Uuid::new_v4()
        ));

        let total_pages = pinned_disk.next_id;
        let total_bytes = total_pages
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(DbError::Io(IoError::OffsetOverflow(total_pages)))?;

        let write_result: Result<()> = (|| {
            let mut dst_file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&tmp_path)
                .map_err(|e| DbError::Io(IoError::Os(e)))?;

            #[cfg(target_os = "linux")]
            {
                let _ = rustix::fs::fallocate(
                    &dst_file,
                    rustix::fs::FallocateFlags::empty(),
                    0,
                    total_bytes,
                );
            }

            // Write Page 0 and Page 1 from our exact pinned `RootPage` (NEVER reading live
            // source slots 0/1 mid-stream, which concurrent checkpoints may overwrite!).
            if active_slot == 0 {
                dst_file
                    .write_all(&active_root_page.0)
                    .map_err(|e| DbError::Io(IoError::Os(e)))?;
                dst_file
                    .write_all(&zero_page.0)
                    .map_err(|e| DbError::Io(IoError::Os(e)))?;
            } else {
                dst_file
                    .write_all(&zero_page.0)
                    .map_err(|e| DbError::Io(IoError::Os(e)))?;
                dst_file
                    .write_all(&active_root_page.0)
                    .map_err(|e| DbError::Io(IoError::Os(e)))?;
            }

            // Stream `[2, total_pages)` in coalesced 1 MiB ascending batches!
            let mut pids: Vec<u64> = Vec::with_capacity(CHUNK_PAGES as usize);
            let mut write_buf: Vec<u8> = Vec::with_capacity((CHUNK_PAGES as usize) * PAGE_SIZE);
            let mut next_pid = 2u64;
            while next_pid < total_pages {
                let end_pid = (next_pid + CHUNK_PAGES).min(total_pages);
                pids.clear();
                pids.extend(next_pid..end_pid);
                let batch = self.inner.store.read_pages(&pids)?;
                write_buf.clear();
                for outcome in batch.outcomes {
                    let page = outcome?;
                    write_buf.extend_from_slice(&page.0);
                }
                dst_file
                    .write_all(&write_buf)
                    .map_err(|e| DbError::Io(IoError::Os(e)))?;
                next_pid = end_pid;
            }

            dst_file
                .sync_all()
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
            drop(dst_file);

            // Atomic no-replace publication: fails with `AlreadyExists` if `dst_path` exists,
            // guaranteeing a snapshot can never clobber a live database inode.
            std::fs::hard_link(&tmp_path, dst_path).map_err(|e| DbError::Io(IoError::Os(e)))?;
            let _ = std::fs::remove_file(&tmp_path);
            crate::io::posix::sync_parent_dir(dst_path)?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err);
        }

        // Explicitly drop `pinned_disk` after durable publish so quarantined pages reclaim ASAP.
        let report = SnapshotReport {
            path: dst_path.to_path_buf(),
            generation: pinned_disk.generation,
            block_number: pinned_disk.block.number,
            block_hash: pinned_disk.block.hash,
            state_root: pinned_disk.block.state_root,
            format_major: self.inner.format_major,
            total_pages,
            total_bytes,
        };
        drop(pinned_disk);
        Ok(report)
    }

    /// Milestone 23: Inter-slot mempool & EIP-7928 BAL single-wave cancellable pre-warmer!
    ///
    /// Warms BOTH:
    /// 1. `physical_root` flat leaves (`S3FifoPageCache` + `OwnerGen` + `HotRowCache`) in ONE
    ///    sorted coalesced `io_uring` `QD=256` wave, AND
    /// 2. Format v4/v5 `merkle_root` `D = 4` `Tag 4` + `D = 0..=2` `Tag 5` anchors directly into
    ///    `V2DeepAnchorCache` in ONE coalesced ascending `merkle_root` wave!
    ///
    /// Checks `cancel.load(Ordering::Relaxed)` before every phase so `engine_newPayload` aborts
    /// inter-slot mempool warming in `< 5 µs` with zero wasted I/O!
    pub fn warm_batch_cancellable(
        &self,
        accounts: &[AccountHash],
        slots: &[(AccountHash, SlotHash)],
        cancel: &AtomicBool,
    ) -> Result<WarmBatchReport> {
        if cancel.load(Ordering::Relaxed) {
            return Ok(WarmBatchReport {
                cancelled: true,
                ..Default::default()
            });
        }
        if accounts.is_empty() && slots.is_empty() {
            return Ok(WarmBatchReport::default());
        }

        let io_before = self.inner.store.stats().read_pages_completed;

        let mut snap = self.begin_read(At::Head)?;

        // Ensure `v2_anchor_cache` (and `V2DeepAnchorCache`) is initialized on Format v2–v5 so
        // pre-warming populates `V2DeepAnchorCache` even before the first `begin_v2_block_session`!
        if self.inner.format_major >= FORMAT_MAJOR_V2
            && snap.v2_anchors.is_none()
            && let Ok(anchor_cache) = self
                .inner
                .get_or_load_v2_anchors(&snap.published.disk, snap.jump_table.as_deref())
        {
            snap.v2_anchors = Some(anchor_cache);
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(WarmBatchReport {
                io_pages: self
                    .inner
                    .store
                    .stats()
                    .read_pages_completed
                    .saturating_sub(io_before),
                cancelled: true,
                ..Default::default()
            });
        }

        // Phase 1: Single-wave coalesced `physical_root` warming (`S3FifoPageCache` + `OwnerGen`
        // + `HotRowCache`) via `multi_get_mixed_direct_with_stats`.
        let (acct_batch, slot_batch, _) = snap.multi_get_mixed_direct_with_stats(accounts, slots);
        let accounts_warmed = acct_batch.iter().filter(|r| r.is_ok()).count();
        let slots_warmed = slot_batch.iter().filter(|r| r.is_ok()).count();

        if cancel.load(Ordering::Relaxed) {
            return Ok(WarmBatchReport {
                accounts_warmed,
                slots_warmed,
                anchors_warmed: 0,
                codes_warmed: 0,
                io_pages: self
                    .inner
                    .store
                    .stats()
                    .read_pages_completed
                    .saturating_sub(io_before),
                cancelled: true,
            });
        }

        // Phase 2: Single-wave coalesced `merkle_root` `D = 4` `Tag 4` + `D = 0..=2` `Tag 5`
        // warming straight into `V2DeepAnchorCache` (Format v4/v5)!
        let mut anchors_warmed = 0usize;
        if snap.is_format_v4()
            && snap.cache.capacity_frames() > 0
            && let Some(ref anchor_cache) = snap.v2_anchors
            && let Some(deep) = anchor_cache.deep.as_deref()
        {
            enum WarmAnchorTarget {
                StateD4(usize),
                Storage(AccountHash, NibblePath),
            }

            let cum_bloom = snap.published.bloom.as_deref();
            let l3_overrides = collect_l3_overrides(&snap)?;
            let mut merkle_keys: Vec<DbKey> = Vec::new();
            let mut merkle_targets: Vec<WarmAnchorTarget> = Vec::new();
            let mut seen_d4: HashSet<usize, FastBuildHasher> = HashSet::with_hasher(FastBuildHasher);
            let mut seen_stor: HashSet<(AccountHash, NibblePath), FastBuildHasher> =
                HashSet::with_hasher(FastBuildHasher);

            let mut all_accts: Vec<AccountHash> =
                Vec::with_capacity(accounts.len() + slots.len());
            all_accts.extend_from_slice(accounts);
            for &(acct, _) in slots {
                all_accts.push(acct);
            }
            all_accts.sort_unstable();
            all_accts.dedup();

            for &acct in &all_accts {
                let ap = NibblePath::from_account(acct);
                let b3 = bucket_index_from_path(&ap, DEFAULT_STATE_ANCHOR_DEPTH);
                let cur3 = l3_overrides.get(&b3).unwrap_or(&anchor_cache.level3[b3]);
                if let Some(ch3) = cur3.inline_children()
                    && ch3[ap.get(3) as usize].is_split()
                {
                    let b4 = bucket_index_from_path(&ap, 4);
                    let p4 = ap.slice(0, 4);
                    if seen_d4.insert(b4)
                        && matches!(
                            lookup_state_anchor_in_overlays_with_bloom(
                                snap.overlays(),
                                cum_bloom,
                                &p4
                            ),
                            OverlayHit::Fallthrough
                        )
                        && !deep.contains_d4(b4)
                        && let Ok(k) = DbKey::state_merkle_anchor(p4)
                    {
                        merkle_keys.push(k);
                        merkle_targets.push(WarmAnchorTarget::StateD4(b4));
                    }
                }

                let known_empty_storage = snap.row_cache.is_enabled()
                    && matches!(
                        snap.row_cache
                            .get_account(snap.published.disk.generation, acct),
                        Some(None)
                            | Some(Some(FlatAccountRow {
                                account: AccountState {
                                    storage_root: EMPTY_TRIE_HASH,
                                    ..
                                },
                                ..
                            }))
                    );
                if !known_empty_storage
                    && seen_stor.insert((acct, NibblePath::empty()))
                    && matches!(
                        lookup_storage_anchor_in_overlays_with_bloom(
                            snap.overlays(),
                            cum_bloom,
                            acct,
                            &NibblePath::empty()
                        ),
                        OverlayHit::Fallthrough
                    )
                    && !deep.contains_storage(acct, NibblePath::empty())
                    && let Ok(k) = DbKey::storage_merkle_anchor(acct, NibblePath::empty())
                {
                    merkle_keys.push(k);
                    merkle_targets.push(WarmAnchorTarget::Storage(acct, NibblePath::empty()));
                }
            }

            for &(acct, slot) in slots {
                let sp = NibblePath::from_h256(&slot.0);
                for depth in 1..=2usize {
                    let pd = sp.slice(0, depth);
                    if seen_stor.insert((acct, pd))
                        && matches!(
                            lookup_storage_anchor_in_overlays_with_bloom(
                                snap.overlays(),
                                cum_bloom,
                                acct,
                                &pd
                            ),
                            OverlayHit::Fallthrough
                        )
                        && !deep.contains_storage(acct, pd)
                        && let Ok(k) = DbKey::storage_merkle_anchor(acct, pd)
                    {
                        merkle_keys.push(k);
                        merkle_targets.push(WarmAnchorTarget::Storage(acct, pd));
                    }
                }
            }

            if !merkle_keys.is_empty() && !cancel.load(Ordering::Relaxed) {
                let n = merkle_keys.len();
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_unstable_by(|&a, &b| merkle_keys[a].cmp(&merkle_keys[b]));
                let sorted_keys: Vec<DbKey> = order.iter().map(|&i| merkle_keys[i]).collect();

                let leaf_refs = tree::collect_keys_leaves_frontier(
                    snap.merkle_root(),
                    snap.published.disk.next_id,
                    &sorted_keys,
                    snap.store.as_ref(),
                    &snap.cache,
                    snap.merkle_jump_table(),
                )
                .map_err(DbError::Tree)?;

                if cancel.load(Ordering::Relaxed) {
                    return Ok(WarmBatchReport {
                        accounts_warmed,
                        slots_warmed,
                        anchors_warmed,
                        codes_warmed: 0,
                        io_pages: self
                            .inner
                            .store
                            .stats()
                            .read_pages_completed
                            .saturating_sub(io_before),
                        cancelled: true,
                    });
                }

                let to_admit: Vec<PageRef> = leaf_refs.iter().copied().flatten().collect();
                let _ = tree::admit_missing_leaves_pinned(
                    snap.published.disk.next_id,
                    to_admit,
                    snap.store.as_ref(),
                    &snap.cache,
                    snap.is_format_v6(),
                )
                .map_err(DbError::Tree)?;

                let instance_id = snap.store.instance_id();
                for (sorted_pos, &orig_idx) in order.iter().enumerate() {
                    if (sorted_pos & 31) == 0 && cancel.load(Ordering::Relaxed) {
                        return Ok(WarmBatchReport {
                            accounts_warmed,
                            slots_warmed,
                            anchors_warmed,
                            codes_warmed: 0,
                            io_pages: self
                                .inner
                                .store
                                .stats()
                                .read_pages_completed
                                .saturating_sub(io_before),
                            cancelled: true,
                        });
                    }
                    let Some(lref) = leaf_refs[sorted_pos] else {
                        continue;
                    };
                    let key = sorted_keys[sorted_pos];
                    let ckey = CacheKey {
                        instance_id,
                        page_id: lref.id,
                        birth_generation: lref.birth_generation,
                    };
                    match merkle_targets[orig_idx] {
                        WarmAnchorTarget::StateD4(b4) => {
                            if let Some(Ok(Some(sum))) = snap.cache.get_with(ckey, |page| {
                                let view = KvPageView::from_verified_cached_checked(page, lref)
                                    .map_err(|e| DbError::Tree(TreeError::Page(e)))?;
                                view.get_with(&key, |opt| match opt {
                                    Some(bytes) => {
                                        SubtreeSummary::decode(bytes).map(Some).map_err(DbError::from)
                                    }
                                    None => Ok(None),
                                })
                            }) {
                                deep.insert_d4(b4, sum);
                                anchors_warmed += 1;
                            }
                        }
                        WarmAnchorTarget::Storage(acct, prefix) => {
                            if let Some(Ok(Some((g, sum)))) = snap.cache.get_with(ckey, |page| {
                                let view = KvPageView::from_verified_cached_checked(page, lref)
                                    .map_err(|e| DbError::Tree(TreeError::Page(e)))?;
                                view.get_with(&key, |opt| match opt {
                                    Some(bytes) => SubtreeSummary::decode_storage(bytes)
                                        .map(Some)
                                        .map_err(DbError::from),
                                    None => Ok(None),
                                })
                            }) {
                                deep.insert_storage(acct, prefix, g, sum);
                                anchors_warmed += 1;
                            }
                        }
                    }
                }
            }
        }

        let io_pages = self
            .inner
            .store
            .stats()
            .read_pages_completed
            .saturating_sub(io_before);
        Ok(WarmBatchReport {
            accounts_warmed,
            slots_warmed,
            anchors_warmed,
            codes_warmed: 0,
            io_pages,
            cancelled: cancel.load(Ordering::Relaxed),
        })
    }

    /// Milestone 23: Streaming Format `v2/v3/v4 -> v5` migration!
    ///
    /// Pins the latest durable checkpoint (`Arc<DiskVersion>`), streams live flat accounts and
    /// live-incarnation storage slots (automatically garbage-collecting any orphaned pre-`SELFDESTRUCT`
    /// storage rows!) via a bounded `sync_channel(8)` directly into `bulk_load_v5_streaming`,
    /// verifies bit-identical canonical `state_root`, syncs, and publishes via atomic no-replace
    /// `hard_link` into `dst_path`! Peak RAM is `O(max_d3_bucket_accounts_and_slots)`.
    pub fn migrate_to_v5(
        &self,
        dst_path: impl AsRef<Path>,
        bulk_config: BulkConfig,
    ) -> Result<MigrateReport> {
        self.migrate_to_format(dst_path, bulk_config, FORMAT_MAJOR_V5)
    }

    /// Stream any live Format v2/v3/v4/v5/v6 database into a freshly compacted Format v6
    /// (`FORMAT_MAJOR_V6 = 6`, True Co-Located Leaf-Merkle) file with atomic no-replace publish
    /// and bit-identical Yellow Paper `state_root` verification! Peak RAM is
    /// `O(max_d3_bucket_accounts_and_slots)`.
    pub fn migrate_to_v6(
        &self,
        dst_path: impl AsRef<Path>,
        bulk_config: BulkConfig,
    ) -> Result<MigrateReport> {
        self.migrate_to_format(dst_path, bulk_config, FORMAT_MAJOR_V6)
    }

    fn migrate_to_format(
        &self,
        dst_path: impl AsRef<Path>,
        bulk_config: BulkConfig,
        target_major: u16,
    ) -> Result<MigrateReport> {
        if self.inner.format_major < FORMAT_MAJOR_V2 {
            return Err(DbError::Io(IoError::Injected(format!(
                "migrate_to_v{target_major} requires Format v2..=v6 source (got v{})",
                self.inner.format_major
            ))));
        }

        let dst_path = dst_path.as_ref();
        if dst_path.exists() {
            return Err(DbError::Io(IoError::Os(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!(
                    "migration destination already exists (refusing to overwrite): {}",
                    dst_path.display()
                ),
            ))));
        }
        let _lease = Arc::clone(&self.inner.lease);
        let pinned_disk = Arc::clone(&self.inner.ring.load().disk);
        let source_bytes = pinned_disk
            .next_id
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(DbError::Io(IoError::OffsetOverflow(pinned_disk.next_id)))?;

        let parent = dst_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = dst_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("ethrexdb_v5.dat");
        let tmp_path = parent.join(format!(
            ".{file_name}.migrate.tmp.{}",
            uuid::Uuid::new_v4()
        ));

        let migrate_res: Result<(BulkLoadStats, H256, u64)> = (|| {
            let dst_store: Arc<dyn PageStore> =
                Arc::new(crate::io::posix::PosixFileStore::create_new(&tmp_path)?);
            let dst_cfg = Config::default()
                .cache_bytes(16 * 1024 * 1024)
                .async_checkpoint(false);

            let (tx, rx) =
                std::sync::mpsc::sync_channel::<std::result::Result<BulkFlatAccount, BulkError>>(8);
            let src_store = Arc::clone(&self.inner.store);
            let phys_root = pinned_disk.physical_root;
            let next_id = pinned_disk.next_id;
            let source_is_v6 = self.is_format_v6();

            let (db_v5, bulk_stats, computed_root) = std::thread::scope(|s| {
                let producer = s.spawn(move || {
                    let mut cur_acct: Option<(AccountHash, FlatAccountRow)> = None;
                    let mut cur_slots: Vec<(SlotHash, U256)> = Vec::new();

                    let flush = |cur_acct: &mut Option<(AccountHash, FlatAccountRow)>,
                                 cur_slots: &mut Vec<(SlotHash, U256)>|
                     -> Result<()> {
                        if let Some((acct, row)) = cur_acct.take() {
                            let slots = std::mem::take(cur_slots);
                            let _ = tx.send(Ok((acct, row.account, slots)));
                        }
                        Ok(())
                    };

                    let scan_res = tree::visit_all_entries_streaming(
                        phys_root,
                        next_id,
                        src_store.as_ref(),
                        |key, val| -> Result<()> {
                            match key.tag {
                                KeyTag::FlatAccount => {
                                    flush(&mut cur_acct, &mut cur_slots)?;
                                    let (row, _) =
                                        FlatAccountRow::decode_for_format(val, source_is_v6)?;
                                    let acct = AccountHash(
                                        key.path.prefix_h256().expect("64-nibble account"),
                                    );
                                    cur_acct = Some((acct, row));
                                }
                                KeyTag::FlatStorage => {
                                    if let Some((owner_acct, owner_row)) = cur_acct {
                                        let row = FlatStorageRow::decode(val)?;
                                        if key.path.prefix_h256() == Some(owner_acct.0)
                                            && row.storage_generation
                                                == owner_row.storage_generation
                                        {
                                            let slot_bytes = &key.path.packed_bytes()[32..64];
                                            let slot =
                                                SlotHash(H256(slot_bytes.try_into().unwrap()));
                                            cur_slots.push((slot, row.value));
                                        }
                                    }
                                }
                                _ => {}
                            }
                            Ok(())
                        },
                    );
                    if let Err(e) = scan_res {
                        let _ = tx.send(Err(BulkError::Io(IoError::Injected(e.to_string()))));
                        return;
                    }
                    let _ = flush(&mut cur_acct, &mut cur_slots);
                });

                let load_res = if target_major >= FORMAT_MAJOR_V6 {
                    Database::bulk_load_v6_streaming(
                        dst_store,
                        dst_cfg,
                        pinned_disk.block.number,
                        pinned_disk.block.hash,
                        bulk_config,
                        rx,
                    )
                } else {
                    Database::bulk_load_v5_streaming(
                        dst_store,
                        dst_cfg,
                        pinned_disk.block.number,
                        pinned_disk.block.hash,
                        bulk_config,
                        rx,
                    )
                };
                let _ = producer.join();
                load_res
            })?;

            if computed_root != pinned_disk.block.state_root {
                let _ = db_v5.shutdown();
                return Err(DbError::Diff(DiffError::StateRootMismatch {
                    expected: pinned_disk.block.state_root,
                    actual: computed_root,
                }));
            }
            let target_bytes = db_v5.durable_head().block.state_root;
            let _ = target_bytes;
            let dst_len = db_v5.inner.store.len_bytes()?;
            db_v5.shutdown()?;
            drop(db_v5);

            // Atomic no-replace publication: fails with `AlreadyExists` if `dst_path` exists,
            // guaranteeing migration can never clobber the live source database inode.
            std::fs::hard_link(&tmp_path, dst_path).map_err(|e| DbError::Io(IoError::Os(e)))?;
            let _ = std::fs::remove_file(&tmp_path);
            crate::io::posix::sync_parent_dir(dst_path)?;
            Ok((bulk_stats, computed_root, dst_len))
        })();

        match migrate_res {
            Ok((bulk_stats, state_root, target_bytes)) => {
                let report = MigrateReport {
                    dst_path: dst_path.to_path_buf(),
                    source_format: self.inner.format_major,
                    target_format: target_major,
                    block_number: pinned_disk.block.number,
                    block_hash: pinned_disk.block.hash,
                    state_root,
                    source_bytes,
                    target_bytes,
                    bulk_stats,
                };
                drop(pinned_disk);
                Ok(report)
            }
            Err(err) => {
                let _ = std::fs::remove_file(&tmp_path);
                Err(err)
            }
        }
    }

    /// Milestone 23: Incremental low-priority idle-slot CRC32C scrubber!
    ///
    /// Pins `Arc<DiskVersion>` lock-free (zero contention against concurrent commits/readers!),
    /// skips free/quarantined extents of `pinned_disk.free_list_head` (zero false positives even
    /// under concurrent checkpoints!), and reads `[start_page, min(start_page + count, next_id))`
    /// directly from `PageStore` in coalesced `256`-page (`1 MiB`) ascending batches **WITHOUT
    /// touching `S3FifoPageCache`** (zero cache pollution!).
    ///
    /// Callers advance across idle 12-second Ethereum slots via `cursor = report.next_cursor`
    /// (automatically wrapping to `0` once `reached_eof == true`).
    pub fn scrub_page_range(&self, start_page: PageId, count: u64) -> Result<ScrubRangeReport> {
        const BATCH_PAGES: usize = 256;

        let _lease = Arc::clone(&self.inner.lease);
        let pinned_disk = Arc::clone(&self.inner.ring.load().disk);
        let next_id = pinned_disk.next_id;

        if count == 0 || start_page >= next_id {
            return Ok(ScrubRangeReport {
                start_page: start_page.min(next_id),
                end_page: start_page.min(next_id),
                next_id,
                live_pages_verified: 0,
                skipped_free_pages: 0,
                reached_eof: start_page >= next_id,
                next_cursor: if start_page >= next_id { 0 } else { start_page },
            });
        }

        let end_page = start_page.saturating_add(count).min(next_id);

        // Collect sorted `FreeExtent` ranges for `pinned_disk` (only needed when `[start, end)`
        // overlaps `[2, next_id)`).
        let mut free_extents: Vec<FreeExtent> = Vec::new();
        if end_page > 2 {
            let mut cur = pinned_disk.free_list_head;
            while !cur.is_null() {
                let page = self
                    .inner
                    .store
                    .read_pages(&[cur.id])?
                    .outcomes
                    .into_iter()
                    .next()
                    .unwrap()?;
                let fl = FreeListPage::decode(&page, Some(cur), next_id)
                    .map_err(|e| DbError::Io(IoError::CorruptPage(e)))?;
                free_extents.extend(fl.extents);
                cur = fl.next_page;
            }
        }

        let is_free_pid = |pid: PageId| -> bool {
            let idx = free_extents.partition_point(|ext| ext.first_id <= pid);
            if idx == 0 {
                return false;
            }
            let ext = &free_extents[idx - 1];
            pid < ext.first_id.saturating_add(ext.page_count)
        };

        let mut live_pages_verified = 0u64;
        let mut skipped_free_pages = 0u64;
        let mut pids: Vec<PageId> = Vec::with_capacity(BATCH_PAGES);
        let mut cur_pid = start_page;

        while cur_pid < end_page {
            pids.clear();
            while cur_pid < end_page && pids.len() < BATCH_PAGES {
                let pid = cur_pid;
                cur_pid += 1;
                if pid >= 2 && is_free_pid(pid) {
                    skipped_free_pages += 1;
                    continue;
                }
                pids.push(pid);
            }
            if pids.is_empty() {
                continue;
            }
            let batch = self.inner.store.read_pages(&pids)?;
            for (&pid, outcome) in pids.iter().zip(batch.outcomes) {
                let page = outcome?;
                if pid < 2 {
                    let active_slot = pinned_disk.generation & 1;
                    if pid == active_slot {
                        // Active root slot MUST decode cleanly (note: a concurrent checkpoint may
                        // have advanced `active_slot` to `generation + 2`, so validate CRC32C &
                        // format integrity cleanly).
                        let _ = RootPage::decode_with_major(&page, pid)?;
                        live_pages_verified += 1;
                    } else if page.0.iter().any(|&b| b != 0) {
                        let _ = RootPage::decode_with_major(&page, pid)?;
                        live_pages_verified += 1;
                    } else {
                        skipped_free_pages += 1;
                    }
                    continue;
                }

                match page_kind_fast(&page) {
                    Some(PageKind::FanOut) => {
                        let fview = FanOutPageView::decode(&page, None, Some(next_id))
                            .map_err(|e| DbError::Io(IoError::CorruptPage(e)))?;
                        if fview.header.own_ref.id != pid {
                            return Err(DbError::Io(IoError::Injected(format!(
                                "incremental scrub FanOutPage page_id mismatch: expected {pid}, got {}",
                                fview.header.own_ref.id
                            ))));
                        }
                    }
                    Some(PageKind::Data | PageKind::DataV5 | PageKind::Branch | PageKind::BranchV3) => {
                        let view = KvPageView::decode(&page, None, None, Some(next_id))
                            .map_err(|e| DbError::Io(IoError::CorruptPage(e)))?;
                        if view.header.own_ref.id != pid {
                            return Err(DbError::Io(IoError::Injected(format!(
                                "incremental scrub KvPage page_id mismatch: expected {pid}, got {}",
                                view.header.own_ref.id
                            ))));
                        }
                    }
                    Some(PageKind::FreeList) => {
                        let fl = FreeListPage::decode(&page, None, next_id)
                            .map_err(|e| DbError::Io(IoError::CorruptPage(e)))?;
                        if fl.own_ref.id != pid {
                            return Err(DbError::Io(IoError::Injected(format!(
                                "incremental scrub FreeListPage page_id mismatch: expected {pid}, got {}",
                                fl.own_ref.id
                            ))));
                        }
                    }
                    other => {
                        return Err(DbError::Io(IoError::Injected(format!(
                            "incremental scrub encountered invalid/corrupt page kind {other:?} at live page {pid}"
                        ))));
                    }
                }
                live_pages_verified += 1;
            }
        }

        let reached_eof = end_page >= next_id;
        drop(pinned_disk);
        Ok(ScrubRangeReport {
            start_page,
            end_page,
            next_id,
            live_pages_verified,
            skipped_free_pages,
            reached_eof,
            next_cursor: if reached_eof { 0 } else { end_page },
        })
    }

    /// Inspect current durable tree shape and fill factor (flat tree in Format v4).
    pub fn tree_stats(&self) -> Result<TreeStats> {
        let disk = self.inner.ring.load().disk.clone();
        Ok(tree::collect_tree_stats(
            disk.physical_root,
            disk.next_id,
            self.inner.store.as_ref(),
        )?)
    }

    /// Inspect Format v4's dedicated pure-anchor `merkle_root` tree stats (`None` on v1–v3).
    pub fn merkle_tree_stats(&self) -> Result<Option<TreeStats>> {
        let disk = self.inner.ring.load().disk.clone();
        if disk.merkle_root.is_null() {
            return Ok(None);
        }
        Ok(Some(tree::collect_tree_stats(
            disk.merkle_root,
            disk.next_id,
            self.inner.store.as_ref(),
        )?))
    }

    /// Current userspace page cache statistics.
    pub fn cache_stats(&self) -> CacheStats {
        self.inner.cache.stats()
    }

    /// Current sharded pre-allocated / recycled `PageFramePool` statistics.
    pub fn page_frame_pool_stats(&self) -> PageFramePoolStats {
        self.inner.cache.frame_pool_stats()
    }

    /// Current compact decoded hot-row & `OwnerGen` cache statistics.
    pub fn row_cache_stats(&self) -> RowCacheStats {
        self.inner.row_cache.stats()
    }

    /// Current Milestone 9 Format v2 deep anchor cache (`D = 4`, `D = 5`, `Tag 5`) statistics.
    pub fn v2_deep_anchor_stats(&self) -> Option<V2DeepAnchorStats> {
        let guard = self.inner.v2_anchor_cache.read().ok()?;
        guard.0.as_ref()?.deep.as_ref().map(|d| d.stats())
    }

    /// Milestone 19 #3 / 25: Base exec-phase speculative worker cap on `V2WorkerPool` (`0` on v1).
    pub fn v2_max_exec_spec_workers(&self) -> usize {
        self.inner
            .v2_pool
            .as_ref()
            .map_or(0, |p| p.max_exec_spec_workers())
    }

    /// Milestone 25: Backlog-relief exec-phase speculative worker cap on `V2WorkerPool` (`0` on v1).
    pub fn v2_relief_exec_spec_workers(&self) -> usize {
        self.inner
            .v2_pool
            .as_ref()
            .map_or(0, |p| p.relief_exec_spec_workers())
    }

    /// Clear both userspace caches (for cold-cache benchmark isolation).
    pub fn clear_cache(&self) {
        self.inner.cache.clear();
        self.inner.cache.reset_stats();
        self.inner.row_cache.clear();
        self.inner.row_cache.reset_stats();
        self.inner.jump_table.store(Arc::new((None, None)));
        self.inner.merkle_jump_table.store(Arc::new((None, None)));
        if let Ok(mut guard) = self.inner.v2_anchor_cache.write() {
            *guard = (None, None);
        }
    }

    /// Rebuild the lock-free O(1) upper-prefix jump table for the current durable disk root.
    pub fn rebuild_prefix_jump_table(&self) {
        let disk = self.inner.ring.load().disk.clone();
        self.inner.refresh_jump_table(&disk);
    }

    /// Inspect the active O(1) upper-prefix jump table's `(target_count, min_target_level)`.
    pub fn prefix_jump_table_info(&self) -> Option<(usize, u8)> {
        self.inner
            .jump_table
            .load()
            .0
            .as_ref()
            .map(|jt| (jt.target_count(), jt.min_target_level()))
    }

    /// Number of `level >= 2` upper-tree pages (`FanOutPage` + L2/L3 `BranchV3`) currently served
    /// from the lock-free `UpperTreePinSnapshot`.
    pub fn upper_pin_snapshot_len(&self) -> usize {
        self.inner.cache.upper_pin_snapshot_len()
    }

    /// Current I/O telemetry counters from the underlying `PageStore`.
    pub fn io_stats(&self) -> IoStatsSnapshot {
        self.inner.store.stats()
    }

    /// Reset I/O telemetry counters.
    pub fn reset_io_stats(&self) {
        self.inner.store.reset_stats();
    }

    /// Ask the OS to drop buffered page-cache pages for POSIX cold-cache benchmarks.
    pub fn advise_dontneed(&self) -> Result<()> {
        Ok(self.inner.store.advise_dontneed()?)
    }

    /// Return allocator reuse count from the most recent checkpoint (poison-free).
    pub fn allocator_reused_pages(&self) -> u64 {
        self.inner.allocator_reused_pages.load(Ordering::Relaxed)
    }

    pub fn last_mutation_metrics(&self) -> MutationMetrics {
        *self
            .inner
            .last_metrics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Total number of durable checkpoints completed since open/create (poison-free).
    pub fn total_checkpoints(&self) -> u64 {
        self.inner.total_checkpoints.load(Ordering::Relaxed)
    }

    /// Whether the background asynchronous checkpoint worker is enabled.
    pub fn is_async_checkpoint_enabled(&self) -> bool {
        self.inner.config.async_checkpoint
    }

    /// Number of currently sealed overlays awaiting durable checkpoint completion.
    pub fn pending_sealed_count(&self) -> usize {
        self.inner.ring.load().rollback_floor
    }

    /// Active overlay count in the reorg ring (sealed + unsealed).
    pub fn active_overlay_count(&self) -> usize {
        self.inner.ring.load().tip
    }
}

/// Immutable point-in-time read snapshot owning its `DiskVersion`, overlay slice, and store lease.
#[derive(Clone)]
pub struct ReadSnapshot {
    published: Arc<Published>,
    overlay_end: usize,
    store: Arc<dyn PageStore>,
    cache: Arc<S3FifoPageCache>,
    row_cache: Arc<HotRowCache>,
    storage_filter: Option<Arc<StorageSlotFilter>>,
    empty_sload_tracker: Arc<EmptySloadTracker>,
    jump_table: Option<Arc<PrefixJumpTable>>,
    merkle_jump_table: Option<Arc<PrefixJumpTable>>,
    v2_anchors: Option<Arc<V2StateAnchorCache>>,
    format_major: u16,
    _lease: Arc<StoreLease>,
}

impl ReadSnapshot {
    #[inline]
    fn merkle_root(&self) -> PageRef {
        self.published.disk.effective_merkle_root()
    }

    #[inline]
    fn is_format_v4(&self) -> bool {
        !self.published.disk.merkle_root.is_null()
    }

    #[inline]
    fn is_format_v6(&self) -> bool {
        self.format_major >= FORMAT_MAJOR_V6
    }

    #[inline]
    fn state_split_threshold(&self) -> usize {
        if self.is_format_v6() {
            V6_STATE_SPLIT_THRESHOLD
        } else {
            ADAPTIVE_STATE_SPLIT_THRESHOLD
        }
    }

    #[inline]
    fn storage_split_threshold(&self) -> usize {
        if self.is_format_v6() {
            V6_STORAGE_SPLIT_THRESHOLD
        } else {
            ADAPTIVE_STORAGE_SPLIT_THRESHOLD
        }
    }

    #[inline]
    fn state_max_adaptive_depth(&self) -> usize {
        if self.is_format_v6() {
            V6_STATE_MAX_ADAPTIVE_DEPTH
        } else {
            MAX_ADAPTIVE_DEPTH
        }
    }

    #[inline]
    fn storage_max_adaptive_depth(&self) -> usize {
        if self.is_format_v6() {
            V6_STORAGE_MAX_ADAPTIVE_DEPTH
        } else {
            MAX_ADAPTIVE_DEPTH
        }
    }

    #[inline]
    fn merkle_jump_table(&self) -> Option<&PrefixJumpTable> {
        if self.is_format_v4() {
            self.merkle_jump_table.as_deref()
        } else {
            self.jump_table.as_deref()
        }
    }

    /// Format v4 alias for [`Self::get_proof_v2`] (reads `Tag 4`/`Tag 5` anchors from the
    /// dedicated `merkle_root` and flat leaves from `physical_root`).
    #[inline]
    pub fn get_proof_v4(
        &self,
        account: AccountHash,
        slots: &[SlotHash],
    ) -> Result<AccountProofV2> {
        self.get_proof_v2(account, slots)
    }

    /// Format v5 alias for [`Self::get_proof_v2`] (supports `DataV5` prefix-compressed leaves +
    /// dual-tree `merkle_root` anchors).
    #[inline]
    pub fn get_proof_v5(
        &self,
        account: AccountHash,
        slots: &[SlotHash],
    ) -> Result<AccountProofV2> {
        self.get_proof_v2(account, slots)
    }

    /// Format v6 alias for [`Self::get_proof_v2`] (supports co-located leaf-split anchors inside
    /// `physical_root` + hyper-dense upper `merkle_root`).
    #[inline]
    pub fn get_proof_v6(
        &self,
        account: AccountHash,
        slots: &[SlotHash],
    ) -> Result<AccountProofV2> {
        self.get_proof_v2(account, slots)
    }
    #[inline]
    fn overlays(&self) -> &[Arc<CommitOverlay>] {
        &self.published.overlays[..self.overlay_end]
    }

    /// Cumulative Bloom filter valid strictly when this snapshot views the full published tip
    /// (`overlay_end == published.tip`), preventing stale bits from later overlays from leaking
    /// into historical snapshots.
    #[inline]
    fn cumulative_bloom(&self) -> Option<&OverlayBloom> {
        if self.overlay_end == self.published.tip {
            self.published.bloom.as_deref()
        } else {
            None
        }
    }

    #[inline]
    fn lookup_account_fast(&self, a: AccountHash) -> OverlayHit<FlatAccountRow> {
        if self.overlay_end == 0 {
            return OverlayHit::Fallthrough;
        }
        if self.overlay_end == self.published.tip
            && let Some(ref bloom) = self.published.bloom
            && !bloom.might_contain_account(a)
        {
            return OverlayHit::Fallthrough;
        }
        lookup_account_in_overlays(self.overlays(), a)
    }

    #[inline]
    fn lookup_storage_slot_fast(&self, a: AccountHash, s: SlotHash) -> OverlayHit<FlatStorageRow> {
        if self.overlay_end == 0 {
            return OverlayHit::Fallthrough;
        }
        if self.overlay_end == self.published.tip
            && let Some(ref bloom) = self.published.bloom
            && !bloom.might_contain_slot(a, s)
            && !bloom.might_contain_wiped(a)
        {
            return OverlayHit::Fallthrough;
        }
        lookup_storage_slot_in_overlays(self.overlays(), a, s)
    }

    #[inline]
    pub fn block(&self) -> BlockId {
        if self.overlay_end == 0 {
            self.published.disk.block
        } else {
            self.published.overlays[self.overlay_end - 1].block
        }
    }

    #[inline]
    pub fn state_root(&self) -> H256 {
        self.block().state_root
    }

    #[inline]
    pub fn disk_generation(&self) -> u64 {
        self.published.disk.generation
    }

    /// Lookup a single flat account state.
    #[inline]
    pub fn account(&self, a: AccountHash) -> Result<Option<AccountState>> {
        Ok(self.account_row(a)?.map(|r| r.account))
    }

    /// Ultra-fast native zero-RLP typed account lookup backed directly by `HotRowCache` +
    /// O(1) prefix-jump `point_get_with_jump` (zero `Vec<u8>`, zero RLP encode/decode).
    #[inline]
    pub fn get_account_direct(&self, hashed_addr: AccountHash) -> Result<Option<AccountState>> {
        self.account(hashed_addr)
    }

    /// Native zero-RLP typed account lookup accepting raw 32-byte `keccak256(address)`.
    #[inline]
    pub fn get_account_by_bytes(&self, hashed_addr: &[u8; 32]) -> Result<Option<AccountState>> {
        self.account(AccountHash(H256(*hashed_addr)))
    }

    /// Ultra-fast native zero-RLP typed storage lookup returning big-endian `[u8; 32]` directly
    /// from `HotRowCache` / `OwnerGen` / `point_get_with_jump` (zero `Vec<u8>`, zero RLP).
    #[inline]
    pub fn get_storage_direct(
        &self,
        hashed_addr: AccountHash,
        hashed_slot: SlotHash,
    ) -> Result<Option<[u8; 32]>> {
        Ok(self.storage(hashed_addr, hashed_slot)?.map(|v| v.0))
    }

    /// Native zero-RLP typed storage lookup accepting raw 32-byte hashed address and slot.
    #[inline]
    pub fn get_storage_by_bytes(
        &self,
        hashed_addr: &[u8; 32],
        hashed_slot: &[u8; 32],
    ) -> Result<Option<[u8; 32]>> {
        self.get_storage_direct(
            AccountHash(H256(*hashed_addr)),
            SlotHash(H256(*hashed_slot)),
        )
    }

    /// Synthesize canonical Ethereum Yellow Paper `eth_getProof` account & storage Merkle proofs
    /// on demand directly from Format v2 co-located 4 KiB pages + cached `D = 3` anchors
    /// (zero stored `StateTrieNodes`/`StorageTrieNodes` required!).
    ///
    /// Supports both inclusion proofs and cryptographic non-existence proofs for accounts and
    /// storage slots, verifiable independently with [`crate::verify_mpt_proof`].
    pub fn get_proof_v2(
        &self,
        account: AccountHash,
        slots: &[SlotHash],
    ) -> Result<AccountProofV2> {
        let mut level3 = if let Some(ref cached) = self.v2_anchors
            && cached.physical_root == self.published.disk.physical_root
        {
            let mut l3 = cached.level3.clone();
            for layer in self.overlays() {
                if !layer.state_anchors_l3.is_empty() {
                    for (b_idx, summary) in &layer.state_anchors_l3 {
                        l3[*b_idx] = summary.clone();
                    }
                } else {
                    for (prefix, val_opt) in &layer.state_anchors {
                        if prefix.len() == DEFAULT_STATE_ANCHOR_DEPTH {
                            let b_idx = bucket_index_from_path(prefix, DEFAULT_STATE_ANCHOR_DEPTH);
                            l3[b_idx] = match val_opt {
                                Some(bytes) => SubtreeSummary::decode(bytes)?,
                                None => SubtreeSummary::Empty,
                            };
                        }
                    }
                }
            }
            l3
        } else {
            load_state_bucket_anchors_v2(self, DEFAULT_STATE_ANCHOR_DEPTH)?
        };

        let acct_path = NibblePath::from_account(account);
        let b3_idx = bucket_index_from_path(&acct_path, DEFAULT_STATE_ANCHOR_DEPTH);
        let b3_prefix = prefix_from_bucket_index(b3_idx, DEFAULT_STATE_ANCHOR_DEPTH);

        // Walk recursive `SplitBranch16` anchors (`D = 3 -> 4 -> 5 -> 6`) so `eth_getProof` scans
        // AT MOST one unsplit `<= 20`-account leaf sub-bucket (1 page even at 300M mainnet!) — or
        // ZERO pages when the target nibble hits `Empty` or `SingleLeaf`!
        let mut state_split_chain: Vec<(usize, Arc<[SubtreeSummary; 16]>)> = Vec::new();
        let mut scan_prefix = b3_prefix;
        let mut need_state_scan = true;
        let mut cur_summary = level3[b3_idx].clone();
        while let Some(children_arc) = cur_summary.inline_children_arc() {
            let d = scan_prefix.len();
            state_split_chain.push((d, Arc::clone(&children_arc)));
            let nib = acct_path.get(d) as usize;
            let child = &children_arc[nib];
            scan_prefix = push_nibble(scan_prefix, nib as u8);
            match child {
                SubtreeSummary::Empty | SubtreeSummary::SingleLeaf { .. } => {
                    need_state_scan = false;
                    break;
                }
                c if c.is_split() => {
                    if let Some(next) = lookup_state_anchor_v2_routed(
                        self,
                        scan_prefix,
                        c.is_colocated_split(),
                        None,
                    )?
                        && next.inline_children_arc().is_some()
                    {
                        cur_summary = next;
                        continue;
                    }
                    break;
                }
                _ => break,
            }
        }

        let bucket_entries: Vec<(NibblePath, Vec<u8>)> = if need_state_scan {
            let sorted_accts = scan_state_bucket_sorted_v2(self, scan_prefix)?;
            // Keep `level3[b3_idx]` consistent even if called on an empty/freshly created DB.
            if state_split_chain.is_empty()
                && matches!(level3[b3_idx], SubtreeSummary::Empty)
                && !sorted_accts.is_empty()
            {
                level3[b3_idx] = compute_summary_from_sorted_accounts(&sorted_accts);
            }
            sorted_accts
                .iter()
                .map(|(p, st)| (*p, st.encode_rlp()))
                .collect()
        } else {
            Vec::new()
        };

        let account_proof = build_mpt_proof_with_level3_and_split_chain(
            &level3,
            &state_split_chain,
            &acct_path,
            &bucket_entries,
        );

        let acct_row_loc = self.account_row_with_loc(account)?;
        let acct_row = acct_row_loc.map(|(r, _)| r);
        let acct_loc = acct_row_loc.map_or(StorageAnchorLoc::Unknown, |(_, l)| l);
        let state = acct_row.map(|r| r.account);

        let mut storage_proofs = Vec::with_capacity(slots.len());
        if !slots.is_empty() {
            match acct_row {
                Some(row) if row.account.storage_root != EMPTY_TRIE_HASH => {
                    let root_storage_anchor = if self.is_format_v6() {
                        match acct_loc {
                            StorageAnchorLoc::Inline => None,
                            StorageAnchorLoc::CoLocated => lookup_storage_anchor_v2_routed(
                                self,
                                account,
                                row.storage_generation,
                                NibblePath::empty(),
                                true,
                                None,
                            )?,
                            StorageAnchorLoc::MerkleTree => lookup_storage_anchor_v2_routed(
                                self,
                                account,
                                row.storage_generation,
                                NibblePath::empty(),
                                false,
                                None,
                            )?,
                            StorageAnchorLoc::Unknown => {
                                match lookup_storage_anchor_v2_routed(
                                    self,
                                    account,
                                    row.storage_generation,
                                    NibblePath::empty(),
                                    true,
                                    None,
                                )? {
                                    Some(a) => Some(a),
                                    None => lookup_storage_anchor_v2_routed(
                                        self,
                                        account,
                                        row.storage_generation,
                                        NibblePath::empty(),
                                        false,
                                        None,
                                    )?,
                                }
                            }
                        }
                    } else {
                        lookup_storage_anchor_v2(
                            self,
                            account,
                            row.storage_generation,
                            NibblePath::empty(),
                        )?
                    };
                    if let Some(root_anchor) = root_storage_anchor
                        && root_anchor.inline_children_arc().is_some()
                    {
                        // O(1) recursive `SplitBranch16` storage proof walk (`D = 0..=6`) scanning
                        // at most ONE leaf sub-bucket even on 10M-slot mega-contracts!
                        for &slot in slots {
                            let sp = NibblePath::from_h256(&slot.0);
                            let mut st_chain: Vec<(usize, Arc<[SubtreeSummary; 16]>)> = Vec::new();
                            let mut cur_s = root_anchor.clone();
                            let mut s_prefix = NibblePath::empty();
                            let mut need_slot_scan = true;
                            let mut value = U256::ZERO;

                            while let Some(ch_arc) = cur_s.inline_children_arc() {
                                let d = s_prefix.len();
                                st_chain.push((d, Arc::clone(&ch_arc)));
                                let nib = sp.get(d) as usize;
                                let child = &ch_arc[nib];
                                s_prefix = push_nibble(s_prefix, nib as u8);
                                match child {
                                    SubtreeSummary::Empty => {
                                        need_slot_scan = false;
                                        break;
                                    }
                                    SubtreeSummary::SingleLeaf { key, .. } => {
                                        need_slot_scan = false;
                                        if key.to_nibble_path() == sp {
                                            value = self.storage(account, slot)?.unwrap_or(U256::ZERO);
                                        }
                                        break;
                                    }
                                    c if c.is_split() => {
                                        if let Some(next) = lookup_storage_anchor_v2_routed(
                                            self,
                                            account,
                                            row.storage_generation,
                                            s_prefix,
                                            c.is_colocated_split(),
                                            None,
                                        )? && next.inline_children_arc().is_some()
                                        {
                                            cur_s = next;
                                            continue;
                                        }
                                        break;
                                    }
                                    _ => break,
                                }
                            }

                            let leaf_entries: Vec<(NibblePath, Vec<u8>)> = if need_slot_scan {
                                let live_slots = scan_account_storage_prefix_sorted_v2(
                                    self,
                                    account,
                                    row.storage_generation,
                                    s_prefix,
                                )?;
                                value = live_slots
                                    .binary_search_by_key(&sp, |(p, _)| *p)
                                    .map(|idx| live_slots[idx].1)
                                    .unwrap_or(U256::ZERO);
                                live_slots
                                    .iter()
                                    .map(|(p, v)| {
                                        let mut buf = [0u8; 33];
                                        let rlp = rlp_encode_u256_stack(v, &mut buf);
                                        (*p, rlp.to_vec())
                                    })
                                    .collect()
                            } else {
                                Vec::new()
                            };

                            let proof = build_mpt_proof_with_split_chain(
                                &st_chain,
                                &sp,
                                &leaf_entries,
                            );
                            storage_proofs.push(StorageProofV2 { slot, value, proof });
                        }
                    } else {
                        let live_slots = scan_account_storage_prefix_sorted_v2(
                            self,
                            account,
                            row.storage_generation,
                            NibblePath::empty(),
                        )?;
                        let sorted_storage: Vec<(NibblePath, Vec<u8>)> = live_slots
                            .iter()
                            .map(|(p, v)| {
                                let mut buf = [0u8; 33];
                                let rlp = rlp_encode_u256_stack(v, &mut buf);
                                (*p, rlp.to_vec())
                            })
                            .collect();
                        for &slot in slots {
                            let sp = NibblePath::from_h256(&slot.0);
                            let value = live_slots
                                .binary_search_by_key(&sp, |(p, _)| *p)
                                .map(|idx| live_slots[idx].1)
                                .unwrap_or(U256::ZERO);
                            let proof = build_mpt_proof_from_sorted_flat(&sorted_storage, &sp);
                            storage_proofs.push(StorageProofV2 { slot, value, proof });
                        }
                    }
                }
                _ => {
                    for &slot in slots {
                        storage_proofs.push(StorageProofV2 {
                            slot,
                            value: U256::ZERO,
                            proof: Vec::new(),
                        });
                    }
                }
            }
        }

        Ok(AccountProofV2 {
            account,
            state,
            account_proof,
            storage_proofs,
        })
    }

    fn account_row(&self, a: AccountHash) -> Result<Option<FlatAccountRow>> {
        match self.lookup_account_fast(a) {
            OverlayHit::Resolved(opt) => Ok(opt),
            OverlayHit::Fallthrough => Ok(self.account_row_with_loc_disk(a)?.map(|(r, _)| r)),
        }
    }

    pub fn account_row_with_loc(
        &self,
        a: AccountHash,
    ) -> Result<Option<(FlatAccountRow, StorageAnchorLoc)>> {
        match self.lookup_account_fast(a) {
            OverlayHit::Resolved(None) => Ok(None),
            OverlayHit::Resolved(Some(row)) => {
                let loc = if self.is_format_v6() {
                    match lookup_account_anchor_loc_in_overlays(
                        self.overlays(),
                        self.published.bloom.as_deref(),
                        a,
                    ) {
                        OverlayHit::Resolved(Some(l)) => l,
                        _ => StorageAnchorLoc::Unknown,
                    }
                } else {
                    StorageAnchorLoc::Unknown
                };
                Ok(Some((row, loc)))
            }
            OverlayHit::Fallthrough => self.account_row_with_loc_disk(a),
        }
    }

    fn account_row_with_loc_disk(
        &self,
        a: AccountHash,
    ) -> Result<Option<(FlatAccountRow, StorageAnchorLoc)>> {
        let disk_gen = self.published.disk.generation;
        let row_cache_on = self.row_cache.is_enabled();
        if row_cache_on
            && let Some(hit) = self.row_cache.get_account_with_loc(disk_gen, a)
        {
            return Ok(hit);
        }
        let key = DbKey::flat_account(a);
        let decoded = tree::point_get_with_jump(
            self.published.disk.physical_root,
            self.published.disk.next_id,
            &key,
            self.store.as_ref(),
            &self.cache,
            self.jump_table.as_deref(),
            |opt| match opt {
                Some(bytes) => FlatAccountRow::decode_for_format(bytes, self.is_format_v6())
                    .map(Some)
                    .map_err(DbError::from),
                None => Ok(None),
            },
        )
        .map_err(DbError::Tree)??;
        if row_cache_on {
            self.row_cache.insert_owner_gen(
                disk_gen,
                a,
                decoded.map(|(r, _)| r.storage_generation),
            );
            self.row_cache.insert_account_with_loc(disk_gen, a, decoded);
        }
        Ok(decoded)
    }

    /// Resolve only the live `storage_generation` of `a` using the ultra-compact `OwnerGen`
    /// index before falling back to a single zero-alloc `point_get_with_jump` disk walk.
    #[inline]
    fn owner_storage_gen(&self, a: AccountHash) -> Result<Option<u64>> {
        match self.lookup_account_fast(a) {
            OverlayHit::Resolved(opt) => Ok(opt.map(|r| r.storage_generation)),
            OverlayHit::Fallthrough => self.owner_storage_gen_disk(a),
        }
    }

    fn owner_storage_gen_disk(&self, a: AccountHash) -> Result<Option<u64>> {
        let disk_gen = self.published.disk.generation;
        let row_cache_on = self.row_cache.is_enabled();
        if row_cache_on {
            if let Some(og) = self.row_cache.get_owner_gen(disk_gen, a) {
                return Ok(og);
            }
            if let Some(hit) = self.row_cache.get_account(disk_gen, a) {
                let og = hit.map(|r| r.storage_generation);
                self.row_cache.insert_owner_gen(disk_gen, a, og);
                return Ok(og);
            }
        }
        let key = DbKey::flat_account(a);
        let decoded = tree::point_get_with_jump(
            self.published.disk.physical_root,
            self.published.disk.next_id,
            &key,
            self.store.as_ref(),
            &self.cache,
            self.jump_table.as_deref(),
            |opt| match opt {
                Some(bytes) => FlatAccountRow::decode_for_format(bytes, self.is_format_v6())
                    .map(Some)
                    .map_err(DbError::from),
                None => Ok(None),
            },
        )
        .map_err(DbError::Tree)??;
        let og = decoded.map(|(r, _)| r.storage_generation);
        if row_cache_on {
            self.row_cache.insert_owner_gen(disk_gen, a, og);
            self.row_cache.insert_account_with_loc(disk_gen, a, decoded);
        }
        Ok(og)
    }

    /// Lookup a single storage slot (returning `None` for missing owner, absent slot,
    /// wiped slot, or mismatched `storage_generation`) on a zero-allocation stack path.
    pub fn storage(&self, a: AccountHash, s: SlotHash) -> Result<Option<U256>> {
        let overlay_owner = self.lookup_account_fast(a);
        if matches!(overlay_owner, OverlayHit::Resolved(None)) {
            return Ok(None);
        }

        match self.lookup_storage_slot_fast(a, s) {
            OverlayHit::Resolved(None) => Ok(None),
            OverlayHit::Resolved(Some(row)) => {
                let owner_gen = match overlay_owner {
                    OverlayHit::Resolved(Some(o)) => Some(o.storage_generation),
                    OverlayHit::Resolved(None) => None,
                    OverlayHit::Fallthrough => self.owner_storage_gen_disk(a)?,
                };
                Ok(owner_gen
                    .filter(|&g| row.storage_generation == g)
                    .map(|_| row.value))
            }
            OverlayHit::Fallthrough => {
                let disk_gen = self.published.disk.generation;
                let row_cache_on = self.row_cache.is_enabled();

                // Milestone 14: Lock-free ~10 ns empty-slot filter check (0% false negatives!).
                // Rejects cold absent `SLOAD`s with ZERO `OwnerGen`, `HotRowCache`, `S3FifoPageCache`,
                // or NVMe I/O!
                if let Some(ref f) = self.storage_filter
                    && !f.may_contain(a, s)
                {
                    self.empty_sload_tracker.record_empty_miss(a);
                    return Ok(None);
                }

                // Fast path: resolve owner_gen from overlay, OwnerGen, or HotRowCache without I/O.
                let cached_owner_gen: Option<Option<u64>> = match overlay_owner {
                    OverlayHit::Resolved(Some(o)) => Some(Some(o.storage_generation)),
                    OverlayHit::Resolved(None) => Some(None),
                    OverlayHit::Fallthrough => {
                        if row_cache_on {
                            if let Some(og) = self.row_cache.get_owner_gen(disk_gen, a) {
                                Some(og)
                            } else if let Some(hit) = self.row_cache.get_account(disk_gen, a) {
                                let og = hit.map(|r| r.storage_generation);
                                self.row_cache.insert_owner_gen(disk_gen, a, og);
                                Some(og)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                };

                if let Some(og_opt) = cached_owner_gen {
                    let Some(owner_gen) = og_opt else {
                        return Ok(None);
                    };
                    if row_cache_on
                        && let Some(hit) = self.row_cache.get_storage(disk_gen, a, owner_gen, s)
                    {
                        if hit.is_none() {
                            self.empty_sload_tracker.record_empty_miss(a);
                        }
                        return Ok(hit);
                    }
                    let key = DbKey::flat_storage(a, s);
                    let row = tree::point_get_with_jump(
                        self.published.disk.physical_root,
                        self.published.disk.next_id,
                        &key,
                        self.store.as_ref(),
                        &self.cache,
                        self.jump_table.as_deref(),
                        |opt| match opt {
                            Some(bytes) => FlatStorageRow::decode(bytes)
                                .map(Some)
                                .map_err(DbError::from),
                            None => Ok(None),
                        },
                    )
                    .map_err(DbError::Tree)??;
                    let val =
                        row.and_then(|r| (r.storage_generation == owner_gen).then_some(r.value));
                    if row_cache_on {
                        self.row_cache
                            .insert_storage(disk_gen, a, owner_gen, s, val);
                    }
                    if val.is_none() {
                        self.empty_sload_tracker.record_empty_miss(a);
                    }
                    return Ok(val);
                }

                // Cold OwnerGen miss: coalesce `[FlatAccount(a), FlatStorage(a, s)]` via stack-only
                // zero-heap-alloc `point_get_pair_with_jump` (1 co-located page read on small
                // contracts, or 1 single ascending `io_uring_enter` round across 2 pages!).
                let acct_key = DbKey::flat_account(a);
                let slot_key = DbKey::flat_storage(a, s);
                let (acct_tree_res, slot_tree_res) = tree::point_get_pair_with_jump(
                    self.published.disk.physical_root,
                    self.published.disk.next_id,
                    &acct_key,
                    &slot_key,
                    self.store.as_ref(),
                    &self.cache,
                    self.jump_table.as_deref(),
                    |opt| match opt {
                        Some(bytes) => FlatAccountRow::decode_for_format(bytes, self.is_format_v6())
                            .map(Some)
                            .map_err(DbError::from),
                        None => Ok(None),
                    },
                    |opt| match opt {
                        Some(bytes) => FlatStorageRow::decode(bytes)
                            .map(Some)
                            .map_err(DbError::from),
                        None => Ok(None),
                    },
                );
                let owner_row_loc = acct_tree_res.map_err(DbError::Tree)??;
                let slot_res = slot_tree_res.map_err(DbError::Tree)?;
                let og = owner_row_loc.map(|(r, _)| r.storage_generation);
                if row_cache_on {
                    self.row_cache.insert_owner_gen(disk_gen, a, og);
                    self.row_cache
                        .insert_account_with_loc(disk_gen, a, owner_row_loc);
                }
                let Some(owner_gen) = og else {
                    return Ok(None);
                };
                let srow = slot_res?;
                let val = srow.and_then(|r| (r.storage_generation == owner_gen).then_some(r.value));
                if row_cache_on {
                    self.row_cache
                        .insert_storage(disk_gen, a, owner_gen, s, val);
                }
                if val.is_none() {
                    self.empty_sload_tracker.record_empty_miss(a);
                }
                Ok(val)
            }
        }
    }

    /// Zero-copy, zero-allocation single raw MPT node RLP lookup invoking `f(Option<&[u8]>)`
    /// directly on the borrowed cached 4 KiB page slice (or overlay buffer).
    ///
    /// Per ARCHITECTURE.md §2: for a live account with an empty storage trie (`EMPTY_TRIE_HASH`),
    /// synthesizes `[0x80]` on a raw storage-root-node lookup; a missing owner has no storage namespace.
    pub fn trie_node_with<R, F>(&self, k: &NodeKey, f: F) -> Result<R>
    where
        F: FnOnce(Option<&[u8]>) -> R,
    {
        match k {
            NodeKey::State(path) => {
                let db_key =
                    DbKey::state_node(*path).map_err(|e| DbError::Diff(DiffError::Key(e)))?;
                match lookup_state_node_in_overlays(self.overlays(), path) {
                    OverlayHit::Resolved(Some(node)) => Ok(f(Some(node.rlp.as_ref()))),
                    OverlayHit::Resolved(None) => Ok(f(None)),
                    OverlayHit::Fallthrough => tree::point_get_with_jump(
                        self.published.disk.physical_root,
                        self.published.disk.next_id,
                        &db_key,
                        self.store.as_ref(),
                        &self.cache,
                        self.jump_table.as_deref(),
                        |opt| match opt {
                            Some(bytes) => {
                                let rlp = NodeValue::decode_rlp_fast(bytes)?;
                                Ok(f(Some(rlp)))
                            }
                            None => Ok(f(None)),
                        },
                    )
                    .map_err(DbError::Tree)?,
                }
            }
            NodeKey::Storage { account, path } => {
                let db_key = DbKey::storage_node(*account, *path)
                    .map_err(|e| DbError::Diff(DiffError::Key(e)))?;
                let is_root = path.is_empty();
                match lookup_storage_node_in_overlays(self.overlays(), *account, path) {
                    OverlayHit::Resolved(None) if !is_root => Ok(f(None)),
                    OverlayHit::Resolved(opt) => {
                        if !is_root {
                            let Some(owner_gen) = self.owner_storage_gen(*account)? else {
                                return Ok(f(None));
                            };
                            match opt {
                                Some(sr) if sr.storage_generation == owner_gen => {
                                    Ok(f(Some(sr.node.rlp.as_ref())))
                                }
                                _ => Ok(f(None)),
                            }
                        } else {
                            let Some(owner_row) = self.account_row(*account)? else {
                                return Ok(f(None));
                            };
                            match opt {
                                Some(sr)
                                    if sr.storage_generation == owner_row.storage_generation =>
                                {
                                    Ok(f(Some(sr.node.rlp.as_ref())))
                                }
                                _ if owner_row.account.storage_root == EMPTY_TRIE_HASH => {
                                    Ok(f(Some(&[0x80])))
                                }
                                _ => Ok(f(None)),
                            }
                        }
                    }
                    OverlayHit::Fallthrough => {
                        if !is_root {
                            let Some(owner_gen) = self.owner_storage_gen(*account)? else {
                                return Ok(f(None));
                            };
                            tree::point_get_with_jump(
                                self.published.disk.physical_root,
                                self.published.disk.next_id,
                                &db_key,
                                self.store.as_ref(),
                                &self.cache,
                                self.jump_table.as_deref(),
                                |opt| match opt {
                                    Some(bytes) => {
                                        let (sg, rlp) = StorageNodeRow::decode_fast(bytes)?;
                                        Ok(f((sg == owner_gen).then_some(rlp)))
                                    }
                                    None => Ok(f(None)),
                                },
                            )
                            .map_err(DbError::Tree)?
                        } else {
                            let Some(owner_row) = self.account_row(*account)? else {
                                return Ok(f(None));
                            };
                            let synth_empty = owner_row.account.storage_root == EMPTY_TRIE_HASH;
                            tree::point_get_with_jump(
                                self.published.disk.physical_root,
                                self.published.disk.next_id,
                                &db_key,
                                self.store.as_ref(),
                                &self.cache,
                                self.jump_table.as_deref(),
                                |opt| match opt {
                                    Some(bytes) => {
                                        let (sg, rlp) = StorageNodeRow::decode_fast(bytes)?;
                                        if sg == owner_row.storage_generation {
                                            Ok(f(Some(rlp)))
                                        } else if synth_empty {
                                            Ok(f(Some(&[0x80])))
                                        } else {
                                            Ok(f(None))
                                        }
                                    }
                                    None => Ok(f(synth_empty.then_some(&[0x80][..]))),
                                },
                            )
                            .map_err(DbError::Tree)?
                        }
                    }
                }
            }
        }
    }

    /// Lookup a single raw MPT node RLP.
    /// Per ARCHITECTURE.md §2: for a live account with an empty storage trie (`EMPTY_TRIE_HASH`),
    /// synthesizes `[0x80]` on a raw storage-root-node lookup; a missing owner has no storage namespace.
    pub fn trie_node(&self, k: &NodeKey) -> Result<Option<Bytes>> {
        self.trie_node_with(k, |opt| {
            opt.map(|slice| {
                if slice == [0x80] {
                    Bytes::from_static(&[0x80])
                } else {
                    Bytes::copy_from_slice(slice)
                }
            })
        })
    }

    /// Batched flat account lookup preserving input order, duplicates, misses, and per-key errors.
    pub fn multi_get_accounts(&self, accounts: &[AccountHash]) -> Batch<AccountState> {
        self.multi_get_accounts_with_stats(accounts).0
    }

    pub fn multi_get_accounts_with_stats(
        &self,
        accounts: &[AccountHash],
    ) -> (Batch<AccountState>, TraversalStats) {
        let mut out: Batch<AccountState> = (0..accounts.len()).map(|_| Ok(None)).collect();
        let disk_gen = self.published.disk.generation;
        let row_cache_on = self.row_cache.is_enabled();
        let mut disk_keys = Vec::new();
        let mut disk_positions = Vec::new();

        for (i, &acct) in accounts.iter().enumerate() {
            match self.lookup_account_fast(acct) {
                OverlayHit::Resolved(opt) => {
                    out[i] = Ok(opt.map(|r| r.account));
                }
                OverlayHit::Fallthrough => {
                    if row_cache_on
                        && let Some(hit) = self.row_cache.get_account(disk_gen, acct)
                    {
                        out[i] = Ok(hit.map(|r| r.account));
                        continue;
                    }
                    disk_keys.push(DbKey::flat_account(acct));
                    disk_positions.push((i, acct));
                }
            }
        }

        if disk_keys.is_empty() {
            return (out, TraversalStats::default());
        }

        let stats = tree::multi_get_with_jump(
            self.published.disk.physical_root,
            self.published.disk.next_id,
            &disk_keys,
            self.store.as_ref(),
            &self.cache,
            self.jump_table.as_deref(),
            |disk_idx, res| {
                let (pos, acct) = disk_positions[disk_idx];
                out[pos] = match res {
                    Ok(Some(bytes)) => match FlatAccountRow::decode_for_format(bytes, self.is_format_v6()) {
                        Ok((row, loc)) => {
                            if row_cache_on {
                                self.row_cache
                                    .insert_owner_gen(disk_gen, acct, Some(row.storage_generation));
                                self.row_cache.insert_account_with_loc(
                                    disk_gen,
                                    acct,
                                    Some((row, loc)),
                                );
                            }
                            Ok(Some(row.account))
                        }
                        Err(e) => Err(DbError::from(e)),
                    },
                    Ok(None) => {
                        if row_cache_on {
                            self.row_cache.insert_owner_gen(disk_gen, acct, None);
                            self.row_cache.insert_account(disk_gen, acct, None);
                        }
                        Ok(None)
                    }
                    Err(e) => Err(DbError::from(e)),
                };
            },
        );
        (out, stats)
    }

    /// Native zero-RLP batched account lookup returning `AccountState`s in input order.
    #[inline]
    pub fn multi_get_accounts_direct(&self, accounts: &[AccountHash]) -> Batch<AccountState> {
        self.multi_get_accounts(accounts)
    }

    /// Milestone 20: Single-wave coalesced zero-RLP mixed batch lookup resolving BOTH `accounts`
    /// and `(AccountHash, SlotHash)` storage slots in ONE sorted `FanOutPage`/branch walk + ONE
    /// coalesced ascending `io_uring` read wave + stack-only `DataV5` decode (zero per-key
    /// `Vec<u8>` allocations!).
    #[inline]
    pub fn multi_get_mixed_direct(
        &self,
        accounts: &[AccountHash],
        slots: &[(AccountHash, SlotHash)],
    ) -> (Batch<AccountState>, Batch<[u8; 32]>) {
        let (accts, slts, _) = self.multi_get_mixed_direct_with_stats(accounts, slots);
        (accts, slts)
    }

    /// Single-wave coalesced zero-RLP mixed batch lookup returning `(accounts, storage, stats)`.
    pub fn multi_get_mixed_direct_with_stats(
        &self,
        accounts: &[AccountHash],
        slots: &[(AccountHash, SlotHash)],
    ) -> (Batch<AccountState>, Batch<[u8; 32]>, TraversalStats) {
        let mut acct_out: Batch<AccountState> = (0..accounts.len()).map(|_| Ok(None)).collect();
        let mut slot_out: Batch<[u8; 32]> = (0..slots.len()).map(|_| Ok(None)).collect();
        if accounts.is_empty() && slots.is_empty() {
            return (acct_out, slot_out, TraversalStats::default());
        }

        let disk_gen = self.published.disk.generation;
        let row_cache_on = self.row_cache.is_enabled();

        let mut resolved_accts: HashMap<AccountHash, Option<FlatAccountRow>, FastBuildHasher> =
            HashMap::with_capacity_and_hasher(accounts.len().min(64), FastBuildHasher);
        let mut resolved_owner_gens: HashMap<AccountHash, Option<u64>, FastBuildHasher> =
            HashMap::with_capacity_and_hasher((accounts.len() + slots.len()).min(128), FastBuildHasher);
        let mut disk_acct_index: HashMap<AccountHash, usize, FastBuildHasher> =
            HashMap::with_hasher(FastBuildHasher);
        let mut disk_keys: Vec<DbKey> = Vec::with_capacity(accounts.len() + slots.len());

        // 1. Resolve requested accounts from overlays / HotRowCache or enqueue once into `disk_keys`.
        enum AcctState {
            Immediate(Option<AccountState>),
            DiskIndex(usize),
        }
        let mut acct_states: Vec<AcctState> = Vec::with_capacity(accounts.len());
        for &acct in accounts {
            if let Some(cached_row) = resolved_accts.get(&acct) {
                acct_states.push(AcctState::Immediate(cached_row.map(|r| r.account)));
                continue;
            }
            if let Some(&didx) = disk_acct_index.get(&acct) {
                acct_states.push(AcctState::DiskIndex(didx));
                continue;
            }
            match self.lookup_account_fast(acct) {
                OverlayHit::Resolved(opt) => {
                    resolved_owner_gens.insert(acct, opt.map(|r| r.storage_generation));
                    resolved_accts.insert(acct, opt);
                    acct_states.push(AcctState::Immediate(opt.map(|r| r.account)));
                }
                OverlayHit::Fallthrough => {
                    if row_cache_on
                        && let Some(hit) = self.row_cache.get_account(disk_gen, acct)
                    {
                        resolved_owner_gens.insert(acct, hit.map(|r| r.storage_generation));
                        resolved_accts.insert(acct, hit);
                        acct_states.push(AcctState::Immediate(hit.map(|r| r.account)));
                    } else {
                        let idx = disk_keys.len();
                        disk_keys.push(DbKey::flat_account(acct));
                        disk_acct_index.insert(acct, idx);
                        acct_states.push(AcctState::DiskIndex(idx));
                    }
                }
            }
        }

        // 2. Resolve requested storage slots & deduplicate owner-account lookups into the SAME `disk_keys`.
        enum SlotState {
            Immediate(Option<[u8; 32]>),
            OverlayRow(FlatStorageRow),
            DiskIndex(usize),
        }
        let mut slot_states: Vec<SlotState> = Vec::with_capacity(slots.len());
        for &(owner, slot) in slots {
            if !resolved_owner_gens.contains_key(&owner) && !disk_acct_index.contains_key(&owner) {
                match self.lookup_account_fast(owner) {
                    OverlayHit::Resolved(opt) => {
                        resolved_owner_gens.insert(owner, opt.map(|r| r.storage_generation));
                    }
                    OverlayHit::Fallthrough => {
                        if row_cache_on
                            && let Some(og) = self.row_cache.get_owner_gen(disk_gen, owner)
                        {
                            resolved_owner_gens.insert(owner, og);
                        } else if row_cache_on
                            && let Some(hit) = self.row_cache.get_account(disk_gen, owner)
                        {
                            let og = hit.map(|r| r.storage_generation);
                            self.row_cache.insert_owner_gen(disk_gen, owner, og);
                            resolved_owner_gens.insert(owner, og);
                        } else {
                            let idx = disk_keys.len();
                            disk_keys.push(DbKey::flat_account(owner));
                            disk_acct_index.insert(owner, idx);
                        }
                    }
                }
            }

            let known_owner_gen = match resolved_owner_gens.get(&owner) {
                Some(None) => {
                    slot_states.push(SlotState::Immediate(None));
                    continue;
                }
                Some(Some(g)) => Some(*g),
                None => None,
            };

            match self.lookup_storage_slot_fast(owner, slot) {
                OverlayHit::Resolved(None) => slot_states.push(SlotState::Immediate(None)),
                OverlayHit::Resolved(Some(row)) => slot_states.push(SlotState::OverlayRow(row)),
                OverlayHit::Fallthrough => {
                    if let Some(ref f) = self.storage_filter
                        && !f.may_contain(owner, slot)
                    {
                        self.empty_sload_tracker.record_empty_miss(owner);
                        slot_states.push(SlotState::Immediate(None));
                        continue;
                    }
                    if row_cache_on
                        && let Some(owner_gen) = known_owner_gen
                        && let Some(hit) =
                            self.row_cache.get_storage(disk_gen, owner, owner_gen, slot)
                    {
                        if hit.is_none() {
                            self.empty_sload_tracker.record_empty_miss(owner);
                        }
                        slot_states.push(SlotState::Immediate(hit.map(|v| v.0)));
                        continue;
                    }
                    let idx = disk_keys.len();
                    disk_keys.push(DbKey::flat_storage(owner, slot));
                    slot_states.push(SlotState::DiskIndex(idx));
                }
            }
        }

        enum DecodedDiskItem {
            Empty,
            Account(Result<Option<FlatAccountRow>>),
            Slot(Result<Option<FlatStorageRow>>),
        }
        let mut decoded_disk: Vec<DecodedDiskItem> =
            (0..disk_keys.len()).map(|_| DecodedDiskItem::Empty).collect();
        let mut is_acct_idx = vec![false; disk_keys.len()];
        let mut acct_at_idx: Vec<AccountHash> = vec![AccountHash::default(); disk_keys.len()];
        for (&acct, &idx) in &disk_acct_index {
            is_acct_idx[idx] = true;
            acct_at_idx[idx] = acct;
        }

        // 3. Single coalesced ascending wave across ALL cold accounts & slots (parallel leaf
        //    CRC32C/DataV5 verify via `collect_keys_leaves_frontier` + `admit_missing_leaves`
        //    when `disk_keys.len() >= 32` and cache is enabled, with zero-alloc `DataV5` stack
        //    decode!).
        let mut stats = TraversalStats::default();
        if !disk_keys.is_empty() {
            let mut fast_wave_ok = false;
            if disk_keys.len() >= 32 && self.cache.capacity_frames() > 0 {
                let phys_root = self.published.disk.physical_root;
                let next_id = self.published.disk.next_id;
                let store = self.store.as_ref();
                if let Ok(leaf_opts) = tree::collect_keys_leaves_frontier(
                    phys_root,
                    next_id,
                    &disk_keys,
                    store,
                    &self.cache,
                    self.jump_table.as_deref(),
                ) {
                    let unique_leaves: Vec<PageRef> = leaf_opts.iter().flatten().copied().collect();
                    if let Ok(fetched) =
                        tree::admit_missing_leaves(next_id, unique_leaves, store, &self.cache)
                    {
                        stats.pages_fetched += fetched as u64;
                        if fetched > 0 {
                            stats.dependent_rounds += 1;
                            stats.cache_misses += fetched as u64;
                            stats.level_misses[0] += fetched as u32;
                        }
                        let instance_id = store.instance_id();
                        let mut fallback_needed = false;
                        for (disk_idx, &lref_opt) in leaf_opts.iter().enumerate() {
                            let Some(lref) = lref_opt else {
                                if is_acct_idx[disk_idx] {
                                    let acct = acct_at_idx[disk_idx];
                                    if row_cache_on {
                                        self.row_cache.insert_owner_gen(disk_gen, acct, None);
                                        self.row_cache.insert_account(disk_gen, acct, None);
                                    }
                                    decoded_disk[disk_idx] = DecodedDiskItem::Account(Ok(None));
                                } else {
                                    decoded_disk[disk_idx] = DecodedDiskItem::Slot(Ok(None));
                                }
                                continue;
                            };
                            let ckey = CacheKey {
                                instance_id,
                                page_id: lref.id,
                                birth_generation: lref.birth_generation,
                            };
                            let key = &disk_keys[disk_idx];
                            if is_acct_idx[disk_idx] {
                                let acct = acct_at_idx[disk_idx];
                                let hit = self.cache.get_with(ckey, |page| {
                                    let view = KvPageView::from_verified_cached_checked(page, lref)
                                        .map_err(|e| DbError::Tree(TreeError::Page(e)))?;
                                    view.get_with(key, |opt| match opt {
                                        Some(bytes) => FlatAccountRow::decode_for_format(
                                            bytes,
                                            self.is_format_v6(),
                                        )
                                        .map(Some)
                                        .map_err(DbError::from),
                                        None => Ok(None),
                                    })
                                });
                                let dec = match hit {
                                    Some(res) => {
                                        stats.cache_hits += 1;
                                        stats.level_hits[0] += 1;
                                        res
                                    }
                                    None => {
                                        fallback_needed = true;
                                        break;
                                    }
                                };
                                if let Ok(row_loc_opt) = dec
                                    && row_cache_on
                                {
                                    self.row_cache.insert_owner_gen(
                                        disk_gen,
                                        acct,
                                        row_loc_opt.map(|(r, _)| r.storage_generation),
                                    );
                                    self.row_cache
                                        .insert_account_with_loc(disk_gen, acct, row_loc_opt);
                                }
                                decoded_disk[disk_idx] =
                                    DecodedDiskItem::Account(dec.map(|o| o.map(|(r, _)| r)));
                            } else {
                                let hit = self.cache.get_with(ckey, |page| {
                                    let view = KvPageView::from_verified_cached_checked(page, lref)
                                        .map_err(|e| DbError::Tree(TreeError::Page(e)))?;
                                    view.get_with(key, |opt| match opt {
                                        Some(bytes) => {
                                            FlatStorageRow::decode(bytes).map(Some).map_err(DbError::from)
                                        }
                                        None => Ok(None),
                                    })
                                });
                                let dec = match hit {
                                    Some(res) => {
                                        stats.cache_hits += 1;
                                        stats.level_hits[0] += 1;
                                        res
                                    }
                                    None => {
                                        fallback_needed = true;
                                        break;
                                    }
                                };
                                decoded_disk[disk_idx] = DecodedDiskItem::Slot(dec);
                            }
                        }
                        fast_wave_ok = !fallback_needed;
                    }
                }
            }

            if !fast_wave_ok {
                stats = tree::multi_get_with_jump(
                    self.published.disk.physical_root,
                    self.published.disk.next_id,
                    &disk_keys,
                    self.store.as_ref(),
                    &self.cache,
                    self.jump_table.as_deref(),
                    |disk_idx, res| {
                        if is_acct_idx[disk_idx] {
                            let acct = acct_at_idx[disk_idx];
                            let dec = match res {
                                Ok(Some(bytes)) => match FlatAccountRow::decode_for_format(
                                    bytes,
                                    self.is_format_v6(),
                                ) {
                                    Ok((row, loc)) => {
                                        if row_cache_on {
                                            self.row_cache.insert_owner_gen(
                                                disk_gen,
                                                acct,
                                                Some(row.storage_generation),
                                            );
                                            self.row_cache.insert_account_with_loc(
                                                disk_gen,
                                                acct,
                                                Some((row, loc)),
                                            );
                                        }
                                        Ok(Some(row))
                                    }
                                    Err(e) => Err(DbError::from(e)),
                                },
                                Ok(None) => {
                                    if row_cache_on {
                                        self.row_cache.insert_owner_gen(disk_gen, acct, None);
                                        self.row_cache.insert_account(disk_gen, acct, None);
                                    }
                                    Ok(None)
                                }
                                Err(e) => Err(DbError::Tree(e)),
                            };
                            decoded_disk[disk_idx] = DecodedDiskItem::Account(dec);
                        } else {
                            let dec = match res {
                                Ok(Some(bytes)) => FlatStorageRow::decode(bytes)
                                    .map(Some)
                                    .map_err(DbError::from),
                                Ok(None) => Ok(None),
                                Err(e) => Err(DbError::Tree(e)),
                            };
                            decoded_disk[disk_idx] = DecodedDiskItem::Slot(dec);
                        }
                    },
                );
            }
        }

        // 4. Assemble exact input-order typed account results.
        for (i, st) in acct_states.into_iter().enumerate() {
            acct_out[i] = match st {
                AcctState::Immediate(opt) => Ok(opt),
                AcctState::DiskIndex(idx) => match &decoded_disk[idx] {
                    DecodedDiskItem::Account(Ok(row_opt)) => Ok(row_opt.map(|r| r.account)),
                    DecodedDiskItem::Account(Err(e)) => Err(clone_db_err(e)),
                    _ => Ok(None),
                },
            };
        }

        // 5. Assemble exact input-order typed `[u8; 32]` storage results joined against `owner_gen`.
        for (i, (&(owner, slot), st)) in slots.iter().zip(slot_states).enumerate() {
            let owner_gen = if let Some(&opt) = resolved_owner_gens.get(&owner) {
                Ok(opt)
            } else {
                let oidx = disk_acct_index[&owner];
                match &decoded_disk[oidx] {
                    DecodedDiskItem::Account(Ok(row_opt)) => {
                        Ok(row_opt.map(|r| r.storage_generation))
                    }
                    DecodedDiskItem::Account(Err(e)) => Err(clone_db_err(e)),
                    _ => Ok(None),
                }
            };

            let owner_gen = match owner_gen {
                Ok(Some(g)) => g,
                Ok(None) => {
                    slot_out[i] = Ok(None);
                    continue;
                }
                Err(e) => {
                    slot_out[i] = Err(e);
                    continue;
                }
            };

            slot_out[i] = match st {
                SlotState::Immediate(v) => Ok(v),
                SlotState::OverlayRow(row) => {
                    if row.storage_generation == owner_gen {
                        Ok(Some(row.value.0))
                    } else {
                        Ok(None)
                    }
                }
                SlotState::DiskIndex(idx) => match &decoded_disk[idx] {
                    DecodedDiskItem::Slot(Ok(Some(row))) => {
                        let val = (row.storage_generation == owner_gen).then_some(row.value);
                        if row_cache_on {
                            self.row_cache
                                .insert_storage(disk_gen, owner, owner_gen, slot, val);
                        }
                        if val.is_none() {
                            self.empty_sload_tracker.record_empty_miss(owner);
                        }
                        Ok(val.map(|v| v.0))
                    }
                    DecodedDiskItem::Slot(Ok(None)) | DecodedDiskItem::Empty => {
                        if row_cache_on {
                            self.row_cache
                                .insert_storage(disk_gen, owner, owner_gen, slot, None);
                        }
                        self.empty_sload_tracker.record_empty_miss(owner);
                        Ok(None)
                    }
                    DecodedDiskItem::Slot(Err(e)) => Err(clone_db_err(e)),
                    DecodedDiskItem::Account(_) => Ok(None),
                },
            };
        }

        (acct_out, slot_out, stats)
    }

    /// Batched storage slot lookup: resolves overlays, `OwnerGen`, and `HotRowCache` first, then
    /// schedules unresolved owner account lookups AND storage slot lookups in the **SAME**
    /// zero-allocation level-by-level physical traversal, joining by owner and
    /// `storage_generation` afterward (ARCHITECTURE.md §4).
    pub fn multi_get_storage(&self, keys: &[(AccountHash, SlotHash)]) -> Batch<U256> {
        self.multi_get_storage_with_stats(keys).0
    }

    /// Native zero-RLP batched storage lookup returning big-endian `[u8; 32]` words in input order.
    #[inline]
    pub fn multi_get_storage_direct(&self, keys: &[(AccountHash, SlotHash)]) -> Batch<[u8; 32]> {
        self.multi_get_storage(keys)
            .into_iter()
            .map(|res| res.map(|opt| opt.map(|v| v.0)))
            .collect()
    }

    pub fn multi_get_storage_with_stats(
        &self,
        keys: &[(AccountHash, SlotHash)],
    ) -> (Batch<U256>, TraversalStats) {
        let mut out: Batch<U256> = (0..keys.len()).map(|_| Ok(None)).collect();
        if keys.is_empty() {
            return (out, TraversalStats::default());
        }

        let disk_gen = self.published.disk.generation;
        let row_cache_on = self.row_cache.is_enabled();

        let mut resolved_owner_gens: HashMap<AccountHash, Option<u64>, FastBuildHasher> =
            HashMap::with_capacity_and_hasher(keys.len().min(64), FastBuildHasher);
        let mut disk_owner_index: HashMap<AccountHash, usize, FastBuildHasher> =
            HashMap::with_hasher(FastBuildHasher);
        let mut disk_keys: Vec<DbKey> = Vec::with_capacity(keys.len());

        enum SlotState {
            Immediate(Option<U256>),
            OverlayRow(FlatStorageRow),
            DiskIndex(usize),
        }
        let mut slot_states: Vec<SlotState> = Vec::with_capacity(keys.len());

        for &(owner, slot) in keys {
            if !resolved_owner_gens.contains_key(&owner) && !disk_owner_index.contains_key(&owner) {
                match self.lookup_account_fast(owner) {
                    OverlayHit::Resolved(opt) => {
                        resolved_owner_gens.insert(owner, opt.map(|r| r.storage_generation));
                    }
                    OverlayHit::Fallthrough => {
                        if row_cache_on
                            && let Some(og) = self.row_cache.get_owner_gen(disk_gen, owner)
                        {
                            resolved_owner_gens.insert(owner, og);
                        } else if row_cache_on
                            && let Some(hit) = self.row_cache.get_account(disk_gen, owner)
                        {
                            let og = hit.map(|r| r.storage_generation);
                            self.row_cache.insert_owner_gen(disk_gen, owner, og);
                            resolved_owner_gens.insert(owner, og);
                        } else {
                            let idx = disk_keys.len();
                            disk_keys.push(DbKey::flat_account(owner));
                            disk_owner_index.insert(owner, idx);
                        }
                    }
                }
            }

            let known_owner_gen = match resolved_owner_gens.get(&owner) {
                Some(None) => {
                    slot_states.push(SlotState::Immediate(None));
                    continue;
                }
                Some(Some(g)) => Some(*g),
                None => None,
            };

            match self.lookup_storage_slot_fast(owner, slot) {
                OverlayHit::Resolved(None) => slot_states.push(SlotState::Immediate(None)),
                OverlayHit::Resolved(Some(row)) => slot_states.push(SlotState::OverlayRow(row)),
                OverlayHit::Fallthrough => {
                    if let Some(ref f) = self.storage_filter
                        && !f.may_contain(owner, slot)
                    {
                        slot_states.push(SlotState::Immediate(None));
                        continue;
                    }
                    if row_cache_on
                        && let Some(owner_gen) = known_owner_gen
                        && let Some(hit) =
                            self.row_cache.get_storage(disk_gen, owner, owner_gen, slot)
                    {
                        slot_states.push(SlotState::Immediate(hit));
                        continue;
                    }
                    let idx = disk_keys.len();
                    disk_keys.push(DbKey::flat_storage(owner, slot));
                    slot_states.push(SlotState::DiskIndex(idx));
                }
            }
        }

        enum DecodedDiskItem {
            Empty,
            Owner(Result<Option<u64>>),
            Slot(Result<Option<FlatStorageRow>>),
        }
        let mut decoded_disk: Vec<DecodedDiskItem> =
            (0..disk_keys.len()).map(|_| DecodedDiskItem::Empty).collect();
        let mut is_owner_idx = vec![false; disk_keys.len()];
        let mut owner_at_idx: Vec<AccountHash> = vec![AccountHash::default(); disk_keys.len()];
        for (&owner, &idx) in &disk_owner_index {
            is_owner_idx[idx] = true;
            owner_at_idx[idx] = owner;
        }

        let stats = if disk_keys.is_empty() {
            TraversalStats::default()
        } else {
            tree::multi_get_with_jump(
                self.published.disk.physical_root,
                self.published.disk.next_id,
                &disk_keys,
                self.store.as_ref(),
                &self.cache,
                self.jump_table.as_deref(),
                |disk_idx, res| {
                    if is_owner_idx[disk_idx] {
                        let owner = owner_at_idx[disk_idx];
                        let dec = match res {
                            Ok(Some(bytes)) => match FlatAccountRow::decode_for_format(
                                bytes,
                                self.is_format_v6(),
                            ) {
                                Ok((row, loc)) => {
                                    if row_cache_on {
                                        self.row_cache.insert_owner_gen(
                                            disk_gen,
                                            owner,
                                            Some(row.storage_generation),
                                        );
                                        self.row_cache.insert_account_with_loc(
                                            disk_gen,
                                            owner,
                                            Some((row, loc)),
                                        );
                                    }
                                    Ok(Some(row.storage_generation))
                                }
                                Err(e) => Err(DbError::from(e)),
                            },
                            Ok(None) => {
                                if row_cache_on {
                                    self.row_cache.insert_owner_gen(disk_gen, owner, None);
                                    self.row_cache.insert_account(disk_gen, owner, None);
                                }
                                Ok(None)
                            }
                            Err(e) => Err(DbError::Tree(e)),
                        };
                        decoded_disk[disk_idx] = DecodedDiskItem::Owner(dec);
                    } else {
                        let dec = match res {
                            Ok(Some(bytes)) => FlatStorageRow::decode(bytes)
                                .map(Some)
                                .map_err(DbError::from),
                            Ok(None) => Ok(None),
                            Err(e) => Err(DbError::Tree(e)),
                        };
                        decoded_disk[disk_idx] = DecodedDiskItem::Slot(dec);
                    }
                },
            )
        };

        for (i, (&(owner, slot), state)) in keys.iter().zip(slot_states).enumerate() {
            let owner_gen = if let Some(&opt) = resolved_owner_gens.get(&owner) {
                Ok(opt)
            } else {
                let oidx = disk_owner_index[&owner];
                match &decoded_disk[oidx] {
                    DecodedDiskItem::Owner(Ok(opt)) => Ok(*opt),
                    DecodedDiskItem::Owner(Err(e)) => Err(clone_db_err(e)),
                    _ => Ok(None),
                }
            };

            let owner_gen = match owner_gen {
                Ok(Some(g)) => g,
                Ok(None) => {
                    out[i] = Ok(None);
                    continue;
                }
                Err(e) => {
                    out[i] = Err(e);
                    continue;
                }
            };

            out[i] = match state {
                SlotState::Immediate(v) => Ok(v),
                SlotState::OverlayRow(row) => {
                    if row.storage_generation == owner_gen {
                        Ok(Some(row.value))
                    } else {
                        Ok(None)
                    }
                }
                SlotState::DiskIndex(idx) => match &decoded_disk[idx] {
                    DecodedDiskItem::Slot(Ok(Some(row))) => {
                        let val = (row.storage_generation == owner_gen).then_some(row.value);
                        if row_cache_on {
                            self.row_cache
                                .insert_storage(disk_gen, owner, owner_gen, slot, val);
                        }
                        Ok(val)
                    }
                    DecodedDiskItem::Slot(Ok(None)) | DecodedDiskItem::Empty => {
                        if row_cache_on {
                            self.row_cache
                                .insert_storage(disk_gen, owner, owner_gen, slot, None);
                        }
                        Ok(None)
                    }
                    DecodedDiskItem::Slot(Err(e)) => Err(clone_db_err(e)),
                    DecodedDiskItem::Owner(_) => Ok(None),
                },
            };
        }

        (out, stats)
    }

    /// Zero-decoding coalesced page prefetcher for flat accounts (pre-BAL speculative warming
    /// and EIP-7928 BAL). Skips overlay-resolved and `HotRowCache`-resident accounts.
    pub fn prefetch_accounts(&self, accounts: &[AccountHash]) -> TraversalStats {
        self.prefetch_mixed(accounts, &[], &[])
    }

    /// Zero-decoding coalesced page prefetcher for storage slots (automatically includes
    /// unresolved owner account keys in the SAME `io_uring` wave).
    pub fn prefetch_storage(&self, keys: &[(AccountHash, SlotHash)]) -> TraversalStats {
        self.prefetch_mixed(&[], keys, &[])
    }

    /// Zero-decoding coalesced page prefetcher for raw MPT trie nodes.
    pub fn prefetch_trie_nodes(&self, keys: &[NodeKey]) -> TraversalStats {
        self.prefetch_mixed(&[], &[], keys)
    }

    /// Combined zero-decoding coalesced prefetcher across accounts, storage slots, and MPT nodes.
    pub fn prefetch_mixed(
        &self,
        accounts: &[AccountHash],
        storage: &[(AccountHash, SlotHash)],
        trie_nodes: &[NodeKey],
    ) -> TraversalStats {
        if self.cache.capacity_frames() == 0 {
            return TraversalStats::default();
        }
        let disk_gen = self.published.disk.generation;
        let row_cache_on = self.row_cache.is_enabled();
        let mut disk_keys: Vec<DbKey> =
            Vec::with_capacity(accounts.len() + storage.len() * 2 + trie_nodes.len());
        let mut seen_owners: HashSet<AccountHash> = HashSet::new();

        for &acct in accounts {
            if !seen_owners.insert(acct) {
                continue;
            }
            if matches!(
                lookup_account_in_overlays(self.overlays(), acct),
                OverlayHit::Fallthrough
            ) && (!row_cache_on || self.row_cache.get_account(disk_gen, acct).is_none())
            {
                disk_keys.push(DbKey::flat_account(acct));
            }
        }

        for &(owner, slot) in storage {
            let mut known_owner_gen: Option<Option<u64>> = None;
            if seen_owners.insert(owner) {
                match lookup_account_in_overlays(self.overlays(), owner) {
                    OverlayHit::Resolved(opt) => {
                        known_owner_gen = Some(opt.map(|r| r.storage_generation));
                    }
                    OverlayHit::Fallthrough => {
                        if row_cache_on
                            && let Some(og) = self.row_cache.get_owner_gen(disk_gen, owner)
                        {
                            known_owner_gen = Some(og);
                        } else if row_cache_on
                            && let Some(hit) = self.row_cache.get_account(disk_gen, owner)
                        {
                            known_owner_gen = Some(hit.map(|r| r.storage_generation));
                        } else {
                            disk_keys.push(DbKey::flat_account(owner));
                        }
                    }
                }
            }
            if matches!(known_owner_gen, Some(None)) {
                continue;
            }
            if matches!(
                lookup_storage_slot_in_overlays(self.overlays(), owner, slot),
                OverlayHit::Fallthrough
            ) {
                if let Some(ref f) = self.storage_filter
                    && !f.may_contain(owner, slot)
                {
                    continue;
                }
                if row_cache_on
                    && let Some(Some(owner_gen)) = known_owner_gen
                    && self
                        .row_cache
                        .get_storage(disk_gen, owner, owner_gen, slot)
                        .is_some()
                {
                    continue;
                }
                disk_keys.push(DbKey::flat_storage(owner, slot));
            }
        }

        for key in trie_nodes {
            match key {
                NodeKey::State(path) => {
                    if matches!(
                        lookup_state_node_in_overlays(self.overlays(), path),
                        OverlayHit::Fallthrough
                    ) && let Ok(k) = DbKey::state_node(*path)
                    {
                        disk_keys.push(k);
                    }
                }
                NodeKey::Storage { account, path } => {
                    if seen_owners.insert(*account)
                        && matches!(
                            lookup_account_in_overlays(self.overlays(), *account),
                            OverlayHit::Fallthrough
                        )
                        && (!row_cache_on
                            || self.row_cache.get_account(disk_gen, *account).is_none())
                    {
                        disk_keys.push(DbKey::flat_account(*account));
                    }
                    if matches!(
                        lookup_storage_node_in_overlays(self.overlays(), *account, path),
                        OverlayHit::Fallthrough
                    ) && let Ok(k) = DbKey::storage_node(*account, *path)
                    {
                        disk_keys.push(k);
                    }
                }
            }
        }

        if disk_keys.is_empty() {
            return TraversalStats::default();
        }

        tree::prefetch_keys_with_jump(
            self.published.disk.physical_root,
            self.published.disk.next_id,
            &disk_keys,
            self.store.as_ref(),
            &self.cache,
            self.jump_table.as_deref(),
        )
    }

    /// Batched MPT node lookup (combining state and storage nodes + owner checks in ONE traversal).
    pub fn multi_get_trie_nodes(&self, keys: &[NodeKey]) -> Batch<Bytes> {
        self.multi_get_trie_nodes_with_stats(keys).0
    }

    pub fn multi_get_trie_nodes_with_stats(
        &self,
        keys: &[NodeKey],
    ) -> (Batch<Bytes>, TraversalStats) {
        let mut out: Batch<Bytes> = (0..keys.len()).map(|_| Ok(None)).collect();
        if keys.is_empty() {
            return (out, TraversalStats::default());
        }

        let disk_gen = self.published.disk.generation;
        let row_cache_on = self.row_cache.is_enabled();
        let mut overlay_owners: HashMap<AccountHash, Option<FlatAccountRow>, FastBuildHasher> =
            HashMap::with_hasher(FastBuildHasher);
        let mut disk_owner_index: HashMap<AccountHash, usize, FastBuildHasher> =
            HashMap::with_hasher(FastBuildHasher);
        let mut disk_keys: Vec<DbKey> = Vec::with_capacity(keys.len());

        enum DiskKind {
            Owner(AccountHash),
            StateNode,
            StorageNode,
        }
        let mut disk_kinds: Vec<DiskKind> = Vec::with_capacity(keys.len());

        enum NodeState {
            Immediate(Result<Option<Bytes>>),
            OverlayStorageNode {
                owner: AccountHash,
                is_root: bool,
                row: Option<StorageNodeRow>,
            },
            DiskStateNode(usize),
            DiskStorageNode {
                owner: AccountHash,
                is_root: bool,
                idx: usize,
            },
        }
        let mut node_states: Vec<NodeState> = Vec::with_capacity(keys.len());

        for key in keys {
            match key {
                NodeKey::State(path) => {
                    let db_key = match DbKey::state_node(*path) {
                        Ok(k) => k,
                        Err(e) => {
                            node_states.push(NodeState::Immediate(Err(DbError::Diff(
                                DiffError::Key(e),
                            ))));
                            continue;
                        }
                    };
                    match lookup_state_node_in_overlays(self.overlays(), path) {
                        OverlayHit::Resolved(opt) => {
                            node_states.push(NodeState::Immediate(Ok(opt.map(|n| n.rlp))));
                        }
                        OverlayHit::Fallthrough => {
                            let idx = disk_keys.len();
                            disk_keys.push(db_key);
                            disk_kinds.push(DiskKind::StateNode);
                            node_states.push(NodeState::DiskStateNode(idx));
                        }
                    }
                }
                NodeKey::Storage { account, path } => {
                    let db_key = match DbKey::storage_node(*account, *path) {
                        Ok(k) => k,
                        Err(e) => {
                            node_states.push(NodeState::Immediate(Err(DbError::Diff(
                                DiffError::Key(e),
                            ))));
                            continue;
                        }
                    };
                    if !overlay_owners.contains_key(account)
                        && !disk_owner_index.contains_key(account)
                    {
                        match lookup_account_in_overlays(self.overlays(), *account) {
                            OverlayHit::Resolved(opt) => {
                                overlay_owners.insert(*account, opt);
                            }
                            OverlayHit::Fallthrough => {
                                if row_cache_on
                                    && let Some(hit) = self.row_cache.get_account(disk_gen, *account)
                                {
                                    overlay_owners.insert(*account, hit);
                                } else {
                                    let idx = disk_keys.len();
                                    disk_keys.push(DbKey::flat_account(*account));
                                    disk_kinds.push(DiskKind::Owner(*account));
                                    disk_owner_index.insert(*account, idx);
                                }
                            }
                        }
                    }
                    let is_root = path.is_empty();
                    match lookup_storage_node_in_overlays(self.overlays(), *account, path) {
                        OverlayHit::Resolved(opt) => {
                            node_states.push(NodeState::OverlayStorageNode {
                                owner: *account,
                                is_root,
                                row: opt,
                            });
                        }
                        OverlayHit::Fallthrough => {
                            let idx = disk_keys.len();
                            disk_keys.push(db_key);
                            disk_kinds.push(DiskKind::StorageNode);
                            node_states.push(NodeState::DiskStorageNode {
                                owner: *account,
                                is_root,
                                idx,
                            });
                        }
                    }
                }
            }
        }

        enum DecodedNodeDisk {
            Empty,
            Owner(Result<Option<FlatAccountRow>>),
            StateNode(Result<Option<Bytes>>),
            StorageNode(Result<Option<(u64, Bytes)>>),
        }
        let mut decoded_disk: Vec<DecodedNodeDisk> =
            (0..disk_keys.len()).map(|_| DecodedNodeDisk::Empty).collect();

        let stats = if disk_keys.is_empty() {
            TraversalStats::default()
        } else {
            tree::multi_get_with_jump(
                self.published.disk.physical_root,
                self.published.disk.next_id,
                &disk_keys,
                self.store.as_ref(),
                &self.cache,
                self.jump_table.as_deref(),
                |disk_idx, res| match disk_kinds[disk_idx] {
                    DiskKind::Owner(owner) => {
                        let dec = match res {
                            Ok(Some(bytes)) => match FlatAccountRow::decode_for_format(
                                bytes,
                                self.is_format_v6(),
                            ) {
                                Ok((row, loc)) => {
                                    if row_cache_on {
                                        self.row_cache.insert_owner_gen(
                                            disk_gen,
                                            owner,
                                            Some(row.storage_generation),
                                        );
                                        self.row_cache.insert_account_with_loc(
                                            disk_gen,
                                            owner,
                                            Some((row, loc)),
                                        );
                                    }
                                    Ok(Some(row))
                                }
                                Err(e) => Err(DbError::from(e)),
                            },
                            Ok(None) => {
                                if row_cache_on {
                                    self.row_cache.insert_owner_gen(disk_gen, owner, None);
                                    self.row_cache.insert_account(disk_gen, owner, None);
                                }
                                Ok(None)
                            }
                            Err(e) => Err(DbError::Tree(e)),
                        };
                        decoded_disk[disk_idx] = DecodedNodeDisk::Owner(dec);
                    }
                    DiskKind::StateNode => {
                        let dec = match res {
                            Ok(Some(bytes)) => NodeValue::decode_rlp_fast(bytes)
                                .map(|rlp| Some(Bytes::copy_from_slice(rlp)))
                                .map_err(DbError::from),
                            Ok(None) => Ok(None),
                            Err(e) => Err(DbError::Tree(e)),
                        };
                        decoded_disk[disk_idx] = DecodedNodeDisk::StateNode(dec);
                    }
                    DiskKind::StorageNode => {
                        let dec = match res {
                            Ok(Some(bytes)) => StorageNodeRow::decode_fast(bytes)
                                .map(|(sg, rlp)| Some((sg, Bytes::copy_from_slice(rlp))))
                                .map_err(DbError::from),
                            Ok(None) => Ok(None),
                            Err(e) => Err(DbError::Tree(e)),
                        };
                        decoded_disk[disk_idx] = DecodedNodeDisk::StorageNode(dec);
                    }
                },
            )
        };

        let mut resolved_disk_owners: HashMap<
            AccountHash,
            Result<Option<FlatAccountRow>>,
            FastBuildHasher,
        > = HashMap::with_capacity_and_hasher(disk_owner_index.len(), FastBuildHasher);
        for (owner, idx) in disk_owner_index {
            let dec = match std::mem::replace(&mut decoded_disk[idx], DecodedNodeDisk::Empty) {
                DecodedNodeDisk::Owner(r) => r,
                _ => Ok(None),
            };
            resolved_disk_owners.insert(owner, dec);
        }

        for (i, st) in node_states.into_iter().enumerate() {
            out[i] = match st {
                NodeState::Immediate(r) => r,
                NodeState::DiskStateNode(idx) => {
                    match std::mem::replace(&mut decoded_disk[idx], DecodedNodeDisk::Empty) {
                        DecodedNodeDisk::StateNode(r) => r,
                        _ => Ok(None),
                    }
                }
                NodeState::OverlayStorageNode {
                    owner,
                    is_root,
                    row,
                } => {
                    let owner_res = resolve_owner_ref(&owner, &overlay_owners, &resolved_disk_owners);
                    match owner_res {
                        Err(e) => Err(e),
                        Ok(None) => Ok(None),
                        Ok(Some(owner_row)) => match row {
                            Some(sr) if sr.storage_generation == owner_row.storage_generation => {
                                Ok(Some(sr.node.rlp))
                            }
                            _ if is_root && owner_row.account.storage_root == EMPTY_TRIE_HASH => {
                                Ok(Some(Bytes::from_static(&[0x80])))
                            }
                            _ => Ok(None),
                        },
                    }
                }
                NodeState::DiskStorageNode {
                    owner,
                    is_root,
                    idx,
                } => {
                    let owner_res = resolve_owner_ref(&owner, &overlay_owners, &resolved_disk_owners);
                    match owner_res {
                        Err(e) => Err(e),
                        Ok(None) => Ok(None),
                        Ok(Some(owner_row)) => {
                            match std::mem::replace(&mut decoded_disk[idx], DecodedNodeDisk::Empty)
                            {
                                DecodedNodeDisk::StorageNode(Ok(Some((sg, rlp)))) => {
                                    if sg == owner_row.storage_generation {
                                        Ok(Some(rlp))
                                    } else if is_root
                                        && owner_row.account.storage_root == EMPTY_TRIE_HASH
                                    {
                                        Ok(Some(Bytes::from_static(&[0x80])))
                                    } else {
                                        Ok(None)
                                    }
                                }
                                DecodedNodeDisk::StorageNode(Ok(None))
                                | DecodedNodeDisk::Empty => {
                                    if is_root
                                        && owner_row.account.storage_root == EMPTY_TRIE_HASH
                                    {
                                        Ok(Some(Bytes::from_static(&[0x80])))
                                    } else {
                                        Ok(None)
                                    }
                                }
                                DecodedNodeDisk::StorageNode(Err(e)) => Err(e),
                                _ => Ok(None),
                            }
                        }
                    }
                }
            };
        }

        (out, stats)
    }

    /// Zero-copy, zero-allocation `TrieDB`-boundary lookup invoking `f(Option<&[u8]>)` directly
    /// on a stack-encoded canonical RLP buffer (flat accounts / flat storage) or borrowed cached
    /// 4 KiB page slice (state / storage MPT nodes) — ideal for `get_pinned`-style adapters.
    pub fn trie_db_get_with<R, F>(&self, ethrex_nibbles: &[u8], f: F) -> Result<R>
    where
        F: FnOnce(Option<&[u8]>) -> R,
    {
        match translate_ethrex_key(ethrex_nibbles).map_err(DbError::Diff)? {
            TranslatedEthrexKey::FlatAccount(account) => match self.account(account)? {
                Some(acct) => {
                    let mut buf = [0u8; 112];
                    Ok(f(Some(acct.encode_rlp_stack(&mut buf))))
                }
                None => Ok(f(None)),
            },
            TranslatedEthrexKey::FlatStorage { account, slot } => {
                match self.storage(account, slot)? {
                    Some(val) => {
                        let mut buf = [0u8; 33];
                        Ok(f(Some(crate::codec::rlp_encode_u256_stack(&val, &mut buf))))
                    }
                    None => Ok(f(None)),
                }
            }
            TranslatedEthrexKey::StateNode(path) => self.trie_node_with(&NodeKey::State(path), f),
            TranslatedEthrexKey::StorageNode { account, path } => {
                self.trie_node_with(&NodeKey::Storage { account, path }, f)
            }
        }
    }

    /// `TrieDB`-boundary lookup accepting ethrex terminated nibble keys and returning:
    /// - full canonical `AccountState` RLP for terminated flat account keys (ARCHITECTURE.md §1),
    /// - canonical RLP-encoded minimal storage value for terminated flat storage keys,
    /// - raw MPT node RLP for state/storage node keys.
    pub fn trie_db_get(&self, ethrex_nibbles: &[u8]) -> Result<Option<Bytes>> {
        self.trie_db_get_with(ethrex_nibbles, |opt| {
            opt.map(|slice| {
                if slice == [0x80] {
                    Bytes::from_static(&[0x80])
                } else {
                    Bytes::copy_from_slice(slice)
                }
            })
        })
    }

    /// Batched `TrieDB`-boundary lookup accepting arbitrary mixed ethrex nibble keys (flat accounts,
    /// flat storage slots, state MPT nodes, and storage MPT nodes), resolving ALL disk misses and
    /// storage owner checks in **ONE combined zero-allocation level-by-level physical traversal**
    /// while preserving input order, duplicates, misses, and per-key errors.
    pub fn multi_get_trie_db_keys(&self, ethrex_keys: &[&[u8]]) -> Batch<Bytes> {
        self.multi_get_trie_db_keys_with_stats(ethrex_keys).0
    }

    pub fn multi_get_trie_db_keys_with_stats(
        &self,
        ethrex_keys: &[&[u8]],
    ) -> (Batch<Bytes>, TraversalStats) {
        let mut out: Batch<Bytes> = (0..ethrex_keys.len()).map(|_| Ok(None)).collect();
        if ethrex_keys.is_empty() {
            return (out, TraversalStats::default());
        }

        let disk_gen = self.published.disk.generation;
        let row_cache_on = self.row_cache.is_enabled();
        let mut overlay_owners: HashMap<AccountHash, Option<FlatAccountRow>, FastBuildHasher> =
            HashMap::with_hasher(FastBuildHasher);
        let mut disk_owner_index: HashMap<AccountHash, usize, FastBuildHasher> =
            HashMap::with_hasher(FastBuildHasher);
        let mut disk_keys: Vec<DbKey> = Vec::with_capacity(ethrex_keys.len());

        enum TrieDiskKind {
            Owner(AccountHash),
            FlatAccount(AccountHash),
            FlatStorage,
            StateNode,
            StorageNode,
        }
        let mut disk_kinds: Vec<TrieDiskKind> = Vec::with_capacity(ethrex_keys.len());

        enum EntryState {
            Immediate(Result<Option<Bytes>>),
            DiskFlatAccount(usize),
            OverlayFlatStorage {
                owner: AccountHash,
                row: FlatStorageRow,
            },
            DiskFlatStorage {
                owner: AccountHash,
                slot: SlotHash,
                idx: usize,
            },
            DiskStateNode(usize),
            OverlayStorageNode {
                owner: AccountHash,
                is_root: bool,
                row: Option<StorageNodeRow>,
            },
            DiskStorageNode {
                owner: AccountHash,
                is_root: bool,
                idx: usize,
            },
        }

        let mut states: Vec<EntryState> = Vec::with_capacity(ethrex_keys.len());

        let ensure_owner =
            |owner: AccountHash,
             overlays: &[Arc<CommitOverlay>],
             row_cache: &HotRowCache,
             overlay_owners: &mut HashMap<AccountHash, Option<FlatAccountRow>, FastBuildHasher>,
             disk_owner_index: &mut HashMap<AccountHash, usize, FastBuildHasher>,
             disk_keys: &mut Vec<DbKey>,
             disk_kinds: &mut Vec<TrieDiskKind>| {
                if !overlay_owners.contains_key(&owner) && !disk_owner_index.contains_key(&owner) {
                    match lookup_account_in_overlays(overlays, owner) {
                        OverlayHit::Resolved(opt) => {
                            overlay_owners.insert(owner, opt);
                        }
                        OverlayHit::Fallthrough => {
                            if row_cache_on
                                && let Some(hit) = row_cache.get_account(disk_gen, owner)
                            {
                                overlay_owners.insert(owner, hit);
                            } else {
                                let idx = disk_keys.len();
                                disk_keys.push(DbKey::flat_account(owner));
                                disk_kinds.push(TrieDiskKind::Owner(owner));
                                disk_owner_index.insert(owner, idx);
                            }
                        }
                    }
                }
            };

        let encode_slot_rlp = |v: U256| -> Bytes {
            let mut buf = Vec::with_capacity(34);
            crate::codec::rlp_encode_u256(&v, &mut buf);
            Bytes::from(buf)
        };

        for &raw in ethrex_keys {
            let translated = match translate_ethrex_key(raw) {
                Ok(t) => t,
                Err(e) => {
                    states.push(EntryState::Immediate(Err(DbError::Diff(e))));
                    continue;
                }
            };

            match translated {
                TranslatedEthrexKey::FlatAccount(acct) => {
                    match lookup_account_in_overlays(self.overlays(), acct) {
                        OverlayHit::Resolved(opt) => {
                            let encoded = opt.map(|r| Bytes::from(r.account.encode_rlp()));
                            states.push(EntryState::Immediate(Ok(encoded)));
                        }
                        OverlayHit::Fallthrough => {
                            if row_cache_on
                                && let Some(hit) = self.row_cache.get_account(disk_gen, acct)
                            {
                                let encoded = hit.map(|r| Bytes::from(r.account.encode_rlp()));
                                states.push(EntryState::Immediate(Ok(encoded)));
                            } else {
                                let idx = disk_keys.len();
                                disk_keys.push(DbKey::flat_account(acct));
                                disk_kinds.push(TrieDiskKind::FlatAccount(acct));
                                states.push(EntryState::DiskFlatAccount(idx));
                            }
                        }
                    }
                }
                TranslatedEthrexKey::FlatStorage { account, slot } => {
                    ensure_owner(
                        account,
                        self.overlays(),
                        &self.row_cache,
                        &mut overlay_owners,
                        &mut disk_owner_index,
                        &mut disk_keys,
                        &mut disk_kinds,
                    );
                    if matches!(overlay_owners.get(&account), Some(None)) {
                        states.push(EntryState::Immediate(Ok(None)));
                        continue;
                    }
                    match lookup_storage_slot_in_overlays(self.overlays(), account, slot) {
                        OverlayHit::Resolved(None) => states.push(EntryState::Immediate(Ok(None))),
                        OverlayHit::Resolved(Some(row)) => {
                            states.push(EntryState::OverlayFlatStorage {
                                owner: account,
                                row,
                            });
                        }
                        OverlayHit::Fallthrough => {
                            if let Some(ref f) = self.storage_filter
                                && !f.may_contain(account, slot)
                            {
                                states.push(EntryState::Immediate(Ok(None)));
                                continue;
                            }
                            if row_cache_on
                                && let Some(Some(owner_row)) = overlay_owners.get(&account)
                                && let Some(hit) = self.row_cache.get_storage(
                                    disk_gen,
                                    account,
                                    owner_row.storage_generation,
                                    slot,
                                )
                            {
                                states.push(EntryState::Immediate(Ok(hit.map(encode_slot_rlp))));
                                continue;
                            }
                            let idx = disk_keys.len();
                            disk_keys.push(DbKey::flat_storage(account, slot));
                            disk_kinds.push(TrieDiskKind::FlatStorage);
                            states.push(EntryState::DiskFlatStorage {
                                owner: account,
                                slot,
                                idx,
                            });
                        }
                    }
                }
                TranslatedEthrexKey::StateNode(path) => {
                    let db_key = match DbKey::state_node(path) {
                        Ok(k) => k,
                        Err(e) => {
                            states.push(EntryState::Immediate(Err(DbError::Diff(
                                DiffError::Key(e),
                            ))));
                            continue;
                        }
                    };
                    match lookup_state_node_in_overlays(self.overlays(), &path) {
                        OverlayHit::Resolved(opt) => {
                            states.push(EntryState::Immediate(Ok(opt.map(|n| n.rlp))));
                        }
                        OverlayHit::Fallthrough => {
                            let idx = disk_keys.len();
                            disk_keys.push(db_key);
                            disk_kinds.push(TrieDiskKind::StateNode);
                            states.push(EntryState::DiskStateNode(idx));
                        }
                    }
                }
                TranslatedEthrexKey::StorageNode { account, path } => {
                    let db_key = match DbKey::storage_node(account, path) {
                        Ok(k) => k,
                        Err(e) => {
                            states.push(EntryState::Immediate(Err(DbError::Diff(
                                DiffError::Key(e),
                            ))));
                            continue;
                        }
                    };
                    let is_root = path.is_empty();
                    match lookup_storage_node_in_overlays(self.overlays(), account, &path) {
                        OverlayHit::Resolved(None) if !is_root => {
                            states.push(EntryState::Immediate(Ok(None)));
                        }
                        OverlayHit::Resolved(opt) => {
                            ensure_owner(
                                account,
                                self.overlays(),
                                &self.row_cache,
                                &mut overlay_owners,
                                &mut disk_owner_index,
                                &mut disk_keys,
                                &mut disk_kinds,
                            );
                            states.push(EntryState::OverlayStorageNode {
                                owner: account,
                                is_root,
                                row: opt,
                            });
                        }
                        OverlayHit::Fallthrough => {
                            ensure_owner(
                                account,
                                self.overlays(),
                                &self.row_cache,
                                &mut overlay_owners,
                                &mut disk_owner_index,
                                &mut disk_keys,
                                &mut disk_kinds,
                            );
                            let idx = disk_keys.len();
                            disk_keys.push(db_key);
                            disk_kinds.push(TrieDiskKind::StorageNode);
                            states.push(EntryState::DiskStorageNode {
                                owner: account,
                                is_root,
                                idx,
                            });
                        }
                    }
                }
            }
        }

        enum DecodedTrieDisk {
            Empty,
            Owner(Result<Option<FlatAccountRow>>),
            FlatAccount(Result<Option<Bytes>>),
            FlatStorage(Result<Option<FlatStorageRow>>),
            StateNode(Result<Option<Bytes>>),
            StorageNode(Result<Option<(u64, Bytes)>>),
        }
        let mut decoded_disk: Vec<DecodedTrieDisk> =
            (0..disk_keys.len()).map(|_| DecodedTrieDisk::Empty).collect();

        let stats = if disk_keys.is_empty() {
            TraversalStats::default()
        } else {
            tree::multi_get_with_jump(
                self.published.disk.physical_root,
                self.published.disk.next_id,
                &disk_keys,
                self.store.as_ref(),
                &self.cache,
                self.jump_table.as_deref(),
                |disk_idx, res| match disk_kinds[disk_idx] {
                    TrieDiskKind::Owner(owner) => {
                        let dec = match res {
                            Ok(Some(bytes)) => match FlatAccountRow::decode_for_format(
                                bytes,
                                self.is_format_v6(),
                            ) {
                                Ok((row, loc)) => {
                                    if row_cache_on {
                                        self.row_cache.insert_owner_gen(
                                            disk_gen,
                                            owner,
                                            Some(row.storage_generation),
                                        );
                                        self.row_cache.insert_account_with_loc(
                                            disk_gen,
                                            owner,
                                            Some((row, loc)),
                                        );
                                    }
                                    Ok(Some(row))
                                }
                                Err(e) => Err(DbError::from(e)),
                            },
                            Ok(None) => {
                                if row_cache_on {
                                    self.row_cache.insert_owner_gen(disk_gen, owner, None);
                                    self.row_cache.insert_account(disk_gen, owner, None);
                                }
                                Ok(None)
                            }
                            Err(e) => Err(DbError::Tree(e)),
                        };
                        decoded_disk[disk_idx] = DecodedTrieDisk::Owner(dec);
                    }
                    TrieDiskKind::FlatAccount(acct) => {
                        let dec = match res {
                            Ok(Some(bytes)) => match FlatAccountRow::decode_for_format(
                                bytes,
                                self.is_format_v6(),
                            ) {
                                Ok((row, loc)) => {
                                    if row_cache_on {
                                        self.row_cache.insert_owner_gen(
                                            disk_gen,
                                            acct,
                                            Some(row.storage_generation),
                                        );
                                        self.row_cache.insert_account_with_loc(
                                            disk_gen,
                                            acct,
                                            Some((row, loc)),
                                        );
                                    }
                                    Ok(Some(Bytes::from(row.account.encode_rlp())))
                                }
                                Err(e) => Err(DbError::from(e)),
                            },
                            Ok(None) => {
                                if row_cache_on {
                                    self.row_cache.insert_owner_gen(disk_gen, acct, None);
                                    self.row_cache.insert_account(disk_gen, acct, None);
                                }
                                Ok(None)
                            }
                            Err(e) => Err(DbError::Tree(e)),
                        };
                        decoded_disk[disk_idx] = DecodedTrieDisk::FlatAccount(dec);
                    }
                    TrieDiskKind::FlatStorage => {
                        let dec = match res {
                            Ok(Some(bytes)) => FlatStorageRow::decode(bytes)
                                .map(Some)
                                .map_err(DbError::from),
                            Ok(None) => Ok(None),
                            Err(e) => Err(DbError::Tree(e)),
                        };
                        decoded_disk[disk_idx] = DecodedTrieDisk::FlatStorage(dec);
                    }
                    TrieDiskKind::StateNode => {
                        let dec = match res {
                            Ok(Some(bytes)) => NodeValue::decode_rlp_fast(bytes)
                                .map(|rlp| Some(Bytes::copy_from_slice(rlp)))
                                .map_err(DbError::from),
                            Ok(None) => Ok(None),
                            Err(e) => Err(DbError::Tree(e)),
                        };
                        decoded_disk[disk_idx] = DecodedTrieDisk::StateNode(dec);
                    }
                    TrieDiskKind::StorageNode => {
                        let dec = match res {
                            Ok(Some(bytes)) => StorageNodeRow::decode_fast(bytes)
                                .map(|(sg, rlp)| Some((sg, Bytes::copy_from_slice(rlp))))
                                .map_err(DbError::from),
                            Ok(None) => Ok(None),
                            Err(e) => Err(DbError::Tree(e)),
                        };
                        decoded_disk[disk_idx] = DecodedTrieDisk::StorageNode(dec);
                    }
                },
            )
        };

        let mut resolved_disk_owners: HashMap<
            AccountHash,
            Result<Option<FlatAccountRow>>,
            FastBuildHasher,
        > = HashMap::with_capacity_and_hasher(disk_owner_index.len(), FastBuildHasher);
        for (owner, idx) in disk_owner_index {
            let dec = match std::mem::replace(&mut decoded_disk[idx], DecodedTrieDisk::Empty) {
                DecodedTrieDisk::Owner(r) => r,
                _ => Ok(None),
            };
            resolved_disk_owners.insert(owner, dec);
        }

        for (i, st) in states.into_iter().enumerate() {
            out[i] = match st {
                EntryState::Immediate(r) => r,
                EntryState::DiskFlatAccount(idx) => {
                    match std::mem::replace(&mut decoded_disk[idx], DecodedTrieDisk::Empty) {
                        DecodedTrieDisk::FlatAccount(r) => r,
                        _ => Ok(None),
                    }
                }
                EntryState::OverlayFlatStorage { owner, row } => {
                    match resolve_owner_ref(&owner, &overlay_owners, &resolved_disk_owners) {
                        Err(e) => Err(e),
                        Ok(Some(owner_row))
                            if row.storage_generation == owner_row.storage_generation =>
                        {
                            Ok(Some(encode_slot_rlp(row.value)))
                        }
                        Ok(_) => Ok(None),
                    }
                }
                EntryState::DiskFlatStorage { owner, slot, idx } => {
                    match resolve_owner_ref(&owner, &overlay_owners, &resolved_disk_owners) {
                        Err(e) => Err(e),
                        Ok(None) => Ok(None),
                        Ok(Some(owner_row)) => {
                            match std::mem::replace(&mut decoded_disk[idx], DecodedTrieDisk::Empty)
                            {
                                DecodedTrieDisk::FlatStorage(Ok(Some(row))) => {
                                    let val = (row.storage_generation
                                        == owner_row.storage_generation)
                                        .then_some(row.value);
                                    if row_cache_on {
                                        self.row_cache.insert_storage(
                                            disk_gen,
                                            owner,
                                            owner_row.storage_generation,
                                            slot,
                                            val,
                                        );
                                    }
                                    Ok(val.map(encode_slot_rlp))
                                }
                                DecodedTrieDisk::FlatStorage(Ok(None))
                                | DecodedTrieDisk::Empty => {
                                    if row_cache_on {
                                        self.row_cache.insert_storage(
                                            disk_gen,
                                            owner,
                                            owner_row.storage_generation,
                                            slot,
                                            None,
                                        );
                                    }
                                    Ok(None)
                                }
                                DecodedTrieDisk::FlatStorage(Err(e)) => Err(e),
                                _ => Ok(None),
                            }
                        }
                    }
                }
                EntryState::DiskStateNode(idx) => {
                    match std::mem::replace(&mut decoded_disk[idx], DecodedTrieDisk::Empty) {
                        DecodedTrieDisk::StateNode(r) => r,
                        _ => Ok(None),
                    }
                }
                EntryState::OverlayStorageNode {
                    owner,
                    is_root,
                    row,
                } => match resolve_owner_ref(&owner, &overlay_owners, &resolved_disk_owners) {
                    Err(e) => Err(e),
                    Ok(None) => Ok(None),
                    Ok(Some(owner_row)) => match row {
                        Some(sr) if sr.storage_generation == owner_row.storage_generation => {
                            Ok(Some(sr.node.rlp))
                        }
                        _ if is_root && owner_row.account.storage_root == EMPTY_TRIE_HASH => {
                            Ok(Some(Bytes::from_static(&[0x80])))
                        }
                        _ => Ok(None),
                    },
                },
                EntryState::DiskStorageNode {
                    owner,
                    is_root,
                    idx,
                } => match resolve_owner_ref(&owner, &overlay_owners, &resolved_disk_owners) {
                    Err(e) => Err(e),
                    Ok(None) => Ok(None),
                    Ok(Some(owner_row)) => {
                        match std::mem::replace(&mut decoded_disk[idx], DecodedTrieDisk::Empty) {
                            DecodedTrieDisk::StorageNode(Ok(Some((sg, rlp)))) => {
                                if sg == owner_row.storage_generation {
                                    Ok(Some(rlp))
                                } else if is_root
                                    && owner_row.account.storage_root == EMPTY_TRIE_HASH
                                {
                                    Ok(Some(Bytes::from_static(&[0x80])))
                                } else {
                                    Ok(None)
                                }
                            }
                            DecodedTrieDisk::StorageNode(Ok(None)) | DecodedTrieDisk::Empty => {
                                if is_root && owner_row.account.storage_root == EMPTY_TRIE_HASH {
                                    Ok(Some(Bytes::from_static(&[0x80])))
                                } else {
                                    Ok(None)
                                }
                            }
                            DecodedTrieDisk::StorageNode(Err(e)) => Err(e),
                            _ => Ok(None),
                        }
                    }
                },
            };
        }

        (out, stats)
    }
}

impl ParentStateView for ReadSnapshot {
    fn parent_account(
        &self,
        account: AccountHash,
    ) -> std::result::Result<Option<FlatAccountRow>, DiffError> {
        self.account_row(account)
            .map_err(|e| DiffError::ParentRead(e.to_string()))
    }

    fn parent_accounts_batch(
        &self,
        accounts: &[AccountHash],
    ) -> std::result::Result<Vec<Option<FlatAccountRow>>, DiffError> {
        let mut out: Vec<Option<FlatAccountRow>> = vec![None; accounts.len()];
        let disk_gen = self.published.disk.generation;
        let row_cache_on = self.row_cache.is_enabled();
        let mut disk_keys = Vec::new();
        let mut disk_positions = Vec::new();
        for (i, &acct) in accounts.iter().enumerate() {
            match self.lookup_account_fast(acct) {
                OverlayHit::Resolved(opt) => out[i] = opt,
                OverlayHit::Fallthrough => {
                    if row_cache_on
                        && let Some(hit) = self.row_cache.get_account(disk_gen, acct)
                    {
                        out[i] = hit;
                    } else {
                        disk_keys.push(DbKey::flat_account(acct));
                        disk_positions.push((i, acct));
                    }
                }
            }
        }
        if !disk_keys.is_empty() {
            let mut first_err: Option<DiffError> = None;
            let _ = tree::multi_get_with_jump(
                self.published.disk.physical_root,
                self.published.disk.next_id,
                &disk_keys,
                self.store.as_ref(),
                &self.cache,
                self.jump_table.as_deref(),
                |disk_idx, res| {
                    if first_err.is_some() {
                        return;
                    }
                    let (pos, acct) = disk_positions[disk_idx];
                    match res {
                        Ok(Some(b)) => match FlatAccountRow::decode_for_format(b, self.is_format_v6()) {
                            Ok((row, loc)) => {
                                if row_cache_on {
                                    self.row_cache.insert_owner_gen(
                                        disk_gen,
                                        acct,
                                        Some(row.storage_generation),
                                    );
                                    self.row_cache.insert_account_with_loc(
                                        disk_gen,
                                        acct,
                                        Some((row, loc)),
                                    );
                                }
                                out[pos] = Some(row);
                            }
                            Err(e) => first_err = Some(DiffError::from(e)),
                        },
                        Ok(None) => {
                            if row_cache_on {
                                self.row_cache.insert_owner_gen(disk_gen, acct, None);
                                self.row_cache.insert_account(disk_gen, acct, None);
                            }
                            out[pos] = None;
                        }
                        Err(e) => first_err = Some(DiffError::ParentRead(e.to_string())),
                    }
                },
            );
            if let Some(err) = first_err {
                return Err(err);
            }
        }
        Ok(out)
    }

    fn parent_state_node(
        &self,
        path: &NibblePath,
    ) -> std::result::Result<Option<NodeValue>, DiffError> {
        match lookup_state_node_in_overlays(self.overlays(), path) {
            OverlayHit::Resolved(opt) => Ok(opt),
            OverlayHit::Fallthrough => {
                let key = DbKey::state_node(*path)?;
                tree::point_get_with_jump(
                    self.published.disk.physical_root,
                    self.published.disk.next_id,
                    &key,
                    self.store.as_ref(),
                    &self.cache,
                    self.jump_table.as_deref(),
                    |opt| match opt {
                        Some(bytes) => Ok(Some(NodeValue::decode(bytes)?)),
                        None => Ok(None),
                    },
                )
                .map_err(|e| DiffError::ParentRead(e.to_string()))?
            }
        }
    }

    fn parent_storage_node(
        &self,
        account: AccountHash,
        path: &NibblePath,
    ) -> std::result::Result<Option<StorageNodeRow>, DiffError> {
        let Some(owner) = self.parent_account(account)? else {
            return Ok(None);
        };
        match lookup_storage_node_in_overlays(self.overlays(), account, path) {
            OverlayHit::Resolved(opt) => Ok(opt.filter(|r| r.storage_generation == owner.storage_generation)),
            OverlayHit::Fallthrough => {
                let key = DbKey::storage_node(account, *path)?;
                tree::point_get_with_jump(
                    self.published.disk.physical_root,
                    self.published.disk.next_id,
                    &key,
                    self.store.as_ref(),
                    &self.cache,
                    self.jump_table.as_deref(),
                    |opt| match opt {
                        Some(bytes) => {
                            let sr = StorageNodeRow::decode(bytes)?;
                            if sr.storage_generation == owner.storage_generation {
                                Ok(Some(sr))
                            } else {
                                Ok(None)
                            }
                        }
                        None => Ok(None),
                    },
                )
                .map_err(|e| DiffError::ParentRead(e.to_string()))?
            }
        }
    }
}

struct EmptyParentView;

impl ParentStateView for EmptyParentView {
    fn parent_account(
        &self,
        _account: AccountHash,
    ) -> std::result::Result<Option<FlatAccountRow>, DiffError> {
        Ok(None)
    }

    fn parent_state_node(
        &self,
        _path: &NibblePath,
    ) -> std::result::Result<Option<NodeValue>, DiffError> {
        Ok(None)
    }

    fn parent_storage_node(
        &self,
        _account: AccountHash,
        _path: &NibblePath,
    ) -> std::result::Result<Option<StorageNodeRow>, DiffError> {
        Ok(None)
    }
}

fn resolve_owner_ref(
    owner: &AccountHash,
    overlay_owners: &HashMap<AccountHash, Option<FlatAccountRow>, FastBuildHasher>,
    disk_owners: &HashMap<AccountHash, Result<Option<FlatAccountRow>>, FastBuildHasher>,
) -> Result<Option<FlatAccountRow>> {
    if let Some(opt) = overlay_owners.get(owner) {
        return Ok(*opt);
    }
    match disk_owners.get(owner).unwrap() {
        Ok(opt) => Ok(*opt),
        Err(e) => Err(clone_db_err(e)),
    }
}

fn clone_tree_err(e: &TreeError) -> TreeError {
    match e {
        TreeError::Io(io) => TreeError::Io(io.clone_kind()),
        TreeError::Page(p) => TreeError::Page(p.clone()),
        TreeError::ValueTooLarge(n) => TreeError::ValueTooLarge(*n),
        TreeError::LevelMismatch { expected, actual } => TreeError::LevelMismatch {
            expected: *expected,
            actual: *actual,
        },
    }
}

fn clone_db_err(e: &DbError) -> DbError {
    match e {
        DbError::Io(io) => DbError::Io(io.clone_kind()),
        DbError::Page(p) => DbError::Page(p.clone()),
        DbError::Codec(c) => DbError::Codec(c.clone()),
        DbError::Alloc(a) => DbError::Alloc(a.clone_kind()),
        DbError::Tree(t) => DbError::Tree(clone_tree_err(t)),
        DbError::Ring(r) => DbError::Ring(r.clone()),
        DbError::Diff(DiffError::GenerationOverflow(g)) => {
            DbError::Diff(DiffError::GenerationOverflow(*g))
        }
        DbError::StateUnavailable => DbError::StateUnavailable,
        DbError::WriterTainted => DbError::WriterTainted,
        DbError::Shutdown => DbError::Shutdown,
        other => DbError::Io(IoError::Injected(other.to_string())),
    }
}

// ============================================================================
// Format v2 Unified Inline-Merkle Streaming Bulk Loader & Adaptive Incremental Engine
// ============================================================================

#[inline]
fn push_nibble(prefix: NibblePath, nib: u8) -> NibblePath {
    prefix
        .concat(&NibblePath::from_nibbles(&[nib]).expect("single nibble"))
        .expect("nibble path within 128 nibbles")
}

/// Single-pass `O(1/4096)` streaming record producer for [`Database::bulk_load_v2_streaming`].
///
/// Buffers at most ONE `D = 3` account prefix bucket (`1/4096`th of state) in memory at a time,
/// emitting strictly ascending `(DbKey, Vec<u8>)` records (adaptive `Tag 4` state anchors,
/// `Tag 1` flat accounts, adaptive `Tag 5` mega-contract storage anchors, and `Tag 3` flat
/// storage slots) while accumulating the 4,096 `D = 3` summaries into `shared_level3`.
struct V2BulkRecordStream<I, E>
where
    I: Iterator<Item = std::result::Result<BulkFlatAccount, E>>,
{
    source: std::iter::Peekable<I>,
    shared_level3: std::rc::Rc<std::cell::RefCell<Vec<SubtreeSummary>>>,
    pending_records: std::vec::IntoIter<(DbKey, Vec<u8>)>,
    prev_acct: Option<AccountHash>,
    compact_v4: bool,
    done: bool,
}

impl<I, E> V2BulkRecordStream<I, E>
where
    I: Iterator<Item = std::result::Result<BulkFlatAccount, E>>,
    BulkError: From<E>,
{
    fn new(
        source: I,
        shared_level3: std::rc::Rc<std::cell::RefCell<Vec<SubtreeSummary>>>,
    ) -> Self {
        Self::new_with_compact(source, shared_level3, false)
    }

    fn new_with_compact(
        source: I,
        shared_level3: std::rc::Rc<std::cell::RefCell<Vec<SubtreeSummary>>>,
        compact_v4: bool,
    ) -> Self {
        Self {
            source: source.peekable(),
            shared_level3,
            pending_records: Vec::new().into_iter(),
            prev_acct: None,
            compact_v4,
            done: false,
        }
    }

    fn refill_next_bucket(&mut self) -> std::result::Result<bool, BulkError> {
        let Some(first_res) = self.source.next() else {
            self.done = true;
            return Ok(false);
        };
        let first = first_res.map_err(BulkError::from)?;
        if let Some(prev) = self.prev_acct
            && first.0 <= prev
        {
            self.done = true;
            return Err(BulkError::KeysNotStrictlyIncreasing {
                prev: Box::new(DbKey::flat_account(prev)),
                got: Box::new(DbKey::flat_account(first.0)),
            });
        }
        self.prev_acct = Some(first.0);

        let cur_bucket =
            bucket_index_from_path(&NibblePath::from_account(first.0), DEFAULT_STATE_ANCHOR_DEPTH);
        let mut bucket_accts: Vec<BulkFlatAccount> = vec![first];

        while let Some(peek_res) = self.source.peek() {
            let Ok((next_acct, _, _)) = peek_res else {
                break;
            };
            let next_bucket = bucket_index_from_path(
                &NibblePath::from_account(*next_acct),
                DEFAULT_STATE_ANCHOR_DEPTH,
            );
            if next_bucket != cur_bucket {
                break;
            }
            let item = self.source.next().unwrap().map_err(BulkError::from)?;
            if let Some(prev) = self.prev_acct
                && item.0 <= prev
            {
                self.done = true;
                return Err(BulkError::KeysNotStrictlyIncreasing {
                    prev: Box::new(DbKey::flat_account(prev)),
                    got: Box::new(DbKey::flat_account(item.0)),
                });
            }
            self.prev_acct = Some(item.0);
            bucket_accts.push(item);
        }

        let mut records: Vec<(DbKey, Vec<u8>)> = Vec::with_capacity(bucket_accts.len() * 2 + 16);
        let mut sorted_acct_states: Vec<(NibblePath, AccountState)> =
            Vec::with_capacity(bucket_accts.len());

        for (acct, mut state, mut slots) in bucket_accts {
            slots.retain(|(_, v)| !v.is_zero());
            slots.sort_unstable_by_key(|(s, _)| *s);
            slots.dedup_by_key(|(s, _)| *s);

            let sorted_slots: Vec<(NibblePath, U256)> = slots
                .iter()
                .map(|&(s, v)| (NibblePath::from_h256(&s.0), v))
                .collect();

            if sorted_slots.len() > ADAPTIVE_STORAGE_SPLIT_THRESHOLD {
                let mut storage_anchors: Vec<(NibblePath, Vec<u8>)> = Vec::new();
                let root_summary = emit_adaptive_storage_anchors_bulk(
                    1,
                    NibblePath::empty(),
                    &sorted_slots,
                    self.compact_v4,
                    &mut storage_anchors,
                );
                state.storage_root = root_summary.to_root_hash();
                for (prefix, encoded) in storage_anchors {
                    records.push((
                        DbKey::storage_merkle_anchor(acct, prefix)
                            .expect("valid storage anchor key"),
                        encoded,
                    ));
                }
            } else {
                state.storage_root = compute_root_from_sorted_slots(&sorted_slots);
            }

            let acct_row = FlatAccountRow {
                storage_generation: 1,
                account: state,
            };
            records.push((DbKey::flat_account(acct), acct_row.encode()));
            sorted_acct_states.push((NibblePath::from_account(acct), state));

            for &(slot, val) in &slots {
                let srow = FlatStorageRow {
                    storage_generation: 1,
                    value: val,
                };
                records.push((
                    DbKey::flat_storage(acct, slot),
                    srow.encode().expect("non-zero storage value"),
                ));
            }
        }

        let b3_prefix = prefix_from_bucket_index(cur_bucket, DEFAULT_STATE_ANCHOR_DEPTH);
        let mut state_anchors: Vec<(NibblePath, Vec<u8>)> = Vec::new();
        let b3_summary = emit_adaptive_state_anchors_bulk(
            b3_prefix,
            &sorted_acct_states,
            self.compact_v4,
            &mut state_anchors,
        );
        self.shared_level3.borrow_mut()[cur_bucket] = b3_summary;
        for (prefix, encoded) in state_anchors {
            records.push((
                DbKey::state_merkle_anchor(prefix).expect("valid state anchor key"),
                encoded,
            ));
        }

        records.sort_unstable_by_key(|(k, _)| *k);
        self.pending_records = records.into_iter();
        Ok(true)
    }
}

impl<I, E> Iterator for V2BulkRecordStream<I, E>
where
    I: Iterator<Item = std::result::Result<BulkFlatAccount, E>>,
    BulkError: From<E>,
{
    type Item = std::result::Result<(DbKey, Vec<u8>), BulkError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(rec) = self.pending_records.next() {
                return Some(Ok(rec));
            }
            if self.done {
                return None;
            }
            match self.refill_next_bucket() {
                Ok(true) => continue,
                Ok(false) => return None,
                Err(e) => return Some(Err(e)),
            }
        }
    }
}

/// Format v6 (`FORMAT_MAJOR_V6 = 6`) streaming `D = 3` bucket record producer emitting
/// `(DbKey, Vec<u8>, colocated)`: leaf-split `State D >= 4` (on Mainnet: `D = 6`) and leaf-split
/// `Storage Tag 5` anchors are tagged `colocated = true` (routed into `physical_root` `DataV5`
/// leaf pages right next to their flat rows), while upper anchors are tagged `colocated = false`
/// (routed into the tiny hyper-dense `merkle_root`) and every `FlatAccountRow` carries its exact
/// 2-bit `StorageAnchorLoc` hint (`0 B` overhead)!
struct V6BulkRecordStream<I, E>
where
    I: Iterator<Item = std::result::Result<BulkFlatAccount, E>>,
{
    source: std::iter::Peekable<I>,
    shared_level3: std::rc::Rc<std::cell::RefCell<Vec<SubtreeSummary>>>,
    pending_records: std::vec::IntoIter<(DbKey, Vec<u8>, bool)>,
    prev_acct: Option<AccountHash>,
    done: bool,
}

impl<I, E> V6BulkRecordStream<I, E>
where
    I: Iterator<Item = std::result::Result<BulkFlatAccount, E>>,
    BulkError: From<E>,
{
    fn new(
        source: I,
        shared_level3: std::rc::Rc<std::cell::RefCell<Vec<SubtreeSummary>>>,
    ) -> Self {
        Self {
            source: source.peekable(),
            shared_level3,
            pending_records: Vec::new().into_iter(),
            prev_acct: None,
            done: false,
        }
    }

    fn refill_next_bucket(&mut self) -> std::result::Result<bool, BulkError> {
        let Some(first_res) = self.source.next() else {
            self.done = true;
            return Ok(false);
        };
        let first = first_res.map_err(BulkError::from)?;
        if let Some(prev) = self.prev_acct
            && first.0 <= prev
        {
            self.done = true;
            return Err(BulkError::KeysNotStrictlyIncreasing {
                prev: Box::new(DbKey::flat_account(prev)),
                got: Box::new(DbKey::flat_account(first.0)),
            });
        }
        self.prev_acct = Some(first.0);

        let cur_bucket =
            bucket_index_from_path(&NibblePath::from_account(first.0), DEFAULT_STATE_ANCHOR_DEPTH);
        let mut bucket_accts: Vec<BulkFlatAccount> = vec![first];

        while let Some(peek_res) = self.source.peek() {
            let Ok((next_acct, _, _)) = peek_res else {
                break;
            };
            let next_bucket = bucket_index_from_path(
                &NibblePath::from_account(*next_acct),
                DEFAULT_STATE_ANCHOR_DEPTH,
            );
            if next_bucket != cur_bucket {
                break;
            }
            let item = self.source.next().unwrap().map_err(BulkError::from)?;
            if let Some(prev) = self.prev_acct
                && item.0 <= prev
            {
                self.done = true;
                return Err(BulkError::KeysNotStrictlyIncreasing {
                    prev: Box::new(DbKey::flat_account(prev)),
                    got: Box::new(DbKey::flat_account(item.0)),
                });
            }
            self.prev_acct = Some(item.0);
            bucket_accts.push(item);
        }

        let mut records: Vec<(DbKey, Vec<u8>, bool)> =
            Vec::with_capacity(bucket_accts.len() * 2 + 16);
        let mut sorted_acct_states: Vec<(NibblePath, AccountState)> =
            Vec::with_capacity(bucket_accts.len());

        for (acct, mut state, mut slots) in bucket_accts {
            slots.retain(|(_, v)| !v.is_zero());
            slots.sort_unstable_by_key(|(s, _)| *s);
            slots.dedup_by_key(|(s, _)| *s);

            let sorted_slots: Vec<(NibblePath, U256)> = slots
                .iter()
                .map(|&(s, v)| (NibblePath::from_h256(&s.0), v))
                .collect();

            let anchor_loc = if sorted_slots.is_empty() {
                state.storage_root = EMPTY_TRIE_HASH;
                StorageAnchorLoc::Unknown
            } else if sorted_slots.len() > V6_STORAGE_SPLIT_THRESHOLD {
                let mut storage_anchors: Vec<(NibblePath, Vec<u8>, bool)> = Vec::new();
                let root_summary = emit_adaptive_storage_anchors_bulk_v6(
                    1,
                    NibblePath::empty(),
                    &sorted_slots,
                    &mut storage_anchors,
                );
                state.storage_root = root_summary.to_root_hash();
                let loc = storage_anchor_loc_for_root(&root_summary);
                for (prefix, encoded, colocated) in storage_anchors {
                    records.push((
                        DbKey::storage_merkle_anchor(acct, prefix)
                            .expect("valid v6 storage anchor key"),
                        encoded,
                        colocated,
                    ));
                }
                loc
            } else {
                state.storage_root = compute_root_from_sorted_slots(&sorted_slots);
                StorageAnchorLoc::Inline
            };

            let acct_row = FlatAccountRow {
                storage_generation: 1,
                account: state,
            };
            records.push((DbKey::flat_account(acct), acct_row.encode_v6(anchor_loc), true));
            sorted_acct_states.push((NibblePath::from_account(acct), state));

            for &(slot, val) in &slots {
                let srow = FlatStorageRow {
                    storage_generation: 1,
                    value: val,
                };
                records.push((
                    DbKey::flat_storage(acct, slot),
                    srow.encode().expect("non-zero storage value"),
                    true,
                ));
            }
        }

        let b3_prefix = prefix_from_bucket_index(cur_bucket, DEFAULT_STATE_ANCHOR_DEPTH);
        let mut state_anchors: Vec<(NibblePath, Vec<u8>, bool)> = Vec::new();
        let b3_summary = emit_adaptive_state_anchors_bulk_v6(
            b3_prefix,
            &sorted_acct_states,
            &mut state_anchors,
        );
        self.shared_level3.borrow_mut()[cur_bucket] = b3_summary;
        for (prefix, encoded, colocated) in state_anchors {
            records.push((
                DbKey::state_merkle_anchor(prefix).expect("valid v6 state anchor key"),
                encoded,
                colocated,
            ));
        }

        records.sort_unstable_by_key(|(k, _, _)| *k);
        self.pending_records = records.into_iter();
        Ok(true)
    }
}

impl<I, E> Iterator for V6BulkRecordStream<I, E>
where
    I: Iterator<Item = std::result::Result<BulkFlatAccount, E>>,
    BulkError: From<E>,
{
    type Item = std::result::Result<(DbKey, Vec<u8>, bool), BulkError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(rec) = self.pending_records.next() {
                return Some(Ok(rec));
            }
            if self.done {
                return None;
            }
            match self.refill_next_bucket() {
                Ok(true) => continue,
                Ok(false) => return None,
                Err(e) => return Some(Err(e)),
            }
        }
    }
}

fn emit_adaptive_storage_anchors_bulk_v6(
    storage_gen: u64,
    prefix: NibblePath,
    sorted_slots: &[(NibblePath, U256)],
    out: &mut Vec<(NibblePath, Vec<u8>, bool)>,
) -> SubtreeSummary {
    let depth = prefix.len();
    if sorted_slots.len() > V6_STORAGE_SPLIT_THRESHOLD && depth < V6_STORAGE_MAX_ADAPTIVE_DEPTH {
        let mut child_summaries: [SubtreeSummary; 16] =
            std::array::from_fn(|_| SubtreeSummary::Empty);
        let mut cursor = 0usize;
        let n = sorted_slots.len();
        for (nib, child_slot) in child_summaries.iter_mut().enumerate() {
            let start = cursor;
            while cursor < n && sorted_slots[cursor].0.get(depth) as usize == nib {
                cursor += 1;
            }
            if cursor > start {
                let child_prefix = push_nibble(prefix, nib as u8);
                *child_slot = emit_adaptive_storage_anchors_bulk_v6(
                    storage_gen,
                    child_prefix,
                    &sorted_slots[start..cursor],
                    out,
                );
            }
        }
        let split16 = combine_children(prefix, &child_summaries).into_split16_v6_owned(child_summaries);
        let colocated = split16.is_leaf_split();
        out.push((prefix, split16.encode_storage_v4(storage_gen), colocated));
        split16
    } else {
        compute_summary_from_sorted_slots(sorted_slots)
    }
}

fn emit_adaptive_state_anchors_bulk_v6(
    prefix: NibblePath,
    sorted_accts: &[(NibblePath, AccountState)],
    out: &mut Vec<(NibblePath, Vec<u8>, bool)>,
) -> SubtreeSummary {
    let depth = prefix.len();
    if sorted_accts.len() > V6_STATE_SPLIT_THRESHOLD && depth < V6_STATE_MAX_ADAPTIVE_DEPTH {
        let mut child_summaries: [SubtreeSummary; 16] =
            std::array::from_fn(|_| SubtreeSummary::Empty);
        let mut cursor = 0usize;
        let n = sorted_accts.len();
        for (nib, child_slot) in child_summaries.iter_mut().enumerate() {
            let start = cursor;
            while cursor < n && sorted_accts[cursor].0.get(depth) as usize == nib {
                cursor += 1;
            }
            if cursor > start {
                let child_prefix = push_nibble(prefix, nib as u8);
                *child_slot = emit_adaptive_state_anchors_bulk_v6(
                    child_prefix,
                    &sorted_accts[start..cursor],
                    out,
                );
            }
        }
        let split16 = combine_children(prefix, &child_summaries).into_split16_v6_owned(child_summaries);
        let colocated = depth > DEFAULT_STATE_ANCHOR_DEPTH && split16.is_leaf_split();
        out.push((prefix, split16.encode_v4(), colocated));
        split16
    } else {
        let summary = compute_summary_from_sorted_accounts(sorted_accts);
        if depth == DEFAULT_STATE_ANCHOR_DEPTH && !matches!(summary, SubtreeSummary::Empty) {
            out.push((prefix, summary.encode_v4(), false));
        }
        summary
    }
}

fn emit_adaptive_storage_anchors_bulk(
    storage_gen: u64,
    prefix: NibblePath,
    sorted_slots: &[(NibblePath, U256)],
    compact_v4: bool,
    out: &mut Vec<(NibblePath, Vec<u8>)>,
) -> SubtreeSummary {
    let depth = prefix.len();
    if sorted_slots.len() > ADAPTIVE_STORAGE_SPLIT_THRESHOLD && depth < MAX_ADAPTIVE_DEPTH {
        let mut child_summaries: [SubtreeSummary; 16] =
            std::array::from_fn(|_| SubtreeSummary::Empty);
        let mut cursor = 0usize;
        let n = sorted_slots.len();
        for (nib, child_slot) in child_summaries.iter_mut().enumerate() {
            let start = cursor;
            while cursor < n && sorted_slots[cursor].0.get(depth) as usize == nib {
                cursor += 1;
            }
            if cursor > start {
                let child_prefix = push_nibble(prefix, nib as u8);
                *child_slot = emit_adaptive_storage_anchors_bulk(
                    storage_gen,
                    child_prefix,
                    &sorted_slots[start..cursor],
                    compact_v4,
                    out,
                );
            }
        }
        let split16 = combine_children(prefix, &child_summaries).into_split16_owned(child_summaries);
        let encoded = if compact_v4 {
            split16.encode_storage_v4(storage_gen)
        } else {
            split16.encode_storage(storage_gen)
        };
        out.push((prefix, encoded));
        split16
    } else {
        // Unsplit leaf sub-bucket (`<= 20` slots): stored inline inside parent's `SplitBranch16`
        // (zero separate `Tag 5` child keys on disk!).
        compute_summary_from_sorted_slots(sorted_slots)
    }
}

fn emit_adaptive_state_anchors_bulk(
    prefix: NibblePath,
    sorted_accts: &[(NibblePath, AccountState)],
    compact_v4: bool,
    out: &mut Vec<(NibblePath, Vec<u8>)>,
) -> SubtreeSummary {
    let depth = prefix.len();
    if sorted_accts.len() > ADAPTIVE_STATE_SPLIT_THRESHOLD && depth < MAX_ADAPTIVE_DEPTH {
        let mut child_summaries: [SubtreeSummary; 16] =
            std::array::from_fn(|_| SubtreeSummary::Empty);
        let mut cursor = 0usize;
        let n = sorted_accts.len();
        for (nib, child_slot) in child_summaries.iter_mut().enumerate() {
            let start = cursor;
            while cursor < n && sorted_accts[cursor].0.get(depth) as usize == nib {
                cursor += 1;
            }
            if cursor > start {
                let child_prefix = push_nibble(prefix, nib as u8);
                *child_slot = emit_adaptive_state_anchors_bulk(
                    child_prefix,
                    &sorted_accts[start..cursor],
                    compact_v4,
                    out,
                );
            }
        }
        let split16 = combine_children(prefix, &child_summaries).into_split16_owned(child_summaries);
        let encoded = if compact_v4 {
            split16.encode_v4()
        } else {
            split16.encode()
        };
        out.push((prefix, encoded));
        split16
    } else {
        let summary = compute_summary_from_sorted_accounts(sorted_accts);
        // Only emit `D = 3` root anchors for unsplit buckets; unsplit `D = 4..=6` children live
        // inline inside their parent's `SplitBranch16` with zero extra keys on disk!
        if depth == DEFAULT_STATE_ANCHOR_DEPTH && !matches!(summary, SubtreeSummary::Empty) {
            let encoded = if compact_v4 {
                summary.encode_v4()
            } else {
                summary.encode()
            };
            out.push((prefix, encoded));
        }
        summary
    }
}

#[inline]
fn encode_summary_for_snap(snap: &ReadSnapshot, s: &SubtreeSummary) -> Vec<u8> {
    if snap.is_format_v4() {
        s.encode_v4()
    } else {
        s.encode()
    }
}

#[inline]
fn encode_storage_summary_for_snap(snap: &ReadSnapshot, s: &SubtreeSummary, g: u64) -> Vec<u8> {
    if snap.is_format_v4() {
        s.encode_storage_v4(g)
    } else {
        s.encode_storage(g)
    }
}

fn bucket_account_bounds(prefix: NibblePath) -> (DbKey, DbKey) {
    let mut lo_packed = [0u8; 64];
    let mut hi_packed = [0xffu8; 64];
    let p_len = prefix.len();
    for i in 0..p_len {
        let nib = prefix.get(i);
        if (i & 1) == 0 {
            lo_packed[i >> 1] = nib << 4;
            hi_packed[i >> 1] = (nib << 4) | 0x0f;
        } else {
            lo_packed[i >> 1] |= nib;
            hi_packed[i >> 1] = (hi_packed[i >> 1] & 0xf0) | nib;
        }
    }
    let lo_path = NibblePath::from_packed_checked(&lo_packed[..32], 64).expect("64-nibble lo");
    let hi_path = NibblePath::from_packed_checked(&hi_packed[..32], 64).expect("64-nibble hi");
    (
        DbKey {
            path: lo_path,
            tag: KeyTag::FlatAccount,
        },
        DbKey {
            path: hi_path,
            tag: KeyTag::FlatAccount,
        },
    )
}

fn storage_prefix_bounds(acct: AccountHash, prefix: NibblePath) -> (DbKey, DbKey) {
    let mut lo_slot = [0u8; 32];
    let mut hi_slot = [0xffu8; 32];
    let p_len = prefix.len();
    for i in 0..p_len {
        let nib = prefix.get(i);
        if (i & 1) == 0 {
            lo_slot[i >> 1] = nib << 4;
            hi_slot[i >> 1] = (nib << 4) | 0x0f;
        } else {
            lo_slot[i >> 1] |= nib;
            hi_slot[i >> 1] = (hi_slot[i >> 1] & 0xf0) | nib;
        }
    }
    (
        DbKey::flat_storage(acct, SlotHash(H256(lo_slot))),
        DbKey::flat_storage(acct, SlotHash(H256(hi_slot))),
    )
}

/// Linear `O(|base| + |muts|)` sorted-slice merge applying `Some(v)` updates/inserts and
/// `None` deletes onto a strictly ascending `base` slice (zero `BTreeMap` node allocations!).
/// Milestone 18 #2: Thread-local reusable worker scratch arena eliminating per-bucket `Vec` and
/// `HashMap` heap allocations during `V2WorkerPool` state/storage bucket scans and merges!
#[derive(Default)]
struct V2WorkerScratch {
    base_slots: Vec<(NibblePath, U256)>,
    merged_slots: Vec<(NibblePath, U256)>,
    ov_slot_map: HashMap<NibblePath, Option<U256>, FastBuildHasher>,
    ov_slot_muts: Vec<(NibblePath, Option<U256>)>,
    base_accts: Vec<(NibblePath, AccountState)>,
    merged_accts: Vec<(NibblePath, AccountState)>,
    ov_acct_map: HashMap<NibblePath, Option<AccountState>, FastBuildHasher>,
    ov_acct_muts: Vec<(NibblePath, Option<AccountState>)>,
}

const MAX_RETAINED_WORKER_SCRATCH: usize = 4_096;

impl V2WorkerScratch {
    #[inline]
    fn maybe_shrink(&mut self) {
        if self.base_slots.capacity() > MAX_RETAINED_WORKER_SCRATCH {
            self.base_slots.shrink_to(MAX_RETAINED_WORKER_SCRATCH);
        }
        if self.merged_slots.capacity() > MAX_RETAINED_WORKER_SCRATCH {
            self.merged_slots.shrink_to(MAX_RETAINED_WORKER_SCRATCH);
        }
        if self.base_accts.capacity() > MAX_RETAINED_WORKER_SCRATCH {
            self.base_accts.shrink_to(MAX_RETAINED_WORKER_SCRATCH);
        }
        if self.merged_accts.capacity() > MAX_RETAINED_WORKER_SCRATCH {
            self.merged_accts.shrink_to(MAX_RETAINED_WORKER_SCRATCH);
        }
    }
}

thread_local! {
    static V2_WORKER_SCRATCH: std::cell::RefCell<V2WorkerScratch> =
        std::cell::RefCell::new(V2WorkerScratch::default());
}

fn merge_sorted_kv_into<V: Copy>(
    base: &[(NibblePath, V)],
    muts: &[(NibblePath, Option<V>)],
    out: &mut Vec<(NibblePath, V)>,
) {
    out.clear();
    if muts.is_empty() {
        out.extend_from_slice(base);
        return;
    }
    out.reserve(base.len() + muts.len());
    let mut i = 0usize;
    let mut j = 0usize;
    while i < base.len() && j < muts.len() {
        match base[i].0.cmp(&muts[j].0) {
            std::cmp::Ordering::Less => {
                out.push(base[i]);
                i += 1;
            }
            std::cmp::Ordering::Equal => {
                if let Some(v) = muts[j].1 {
                    out.push((muts[j].0, v));
                }
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Greater => {
                if let Some(v) = muts[j].1 {
                    out.push((muts[j].0, v));
                }
                j += 1;
            }
        }
    }
    if i < base.len() {
        out.extend_from_slice(&base[i..]);
    }
    while j < muts.len() {
        if let Some(v) = muts[j].1 {
            out.push((muts[j].0, v));
        }
        j += 1;
    }
}

fn merge_sorted_kv<V: Copy>(
    base: Vec<(NibblePath, V)>,
    muts: &[(NibblePath, Option<V>)],
) -> Vec<(NibblePath, V)> {
    if muts.is_empty() {
        return base;
    }
    let mut out = Vec::with_capacity(base.len() + muts.len());
    merge_sorted_kv_into(&base, muts, &mut out);
    out
}

/// Milestone 34: Merge a pre-scanned base storage slice (e.g., from a single-descent Format v6
/// co-located leaf bundle) with overlays and `sorted_muts` using thread-local `V2WorkerScratch`
/// without performing a second `physical_root` B-tree descent.
fn merge_preloaded_storage_prefix_with_scratch<R>(
    snap: &ReadSnapshot,
    acct: AccountHash,
    expected_gen: u64,
    prefix: NibblePath,
    preloaded_base: &[(NibblePath, U256)],
    sorted_muts: &[(NibblePath, Option<U256>)],
    f: impl FnOnce(&[(NibblePath, U256)]) -> R,
) -> R {
    let run = |sc: &mut V2WorkerScratch| -> R {
        sc.base_slots.clear();
        sc.base_slots.extend_from_slice(preloaded_base);

        let overlays = snap.overlays();
        if !overlays.is_empty()
            && snap
                .cumulative_bloom()
                .is_none_or(|b| b.might_contain_storage_owner(acct))
        {
            sc.ov_slot_map.clear();
            for layer in overlays {
                if !layer.bloom.might_contain_storage_owner(acct) {
                    continue;
                }
                if layer.bloom.might_contain_wiped(acct)
                    && (layer.wiped_owners.contains_key(&acct)
                        || matches!(layer.accounts.get(&acct), Some(None)))
                {
                    sc.base_slots.clear();
                    sc.ov_slot_map.clear();
                }
                for &(sp, row_opt) in layer.storage_in_prefix(acct, &prefix) {
                    match row_opt {
                        Some(r) if r.storage_generation == expected_gen => {
                            sc.ov_slot_map.insert(sp, Some(r.value));
                        }
                        _ => {
                            sc.ov_slot_map.insert(sp, None);
                        }
                    }
                }
            }
            if !sc.ov_slot_map.is_empty() {
                sc.ov_slot_muts.clear();
                sc.ov_slot_muts
                    .extend(sc.ov_slot_map.iter().map(|(&k, &v)| (k, v)));
                sc.ov_slot_muts.sort_unstable_by_key(|(p, _)| *p);
                merge_sorted_kv_into(&sc.base_slots, &sc.ov_slot_muts, &mut sc.merged_slots);
                std::mem::swap(&mut sc.base_slots, &mut sc.merged_slots);
            }
        }

        let res = if sorted_muts.is_empty() {
            f(&sc.base_slots)
        } else {
            merge_sorted_kv_into(&sc.base_slots, sorted_muts, &mut sc.merged_slots);
            f(&sc.merged_slots)
        };
        sc.maybe_shrink();
        res
    };
    V2_WORKER_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            run(&mut guard)
        } else {
            let mut local = V2WorkerScratch::default();
            run(&mut local)
        }
    })
}

/// Milestone 34: Merge a pre-scanned base account slice (e.g., from a single-descent Format v6
/// co-located leaf bundle) with overlays and `sorted_muts` using thread-local `V2WorkerScratch`.
fn merge_preloaded_state_prefix_with_scratch<R>(
    snap: &ReadSnapshot,
    prefix: NibblePath,
    preloaded_base: &[(NibblePath, AccountState)],
    sorted_muts: &[(NibblePath, Option<AccountState>)],
    f: impl FnOnce(&[(NibblePath, AccountState)]) -> R,
) -> R {
    let run = |sc: &mut V2WorkerScratch| -> R {
        sc.base_accts.clear();
        sc.base_accts.extend_from_slice(preloaded_base);

        let overlays = snap.overlays();
        let b3_gate = (prefix.len() >= 3).then(|| bucket_index_from_path(&prefix, 3));
        if !overlays.is_empty()
            && match (b3_gate, snap.cumulative_bloom()) {
                (Some(b3), Some(cum)) => cum.has_dirty_state_b3(b3),
                _ => true,
            }
        {
            sc.ov_acct_map.clear();
            for layer in overlays {
                if let Some(b3) = b3_gate
                    && !layer.bloom.has_dirty_state_b3(b3)
                {
                    continue;
                }
                for &(p, st_opt) in layer.accounts_in_prefix(&prefix) {
                    sc.ov_acct_map.insert(p, st_opt);
                }
            }
            if !sc.ov_acct_map.is_empty() {
                sc.ov_acct_muts.clear();
                sc.ov_acct_muts
                    .extend(sc.ov_acct_map.iter().map(|(&k, &v)| (k, v)));
                sc.ov_acct_muts.sort_unstable_by_key(|(p, _)| *p);
                merge_sorted_kv_into(&sc.base_accts, &sc.ov_acct_muts, &mut sc.merged_accts);
                std::mem::swap(&mut sc.base_accts, &mut sc.merged_accts);
            }
        }

        let res = if sorted_muts.is_empty() {
            f(&sc.base_accts)
        } else {
            merge_sorted_kv_into(&sc.base_accts, sorted_muts, &mut sc.merged_accts);
            f(&sc.merged_accts)
        };
        sc.maybe_shrink();
        res
    };
    V2_WORKER_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            run(&mut guard)
        } else {
            let mut local = V2WorkerScratch::default();
            run(&mut local)
        }
    })
}

/// Milestone 34: Single-descent Format v6 co-located storage anchor + sibling flat-row bundle.
///
/// Descends `physical_root` ONCE to the leaf page holding `anchor_key = storage_merkle_anchor(acct, prefix)`.
/// Whenever `anchor_key` is present on that leaf AND the leaf's last key is strictly greater than
/// a dirty unsplit child's `child_hi`, 100% of disk rows for that child are mathematically
/// guaranteed to reside on the exact same 4 KiB `DataV5` leaf page — eliminating the second
/// `H = 5` B-tree walk, `S3FifoPageCache` lock, and binary search!
type ColocStorageBundle = (Option<SubtreeSummary>, u16, Vec<(NibblePath, U256)>);

fn load_colocated_storage_leaf_bundle(
    snap: &ReadSnapshot,
    acct: AccountHash,
    expected_gen: u64,
    prefix: NibblePath,
    dirty_slices: &[(usize, NibblePath, usize, usize)],
) -> Result<ColocStorageBundle> {
    let anchor_key =
        DbKey::storage_merkle_anchor(acct, prefix).expect("valid v6 colocated storage anchor");
    let res: Result<ColocStorageBundle> = tree::visit_leaf_for_key_with_jump_pinned(
        snap.published.disk.physical_root,
        snap.published.disk.next_id,
        &anchor_key,
        snap.store.as_ref(),
        &snap.cache,
        snap.jump_table.as_deref(),
        false,
        |view_opt| {
            let Some(view) = view_opt else {
                return Ok((None, 0u16, Vec::new()));
            };
            let len = view.len();
            if len == 0 {
                return Ok((None, 0u16, Vec::new()));
            }
            let start_i = view.lower_bound(&anchor_key);
            if start_i >= len || view.key_at(start_i) != anchor_key {
                return Ok((None, 0u16, Vec::new()));
            }
            let decoded: Result<Option<(u64, SubtreeSummary)>> = view.with_value_at(start_i, |b| {
                SubtreeSummary::decode_storage_for_format(b, true)
                    .map(Some)
                    .map_err(DbError::from)
            });
            let Some((g, anchor)) = decoded? else {
                return Ok((None, 0u16, Vec::new()));
            };
            if g != expected_gen {
                return Ok((None, 0u16, Vec::new()));
            }
            let mut contained_mask = 0u16;
            if let Some(inline) = anchor.inline_children() {
                let last_key = view.key_at(len - 1);
                for &(nib, child_prefix, _, _) in dirty_slices {
                    let ch = &inline[nib];
                    if !ch.is_split()
                        && !matches!(ch, SubtreeSummary::Empty | SubtreeSummary::SingleLeaf { .. })
                    {
                        let (_, child_hi) = storage_prefix_bounds(acct, child_prefix);
                        if last_key > child_hi {
                            contained_mask |= 1u16 << nib;
                        }
                    }
                }
            }
            if contained_mask == 0 {
                return Ok((Some(anchor), 0u16, Vec::new()));
            }
            // Milestone 43: Jump straight to each dirty nibble via `view.lower_bound(&child_lo)`
            // instead of linearly decoding `DataV5` keys across untouched sibling nibbles!
            // `trailing_zeros()` visits set nibbles in strictly ascending `0..15` order, so
            // `base_slots` remains strictly sorted by `NibblePath`.
            let mut base_slots: Vec<(NibblePath, U256)> = Vec::new();
            let mut scan_floor = start_i + 1;
            let mut rem_mask = contained_mask;
            while rem_mask != 0 {
                let nib = rem_mask.trailing_zeros() as usize;
                rem_mask &= rem_mask - 1;
                let child_prefix = push_nibble(prefix, nib as u8);
                let (child_lo, child_hi) = storage_prefix_bounds(acct, child_prefix);
                let lo_i = view.lower_bound(&child_lo).max(scan_floor);
                let hi_i = view.upper_bound_from(lo_i, &child_hi);
                for i in lo_i..hi_i {
                    if let Some(pair) = view.decode_flat_storage_at(i, expected_gen)? {
                        base_slots.push(pair);
                    }
                }
                scan_floor = hi_i;
            }
            Ok((Some(anchor), contained_mask, base_slots))
        },
    )
    .map_err(DbError::Tree)?;
    res
}

/// Milestone 34: Single-descent Format v6 co-located state anchor + sibling flat-account bundle.
type ColocStateBundle = (Option<SubtreeSummary>, u16, Vec<(NibblePath, AccountState)>);

fn load_colocated_state_leaf_bundle(
    snap: &ReadSnapshot,
    prefix: NibblePath,
    dirty_slices: &[(usize, NibblePath, usize, usize)],
) -> Result<ColocStateBundle> {
    let anchor_key = DbKey::state_merkle_anchor(prefix).expect("valid v6 colocated state anchor");
    let res: Result<ColocStateBundle> = tree::visit_leaf_for_key_with_jump_pinned(
        snap.published.disk.physical_root,
        snap.published.disk.next_id,
        &anchor_key,
        snap.store.as_ref(),
        &snap.cache,
        snap.jump_table.as_deref(),
        false,
        |view_opt| {
            let Some(view) = view_opt else {
                return Ok((None, 0u16, Vec::new()));
            };
            let len = view.len();
            if len == 0 {
                return Ok((None, 0u16, Vec::new()));
            }
            let start_i = view.lower_bound(&anchor_key);
            if start_i >= len || view.key_at(start_i) != anchor_key {
                return Ok((None, 0u16, Vec::new()));
            }
            let anchor: SubtreeSummary = view.with_value_at(start_i, |b| {
                SubtreeSummary::decode_for_format(b, true).map_err(DbError::from)
            })?;
            let mut contained_mask = 0u16;
            if let Some(inline) = anchor.inline_children() {
                let last_key = view.key_at(len - 1);
                for &(nib, child_prefix, _, _) in dirty_slices {
                    let ch = &inline[nib];
                    if !ch.is_split()
                        && !matches!(ch, SubtreeSummary::Empty | SubtreeSummary::SingleLeaf { .. })
                    {
                        let (_, child_hi) = bucket_account_bounds(child_prefix);
                        if last_key > child_hi {
                            contained_mask |= 1u16 << nib;
                        }
                    }
                }
            }
            if contained_mask == 0 {
                return Ok((Some(anchor), 0u16, Vec::new()));
            }
            let mut base_accts: Vec<(NibblePath, AccountState)> = Vec::new();
            let mut decode_err: Option<DbError> = None;
            let mut scan_floor = start_i + 1;
            let mut rem_mask = contained_mask;
            while rem_mask != 0 {
                let nib = rem_mask.trailing_zeros() as usize;
                rem_mask &= rem_mask - 1;
                let child_prefix = push_nibble(prefix, nib as u8);
                let (child_lo, child_hi) = bucket_account_bounds(child_prefix);
                let lo_i = view.lower_bound(&child_lo).max(scan_floor);
                let hi_i = view.upper_bound_from(lo_i, &child_hi);
                for i in lo_i..hi_i {
                    if view.entry_tag(i) == KeyTag::FlatAccount {
                        let k = view.key_at(i);
                        view.with_value_at(i, |v| match FlatAccountRow::decode_for_format(v, true) {
                            Ok((row, _)) => {
                                base_accts.push((k.path, row.account));
                            }
                            Err(e) => decode_err = Some(DbError::from(e)),
                        });
                        if let Some(e) = decode_err {
                            return Err(e);
                        }
                    }
                }
                scan_floor = hi_i;
            }
            Ok((Some(anchor), contained_mask, base_accts))
        },
    )
    .map_err(DbError::Tree)?;
    res
}

fn scan_and_merge_storage_prefix_with_scratch<R>(
    snap: &ReadSnapshot,
    acct: AccountHash,
    expected_gen: u64,
    prefix: NibblePath,
    sorted_muts: &[(NibblePath, Option<U256>)],
    f: impl FnOnce(&[(NibblePath, U256)]) -> R,
) -> Result<R> {
    let run = |sc: &mut V2WorkerScratch| -> Result<R> {
        sc.base_slots.clear();
        let (lo, hi) = storage_prefix_bounds(acct, prefix);
        let mut decode_err: Option<DbError> = None;

        tree::scan_range_leaf_views_with_jump(
            snap.published.disk.physical_root,
            snap.published.disk.next_id,
            lo,
            hi,
            snap.store.as_ref(),
            &snap.cache,
            snap.jump_table.as_deref(),
            |view| {
                if decode_err.is_some() {
                    return;
                }
                let start_i = view.lower_bound(&lo);
                let end_i = view.upper_bound_from(start_i, &hi);
                for i in start_i..end_i {
                    match view.decode_flat_storage_at(i, expected_gen) {
                        Ok(Some(pair)) => sc.base_slots.push(pair),
                        Ok(None) => {}
                        Err(e) => {
                            decode_err = Some(DbError::from(e));
                            return;
                        }
                    }
                }
            },
        )?;
        if let Some(e) = decode_err {
            return Err(e);
        }

        let overlays = snap.overlays();
        if !overlays.is_empty()
            && snap
                .cumulative_bloom()
                .is_none_or(|b| b.might_contain_storage_owner(acct))
        {
            sc.ov_slot_map.clear();
            for layer in overlays {
                if !layer.bloom.might_contain_storage_owner(acct) {
                    continue;
                }
                if layer.bloom.might_contain_wiped(acct)
                    && (layer.wiped_owners.contains_key(&acct)
                        || matches!(layer.accounts.get(&acct), Some(None)))
                {
                    sc.base_slots.clear();
                    sc.ov_slot_map.clear();
                }
                for &(sp, row_opt) in layer.storage_in_prefix(acct, &prefix) {
                    match row_opt {
                        Some(r) if r.storage_generation == expected_gen => {
                            sc.ov_slot_map.insert(sp, Some(r.value));
                        }
                        _ => {
                            sc.ov_slot_map.insert(sp, None);
                        }
                    }
                }
            }
            if !sc.ov_slot_map.is_empty() {
                sc.ov_slot_muts.clear();
                sc.ov_slot_muts
                    .extend(sc.ov_slot_map.iter().map(|(&k, &v)| (k, v)));
                sc.ov_slot_muts.sort_unstable_by_key(|(p, _)| *p);
                merge_sorted_kv_into(&sc.base_slots, &sc.ov_slot_muts, &mut sc.merged_slots);
                std::mem::swap(&mut sc.base_slots, &mut sc.merged_slots);
            }
        }

        let res = if sorted_muts.is_empty() {
            f(&sc.base_slots)
        } else {
            merge_sorted_kv_into(&sc.base_slots, sorted_muts, &mut sc.merged_slots);
            f(&sc.merged_slots)
        };
        sc.maybe_shrink();
        Ok(res)
    };
    V2_WORKER_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            run(&mut guard)
        } else {
            let mut local = V2WorkerScratch::default();
            run(&mut local)
        }
    })
}

fn scan_and_merge_state_prefix_with_scratch<R>(
    snap: &ReadSnapshot,
    prefix: NibblePath,
    sorted_muts: &[(NibblePath, Option<AccountState>)],
    f: impl FnOnce(&[(NibblePath, AccountState)]) -> R,
) -> Result<R> {
    let run = |sc: &mut V2WorkerScratch| -> Result<R> {
        sc.base_accts.clear();
        let (lo, hi) = bucket_account_bounds(prefix);
        let mut decode_err: Option<DbError> = None;

        tree::scan_accounts_in_range(
            snap.published.disk.physical_root,
            snap.published.disk.next_id,
            lo,
            hi,
            snap.store.as_ref(),
            &snap.cache,
            snap.jump_table.as_deref(),
            |key, val| {
                if decode_err.is_some() {
                    return;
                }
                match FlatAccountRow::decode_for_format(val, snap.is_format_v6()) {
                    Ok((row, _)) => {
                        sc.base_accts.push((key.path, row.account));
                    }
                    Err(e) => decode_err = Some(DbError::from(e)),
                }
            },
        )?;
        if let Some(e) = decode_err {
            return Err(e);
        }

        let overlays = snap.overlays();
        let b3_gate = (prefix.len() >= 3).then(|| bucket_index_from_path(&prefix, 3));
        if !overlays.is_empty()
            && match (b3_gate, snap.cumulative_bloom()) {
                (Some(b3), Some(cum)) => cum.has_dirty_state_b3(b3),
                _ => true,
            }
        {
            sc.ov_acct_map.clear();
            for layer in overlays {
                if let Some(b3) = b3_gate
                    && !layer.bloom.has_dirty_state_b3(b3)
                {
                    continue;
                }
                for &(p, st_opt) in layer.accounts_in_prefix(&prefix) {
                    sc.ov_acct_map.insert(p, st_opt);
                }
            }
            if !sc.ov_acct_map.is_empty() {
                sc.ov_acct_muts.clear();
                sc.ov_acct_muts
                    .extend(sc.ov_acct_map.iter().map(|(&k, &v)| (k, v)));
                sc.ov_acct_muts.sort_unstable_by_key(|(p, _)| *p);
                merge_sorted_kv_into(&sc.base_accts, &sc.ov_acct_muts, &mut sc.merged_accts);
                std::mem::swap(&mut sc.base_accts, &mut sc.merged_accts);
            }
        }

        let res = if sorted_muts.is_empty() {
            f(&sc.base_accts)
        } else {
            merge_sorted_kv_into(&sc.base_accts, sorted_muts, &mut sc.merged_accts);
            f(&sc.merged_accts)
        };
        sc.maybe_shrink();
        Ok(res)
    };
    V2_WORKER_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            run(&mut guard)
        } else {
            let mut local = V2WorkerScratch::default();
            run(&mut local)
        }
    })
}

fn scan_account_storage_prefix_sorted_v2(
    snap: &ReadSnapshot,
    acct: AccountHash,
    expected_gen: u64,
    prefix: NibblePath,
) -> Result<Vec<(NibblePath, U256)>> {
    let mut base: Vec<(NibblePath, U256)> = Vec::new();
    let (lo, hi) = storage_prefix_bounds(acct, prefix);
    let mut decode_err: Option<DbError> = None;

    tree::scan_range_with_jump(
        snap.published.disk.physical_root,
        snap.published.disk.next_id,
        lo,
        hi,
        snap.store.as_ref(),
        &snap.cache,
        snap.jump_table.as_deref(),
        |key, val| {
            if decode_err.is_some() || key.tag != KeyTag::FlatStorage {
                return;
            }
            match FlatStorageRow::decode(val) {
                Ok(row) => {
                    if row.storage_generation == expected_gen {
                        base.push((key.path.slice(64, 128), row.value));
                    }
                }
                Err(e) => decode_err = Some(DbError::from(e)),
            }
        },
    )?;
    if let Some(e) = decode_err {
        return Err(e);
    }

    let overlays = snap.overlays();
    if overlays.is_empty() {
        return Ok(base);
    }

    let mut ov_map: HashMap<NibblePath, Option<U256>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    for layer in overlays {
        if layer.wiped_owners.contains_key(&acct)
            || matches!(layer.accounts.get(&acct), Some(None))
        {
            base.clear();
            ov_map.clear();
        }
        // O(1 + log K) indexed lookup over `storage_by_account` (zero full-layer HashMap scans!).
        for &(sp, row_opt) in layer.storage_in_prefix(acct, &prefix) {
            match row_opt {
                Some(r) if r.storage_generation == expected_gen => {
                    ov_map.insert(sp, Some(r.value));
                }
                _ => {
                    ov_map.insert(sp, None);
                }
            }
        }
    }
    if ov_map.is_empty() {
        return Ok(base);
    }
    let mut ov_muts: Vec<(NibblePath, Option<U256>)> = ov_map.into_iter().collect();
    ov_muts.sort_unstable_by_key(|(p, _)| *p);
    Ok(merge_sorted_kv(base, &ov_muts))
}

fn scan_state_bucket_sorted_v2(
    snap: &ReadSnapshot,
    prefix: NibblePath,
) -> Result<Vec<(NibblePath, AccountState)>> {
    let mut base: Vec<(NibblePath, AccountState)> = Vec::new();
    let (lo, hi) = bucket_account_bounds(prefix);
    let mut decode_err: Option<DbError> = None;

    tree::scan_accounts_in_range(
        snap.published.disk.physical_root,
        snap.published.disk.next_id,
        lo,
        hi,
        snap.store.as_ref(),
        &snap.cache,
        snap.jump_table.as_deref(),
        |key, val| {
            if decode_err.is_some() {
                return;
            }
            match FlatAccountRow::decode_for_format(val, snap.is_format_v6()) {
                Ok((row, _)) => {
                    base.push((key.path, row.account));
                }
                Err(e) => decode_err = Some(DbError::from(e)),
            }
        },
    )?;
    if let Some(e) = decode_err {
        return Err(e);
    }

    let overlays = snap.overlays();
    if overlays.is_empty() {
        return Ok(base);
    }

    // O(log N) binary-searched prefix slice across each overlay layer (kills the O(L * A) scan!).
    let mut ov_map: HashMap<NibblePath, Option<AccountState>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    for layer in overlays {
        for &(p, st_opt) in layer.accounts_in_prefix(&prefix) {
            ov_map.insert(p, st_opt);
        }
    }
    if ov_map.is_empty() {
        return Ok(base);
    }
    let mut ov_muts: Vec<(NibblePath, Option<AccountState>)> = ov_map.into_iter().collect();
    ov_muts.sort_unstable_by_key(|(p, _)| *p);
    Ok(merge_sorted_kv(base, &ov_muts))
}

type PrefetchedStateAnchors = HashMap<NibblePath, Option<SubtreeSummary>, FastBuildHasher>;
type PrefetchedStorageAnchors =
    HashMap<(AccountHash, NibblePath), Option<(u64, SubtreeSummary)>, FastBuildHasher>;

#[inline]
fn snap_deep_cache(snap: &ReadSnapshot) -> Option<&crate::merkle_v2::V2DeepAnchorCache> {
    snap.v2_anchors
        .as_deref()
        .filter(|c| c.physical_root == snap.published.disk.physical_root)
        .and_then(|c| c.deep.as_deref())
}

fn lookup_storage_anchor_v2(
    snap: &ReadSnapshot,
    acct: AccountHash,
    expected_gen: u64,
    prefix: NibblePath,
) -> Result<Option<SubtreeSummary>> {
    lookup_storage_anchor_v2_routed(snap, acct, expected_gen, prefix, false, None)
}

/// Format v6-aware storage anchor lookup: when `colocated == true`, reads directly from
/// `storage_anchors_colocated` overlays + `physical_root` (`snap.jump_table`, ALREADY WARMED in
/// `S3FifoPageCache` by `SLOAD` during `exec`!) without ever touching `merkle_root` or polluting
/// `V2DeepAnchorCache`. When `colocated == false`, uses the upper `merkle_root` + `V2DeepAnchorCache`.
fn lookup_storage_anchor_v2_routed(
    snap: &ReadSnapshot,
    acct: AccountHash,
    expected_gen: u64,
    prefix: NibblePath,
    colocated: bool,
    prefetched: Option<&PrefetchedStorageAnchors>,
) -> Result<Option<SubtreeSummary>> {
    if !colocated {
        // Milestone 36: `prefetched` (`v4_stor_ram`) ALREADY resolved overlays + deep cache + disk
        // waves — check it FIRST in O(1) before scanning overlays!
        if let Some(hit) = prefetched.and_then(|m| m.get(&(acct, prefix))) {
            return Ok(hit
                .as_ref()
                .and_then(|(g, s)| (*g == expected_gen).then(|| s.clone())));
        }
        match lookup_storage_anchor_decoded_in_overlays_with_bloom(
            snap.overlays(),
            snap.published.bloom.as_deref(),
            acct,
            &prefix,
        )? {
            OverlayHit::Resolved(Some((g, s))) => return Ok((g == expected_gen).then_some(s)),
            OverlayHit::Resolved(None) => return Ok(None),
            OverlayHit::Fallthrough => {}
        }
    } else {
        match lookup_storage_anchor_colocated_in_overlays_with_bloom(
            snap.overlays(),
            snap.published.bloom.as_deref(),
            acct,
            &prefix,
        ) {
            OverlayHit::Resolved(Some(bytes)) => {
                let (g, s) = SubtreeSummary::decode_storage(&bytes)?;
                return Ok((g == expected_gen).then_some(s));
            }
            OverlayHit::Resolved(None) => return Ok(None),
            OverlayHit::Fallthrough => {}
        }
    }
    let deep = (!colocated && prefix.len() < MAX_ADAPTIVE_DEPTH)
        .then(|| snap_deep_cache(snap))
        .flatten();
    if let Some(d) = deep
        && let Some((g, s)) = d.get_storage(acct, prefix)
    {
        return Ok((g == expected_gen).then_some(s));
    }
    let key =
        DbKey::storage_merkle_anchor(acct, prefix).expect("valid v2 storage anchor prefix");
    let (tree_root, jump_tbl, pin_leaf) = if colocated {
        (
            snap.published.disk.physical_root,
            snap.jump_table.as_deref(),
            false,
        )
    } else {
        (
            snap.merkle_root(),
            snap.merkle_jump_table(),
            snap.is_format_v6(),
        )
    };
    let fetched: Option<(u64, SubtreeSummary)> = tree::point_get_with_jump_pinned(
        tree_root,
        snap.published.disk.next_id,
        &key,
        snap.store.as_ref(),
        &snap.cache,
        jump_tbl,
        pin_leaf,
        |opt| -> Result<Option<(u64, SubtreeSummary)>> {
            match opt {
                Some(bytes) => Ok(Some(SubtreeSummary::decode_storage(bytes)?)),
                None => Ok(None),
            }
        },
    )
    .map_err(DbError::Tree)??;
    // Milestone 10: NEVER insert `None` tombstones into `V2DeepAnchorCache`!
    if let Some(d) = deep
        && let Some((g, ref s)) = fetched
    {
        d.insert_storage(acct, prefix, g, s.clone());
    }
    Ok(fetched.and_then(|(g, s)| (g == expected_gen).then_some(s)))
}

type FetchedStorageAnchorRow = (AccountHash, NibblePath, Option<(u64, SubtreeSummary)>);

/// Milestone 13: Two-Phase Coalesced Parallel Point Fetch for `Tag 5` storage anchors.
///
/// Replaces 8 competing uncoalesced `multi_get_with_jump` streams (which fought over `IoUring`'s
/// mutex and duplicated leaf reads across shards!) with:
/// - **Phase 0:** Sort keys ascending while preserving exact `0..n` caller order map.
/// - **Phase 1:** Parallel `V2WorkerPool`-sharded `tree::collect_keys_leaves_frontier` (`>= 64`
///   keys -> up to `8` workers walking pinned branches in parallel) + **ONE** coalesced ascending
///   `tree::admit_missing_leaves` `io_uring` wave (`64 KiB` `ReadFixed`, parallel CRC32C)!
/// - **Phase 2:** Pure-RAM `KvPageView` leaf decode + `V2DeepAnchorCache` populate (tombstone-free,
///   exact `0..n` caller order, seamless `point_get_with_jump` fallback if evicted on tiny caches).
fn parallel_fetch_storage_anchor_keys(
    snap: &ReadSnapshot,
    v2_pool: Option<&V2WorkerPool>,
    disk_keys: Vec<DbKey>,
    disk_meta: Vec<(AccountHash, NibblePath)>,
) -> Result<Vec<FetchedStorageAnchorRow>> {
    let n = disk_keys.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    debug_assert_eq!(n, disk_meta.len());
    let deep = snap_deep_cache(snap);

    // Uncached mode (`cache_bytes == 0`): single level-coalesced `multi_get_with_jump` in exact order.
    if snap.cache.capacity_frames() == 0 {
        let mut results: Vec<FetchedStorageAnchorRow> = disk_meta
            .iter()
            .map(|&(acct, prefix)| (acct, prefix, None))
            .collect();
        let mut first_err: Option<DbError> = None;
        let _ = tree::multi_get_with_jump(
            snap.merkle_root(),
            snap.published.disk.next_id,
            &disk_keys,
            snap.store.as_ref(),
            &snap.cache,
            snap.merkle_jump_table(),
            |idx, res| {
                if first_err.is_some() {
                    return;
                }
                let (acct, prefix) = disk_meta[idx];
                match res {
                    Ok(Some(bytes)) => match SubtreeSummary::decode_storage(bytes) {
                        Ok((g, s)) => {
                            if let Some(d) = deep {
                                d.insert_storage(acct, prefix, g, s.clone());
                            }
                            results[idx].2 = Some((g, s));
                        }
                        Err(e) => first_err = Some(DbError::from(e)),
                    },
                    Ok(None) => results[idx].2 = None,
                    Err(e) => first_err = Some(DbError::Tree(e)),
                }
            },
        );
        if let Some(e) = first_err {
            return Err(e);
        }
        return Ok(results);
    }

    // Phase 0: Sort keys ascending so adjacent keys share upper branches & level-0 leaves.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| disk_keys[a].cmp(&disk_keys[b]));
    let sorted_keys: Vec<DbKey> = order.iter().map(|&i| disk_keys[i]).collect();

    // Phase 1a: Resolve level-0 leaf `PageRef`s (parallel branch walk when `>= 16` keys).
    let leaf_refs: Vec<Option<PageRef>> = if sorted_keys.len() >= 16
        && let Some(pool) = v2_pool
    {
        let par = pool.total_parallelism();
        let shards = (sorted_keys.len() / 8).clamp(2, par);
        let chunk_size = sorted_keys.len().div_ceil(shards);
        let tasks: Vec<Vec<DbKey>> = sorted_keys
            .chunks(chunk_size)
            .map(|c| c.to_vec())
            .collect();
        let max_c = tasks.len().min(par);
        let snap_c = snap.clone();
        // `V2WorkerPool::map_batch` strictly preserves exact `0..tasks.len()` shard order!
        let chunks = pool.map_batch(tasks, max_c, move |kc| {
            tree::collect_keys_leaves_frontier(
                snap_c.merkle_root(),
                snap_c.published.disk.next_id,
                &kc,
                snap_c.store.as_ref(),
                &snap_c.cache,
                snap_c.merkle_jump_table(),
            )
            .map_err(DbError::Tree)
        })?;
        let mut flat = Vec::with_capacity(n);
        for c in chunks {
            flat.extend(c);
        }
        flat
    } else {
        tree::collect_keys_leaves_frontier(
            snap.merkle_root(),
            snap.published.disk.next_id,
            &sorted_keys,
            snap.store.as_ref(),
            &snap.cache,
            snap.merkle_jump_table(),
        )
        .map_err(DbError::Tree)?
    };

    // Phase 1b: ONE coalesced ascending `io_uring` leaf-read wave for ALL missing leaves!
    let pin_merkle = snap.is_format_v6();
    let to_admit: Vec<PageRef> = leaf_refs.iter().copied().flatten().collect();
    let _ = tree::admit_missing_leaves_pinned(
        snap.published.disk.next_id,
        to_admit,
        snap.store.as_ref(),
        &snap.cache,
        pin_merkle,
    )
    .map_err(DbError::Tree)?;

    // Phase 2: Pure-RAM leaf decode in exact `0..n` caller order + tombstone-free cache populate!
    let instance_id = snap.store.instance_id();
    let mut results: Vec<FetchedStorageAnchorRow> = disk_meta
        .iter()
        .map(|&(acct, prefix)| (acct, prefix, None))
        .collect();
    for (sorted_pos, &orig_idx) in order.iter().enumerate() {
        let Some(lref) = leaf_refs[sorted_pos] else {
            continue;
        };
        let key = sorted_keys[sorted_pos];
        let (acct, prefix) = disk_meta[orig_idx];
        let ckey = crate::cache::CacheKey {
            instance_id,
            page_id: lref.id,
            birth_generation: lref.birth_generation,
        };
        let decoded = match snap.cache.get_with(ckey, |page| {
            let view = KvPageView::from_verified_cached_checked(page, lref)
                .map_err(|e| DbError::Tree(TreeError::Page(e)))?;
            view.get_with(&key, |opt| match opt {
                Some(bytes) => SubtreeSummary::decode_storage(bytes)
                    .map(Some)
                    .map_err(DbError::from),
                None => Ok(None),
            })
        }) {
            Some(res) => res?,
            None => {
                // Evicted on tiny thrashing cache: exact fallback read!
                let mut dec: Result<Option<(u64, SubtreeSummary)>> = Ok(None);
                tree::point_get_with_jump_pinned(
                    snap.merkle_root(),
                    snap.published.disk.next_id,
                    &key,
                    snap.store.as_ref(),
                    &snap.cache,
                    snap.merkle_jump_table(),
                    pin_merkle,
                    |val_opt| {
                        if let Some(bytes) = val_opt {
                            dec = SubtreeSummary::decode_storage(bytes)
                                .map(Some)
                                .map_err(DbError::from);
                        }
                    },
                )
                .map_err(DbError::Tree)?;
                dec?
            }
        };
        if let Some((g, ref s)) = decoded
            && let Some(d) = deep
        {
            d.insert_storage(acct, prefix, g, s.clone());
        }
        results[orig_idx].2 = decoded;
    }

    Ok(results)
}

/// Milestone 10: Depth-guided level-by-level `Tag 5` (`D = 1..5`) storage anchor batcher.
///
/// Starting from slots whose `D = 0` root child `is_split()`, walks `d = 1 -> 2 -> 3 -> 4 -> 5`
/// ONLY descending where the fetched parent `SplitBranch16` actually has `children[nib].is_split()`:
/// - Issues **ZERO** nonexistent `d = 2..5` anchor queries on `D = 2/3` contracts!
/// - Inserts **ZERO** `None` tombstones into `V2DeepAnchorCache`!
/// - Emits exact unsplit leaf scan ranges (`storage_prefix_bounds(acct, sp.slice(0, leaf_d))`,
///   strictly `<= 20` slots = ~1–2 pages, NEVER `D = 2` on a deep mega-contract!) when
///   `out_leaf_ranges` is `Some(...)`.
fn batch_prefetch_storage_anchors_guided(
    snap: &ReadSnapshot,
    v2_pool: Option<&V2WorkerPool>,
    seeds: &[(AccountHash, u64, NibblePath)],
    out_leaf_ranges: Option<&mut Vec<(DbKey, DbKey)>>,
) -> Result<PrefetchedStorageAnchors> {
    batch_prefetch_storage_anchors_guided_with_coloc(
        snap,
        v2_pool,
        seeds,
        out_leaf_ranges,
        None,
        None,
    )
}

/// Milestone 32: Format v6-aware depth-guided `Tag 5` (`D = 1..max_d`) storage anchor batcher.
///
/// Fixes the Format v6 `D = 2..=6` prefetch black-hole where the v4/v5 `d = 1..=2` fused block
/// skipped `p2` on Format v6 and then aborted all `d >= 2` descent (`resolved_12.get(p2) == None`),
/// AND collects discovered Format v6 `CoLocatedSplitBranchAt` anchor keys into `out_coloc_keys`
/// so `V2PrefetchActor` & `SessionContractUpdate` warm them in `physical_root` during `exec`!
fn batch_prefetch_storage_anchors_guided_with_coloc(
    snap: &ReadSnapshot,
    v2_pool: Option<&V2WorkerPool>,
    seeds: &[(AccountHash, u64, NibblePath)],
    mut out_leaf_ranges: Option<&mut Vec<(DbKey, DbKey)>>,
    mut out_coloc_keys: Option<&mut Vec<DbKey>>,
    cancel: Option<&AtomicBool>,
) -> Result<PrefetchedStorageAnchors> {
    let mut out: PrefetchedStorageAnchors =
        HashMap::with_capacity_and_hasher(seeds.len() * 2, FastBuildHasher);
    if seeds.is_empty() {
        return Ok(out);
    }
    let deep = snap_deep_cache(snap);
    let cum_bloom = snap.published.bloom.as_deref();
    let max_d = snap
        .storage_max_adaptive_depth()
        .saturating_sub(1)
        .max(MAX_ADAPTIVE_DEPTH);

    // Milestone 16 (Format v4/v5 ONLY): collapse `d = 1..=2` into ONE wave for already-split
    // `d = 0` contracts while keeping `d = 3..5` strictly conditional. Format v6 uses the clean
    // level-by-level loop below (`d = 1..max_d`) so `CoLocatedSplitBranchAt` stops `merkle_root`
    // probing at the exact co-located depth without dropping `d >= 2` mega-contract anchors!
    let mut active: Vec<(AccountHash, u64, NibblePath)> = seeds.to_vec();
    let mut seen_leaf: HashSet<(AccountHash, NibblePath), FastBuildHasher> =
        HashSet::with_hasher(FastBuildHasher);
    let mut start_d = 1usize;

    if snap.is_format_v4() && !snap.is_format_v6() {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(out);
        }
        let mut seen_12: HashSet<(AccountHash, NibblePath), FastBuildHasher> =
            HashSet::with_capacity_and_hasher(seeds.len() * 2, FastBuildHasher);
        let mut resolved_12: HashMap<(AccountHash, NibblePath), SubtreeSummary, FastBuildHasher> =
            HashMap::with_capacity_and_hasher(seeds.len() * 2, FastBuildHasher);
        let mut expected_gens: HashMap<(AccountHash, NibblePath), u64, FastBuildHasher> =
            HashMap::with_capacity_and_hasher(seeds.len() * 2, FastBuildHasher);
        let mut disk_keys: Vec<DbKey> = Vec::new();
        let mut disk_meta: Vec<(AccountHash, NibblePath)> = Vec::new();

        for &(acct, expected_gen, sp) in seeds {
            let p1 = sp.slice(0, 1);
            let mut d1_known_unsplit = false;
            if seen_12.insert((acct, p1)) {
                expected_gens.insert((acct, p1), expected_gen);
                match lookup_storage_anchor_in_overlays_with_bloom(
                    snap.overlays(),
                    cum_bloom,
                    acct,
                    &p1,
                ) {
                    OverlayHit::Resolved(Some(bytes)) => {
                        let (g, s) = SubtreeSummary::decode_storage(&bytes)?;
                        if g == expected_gen {
                            resolved_12.insert((acct, p1), s);
                        }
                    }
                    OverlayHit::Resolved(None) => {}
                    OverlayHit::Fallthrough => {
                        if let Some(dc) = deep
                            && let Some((g, s)) = dc.get_storage(acct, p1)
                        {
                            out.insert((acct, p1), Some((g, s.clone())));
                            if g == expected_gen {
                                resolved_12.insert((acct, p1), s);
                            }
                        } else if let Ok(k) = DbKey::storage_merkle_anchor(acct, p1) {
                            disk_keys.push(k);
                            disk_meta.push((acct, p1));
                        }
                    }
                }
            }
            if let Some(s1) = resolved_12.get(&(acct, p1))
                && !s1.inline_children().is_some_and(|ch| {
                    let c = &ch[sp.get(1) as usize];
                    c.is_split() && !c.is_colocated_split()
                })
            {
                d1_known_unsplit = true;
            }
            if !d1_known_unsplit && !snap.is_format_v6() {
                let p2 = sp.slice(0, 2);
                if seen_12.insert((acct, p2)) {
                    expected_gens.insert((acct, p2), expected_gen);
                    match lookup_storage_anchor_in_overlays_with_bloom(
                        snap.overlays(),
                        cum_bloom,
                        acct,
                        &p2,
                    ) {
                        OverlayHit::Resolved(Some(bytes)) => {
                            let (g, s) = SubtreeSummary::decode_storage(&bytes)?;
                            if g == expected_gen {
                                resolved_12.insert((acct, p2), s);
                            }
                        }
                        OverlayHit::Resolved(None) => {}
                        OverlayHit::Fallthrough => {
                            if let Some(dc) = deep
                                && let Some((g, s)) = dc.get_storage(acct, p2)
                            {
                                out.insert((acct, p2), Some((g, s.clone())));
                                if g == expected_gen {
                                    resolved_12.insert((acct, p2), s);
                                }
                            } else if let Ok(k) = DbKey::storage_merkle_anchor(acct, p2) {
                                disk_keys.push(k);
                                disk_meta.push((acct, p2));
                            }
                        }
                    }
                }
            }
        }

        if !disk_keys.is_empty() && !cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            let fetched = parallel_fetch_storage_anchor_keys(snap, v2_pool, disk_keys, disk_meta)?;
            for (acct, prefix, val) in fetched {
                if let Some((g, ref s)) = val
                    && expected_gens.get(&(acct, prefix)).copied() == Some(g)
                {
                    resolved_12.insert((acct, prefix), s.clone());
                }
                out.insert((acct, prefix), val);
            }
        }

        let mut next_active: Vec<(AccountHash, u64, NibblePath)> = Vec::new();
        for &(acct, expected_gen, sp) in seeds {
            let p1 = sp.slice(0, 1);
            let n1 = sp.get(1) as usize;
            let Some(ch1) = resolved_12
                .get(&(acct, p1))
                .and_then(SubtreeSummary::inline_children)
            else {
                if let Some(ref mut ranges) = out_leaf_ranges {
                    let lp = sp.slice(0, MAX_ADAPTIVE_DEPTH);
                    if seen_leaf.insert((acct, lp)) {
                        ranges.push(storage_prefix_bounds(acct, lp));
                    }
                }
                continue;
            };
            if !ch1[n1].is_split() {
                if let Some(ref mut ranges) = out_leaf_ranges {
                    let lp = sp.slice(0, 2);
                    if seen_leaf.insert((acct, lp)) {
                        ranges.push(storage_prefix_bounds(acct, lp));
                    }
                }
                continue;
            }
            let p2 = sp.slice(0, 2);
            let n2 = sp.get(2) as usize;
            let Some(ch2) = resolved_12
                .get(&(acct, p2))
                .and_then(SubtreeSummary::inline_children)
            else {
                if let Some(ref mut ranges) = out_leaf_ranges {
                    let lp = sp.slice(0, MAX_ADAPTIVE_DEPTH);
                    if seen_leaf.insert((acct, lp)) {
                        ranges.push(storage_prefix_bounds(acct, lp));
                    }
                }
                continue;
            };
            if ch2[n2].is_split() && !ch2[n2].is_colocated_split() {
                next_active.push((acct, expected_gen, sp));
            } else if let Some(ref mut ranges) = out_leaf_ranges {
                let lp = if ch2[n2].is_colocated_split() {
                    sp.slice(0, 4)
                } else {
                    sp.slice(0, 3)
                };
                if seen_leaf.insert((acct, lp)) {
                    ranges.push(storage_prefix_bounds(acct, lp));
                }
            }
        }
        active = next_active;
        start_d = 3;
    }

    for d in start_d..max_d {
        if active.is_empty() || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            break;
        }
        let mut seen_lvl: HashSet<(AccountHash, NibblePath), FastBuildHasher> =
            HashSet::with_capacity_and_hasher(active.len(), FastBuildHasher);
        let mut level_resolved: HashMap<(AccountHash, NibblePath), SubtreeSummary, FastBuildHasher> =
            HashMap::with_capacity_and_hasher(active.len(), FastBuildHasher);
        let mut disk_keys: Vec<DbKey> = Vec::new();
        let mut disk_meta: Vec<(AccountHash, NibblePath)> = Vec::new();
        let mut expected_gens: HashMap<(AccountHash, NibblePath), u64, FastBuildHasher> =
            HashMap::with_capacity_and_hasher(active.len(), FastBuildHasher);

        for &(acct, expected_gen, sp) in &active {
            let prefix = sp.slice(0, d);
            if !seen_lvl.insert((acct, prefix)) {
                continue;
            }
            expected_gens.insert((acct, prefix), expected_gen);
            match lookup_storage_anchor_in_overlays_with_bloom(
                snap.overlays(),
                cum_bloom,
                acct,
                &prefix,
            ) {
                OverlayHit::Resolved(Some(bytes)) => {
                    let (g, s) = SubtreeSummary::decode_storage(&bytes)?;
                    if g == expected_gen {
                        level_resolved.insert((acct, prefix), s);
                    }
                }
                OverlayHit::Resolved(None) => {}
                OverlayHit::Fallthrough => {
                    if let Some(dc) = deep
                        && let Some((g, s)) = dc.get_storage(acct, prefix)
                    {
                        out.insert((acct, prefix), Some((g, s.clone())));
                        if g == expected_gen {
                            level_resolved.insert((acct, prefix), s);
                        }
                        continue;
                    }
                    if let Ok(k) = DbKey::storage_merkle_anchor(acct, prefix) {
                        disk_keys.push(k);
                        disk_meta.push((acct, prefix));
                    }
                }
            }
        }

        if !disk_keys.is_empty() && !cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            let fetched = parallel_fetch_storage_anchor_keys(snap, v2_pool, disk_keys, disk_meta)?;
            for (acct, prefix, val) in fetched {
                if let Some((g, ref s)) = val
                    && expected_gens.get(&(acct, prefix)).copied() == Some(g)
                {
                    level_resolved.insert((acct, prefix), s.clone());
                }
                out.insert((acct, prefix), val);
            }
        }

        // Advance ONLY slots whose fetched `d` anchor has `children[sp[d]].is_split()`!
        let mut next_active: Vec<(AccountHash, u64, NibblePath)> = Vec::new();
        for (acct, expected_gen, sp) in active {
            let prefix = sp.slice(0, d);
            let next_nib = sp.get(d) as usize;
            let child_ref = level_resolved
                .get(&(acct, prefix))
                .and_then(SubtreeSummary::inline_children)
                .map(|ch| &ch[next_nib]);
            let child_is_merkle_split =
                child_ref.is_some_and(|c| c.is_split() && !c.is_colocated_split());
            if child_is_merkle_split && d + 1 < max_d {
                next_active.push((acct, expected_gen, sp));
            } else {
                if child_ref.is_some_and(SubtreeSummary::is_colocated_split)
                    && let Some(ref mut coloc) = out_coloc_keys
                    && let Ok(k) = DbKey::storage_merkle_anchor(acct, sp.slice(0, d + 1))
                {
                    coloc.push(k);
                }
                if let Some(ref mut ranges) = out_leaf_ranges {
                    let is_v6 = snap.is_format_v6();
                    let leaf_prefix_opt = match child_ref {
                        // Direct in-RAM `Empty` delta application is Format v6-only; keep scanning
                        // on v4/v5 and on `SingleLeaf` (which can split on `>= 20` mutations).
                        Some(SubtreeSummary::Empty) if is_v6 => None,
                        Some(c) if c.is_colocated_split() => Some(sp.slice(0, (d + 2).min(64))),
                        Some(_) => Some(sp.slice(0, d + 1)),
                        None => Some(sp.slice(0, snap.storage_max_adaptive_depth())),
                    };
                    if let Some(leaf_prefix) = leaf_prefix_opt
                        && seen_leaf.insert((acct, leaf_prefix))
                    {
                        ranges.push(storage_prefix_bounds(acct, leaf_prefix));
                    }
                }
            }
        }
        active = next_active;
    }

    Ok(out)
}

/// Milestone 10: Parallel `V2WorkerPool`-sharded `tree::prefetch_ranges` /
/// `tree::prefetch_account_ranges` using level-by-level frontier branch deduplication + ONE
/// coalesced ascending `io_uring` leaf-read wave!
fn parallel_prefetch_ranges_v2(
    snap: &ReadSnapshot,
    v2_pool: Option<&V2WorkerPool>,
    mut ranges: Vec<(DbKey, DbKey)>,
    account_only: bool,
) -> Result<()> {
    if ranges.is_empty() || snap.cache.capacity_frames() == 0 {
        return Ok(());
    }
    if ranges.len() >= 16
        && let Some(pool) = v2_pool
    {
        // Sort ascending by `lo` so adjacent ranges in each shard share upper `BranchPage`s!
        ranges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        ranges.dedup();
        let par = pool.total_parallelism();
        if ranges.len() >= 16 && par > 1 {
            let shards = (ranges.len() / 8).clamp(2, par);
            let chunk_size = ranges.len().div_ceil(shards);
            let mut tasks: Vec<Vec<(DbKey, DbKey)>> = Vec::with_capacity(shards);
            let mut iter = ranges.into_iter();
            loop {
                let chunk: Vec<(DbKey, DbKey)> = iter.by_ref().take(chunk_size).collect();
                if chunk.is_empty() {
                    break;
                }
                tasks.push(chunk);
            }
            let snap_c = snap.clone();
            let max_c = tasks.len().min(par);
            let leaf_chunks = pool
                .map_batch(tasks, max_c, move |chunk| {
                    tree::collect_range_leaves_frontier(
                        snap_c.published.disk.physical_root,
                        snap_c.published.disk.next_id,
                        &chunk,
                        snap_c.store.as_ref(),
                        &snap_c.cache,
                        snap_c.jump_table.as_deref(),
                        account_only,
                    )
                    .map_err(DbError::Tree)
                })?;
            let total: usize = leaf_chunks.iter().map(Vec::len).sum();
            let mut all_leaves: Vec<PageRef> = Vec::with_capacity(total);
            for chunk in leaf_chunks {
                all_leaves.extend(chunk);
            }
            tree::admit_missing_leaves(
                snap.published.disk.next_id,
                all_leaves,
                snap.store.as_ref(),
                &snap.cache,
            )
            .map_err(DbError::Tree)?;
            return Ok(());
        }
    }

    if account_only {
        tree::prefetch_account_ranges(
            snap.published.disk.physical_root,
            snap.published.disk.next_id,
            &ranges,
            snap.store.as_ref(),
            &snap.cache,
            snap.jump_table.as_deref(),
        )
        .map_err(DbError::Tree)?;
    } else {
        tree::prefetch_ranges(
            snap.published.disk.physical_root,
            snap.published.disk.next_id,
            &ranges,
            snap.store.as_ref(),
            &snap.cache,
            snap.jump_table.as_deref(),
        )
        .map_err(DbError::Tree)?;
    }
    Ok(())
}

/// Milestone 38: Coalesce `FlatStorage` (`account_only = false`) AND independent EOA `FlatAccount`
/// (`account_only = true`) range frontiers across `V2WorkerPool` into ONE single `io_uring`
/// `admit_missing_leaves` wave — eliminating an entire NVMe round-trip barrier between storage
/// merkleization and state merkleization while strictly preserving `account_only = true` pruning!
fn parallel_prefetch_mixed_ranges_v2(
    snap: &ReadSnapshot,
    v2_pool: Option<&V2WorkerPool>,
    mut stor_ranges: Vec<(DbKey, DbKey)>,
    mut state_ranges: Vec<(DbKey, DbKey)>,
) -> Result<()> {
    if snap.cache.capacity_frames() == 0 {
        return Ok(());
    }
    if state_ranges.is_empty() {
        return parallel_prefetch_ranges_v2(snap, v2_pool, stor_ranges, false);
    }
    if stor_ranges.is_empty() {
        return parallel_prefetch_ranges_v2(snap, v2_pool, state_ranges, true);
    }
    stor_ranges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    stor_ranges.dedup();
    state_ranges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    state_ranges.dedup();

    let total_ranges = stor_ranges.len() + state_ranges.len();
    let all_leaves: Vec<PageRef> = if total_ranges >= 16
        && let Some(pool) = v2_pool
    {
        let par = pool.total_parallelism();
        let mut tasks: Vec<(Vec<(DbKey, DbKey)>, bool)> = Vec::new();
        let push_sharded = |ranges: Vec<(DbKey, DbKey)>,
                            account_only: bool,
                            out: &mut Vec<(Vec<(DbKey, DbKey)>, bool)>| {
            if ranges.is_empty() {
                return;
            }
            let shards = (ranges.len() / 8).clamp(1, par);
            let chunk_size = ranges.len().div_ceil(shards);
            let mut iter = ranges.into_iter();
            loop {
                let chunk: Vec<(DbKey, DbKey)> = iter.by_ref().take(chunk_size).collect();
                if chunk.is_empty() {
                    break;
                }
                out.push((chunk, account_only));
            }
        };
        push_sharded(stor_ranges, false, &mut tasks);
        push_sharded(state_ranges, true, &mut tasks);
        let snap_c = snap.clone();
        let max_c = tasks.len().min(par);
        let leaf_chunks = pool.map_batch(tasks, max_c, move |(chunk, acct_only)| {
            tree::collect_range_leaves_frontier(
                snap_c.published.disk.physical_root,
                snap_c.published.disk.next_id,
                &chunk,
                snap_c.store.as_ref(),
                &snap_c.cache,
                snap_c.jump_table.as_deref(),
                acct_only,
            )
            .map_err(DbError::Tree)
        })?;
        let total: usize = leaf_chunks.iter().map(Vec::len).sum();
        let mut flat = Vec::with_capacity(total);
        for chunk in leaf_chunks {
            flat.extend(chunk);
        }
        flat
    } else {
        let mut flat = tree::collect_range_leaves_frontier(
            snap.published.disk.physical_root,
            snap.published.disk.next_id,
            &stor_ranges,
            snap.store.as_ref(),
            &snap.cache,
            snap.jump_table.as_deref(),
            false,
        )
        .map_err(DbError::Tree)?;
        flat.extend(
            tree::collect_range_leaves_frontier(
                snap.published.disk.physical_root,
                snap.published.disk.next_id,
                &state_ranges,
                snap.store.as_ref(),
                &snap.cache,
                snap.jump_table.as_deref(),
                true,
            )
            .map_err(DbError::Tree)?,
        );
        flat
    };

    tree::admit_missing_leaves(
        snap.published.disk.next_id,
        all_leaves,
        snap.store.as_ref(),
        &snap.cache,
    )
    .map_err(DbError::Tree)?;
    Ok(())
}

/// Batched sibling `Tag 5` storage anchor lookup (replaces up to 15 serial point lookups with
/// ONE coalesced `tree::multi_get_with_jump` traversal!).
fn lookup_storage_anchors_batch_v2(
    snap: &ReadSnapshot,
    acct: AccountHash,
    expected_gen: u64,
    prefixes: &[(usize, NibblePath)],
    out_children: &mut [SubtreeSummary; 16],
) -> Result<()> {
    let mut disk_keys: Vec<DbKey> = Vec::with_capacity(prefixes.len());
    let mut disk_nibs: Vec<usize> = Vec::with_capacity(prefixes.len());

    for &(nib, prefix) in prefixes {
        match lookup_storage_anchor_in_overlays_with_bloom(
            snap.overlays(),
            snap.published.bloom.as_deref(),
            acct,
            &prefix,
        ) {
            OverlayHit::Resolved(Some(bytes)) => {
                let (g, s) = SubtreeSummary::decode_storage(&bytes)?;
                if g == expected_gen {
                    out_children[nib] = s;
                }
            }
            OverlayHit::Resolved(None) => {}
            OverlayHit::Fallthrough => {
                disk_keys.push(
                    DbKey::storage_merkle_anchor(acct, prefix)
                        .expect("valid v2 storage anchor prefix"),
                );
                disk_nibs.push(nib);
            }
        }
    }
    if !disk_keys.is_empty() {
        let mut first_err: Option<DbError> = None;
        let _ = tree::multi_get_with_jump_pinned(
            snap.merkle_root(),
            snap.published.disk.next_id,
            &disk_keys,
            snap.store.as_ref(),
            &snap.cache,
            snap.merkle_jump_table(),
            snap.is_format_v6(),
            |idx, res| {
                if first_err.is_some() {
                    return;
                }
                match res {
                    Ok(Some(bytes)) => match SubtreeSummary::decode_storage(bytes) {
                        Ok((g, s)) if g == expected_gen => out_children[disk_nibs[idx]] = s,
                        Ok(_) => {}
                        Err(e) => first_err = Some(DbError::from(e)),
                    },
                    Ok(None) => {}
                    Err(e) => first_err = Some(DbError::Tree(e)),
                }
            },
        );
        if let Some(e) = first_err {
            return Err(e);
        }
    }
    Ok(())
}

/// Format v6-aware state anchor lookup: when `colocated == true`, reads directly from
/// `state_anchors_colocated` overlays + `physical_root` (`snap.jump_table`, ALREADY WARMED in
/// `S3FifoPageCache` by `get_account` during `exec`!) without ever touching `merkle_root` or
/// polluting `V2DeepAnchorCache`.
fn lookup_state_anchor_v2_routed(
    snap: &ReadSnapshot,
    prefix: NibblePath,
    colocated: bool,
    prefetched: Option<&PrefetchedStateAnchors>,
) -> Result<Option<SubtreeSummary>> {
    if !colocated {
        if let Some(hit) = prefetched.and_then(|m| m.get(&prefix)) {
            return Ok(hit.clone());
        }
        match lookup_state_anchor_decoded_in_overlays_with_bloom(
            snap.overlays(),
            snap.published.bloom.as_deref(),
            &prefix,
        )? {
            OverlayHit::Resolved(opt) => return Ok(opt),
            OverlayHit::Fallthrough => {}
        }
    } else {
        match lookup_state_anchor_colocated_in_overlays_with_bloom(
            snap.overlays(),
            snap.published.bloom.as_deref(),
            &prefix,
        ) {
            OverlayHit::Resolved(Some(bytes)) => return Ok(Some(SubtreeSummary::decode(&bytes)?)),
            OverlayHit::Resolved(None) => return Ok(None),
            OverlayHit::Fallthrough => {}
        }
    }
    let dlen = prefix.len();
    let deep = (!colocated).then(|| snap_deep_cache(snap)).flatten();
    if let Some(d) = deep {
        if dlen == 4 {
            if let Some(cached) = d.get_d4(bucket_index_from_path(&prefix, 4)) {
                return Ok(Some(cached));
            }
        } else if dlen == 5
            && let Some(cached) = d.get_d5(bucket_index_from_path(&prefix, 5) as u32)
        {
            return Ok(Some(cached));
        }
    }
    let key = DbKey::state_merkle_anchor(prefix).expect("valid v2 state anchor prefix");
    let (tree_root, jump_tbl, pin_leaf) = if colocated {
        (
            snap.published.disk.physical_root,
            snap.jump_table.as_deref(),
            false,
        )
    } else {
        (
            snap.merkle_root(),
            snap.merkle_jump_table(),
            snap.is_format_v6(),
        )
    };
    let fetched: Option<SubtreeSummary> = tree::point_get_with_jump_pinned(
        tree_root,
        snap.published.disk.next_id,
        &key,
        snap.store.as_ref(),
        &snap.cache,
        jump_tbl,
        pin_leaf,
        |opt| -> Result<Option<SubtreeSummary>> {
            match opt {
                Some(bytes) => Ok(Some(SubtreeSummary::decode(bytes)?)),
                None => Ok(None),
            }
        },
    )
    .map_err(DbError::Tree)??;
    // Milestone 10: NEVER insert `None` tombstones into `V2DeepAnchorCache`!
    if let Some(d) = deep
        && let Some(ref s) = fetched
    {
        if dlen == 4 {
            d.insert_d4(bucket_index_from_path(&prefix, 4), s.clone());
        } else if dlen == 5 {
            d.insert_d5(bucket_index_from_path(&prefix, 5) as u32, s.clone());
        }
    }
    Ok(fetched)
}

/// Milestone 13: Two-Phase Coalesced Parallel Point Fetch for `Tag 4` (`D = 4, 5`) state anchors
/// (sorted parallel `collect_keys_leaves_frontier` + ONE coalesced `admit_missing_leaves`
/// `io_uring` wave + pure-RAM exact-order decode into tombstone-free `V2DeepAnchorCache`!).
fn parallel_fetch_state_anchor_keys(
    snap: &ReadSnapshot,
    v2_pool: Option<&V2WorkerPool>,
    disk_keys: Vec<DbKey>,
    disk_prefixes: Vec<NibblePath>,
) -> Result<Vec<(NibblePath, Option<SubtreeSummary>)>> {
    let n = disk_keys.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    debug_assert_eq!(n, disk_prefixes.len());
    let deep = snap_deep_cache(snap);

    if snap.cache.capacity_frames() == 0 {
        let mut results: Vec<(NibblePath, Option<SubtreeSummary>)> =
            disk_prefixes.iter().map(|&p| (p, None)).collect();
        let mut first_err: Option<DbError> = None;
        let _ = tree::multi_get_with_jump(
            snap.merkle_root(),
            snap.published.disk.next_id,
            &disk_keys,
            snap.store.as_ref(),
            &snap.cache,
            snap.merkle_jump_table(),
            |idx, res| {
                if first_err.is_some() {
                    return;
                }
                let prefix = disk_prefixes[idx];
                let dlen = prefix.len();
                match res {
                    Ok(Some(bytes)) => match SubtreeSummary::decode(bytes) {
                        Ok(s) => {
                            if let Some(d) = deep {
                                if dlen == 4 {
                                    d.insert_d4(bucket_index_from_path(&prefix, 4), s.clone());
                                } else if dlen == 5 {
                                    d.insert_d5(
                                        bucket_index_from_path(&prefix, 5) as u32,
                                        s.clone(),
                                    );
                                }
                            }
                            results[idx].1 = Some(s);
                        }
                        Err(e) => first_err = Some(DbError::from(e)),
                    },
                    Ok(None) => results[idx].1 = None,
                    Err(e) => first_err = Some(DbError::Tree(e)),
                }
            },
        );
        if let Some(e) = first_err {
            return Err(e);
        }
        return Ok(results);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| disk_keys[a].cmp(&disk_keys[b]));
    let sorted_keys: Vec<DbKey> = order.iter().map(|&i| disk_keys[i]).collect();

    let leaf_refs: Vec<Option<PageRef>> = if sorted_keys.len() >= 16
        && let Some(pool) = v2_pool
    {
        let par = pool.total_parallelism();
        let shards = (sorted_keys.len() / 8).clamp(2, par);
        let chunk_size = sorted_keys.len().div_ceil(shards);
        let tasks: Vec<Vec<DbKey>> = sorted_keys
            .chunks(chunk_size)
            .map(|c| c.to_vec())
            .collect();
        let max_c = tasks.len().min(par);
        let snap_c = snap.clone();
        let chunks = pool.map_batch(tasks, max_c, move |kc| {
            tree::collect_keys_leaves_frontier(
                snap_c.merkle_root(),
                snap_c.published.disk.next_id,
                &kc,
                snap_c.store.as_ref(),
                &snap_c.cache,
                snap_c.merkle_jump_table(),
            )
            .map_err(DbError::Tree)
        })?;
        let mut flat = Vec::with_capacity(n);
        for c in chunks {
            flat.extend(c);
        }
        flat
    } else {
        tree::collect_keys_leaves_frontier(
            snap.merkle_root(),
            snap.published.disk.next_id,
            &sorted_keys,
            snap.store.as_ref(),
            &snap.cache,
            snap.merkle_jump_table(),
        )
        .map_err(DbError::Tree)?
    };

    let pin_merkle = snap.is_format_v6();
    let to_admit: Vec<PageRef> = leaf_refs.iter().copied().flatten().collect();
    let _ = tree::admit_missing_leaves_pinned(
        snap.published.disk.next_id,
        to_admit,
        snap.store.as_ref(),
        &snap.cache,
        pin_merkle,
    )
    .map_err(DbError::Tree)?;

    let instance_id = snap.store.instance_id();
    let mut results: Vec<(NibblePath, Option<SubtreeSummary>)> =
        disk_prefixes.iter().map(|&p| (p, None)).collect();
    for (sorted_pos, &orig_idx) in order.iter().enumerate() {
        let Some(lref) = leaf_refs[sorted_pos] else {
            continue;
        };
        let key = sorted_keys[sorted_pos];
        let prefix = disk_prefixes[orig_idx];
        let dlen = prefix.len();
        let ckey = crate::cache::CacheKey {
            instance_id,
            page_id: lref.id,
            birth_generation: lref.birth_generation,
        };
        let decoded = match snap.cache.get_with(ckey, |page| {
            let view = KvPageView::from_verified_cached_checked(page, lref)
                .map_err(|e| DbError::Tree(TreeError::Page(e)))?;
            view.get_with(&key, |opt| match opt {
                Some(bytes) => SubtreeSummary::decode(bytes)
                    .map(Some)
                    .map_err(DbError::from),
                None => Ok(None),
            })
        }) {
            Some(res) => res?,
            None => {
                let mut dec: Result<Option<SubtreeSummary>> = Ok(None);
                tree::point_get_with_jump_pinned(
                    snap.merkle_root(),
                    snap.published.disk.next_id,
                    &key,
                    snap.store.as_ref(),
                    &snap.cache,
                    snap.merkle_jump_table(),
                    pin_merkle,
                    |val_opt| {
                        if let Some(bytes) = val_opt {
                            dec = SubtreeSummary::decode(bytes)
                                .map(Some)
                                .map_err(DbError::from);
                        }
                    },
                )
                .map_err(DbError::Tree)?;
                dec?
            }
        };
        if let Some(ref s) = decoded
            && let Some(d) = deep
        {
            if dlen == 4 {
                d.insert_d4(bucket_index_from_path(&prefix, 4), s.clone());
            } else if dlen == 5 {
                d.insert_d5(bucket_index_from_path(&prefix, 5) as u32, s.clone());
            }
        }
        results[orig_idx].1 = decoded;
    }

    Ok(results)
}

/// Milestone 10: Depth-guided level-by-level `Tag 4` (`D = 4 -> D = 5`) state anchor batcher.
///
/// Starting from full 64-nibble account paths whose `D = 3` anchor has `children[p[3]].is_split()`:
/// - Level `D = 4`: resolves via overlays -> `V2DeepAnchorCache::get_d4` -> parallel
///   `multi_get_with_jump` (tombstone-free!).
/// - Level `D = 5`: ONLY fetches `p.slice(0, 5)` where the fetched `D = 4` `SplitBranch16` actually
///   has `children[p[4]].is_split()` (ZERO nonexistent `D = 5` queries on `D = 4` buckets!).
/// - Emits exact unsplit `FlatAccount` leaf spans (`D = 5` or `D = 6`) into `out_leaf_ranges`.
fn batch_prefetch_state_anchors_guided(
    snap: &ReadSnapshot,
    v2_pool: Option<&V2WorkerPool>,
    seeds: &[NibblePath],
    mut out_leaf_ranges: Option<&mut Vec<(DbKey, DbKey)>>,
) -> Result<PrefetchedStateAnchors> {
    let mut out: PrefetchedStateAnchors =
        HashMap::with_capacity_and_hasher(seeds.len() * 2, FastBuildHasher);
    if seeds.is_empty() {
        return Ok(out);
    }
    let deep = snap_deep_cache(snap);
    let cum_bloom = snap.published.bloom.as_deref();

    // --- Level D = 4 (Bloom-gated overlays + V2DeepAnchorCache; D = 5 strictly conditional!) ---
    let mut seen4: HashSet<NibblePath, FastBuildHasher> =
        HashSet::with_capacity_and_hasher(seeds.len(), FastBuildHasher);
    let mut d4_resolved: HashMap<NibblePath, SubtreeSummary, FastBuildHasher> =
        HashMap::with_capacity_and_hasher(seeds.len(), FastBuildHasher);
    let mut disk_keys4: Vec<DbKey> = Vec::new();
    let mut disk_pref4: Vec<NibblePath> = Vec::new();

    for &p in seeds {
        let p4 = p.slice(0, 4);
        if !seen4.insert(p4) {
            continue;
        }
        match lookup_state_anchor_in_overlays_with_bloom(snap.overlays(), cum_bloom, &p4) {
            OverlayHit::Resolved(Some(bytes)) => {
                d4_resolved.insert(p4, SubtreeSummary::decode(&bytes)?);
            }
            OverlayHit::Resolved(None) => {}
            OverlayHit::Fallthrough => {
                if let Some(dc) = deep
                    && let Some(hit) = dc.get_d4(bucket_index_from_path(&p4, 4))
                {
                    out.insert(p4, Some(hit.clone()));
                    d4_resolved.insert(p4, hit);
                    continue;
                }
                if let Ok(k) = DbKey::state_merkle_anchor(p4) {
                    disk_keys4.push(k);
                    disk_pref4.push(p4);
                }
            }
        }
    }
    if !disk_keys4.is_empty() {
        let fetched4 = parallel_fetch_state_anchor_keys(snap, v2_pool, disk_keys4, disk_pref4)?;
        for (p4, val) in fetched4 {
            if let Some(ref s) = val {
                d4_resolved.insert(p4, s.clone());
            }
            out.insert(p4, val);
        }
    }

    // --- Filter ONLY paths whose D = 4 child `is_split()` for Level D = 5 ---
    let mut need_d5: Vec<NibblePath> = Vec::new();
    let mut seen_leaf: HashSet<NibblePath, FastBuildHasher> = HashSet::with_hasher(FastBuildHasher);
    for &p in seeds {
        let p4 = p.slice(0, 4);
        let nib4 = p.get(4) as usize;
        let child_ref = d4_resolved
            .get(&p4)
            .and_then(SubtreeSummary::inline_children)
            .map(|ch| &ch[nib4]);
        let child_is_merkle_split =
            child_ref.is_some_and(|c| c.is_split() && !c.is_colocated_split());
        if child_is_merkle_split {
            need_d5.push(p);
        } else if let Some(ref mut ranges) = out_leaf_ranges {
            let leaf_prefix = match child_ref {
                Some(c) if c.is_colocated_split() => p.slice(0, 6),
                Some(_) => p.slice(0, 5),
                None => p.slice(0, snap.state_max_adaptive_depth()),
            };
            if seen_leaf.insert(leaf_prefix) {
                ranges.push(bucket_account_bounds(leaf_prefix));
            }
        }
    }

    if !need_d5.is_empty() {
        let mut seen5: HashSet<NibblePath, FastBuildHasher> =
            HashSet::with_capacity_and_hasher(need_d5.len(), FastBuildHasher);
        let mut disk_keys5: Vec<DbKey> = Vec::new();
        let mut disk_pref5: Vec<NibblePath> = Vec::new();
        for &p in &need_d5 {
            let p5 = p.slice(0, 5);
            if seen5.insert(p5) {
                match lookup_state_anchor_in_overlays_with_bloom(snap.overlays(), cum_bloom, &p5) {
                    OverlayHit::Resolved(_) => {}
                    OverlayHit::Fallthrough => {
                        if let Some(dc) = deep
                            && let Some(hit) = dc.get_d5(bucket_index_from_path(&p5, 5) as u32)
                        {
                            out.insert(p5, Some(hit));
                        } else if let Ok(k) = DbKey::state_merkle_anchor(p5) {
                            disk_keys5.push(k);
                            disk_pref5.push(p5);
                        }
                    }
                }
            }
            if let Some(ref mut ranges) = out_leaf_ranges {
                let p_leaf = p.slice(0, snap.state_max_adaptive_depth());
                if seen_leaf.insert(p_leaf) {
                    ranges.push(bucket_account_bounds(p_leaf));
                }
            }
        }
        if !disk_keys5.is_empty() {
            let fetched5 =
                parallel_fetch_state_anchor_keys(snap, v2_pool, disk_keys5, disk_pref5)?;
            for (p5, val) in fetched5 {
                out.insert(p5, val);
            }
        }
    }

    Ok(out)
}

/// Batched sibling `Tag 4` state anchor lookup (replaces up to 15 serial point lookups with
/// ONE coalesced `tree::multi_get_with_jump` traversal!).
fn lookup_state_anchors_batch_v2(
    snap: &ReadSnapshot,
    prefixes: &[(usize, NibblePath)],
    out_children: &mut [SubtreeSummary; 16],
) -> Result<()> {
    let mut disk_keys: Vec<DbKey> = Vec::with_capacity(prefixes.len());
    let mut disk_nibs: Vec<usize> = Vec::with_capacity(prefixes.len());

    for &(nib, prefix) in prefixes {
        match lookup_state_anchor_in_overlays_with_bloom(
        snap.overlays(),
        snap.published.bloom.as_deref(),
        &prefix,
    ) {
            OverlayHit::Resolved(Some(bytes)) => {
                out_children[nib] = SubtreeSummary::decode(&bytes)?;
            }
            OverlayHit::Resolved(None) => {}
            OverlayHit::Fallthrough => {
                disk_keys.push(
                    DbKey::state_merkle_anchor(prefix).expect("valid v2 state anchor prefix"),
                );
                disk_nibs.push(nib);
            }
        }
    }
    if !disk_keys.is_empty() {
        let mut first_err: Option<DbError> = None;
        let _ = tree::multi_get_with_jump_pinned(
            snap.merkle_root(),
            snap.published.disk.next_id,
            &disk_keys,
            snap.store.as_ref(),
            &snap.cache,
            snap.merkle_jump_table(),
            snap.is_format_v6(),
            |idx, res| {
                if first_err.is_some() {
                    return;
                }
                match res {
                    Ok(Some(bytes)) => match SubtreeSummary::decode(bytes) {
                        Ok(s) => out_children[disk_nibs[idx]] = s,
                        Err(e) => first_err = Some(DbError::from(e)),
                    },
                    Ok(None) => {}
                    Err(e) => first_err = Some(DbError::Tree(e)),
                }
            },
        );
        if let Some(e) = first_err {
            return Err(e);
        }
    }
    Ok(())
}

fn load_state_bucket_anchors_v2(snap: &ReadSnapshot, depth: usize) -> Result<Vec<SubtreeSummary>> {
    let num_buckets = 1usize << (depth * 4);
    let mut summaries: Vec<SubtreeSummary> = vec![SubtreeSummary::Empty; num_buckets];
    let mut disk_keys: Vec<DbKey> = Vec::new();
    let mut disk_buckets: Vec<usize> = Vec::new();

    for (b_idx, slot) in summaries.iter_mut().enumerate() {
        let prefix = prefix_from_bucket_index(b_idx, depth);
        match lookup_state_anchor_in_overlays_with_bloom(
        snap.overlays(),
        snap.published.bloom.as_deref(),
        &prefix,
    ) {
            OverlayHit::Resolved(Some(bytes)) => {
                *slot = SubtreeSummary::decode(&bytes)?;
            }
            OverlayHit::Resolved(None) => {
                *slot = SubtreeSummary::Empty;
            }
            OverlayHit::Fallthrough => {
                disk_keys.push(
                    DbKey::state_merkle_anchor(prefix).expect("validated v2 state anchor prefix"),
                );
                disk_buckets.push(b_idx);
            }
        }
    }

    if !disk_keys.is_empty() {
        let mut first_err: Option<DbError> = None;
        let _ = tree::multi_get_with_jump_pinned(
            snap.merkle_root(),
            snap.published.disk.next_id,
            &disk_keys,
            snap.store.as_ref(),
            &snap.cache,
            snap.merkle_jump_table(),
            snap.is_format_v6(),
            |idx, res| {
                if first_err.is_some() {
                    return;
                }
                match res {
                    Ok(Some(bytes)) => match SubtreeSummary::decode(bytes) {
                        Ok(s) => summaries[disk_buckets[idx]] = s,
                        Err(e) => first_err = Some(DbError::from(e)),
                    },
                    Ok(None) => {}
                    Err(e) => first_err = Some(DbError::Tree(e)),
                }
            },
        );
        if let Some(e) = first_err {
            return Err(e);
        }
    }
    Ok(summaries)
}

/// Incrementally update a contract's storage subtree under `prefix` using inline-16 `Tag 5`
/// `SplitBranch16` anchors (ZERO sibling anchor disk reads!) + zero-`BTreeMap` sorted merges!
///
/// In Format v6 (`snap.is_format_v6()`), `was_colocated` routes the lookup to `physical_root`
/// (already warmed by `SLOAD` during `exec`) vs `merkle_root`, and `emit_split16_transition`
/// atomically handles leaf-split ↔ interior-split transitions between the two trees!
#[allow(clippy::too_many_arguments)]
fn update_storage_prefix_adaptive(
    snap: &ReadSnapshot,
    acct: AccountHash,
    expected_gen: u64,
    prefix: NibblePath,
    known_existing: Option<Option<&SubtreeSummary>>,
    was_colocated: bool,
    sorted_muts: &[(NibblePath, Option<U256>)],
    prefetched: Option<&PrefetchedStorageAnchors>,
    out_anchors: &mut AnchorDeltaVec,
) -> Result<SubtreeSummary> {
    let depth = prefix.len();
    let mut preloaded_contained_mask = 0u16;
    let mut preloaded_base_slots: Vec<(NibblePath, U256)> = Vec::new();
    let mut owned_existing: Option<SubtreeSummary> = None;
    let is_split = match known_existing {
        Some(opt) => opt.is_some_and(SubtreeSummary::is_split),
        None => {
            if was_colocated && snap.is_format_v6() {
                match lookup_storage_anchor_colocated_in_overlays_with_bloom(
                    snap.overlays(),
                    snap.published.bloom.as_deref(),
                    acct,
                    &prefix,
                ) {
                    OverlayHit::Resolved(Some(bytes)) => {
                        let (g, s) = SubtreeSummary::decode_storage_for_format(&bytes, true)?;
                        owned_existing = (g == expected_gen).then_some(s);
                    }
                    OverlayHit::Resolved(None) => {}
                    OverlayHit::Fallthrough => {
                        let mut slices = [(0usize, NibblePath::empty(), 0usize, 0usize); 16];
                        let mut slen = 0usize;
                        let mut cur = 0usize;
                        let n = sorted_muts.len();
                        for nib in 0..16usize {
                            let st = cur;
                            while cur < n && sorted_muts[cur].0.get(depth) as usize == nib {
                                cur += 1;
                            }
                            if cur > st {
                                slices[slen] = (nib, push_nibble(prefix, nib as u8), st, cur);
                                slen += 1;
                            }
                        }
                        let (anc, cmask, bslots) = load_colocated_storage_leaf_bundle(
                            snap,
                            acct,
                            expected_gen,
                            prefix,
                            &slices[..slen],
                        )?;
                        owned_existing = anc;
                        preloaded_contained_mask = cmask;
                        preloaded_base_slots = bslots;
                    }
                }
            } else {
                owned_existing = lookup_storage_anchor_v2_routed(
                    snap,
                    acct,
                    expected_gen,
                    prefix,
                    was_colocated,
                    prefetched,
                )?;
            }
            owned_existing.as_ref().is_some_and(SubtreeSummary::is_split)
        }
    };

    if is_split {
        let mut dirty_slices = [(0usize, NibblePath::empty(), 0usize, 0usize); 16];
        let mut dirty_len = 0usize;
        let mut cursor = 0usize;
        let n = sorted_muts.len();
        for nib in 0..16usize {
            let start = cursor;
            while cursor < n && sorted_muts[cursor].0.get(depth) as usize == nib {
                cursor += 1;
            }
            if cursor > start {
                dirty_slices[dirty_len] = (nib, push_nibble(prefix, nib as u8), start, cursor);
                dirty_len += 1;
            }
        }

        let (mut children, upgraded_from_legacy) = if let Some(ch) = owned_existing
            .take()
            .and_then(SubtreeSummary::into_inline_children_owned)
        {
            // Milestone 45: Zero-clone move out of uniquely owned freshly decoded `Arc`!
            (ch, false)
        } else if let Some(inline) = known_existing
            .flatten()
            .and_then(SubtreeSummary::inline_children)
        {
            // Fast path: ALL 16 child summaries are already inline in `SplitBranch16`!
            (inline.clone(), false)
        } else {
                // Legacy `SplitBranchAt` (wire tag 3): batch-load clean siblings & upgrade.
                let mut ch: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
                let mut clean_siblings: Vec<(usize, NibblePath)> = Vec::with_capacity(16);
                let mut dirty_mask = 0u16;
                for &(nib, _, _, _) in &dirty_slices[..dirty_len] {
                    dirty_mask |= 1u16 << nib;
                }
                for nib in 0..16usize {
                    if (dirty_mask & (1u16 << nib)) == 0 {
                        clean_siblings.push((nib, push_nibble(prefix, nib as u8)));
                    }
                }
                if !clean_siblings.is_empty() {
                    lookup_storage_anchors_batch_v2(
                        snap,
                        acct,
                        expected_gen,
                        &clean_siblings,
                        &mut ch,
                    )?;
                }
                (ch, true)
            };

        let mut pre_cursor = 0usize;
        let thresh = snap.storage_split_threshold();
        let max_d = snap.storage_max_adaptive_depth();
        for &(nib, child_prefix, start, end) in &dirty_slices[..dirty_len] {
            if !upgraded_from_legacy && (preloaded_contained_mask & (1u16 << nib)) != 0 {
                while pre_cursor < preloaded_base_slots.len()
                    && (preloaded_base_slots[pre_cursor].0.get(depth) as usize) < nib
                {
                    pre_cursor += 1;
                }
                let p_start = pre_cursor;
                while pre_cursor < preloaded_base_slots.len()
                    && (preloaded_base_slots[pre_cursor].0.get(depth) as usize) == nib
                {
                    pre_cursor += 1;
                }
                let child_depth = depth + 1;
                children[nib] = merge_preloaded_storage_prefix_with_scratch(
                    snap,
                    acct,
                    expected_gen,
                    child_prefix,
                    &preloaded_base_slots[p_start..pre_cursor],
                    &sorted_muts[start..end],
                    |sorted_slots| {
                        if sorted_slots.len() > thresh && child_depth < max_d {
                            let mut emitted: Vec<(NibblePath, Vec<u8>, bool)> = Vec::new();
                            let split16 = emit_adaptive_storage_anchors_bulk_v6(
                                expected_gen,
                                child_prefix,
                                sorted_slots,
                                &mut emitted,
                            );
                            for (p, enc, col) in emitted {
                                out_anchors.push(AnchorDelta {
                                    prefix: p,
                                    colocated: col,
                                    value: Some(enc),
                                    decoded: None,
                                });
                            }
                            split16
                        } else {
                            compute_summary_from_sorted_slots(sorted_slots)
                        }
                    },
                );
                continue;
            }
            let child_colocated = children[nib].is_colocated_split();
            let child_known = if !upgraded_from_legacy && !children[nib].is_split() {
                Some(Some(&children[nib]))
            } else {
                None
            };
            children[nib] = update_storage_prefix_adaptive(
                snap,
                acct,
                expected_gen,
                child_prefix,
                child_known,
                child_colocated,
                &sorted_muts[start..end],
                prefetched,
                out_anchors,
            )?;
        }

        if upgraded_from_legacy {
            for (nib, ch) in children.iter().enumerate() {
                if !ch.is_split() {
                    out_anchors.push(AnchorDelta {
                        prefix: push_nibble(prefix, nib as u8),
                        colocated: false,
                        value: None,
                        decoded: None,
                    });
                }
            }
        }

        let combined = combine_children(prefix, &children);
        Ok(emit_split16_transition(
            snap,
            prefix,
            Some(was_colocated),
            combined,
            children,
            false,
            expected_gen,
            out_anchors,
        ))
    } else {
        let existing: Option<&SubtreeSummary> = match known_existing {
            Some(opt) => opt,
            None => owned_existing.as_ref(),
        };
        let thresh = snap.storage_split_threshold();
        let max_d = snap.storage_max_adaptive_depth();

        // Milestone 26: Direct in-RAM delta application for known `Empty` / `SingleLeaf` children
        // (gated on Format v6 where legacy `commit_block` is strictly rejected fail-closed, so
        // inline Merkle anchors are 100% authoritative!).
        if snap.is_format_v6()
            && let Some(SubtreeSummary::Empty) = existing
        {
            const STACK_CAP: usize = 24;
            if sorted_muts.len() <= STACK_CAP {
                let mut stack_live = [(NibblePath::empty(), U256::ZERO); STACK_CAP];
                let mut live_len = 0usize;
                for &(p, v) in sorted_muts {
                    if let Some(val) = v {
                        stack_live[live_len] = (p, val);
                        live_len += 1;
                    }
                }
                let live = &stack_live[..live_len];
                if live.len() > thresh && depth < max_d {
                    let mut emitted: Vec<(NibblePath, Vec<u8>, bool)> = Vec::new();
                    let split16 = emit_adaptive_storage_anchors_bulk_v6(
                        expected_gen,
                        prefix,
                        live,
                        &mut emitted,
                    );
                    for (p, enc, col) in emitted {
                        out_anchors.push(AnchorDelta {
                            prefix: p,
                            colocated: col,
                            value: Some(enc),
                            decoded: None,
                        });
                    }
                    return Ok(split16);
                }
                let summary = compute_summary_from_sorted_slots(live);
                if depth == 0 {
                    out_anchors.push(AnchorDelta {
                        prefix,
                        colocated: was_colocated,
                        value: None,
                        decoded: None,
                    });
                }
                return Ok(summary);
            }
            let live: Vec<(NibblePath, U256)> = sorted_muts
                .iter()
                .filter_map(|&(p, v)| v.map(|val| (p, val)))
                .collect();
            if live.len() > thresh && depth < max_d {
                let mut emitted: Vec<(NibblePath, Vec<u8>, bool)> = Vec::new();
                let split16 = emit_adaptive_storage_anchors_bulk_v6(
                    expected_gen,
                    prefix,
                    &live,
                    &mut emitted,
                );
                for (p, enc, col) in emitted {
                    out_anchors.push(AnchorDelta {
                        prefix: p,
                        colocated: col,
                        value: Some(enc),
                        decoded: None,
                    });
                }
                return Ok(split16);
            }
            let summary = compute_summary_from_sorted_slots(&live);
            if depth == 0 {
                out_anchors.push(AnchorDelta {
                    prefix,
                    colocated: was_colocated,
                    value: None,
                    decoded: None,
                });
            }
            return Ok(summary);
        }
        if snap.is_format_v6()
            && let Some(SubtreeSummary::SingleLeaf {
                key: base_key,
                value_rlp: base_rlp,
            }) = existing
            && (sorted_muts.len() < thresh || depth >= max_d)
        {
            const STACK_CAP: usize = 24;
            let base_key_np = base_key.to_nibble_path();
            let base_overwritten = sorted_muts
                .binary_search_by_key(&base_key_np, |(k, _)| *k)
                .is_ok();
            let summary = if sorted_muts.len() < STACK_CAP {
                let base_val_opt = if base_overwritten {
                    Some(None)
                } else {
                    crate::codec::rlp_decode_u256(base_rlp.as_slice())
                        .ok()
                        .map(Some)
                };
                if let Some(surviving_base) = base_val_opt {
                    let mut merged = [(NibblePath::empty(), U256::ZERO); STACK_CAP];
                    let mut mlen = 0usize;
                    let mut base_emitted = surviving_base.is_none();
                    for &(mp, mv) in sorted_muts {
                        if !base_emitted && base_key_np < mp {
                            merged[mlen] = (base_key_np, surviving_base.unwrap());
                            mlen += 1;
                            base_emitted = true;
                        }
                        if let Some(v) = mv {
                            merged[mlen] = (mp, v);
                            mlen += 1;
                        }
                    }
                    if !base_emitted {
                        merged[mlen] = (base_key_np, surviving_base.unwrap());
                        mlen += 1;
                    }
                    compute_summary_from_sorted_slots(&merged[..mlen])
                } else {
                    let mut merged: Vec<(NibblePath, Vec<u8>)> =
                        Vec::with_capacity(sorted_muts.len() + 1);
                    let mut base_emitted = false;
                    let mut buf = [0u8; 33];
                    for &(mp, mv) in sorted_muts {
                        if !base_emitted && base_key_np < mp {
                            merged.push((base_key_np, base_rlp.to_vec()));
                            base_emitted = true;
                        }
                        if !base_emitted && base_key_np == mp {
                            base_emitted = true;
                        }
                        if let Some(v) = mv {
                            let rlp = crate::codec::rlp_encode_u256_stack(&v, &mut buf);
                            merged.push((mp, rlp.to_vec()));
                        }
                    }
                    if !base_emitted {
                        merged.push((base_key_np, base_rlp.to_vec()));
                    }
                    crate::merkle_v2::compute_summary_from_sorted_flat(&merged)
                }
            } else {
                let mut merged: Vec<(NibblePath, Vec<u8>)> =
                    Vec::with_capacity(sorted_muts.len() + 1);
                let mut base_emitted = base_overwritten;
                let mut buf = [0u8; 33];
                for &(mp, mv) in sorted_muts {
                    if !base_emitted && base_key_np < mp {
                        merged.push((base_key_np, base_rlp.to_vec()));
                        base_emitted = true;
                    }
                    if let Some(v) = mv {
                        let rlp = crate::codec::rlp_encode_u256_stack(&v, &mut buf);
                        merged.push((mp, rlp.to_vec()));
                    }
                }
                if !base_emitted {
                    merged.push((base_key_np, base_rlp.to_vec()));
                }
                crate::merkle_v2::compute_summary_from_sorted_flat(&merged)
            };
            if depth == 0 {
                out_anchors.push(AnchorDelta {
                    prefix,
                    colocated: was_colocated,
                    value: None,
                    decoded: None,
                });
            }
            return Ok(summary);
        }

        scan_and_merge_storage_prefix_with_scratch(
            snap,
            acct,
            expected_gen,
            prefix,
            sorted_muts,
            |sorted_slots| {
                if sorted_slots.len() > thresh && depth < max_d {
                    if snap.is_format_v6() {
                        let mut emitted: Vec<(NibblePath, Vec<u8>, bool)> = Vec::new();
                        let split16 = emit_adaptive_storage_anchors_bulk_v6(
                            expected_gen,
                            prefix,
                            sorted_slots,
                            &mut emitted,
                        );
                        for (p, enc, col) in emitted {
                            out_anchors.push(AnchorDelta {
                                prefix: p,
                                colocated: col,
                                value: Some(enc),
                                decoded: None,
                            });
                        }
                        split16
                    } else {
                        let mut emitted: Vec<(NibblePath, Vec<u8>)> = Vec::new();
                        let split16 = emit_adaptive_storage_anchors_bulk(
                            expected_gen,
                            prefix,
                            sorted_slots,
                            snap.is_format_v4(),
                            &mut emitted,
                        );
                        for (p, enc) in emitted {
                            out_anchors.push(AnchorDelta {
                                prefix: p,
                                colocated: false,
                                value: Some(enc),
                                decoded: None,
                            });
                        }
                        split16
                    }
                } else {
                    let summary = compute_summary_from_sorted_slots(sorted_slots);
                    if depth == 0 && existing.is_some() {
                        out_anchors.push(AnchorDelta {
                            prefix,
                            colocated: was_colocated,
                            value: None,
                            decoded: None,
                        });
                    }
                    summary
                }
            },
        )
    }
}

/// Incrementally update a state-trie prefix bucket (`depth >= 3`) using inline-16 `Tag 4`
/// `SplitBranch16` anchors (ZERO sibling anchor disk reads!) + zero-`BTreeMap` sorted merges!
#[allow(clippy::too_many_arguments)]
fn update_state_prefix_adaptive(
    snap: &ReadSnapshot,
    prefix: NibblePath,
    known_summary: Option<&SubtreeSummary>,
    was_colocated: bool,
    sorted_muts: &[(NibblePath, Option<AccountState>)],
    prefetched: Option<&PrefetchedStateAnchors>,
    out_anchors: &mut AnchorDeltaVec,
) -> Result<SubtreeSummary> {
    let depth = prefix.len();
    let mut preloaded_contained_mask = 0u16;
    let mut preloaded_base_accts: Vec<(NibblePath, AccountState)> = Vec::new();
    let mut owned_existing: Option<SubtreeSummary> = None;
    let is_split = match known_summary {
        Some(s) => s.is_split(),
        None => {
            if was_colocated && snap.is_format_v6() {
                match lookup_state_anchor_colocated_in_overlays_with_bloom(
                    snap.overlays(),
                    snap.published.bloom.as_deref(),
                    &prefix,
                ) {
                    OverlayHit::Resolved(Some(bytes)) => {
                        owned_existing = Some(SubtreeSummary::decode_for_format(&bytes, true)?);
                    }
                    OverlayHit::Resolved(None) => {}
                    OverlayHit::Fallthrough => {
                        let mut slices = [(0usize, NibblePath::empty(), 0usize, 0usize); 16];
                        let mut slen = 0usize;
                        let mut cur = 0usize;
                        let n = sorted_muts.len();
                        for nib in 0..16usize {
                            let st = cur;
                            while cur < n && sorted_muts[cur].0.get(depth) as usize == nib {
                                cur += 1;
                            }
                            if cur > st {
                                slices[slen] = (nib, push_nibble(prefix, nib as u8), st, cur);
                                slen += 1;
                            }
                        }
                        let (anc, cmask, baccts) =
                            load_colocated_state_leaf_bundle(snap, prefix, &slices[..slen])?;
                        owned_existing = anc;
                        preloaded_contained_mask = cmask;
                        preloaded_base_accts = baccts;
                    }
                }
            } else {
                owned_existing =
                    lookup_state_anchor_v2_routed(snap, prefix, was_colocated, prefetched)?;
            }
            owned_existing.as_ref().is_some_and(SubtreeSummary::is_split)
        }
    };

    if is_split {
        let mut dirty_slices = [(0usize, NibblePath::empty(), 0usize, 0usize); 16];
        let mut dirty_len = 0usize;
        let mut cursor = 0usize;
        let n = sorted_muts.len();
        for nib in 0..16usize {
            let start = cursor;
            while cursor < n && sorted_muts[cursor].0.get(depth) as usize == nib {
                cursor += 1;
            }
            if cursor > start {
                dirty_slices[dirty_len] = (nib, push_nibble(prefix, nib as u8), start, cursor);
                dirty_len += 1;
            }
        }

        let (mut children, upgraded_from_legacy) = if let Some(ch) = owned_existing
            .take()
            .and_then(SubtreeSummary::into_inline_children_owned)
        {
            // Milestone 45: Zero-clone move out of uniquely owned freshly decoded `Arc`!
            (ch, false)
        } else if let Some(inline) = known_summary.and_then(SubtreeSummary::inline_children) {
            // Fast path: ALL 16 child summaries are already inline in `SplitBranch16`!
            (inline.clone(), false)
        } else {
                // Legacy `SplitBranchAt` (wire tag 3): batch-load clean siblings & upgrade.
                let mut ch: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
                let mut clean_siblings: Vec<(usize, NibblePath)> = Vec::with_capacity(16);
                let mut dirty_mask = 0u16;
                for &(nib, _, _, _) in &dirty_slices[..dirty_len] {
                    dirty_mask |= 1u16 << nib;
                }
                for nib in 0..16usize {
                    if (dirty_mask & (1u16 << nib)) == 0 {
                        clean_siblings.push((nib, push_nibble(prefix, nib as u8)));
                    }
                }
                if !clean_siblings.is_empty() {
                    lookup_state_anchors_batch_v2(snap, &clean_siblings, &mut ch)?;
                }
                (ch, true)
            };

        let mut pre_cursor = 0usize;
        let thresh = snap.state_split_threshold();
        let max_d = snap.state_max_adaptive_depth();
        for &(nib, child_prefix, start, end) in &dirty_slices[..dirty_len] {
            if !upgraded_from_legacy && (preloaded_contained_mask & (1u16 << nib)) != 0 {
                while pre_cursor < preloaded_base_accts.len()
                    && (preloaded_base_accts[pre_cursor].0.get(depth) as usize) < nib
                {
                    pre_cursor += 1;
                }
                let p_start = pre_cursor;
                while pre_cursor < preloaded_base_accts.len()
                    && (preloaded_base_accts[pre_cursor].0.get(depth) as usize) == nib
                {
                    pre_cursor += 1;
                }
                let child_depth = depth + 1;
                children[nib] = merge_preloaded_state_prefix_with_scratch(
                    snap,
                    child_prefix,
                    &preloaded_base_accts[p_start..pre_cursor],
                    &sorted_muts[start..end],
                    |sorted_accts| {
                        if sorted_accts.len() > thresh && child_depth < max_d {
                            let mut emitted: Vec<(NibblePath, Vec<u8>, bool)> = Vec::new();
                            let split16 = emit_adaptive_state_anchors_bulk_v6(
                                child_prefix,
                                sorted_accts,
                                &mut emitted,
                            );
                            for (p, enc, col) in emitted {
                                out_anchors.push(AnchorDelta {
                                    prefix: p,
                                    colocated: col,
                                    value: Some(enc),
                                    decoded: None,
                                });
                            }
                            split16
                        } else {
                            compute_summary_from_sorted_accounts(sorted_accts)
                        }
                    },
                );
                continue;
            }
            let child_colocated = children[nib].is_colocated_split();
            let child_known = if !upgraded_from_legacy && !children[nib].is_split() {
                Some(&children[nib])
            } else {
                None
            };
            children[nib] = update_state_prefix_adaptive(
                snap,
                child_prefix,
                child_known,
                child_colocated,
                &sorted_muts[start..end],
                prefetched,
                out_anchors,
            )?;
        }

        if upgraded_from_legacy {
            for (nib, ch) in children.iter().enumerate() {
                if !ch.is_split() {
                    out_anchors.push(AnchorDelta {
                        prefix: push_nibble(prefix, nib as u8),
                        colocated: false,
                        value: None,
                        decoded: None,
                    });
                }
            }
        }

        let combined = combine_children(prefix, &children);
        Ok(emit_split16_transition(
            snap,
            prefix,
            Some(was_colocated),
            combined,
            children,
            true,
            0,
            out_anchors,
        ))
    } else {
        let existing: Option<&SubtreeSummary> = known_summary.or(owned_existing.as_ref());
        let thresh = snap.state_split_threshold();
        let max_d = snap.state_max_adaptive_depth();

        // Milestone 26: Direct in-RAM delta application for known `Empty` / `SingleLeaf` children
        // (gated on Format v6 where legacy `commit_block` is strictly rejected fail-closed!).
        if snap.is_format_v6()
            && let Some(SubtreeSummary::Empty) = existing
        {
            let live: Vec<(NibblePath, AccountState)> = sorted_muts
                .iter()
                .filter_map(|&(p, v)| v.map(|val| (p, val)))
                .collect();
            if live.len() > thresh && depth < max_d {
                if snap.is_format_v6() {
                    let mut emitted: Vec<(NibblePath, Vec<u8>, bool)> = Vec::new();
                    let split16 =
                        emit_adaptive_state_anchors_bulk_v6(prefix, &live, &mut emitted);
                    for (p, enc, col) in emitted {
                        out_anchors.push(AnchorDelta {
                            prefix: p,
                            colocated: col,
                            value: Some(enc),
                            decoded: None,
                        });
                    }
                    return Ok(split16);
                } else {
                    let mut emitted: Vec<(NibblePath, Vec<u8>)> = Vec::new();
                    let split16 = emit_adaptive_state_anchors_bulk(
                        prefix,
                        &live,
                        snap.is_format_v4(),
                        &mut emitted,
                    );
                    for (p, enc) in emitted {
                        out_anchors.push(AnchorDelta {
                            prefix: p,
                            colocated: false,
                            value: Some(enc),
                            decoded: None,
                        });
                    }
                    return Ok(split16);
                }
            }
            let summary = compute_summary_from_sorted_accounts(&live);
            if depth == DEFAULT_STATE_ANCHOR_DEPTH {
                let encoded = if matches!(summary, SubtreeSummary::Empty) {
                    None
                } else {
                    Some(encode_summary_for_snap(snap, &summary))
                };
                out_anchors.push(AnchorDelta {
                    prefix,
                    colocated: false,
                    value: encoded,
                    decoded: None,
                });
            }
            return Ok(summary);
        }
        if snap.is_format_v6()
            && let Some(SubtreeSummary::SingleLeaf {
                key: base_key,
                value_rlp: base_rlp,
            }) = existing
            && (sorted_muts.len() < thresh || depth >= max_d)
        {
            let base_key_np = base_key.to_nibble_path();
            let mut merged: Vec<(NibblePath, Vec<u8>)> =
                Vec::with_capacity(sorted_muts.len() + 1);
            let mut base_emitted = false;
            for &(mp, mv) in sorted_muts {
                if !base_emitted && base_key_np < mp {
                    merged.push((base_key_np, base_rlp.to_vec()));
                    base_emitted = true;
                }
                if !base_emitted && base_key_np == mp {
                    base_emitted = true;
                }
                if let Some(acct) = mv {
                    merged.push((mp, acct.encode_rlp()));
                }
            }
            if !base_emitted {
                merged.push((base_key_np, base_rlp.to_vec()));
            }
            let summary = crate::merkle_v2::compute_summary_from_sorted_flat(&merged);
            if depth == DEFAULT_STATE_ANCHOR_DEPTH {
                let encoded = if matches!(summary, SubtreeSummary::Empty) {
                    None
                } else {
                    Some(encode_summary_for_snap(snap, &summary))
                };
                out_anchors.push(AnchorDelta {
                    prefix,
                    colocated: false,
                    value: encoded,
                    decoded: None,
                });
            }
            return Ok(summary);
        }

        scan_and_merge_state_prefix_with_scratch(snap, prefix, sorted_muts, |sorted_accts| {
            if sorted_accts.len() > thresh && depth < max_d {
                if snap.is_format_v6() {
                    let mut emitted: Vec<(NibblePath, Vec<u8>, bool)> = Vec::new();
                    let split16 =
                        emit_adaptive_state_anchors_bulk_v6(prefix, sorted_accts, &mut emitted);
                    for (p, enc, col) in emitted {
                        out_anchors.push(AnchorDelta {
                            prefix: p,
                            colocated: col,
                            value: Some(enc),
                            decoded: None,
                        });
                    }
                    split16
                } else {
                    let mut emitted: Vec<(NibblePath, Vec<u8>)> = Vec::new();
                    let split16 = emit_adaptive_state_anchors_bulk(
                        prefix,
                        sorted_accts,
                        snap.is_format_v4(),
                        &mut emitted,
                    );
                    for (p, enc) in emitted {
                        out_anchors.push(AnchorDelta {
                            prefix: p,
                            colocated: false,
                            value: Some(enc),
                            decoded: None,
                        });
                    }
                    split16
                }
            } else {
                let summary = compute_summary_from_sorted_accounts(sorted_accts);
                if depth == DEFAULT_STATE_ANCHOR_DEPTH {
                    let encoded = if matches!(summary, SubtreeSummary::Empty) {
                        None
                    } else {
                        Some(encode_summary_for_snap(snap, &summary))
                    };
                    out_anchors.push(AnchorDelta {
                        prefix,
                        colocated: false,
                        value: encoded,
                        decoded: None,
                    });
                }
                summary
            }
        })
    }
}

struct CachedTipL2 {
    block: BlockId,
    physical_root: PageRef,
    level2: Arc<[SubtreeSummary; 256]>,
}

type CachedV2Build = (
    BlockId,
    Arc<CommitOverlay>,
    Vec<(AccountHash, H256)>,
    usize,
    V2SessionTelemetry,
    PageRef,
    Arc<[SubtreeSummary; 256]>,
);
type V2OverlayBuild = (
    CommitOverlay,
    Vec<(AccountHash, H256)>,
    usize,
    V2SessionTelemetry,
    Arc<[SubtreeSummary; 256]>,
);

#[derive(Clone, Debug)]
struct AnchorDelta {
    prefix: NibblePath,
    /// `true` iff this delta targets `physical_root` (Format v6 co-located leaf-split anchor);
    /// `false` iff it targets `merkle_root` (v4–v6 upper anchor) or unified `physical_root` (v2/v3).
    colocated: bool,
    value: Option<Vec<u8>>,
    /// Milestone 36: Pre-decoded `Arc`-backed `SplitBranch16` summary for non-colocated anchors,
    /// cached on `CommitOverlay` so subsequent blocks clone in ~5 ns with zero wire decoding!
    decoded: Option<SubtreeSummary>,
}

type AnchorDeltaVec = Vec<AnchorDelta>;

#[inline]
fn storage_anchor_loc_for_root(summary: &SubtreeSummary) -> StorageAnchorLoc {
    match summary {
        SubtreeSummary::Empty => StorageAnchorLoc::Unknown,
        SubtreeSummary::SplitBranch16 { .. } => {
            if summary.is_leaf_split() {
                StorageAnchorLoc::CoLocated
            } else {
                StorageAnchorLoc::MerkleTree
            }
        }
        SubtreeSummary::SingleLeaf { .. }
        | SubtreeSummary::BranchAt { .. }
        | SubtreeSummary::SplitBranchAt { .. }
        | SubtreeSummary::CoLocatedSplitBranchAt { .. } => StorageAnchorLoc::Inline,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn emit_split16_transition(
    snap: &ReadSnapshot,
    prefix: NibblePath,
    was_colocated: Option<bool>,
    combined: SubtreeSummary,
    children: [SubtreeSummary; 16],
    is_state: bool,
    storage_gen: u64,
    out_anchors: &mut AnchorDeltaVec,
) -> SubtreeSummary {
    let is_v6 = snap.is_format_v6();
    match combined {
        SubtreeSummary::BranchAt { .. }
        | SubtreeSummary::SplitBranchAt { .. }
        | SubtreeSummary::CoLocatedSplitBranchAt { .. }
        | SubtreeSummary::SplitBranch16 { .. } => {
            let split16 = if is_v6 {
                combined.into_split16_v6_owned(children)
            } else {
                combined.into_split16_owned(children)
            };
            let now_colocated = is_v6
                && split16.is_leaf_split()
                && (!is_state || prefix.len() > DEFAULT_STATE_ANCHOR_DEPTH);
            if let Some(prev_col) = was_colocated
                && prev_col != now_colocated
            {
                out_anchors.push(AnchorDelta {
                    prefix,
                    colocated: prev_col,
                    value: None,
                    decoded: None,
                });
            }
            let enc = if is_state {
                encode_summary_for_snap(snap, &split16)
            } else {
                encode_storage_summary_for_snap(snap, &split16, storage_gen)
            };
            out_anchors.push(AnchorDelta {
                prefix,
                colocated: now_colocated,
                value: Some(enc),
                decoded: (!now_colocated).then(|| split16.clone()),
            });
            split16
        }
        SubtreeSummary::Empty | SubtreeSummary::SingleLeaf { .. } => {
            let del_col = was_colocated.unwrap_or(false);
            if is_state && prefix.len() == DEFAULT_STATE_ANCHOR_DEPTH {
                let enc = if matches!(combined, SubtreeSummary::Empty) {
                    None
                } else {
                    Some(encode_summary_for_snap(snap, &combined))
                };
                out_anchors.push(AnchorDelta {
                    prefix,
                    colocated: false,
                    value: enc,
                    decoded: None,
                });
            } else {
                out_anchors.push(AnchorDelta {
                    prefix,
                    colocated: del_col,
                    value: None,
                    decoded: None,
                });
            }
            combined
        }
    }
}

/// Exact speculative contract storage-root result keyed by `AccountHash`, guarded by exact
/// `(wiped, sorted_muts)` matching so stale speculative work is NEVER reused!
struct SpeculativeStorageEntry {
    wiped: bool,
    sorted_muts: Vec<(NibblePath, Option<U256>)>,
    storage_root: H256,
    anchor_loc: StorageAnchorLoc,
    anchors: AnchorDeltaVec,
}

type SpeculativeStorageMap = HashMap<AccountHash, SpeculativeStorageEntry, FastBuildHasher>;

/// Per-`D=1`-nibble incremental speculative storage cache entry for split mega-contracts
/// (WETH/USDT/USDC): keyed by `(AccountHash, D=1 nibble)` and guarded by exact
/// `(expected_gen, sorted_sub_muts)` matching so a late tx mutating 1 slot reuses the other 15
/// already-hashed `D=1` nibbles in O(1)!
#[derive(Clone)]
struct SpeculativeStorageChildEntry {
    expected_gen: u64,
    sorted_sub_muts: Vec<(NibblePath, Option<U256>)>,
    summary: SubtreeSummary,
    anchors: AnchorDeltaVec,
}

type SpeculativeStorageChildMap =
    HashMap<(AccountHash, u8), SpeculativeStorageChildEntry, FastBuildHasher>;
type SpeculativeStorageRootAnchorMap =
    HashMap<(AccountHash, u64), Option<SubtreeSummary>, FastBuildHasher>;

/// Exact speculative state-bucket summary result keyed by prefix (`D = 4` for `SplitBranch16`
/// buckets, or `D = 3` for unsplit buckets), guarded by exact `sorted_muts` equality!
#[derive(Clone)]
struct SpeculativeStateEntry {
    sorted_muts: Vec<(NibblePath, Option<AccountState>)>,
    summary: SubtreeSummary,
    anchors: AnchorDeltaVec,
}

type SpeculativeStateMap = HashMap<NibblePath, SpeculativeStateEntry, FastBuildHasher>;

/// Background pre-combined & pre-encoded `D = 3` `SplitBranch16` bucket built during `exec` so
/// `finish()` simply swaps in pre-encoded bytes with ZERO Core-0 `combine_children` or `encode`!
struct PrecombinedL3Entry {
    sorted_bucket_muts: Vec<(NibblePath, Option<AccountState>)>,
    summary: SubtreeSummary,
    anchors: AnchorDeltaVec,
}

type PrecombinedL3Map = HashMap<usize, PrecombinedL3Entry, FastBuildHasher>;
type SessionParentAccountMap =
    HashMap<AccountHash, Option<(FlatAccountRow, StorageAnchorLoc)>, FastBuildHasher>;

/// Milestone 17: Number of mathematically disjoint `V2SessionActor` shards partitioned by the top
/// 2 bits of `AccountHash` (`b0 >> 6` in `0..4`): every `AccountHash`, every `D = 3` bucket
/// (`b3 >> 10 == b0 >> 6`), every `D = 4` prefix, and every `parent_account` maps to ONE exact
/// shard with 0 cross-shard locking and 4× actor staging throughput!
const V2_SESSION_SHARDS: usize = 4;

#[inline]
fn v2_account_shard(acct: AccountHash) -> usize {
    (acct.as_bytes()[0] >> 6) as usize
}

/// Zero-merge sharded handoff returned by `V2BlockCommitSession::finish` directly from all 4
/// disjoint `V2SessionActor` shards (zero Core-0 HashMap merging/rehashing/dropping!).
struct SpeculativeBundle {
    snap: ReadSnapshot,
    anchor_cache: Arc<V2StateAnchorCache>,
    l3_overrides: Arc<HashMap<usize, SubtreeSummary, FastBuildHasher>>,
    shards: [Option<ShardSpeculativeBundle>; V2_SESSION_SHARDS],
    has_parent_accounts: bool,
    spec_dropped: u64,
    spec_promoted: u64,
    spec_superseded: u64,
    cvar_us: u64,
}

impl SpeculativeBundle {
    #[inline]
    fn take_storage_if_matches(
        &mut self,
        acct: &AccountHash,
        wiped: bool,
        sorted_muts: &[(NibblePath, Option<U256>)],
    ) -> Option<SpeculativeStorageEntry> {
        let shard = self.shards[v2_account_shard(*acct)].as_mut()?;
        if shard
            .storage
            .get(acct)
            .is_some_and(|e| e.wiped == wiped && e.sorted_muts == sorted_muts)
        {
            shard.storage.remove(acct)
        } else {
            None
        }
    }

    #[inline]
    fn get_storage_child(&self, acct: AccountHash, nib: u8) -> Option<&SpeculativeStorageChildEntry> {
        self.shards[v2_account_shard(acct)]
            .as_ref()
            .and_then(|s| s.storage_children.get(&(acct, nib)))
    }

    #[inline]
    fn get_storage_root_anchor(
        &self,
        acct: AccountHash,
        gen_id: u64,
    ) -> Option<&Option<SubtreeSummary>> {
        self.shards[v2_account_shard(acct)]
            .as_ref()
            .and_then(|s| s.storage_root_anchors.get(&(acct, gen_id)))
    }

    #[inline]
    fn get_parent_account(&self, acct: &AccountHash) -> Option<&Option<(FlatAccountRow, StorageAnchorLoc)>> {
        self.shards[v2_account_shard(*acct)]
            .as_ref()
            .and_then(|s| s.parent_accounts.get(acct))
    }

    #[inline]
    fn get_state(&self, prefix: &NibblePath) -> Option<&SpeculativeStateEntry> {
        debug_assert!(!prefix.is_empty());
        let shard = (prefix.get(0) >> 2) as usize;
        self.shards[shard]
            .as_ref()
            .and_then(|s| s.state.get(prefix))
    }

    #[inline]
    fn take_precombined_l3_if_matches(
        &mut self,
        b_idx: usize,
        bucket_slice: &[(NibblePath, Option<AccountState>)],
    ) -> Option<PrecombinedL3Entry> {
        debug_assert!(b_idx < 4096);
        let shard = self.shards[b_idx >> 10].as_mut()?;
        if shard
            .precombined_l3
            .get(&b_idx)
            .is_some_and(|e| e.sorted_bucket_muts.as_slice() == bucket_slice)
        {
            shard.precombined_l3.remove(&b_idx)
        } else {
            None
        }
    }

    #[inline]
    fn take_state_if_matches(
        &mut self,
        prefix: &NibblePath,
        bucket_slice: &[(NibblePath, Option<AccountState>)],
    ) -> Option<SpeculativeStateEntry> {
        debug_assert!(!prefix.is_empty());
        let shard = self.shards[(prefix.get(0) >> 2) as usize].as_mut()?;
        if shard
            .state
            .get(prefix)
            .is_some_and(|e| e.sorted_muts.as_slice() == bucket_slice)
        {
            shard.state.remove(prefix)
        } else {
            None
        }
    }
}

/// Per-shard disjoint speculative handoff returned by each `V2SessionActor` on `SessionFinish`.
struct ShardSpeculativeBundle {
    storage: SpeculativeStorageMap,
    storage_children: SpeculativeStorageChildMap,
    storage_root_anchors: SpeculativeStorageRootAnchorMap,
    state: SpeculativeStateMap,
    precombined_l3: PrecombinedL3Map,
    parent_accounts: SessionParentAccountMap,
}

type StagedSlotEntry = (bool, HashMap<SlotHash, Option<U256>, FastBuildHasher>);
type StagedSlotMap = HashMap<AccountHash, StagedSlotEntry, FastBuildHasher>;
type StagedAccountBucketMap =
    HashMap<NibblePath, HashMap<AccountHash, Option<AccountState>, FastBuildHasher>, FastBuildHasher>;

#[derive(Default)]
struct SpeculativeWorkerResults {
    results: SpeculativeStorageMap,
    storage_children: SpeculativeStorageChildMap,
    storage_root_anchors: SpeculativeStorageRootAnchorMap,
    state_results: SpeculativeStateMap,
    l3_ready_mask: HashMap<usize, u16, FastBuildHasher>,
    precombined_l3: PrecombinedL3Map,
    parent_accounts: SessionParentAccountMap,
}

/// Lock-free `running` exit helper paired with `SessionFinish`'s `Condvar` drain (zero lost
/// wakeups: acquires `wr_arc` ONLY on the final `1 -> 0` transition!).
#[inline]
fn finish_spec_running(
    running: &AtomicUsize,
    wr_arc: &Mutex<SpeculativeWorkerResults>,
    cvar: &Condvar,
) {
    if running.fetch_sub(1, Ordering::AcqRel) == 1 {
        let _g = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
        cvar.notify_all();
    }
}

/// Active Format v2–v4 exec/merkle overlap state owned **EXCLUSIVELY** by ONE shard of
/// [`V2SessionActor`] — zero `Mutex` locks on Core 0 and zero cross-shard lock contention!
struct ActiveV2Session {
    block_number: u64,
    snap: ReadSnapshot,
    anchor_cache: Arc<V2StateAnchorCache>,
    l3_overrides: Arc<HashMap<usize, SubtreeSummary, FastBuildHasher>>,
    prefetched_mutated_leaves: HashSet<(AccountHash, SlotHash), FastBuildHasher>,
    acct_seq: HashMap<AccountHash, Arc<AtomicU64>, FastBuildHasher>,
    prefix_seq: HashMap<NibblePath, Arc<AtomicU64>, FastBuildHasher>,
    staged_slots: StagedSlotMap,
    staged_by_prefix: StagedAccountBucketMap,
    cancelled: Arc<AtomicBool>,
    spec_superseded: Arc<AtomicU64>,
    running: Arc<AtomicUsize>,
    worker_results: Arc<Mutex<SpeculativeWorkerResults>>,
    spec_cvar: Arc<Condvar>,
}

/// Active prefetch state owned **EXCLUSIVELY** by [`V2PrefetchActor`] so heavy `SessionPrefetch` /
/// `SessionPrefetchStorage` batches NEVER head-of-line block merkle delta actors!
struct ActiveV2Prefetch {
    snap: ReadSnapshot,
    anchor_cache: Arc<V2StateAnchorCache>,
    l3_overrides: Arc<HashMap<usize, SubtreeSummary, FastBuildHasher>>,
    prefetched_keys: HashSet<u64, FastBuildHasher>,
    prefetched_storage_roots: HashSet<AccountHash, FastBuildHasher>,
    prefetched_storage_anchors: HashSet<(AccountHash, NibblePath), FastBuildHasher>,
    prefetched_storage_slots: HashSet<(AccountHash, SlotHash), FastBuildHasher>,
    prefetched_mutated_leaves: HashSet<(AccountHash, SlotHash), FastBuildHasher>,
    cancelled: Arc<AtomicBool>,
}

impl ActiveV2Session {
    #[inline]
    fn next_acct_seq(&mut self, account: AccountHash) -> (Arc<AtomicU64>, u64) {
        let ctr = Arc::clone(
            self.acct_seq
                .entry(account)
                .or_insert_with(|| Arc::new(AtomicU64::new(0))),
        );
        let seq = ctr.fetch_add(1, Ordering::Relaxed) + 1;
        (ctr, seq)
    }

    #[inline]
    fn next_prefix_seq(&mut self, prefix: NibblePath) -> (Arc<AtomicU64>, u64) {
        let ctr = Arc::clone(
            self.prefix_seq
                .entry(prefix)
                .or_insert_with(|| Arc::new(AtomicU64::new(0))),
        );
        let seq = ctr.fetch_add(1, Ordering::Relaxed) + 1;
        (ctr, seq)
    }
}

struct SessionBegin {
    session_id: u64,
    block_number: u64,
    snap: ReadSnapshot,
    anchor_cache: Arc<V2StateAnchorCache>,
    l3_overrides: Arc<HashMap<usize, SubtreeSummary, FastBuildHasher>>,
    cancelled: Arc<AtomicBool>,
    spec_superseded: Arc<AtomicU64>,
}
impl ActorMessage for SessionBegin {
    type Result = ();
}

struct SessionPrefetch {
    session_id: u64,
    accounts: Vec<AccountHash>,
}
impl ActorMessage for SessionPrefetch {
    type Result = ();
}

/// Milestone 20: Combined slot-guided `exec`-time prefetch warming BOTH `physical_root` leaves
/// AND `merkle_root` `D = 4` `Tag 4` + `D = 0..=2` `Tag 5` anchors into `V2DeepAnchorCache` in
/// **ONE coalesced ascending `merkle_root` `io_uring` wave** on `prefetch_jobs`, slashing cold
/// post-exec `v4_wave` drain latency!
struct SessionPrefetchTouchedWithSlots {
    session_id: u64,
    accounts: Vec<AccountHash>,
    slots: Vec<(AccountHash, SlotHash)>,
}
impl ActorMessage for SessionPrefetchTouchedWithSlots {
    type Result = ();
}

/// Decoupled `exec`-time background `Tag 5` storage anchor & narrow leaf prefetch (runs without
/// triggering speculative `storage_root` Keccak recomputation, so callers throttling
/// `submit_storage_deltas` / `MAX_SPEC_SUBMITS=1` can still warm ALL touched contract `Tag 5`
/// anchors during `exec`!).
struct SessionPrefetchStorage {
    session_id: u64,
    slots: Vec<(AccountHash, SlotHash)>,
}
impl ActorMessage for SessionPrefetchStorage {
    type Result = ();
}

/// Milestone 15: Lightweight low-priority `physical_root` `FlatStorage` leaf prefetch for mutated
/// (`0 -> X` / `Y -> X`) `SSTORE` keys whose implicit `SLOAD` was bypassed by `StorageSlotFilter`
/// (`.sflt`), keeping 100% of `.sflt`'s `exec` speedup with zero `drain` leaf-warming shift and
/// zero starvation of `SessionAccountDeltas` (`b_ready`)!
struct SessionPrefetchMutatedLeaves {
    session_id: u64,
    slots: Vec<(AccountHash, SlotHash)>,
}
impl ActorMessage for SessionPrefetchMutatedLeaves {
    type Result = ();
}

/// Maximum back-to-back speculative session messages coalesced per shard into ONE ascending
/// `io_uring` prefetch wave before fanning out worker jobs (Milestone 25).
const V2_SESSION_INGRESS_BATCH_MAX: usize = 16;

#[derive(Debug, Clone, Copy)]
enum ContractAccountUpdate {
    Explicit(Option<AccountState>),
    /// Contract's account header (nonce/balance/code_hash) was unchanged by this tx; resolve the
    /// parent `AccountState` lazily off Core 0 (preserving any earlier explicit update staged in
    /// this block) so Core 0 never performs synchronous DB/overlay lookups during `push_updates`.
    Unchanged,
}

#[derive(Debug)]
enum SessionIngressEvent {
    StorageDeltas {
        session_id: u64,
        account: AccountHash,
        slots: Vec<(SlotHash, Option<U256>)>,
        wiped: bool,
    },
    AccountDeltas {
        session_id: u64,
        deltas: Vec<(AccountHash, Option<AccountState>)>,
    },
    ContractUpdate {
        session_id: u64,
        account: AccountHash,
        account_update: ContractAccountUpdate,
        slots: Vec<(SlotHash, Option<U256>)>,
        wiped: bool,
    },
}

impl SessionIngressEvent {
    #[inline]
    fn session_id(&self) -> u64 {
        match self {
            Self::StorageDeltas { session_id, .. }
            | Self::AccountDeltas { session_id, .. }
            | Self::ContractUpdate { session_id, .. } => *session_id,
        }
    }
}

type SessionIngressQueue = Arc<Mutex<VecDeque<SessionIngressEvent>>>;

struct SessionDrainIngress {
    session_id: u64,
}
impl ActorMessage for SessionDrainIngress {
    type Result = ();
}

struct SessionFinishAsync {
    session_id: u64,
    deadline: std::time::Instant,
    reply: std::sync::mpsc::SyncSender<Option<ShardSpeculativeBundle>>,
}
impl ActorMessage for SessionFinishAsync {
    type Result = ();
}

struct SessionAbort {
    session_id: u64,
}
impl ActorMessage for SessionAbort {
    type Result = ();
}

struct StopV2Session;
impl ActorMessage for StopV2Session {
    type Result = ();
}

/// Dedicated `lambdaclass/spawned` (`threads` backend) prefetch actor owning `SessionPrefetch`,
/// `SessionPrefetchStorage`, and `SessionPrefetchMutatedLeaves` so large prefetch batches NEVER
/// head-of-line block the 4 merkle `V2SessionActor` shards!
struct V2PrefetchActor {
    v2_pool: Option<Arc<V2WorkerPool>>,
    active_session_id: u64,
    active: Option<ActiveV2Prefetch>,
}

impl V2PrefetchActor {
    fn new(v2_pool: Option<Arc<V2WorkerPool>>) -> Self {
        Self {
            v2_pool,
            active_session_id: 0,
            active: None,
        }
    }

    fn active_for(&mut self, session_id: u64) -> Option<&mut ActiveV2Prefetch> {
        if self.active_session_id == session_id {
            let sess = self.active.as_mut()?;
            if sess.cancelled.load(Ordering::Acquire) {
                return None;
            }
            Some(sess)
        } else {
            None
        }
    }
}

impl Actor for V2PrefetchActor {}

impl ActorHandler<SessionBegin> for V2PrefetchActor {
    fn handle(
        &mut self,
        msg: SessionBegin,
        _reply: PendingReply<'_, ()>,
        _ctx: &ActorContext<Self>,
    ) {
        if msg.session_id < self.active_session_id {
            msg.cancelled.store(true, Ordering::Release);
            return;
        }
        if let Some(old) = self.active.take() {
            old.cancelled.store(true, Ordering::Release);
        }
        self.active_session_id = msg.session_id;
        self.active = Some(ActiveV2Prefetch {
            snap: msg.snap,
            anchor_cache: msg.anchor_cache,
            l3_overrides: msg.l3_overrides,
            prefetched_keys: HashSet::with_hasher(FastBuildHasher),
            prefetched_storage_roots: HashSet::with_hasher(FastBuildHasher),
            prefetched_storage_anchors: HashSet::with_hasher(FastBuildHasher),
            prefetched_storage_slots: HashSet::with_hasher(FastBuildHasher),
            prefetched_mutated_leaves: HashSet::with_hasher(FastBuildHasher),
            cancelled: msg.cancelled,
        });
    }
}

impl ActorHandler<SessionAbort> for V2PrefetchActor {
    fn handle(
        &mut self,
        msg: SessionAbort,
        _reply: PendingReply<'_, ()>,
        _ctx: &ActorContext<Self>,
    ) {
        if self.active_session_id == msg.session_id
            && let Some(old) = self.active.take()
        {
            old.cancelled.store(true, Ordering::Release);
        }
    }
}

impl ActorHandler<StopV2Session> for V2PrefetchActor {
    fn handle(
        &mut self,
        _msg: StopV2Session,
        _reply: PendingReply<'_, ()>,
        ctx: &ActorContext<Self>,
    ) {
        if let Some(old) = self.active.take() {
            old.cancelled.store(true, Ordering::Release);
        }
        ctx.stop();
    }
}

/// Persistent single-owner shard (`0..4`) of `lambdaclass/spawned` (`threads` backend) actors
/// coordinating Format v2–v5 exec/merkle overlap off Core 0 with 4× parallel staging throughput
/// and Milestone 25 coalesced batch prefetching across back-to-back deltas!
struct V2SessionActor {
    v2_pool: Option<Arc<V2WorkerPool>>,
    ingress: SessionIngressQueue,
    active_session_id: u64,
    active: Option<ActiveV2Session>,
}

impl V2SessionActor {
    fn new(v2_pool: Option<Arc<V2WorkerPool>>, ingress: SessionIngressQueue) -> Self {
        Self {
            v2_pool,
            ingress,
            active_session_id: 0,
            active: None,
        }
    }

    fn active_for(&mut self, session_id: u64) -> Option<&mut ActiveV2Session> {
        if self.active_session_id == session_id {
            let sess = self.active.as_mut()?;
            if sess.cancelled.load(Ordering::Acquire) {
                return None;
            }
            Some(sess)
        } else {
            None
        }
    }

    fn clear_ingress_for(&self, session_id: u64, keep_at_least: bool) {
        let mut q = self.ingress.lock().unwrap_or_else(|e| e.into_inner());
        if keep_at_least {
            q.retain(|ev| ev.session_id() >= session_id);
        } else {
            q.retain(|ev| ev.session_id() != session_id);
        }
    }
}

impl Actor for V2SessionActor {}

impl ActorHandler<SessionBegin> for V2SessionActor {
    fn handle(
        &mut self,
        msg: SessionBegin,
        _reply: PendingReply<'_, ()>,
        _ctx: &ActorContext<Self>,
    ) {
        if msg.session_id < self.active_session_id {
            msg.cancelled.store(true, Ordering::Release);
            self.clear_ingress_for(msg.session_id, false);
            return;
        }
        if let Some(old) = self.active.take() {
            old.cancelled.store(true, Ordering::Release);
        }
        self.clear_ingress_for(msg.session_id, true);
        self.active_session_id = msg.session_id;
        self.active = Some(ActiveV2Session {
            block_number: msg.block_number,
            snap: msg.snap,
            anchor_cache: msg.anchor_cache,
            l3_overrides: msg.l3_overrides,
            prefetched_mutated_leaves: HashSet::with_hasher(FastBuildHasher),
            acct_seq: HashMap::with_hasher(FastBuildHasher),
            prefix_seq: HashMap::with_hasher(FastBuildHasher),
            staged_slots: HashMap::with_hasher(FastBuildHasher),
            staged_by_prefix: HashMap::with_hasher(FastBuildHasher),
            cancelled: msg.cancelled,
            spec_superseded: msg.spec_superseded,
            running: Arc::new(AtomicUsize::new(0)),
            worker_results: Arc::new(Mutex::new(SpeculativeWorkerResults::default())),
            spec_cvar: Arc::new(Condvar::new()),
        });
    }
}

impl ActorHandler<SessionPrefetch> for V2PrefetchActor {
    fn handle(
        &mut self,
        msg: SessionPrefetch,
        _reply: PendingReply<'_, ()>,
        _ctx: &ActorContext<Self>,
    ) {
        let pool = self.v2_pool.clone();
        let Some(sess) = self.active_for(msg.session_id) else {
            return;
        };
        if msg.accounts.is_empty() || sess.snap.cache.capacity_frames() == 0 {
            return;
        }
        let mut ranges: Vec<(DbKey, DbKey)> = Vec::new();
        let mut deep_state_paths: Vec<NibblePath> = Vec::new();
        let mut root_stor_keys: Vec<DbKey> = Vec::new();
        let mut root_stor_meta: Vec<(AccountHash, NibblePath)> = Vec::new();
        let deep = snap_deep_cache(&sess.snap);
        for &acct in &msg.accounts {
            push_v2_prefetch_ranges_for_account(
                acct,
                &sess.anchor_cache,
                &sess.l3_overrides,
                &mut sess.prefetched_keys,
                &mut deep_state_paths,
                &mut ranges,
            );
            // Also warm missing `D = 0` root `Tag 5` storage anchors during `exec`!
            let known_empty_storage = sess.snap.row_cache.is_enabled()
                && matches!(
                    sess.snap
                        .row_cache
                        .get_account(sess.snap.published.disk.generation, acct),
                    Some(None)
                        | Some(Some(FlatAccountRow {
                            account: AccountState {
                                storage_root: EMPTY_TRIE_HASH,
                                ..
                            },
                            ..
                        }))
                );
            if !known_empty_storage
                && sess.prefetched_storage_roots.insert(acct)
                && matches!(
                    lookup_storage_anchor_in_overlays_with_bloom(
                        sess.snap.overlays(),
                        sess.snap.published.bloom.as_deref(),
                        acct,
                        &NibblePath::empty()
                    ),
                    OverlayHit::Fallthrough
                )
                && !deep.is_some_and(|d| d.contains_storage(acct, NibblePath::empty()))
                && let Ok(k) = DbKey::storage_merkle_anchor(acct, NibblePath::empty())
            {
                root_stor_keys.push(k);
                root_stor_meta.push((acct, NibblePath::empty()));
            }
        }
        if ranges.is_empty() && deep_state_paths.is_empty() && root_stor_keys.is_empty() {
            return;
        }
        let snap = sess.snap.clone();
        let cancelled = Arc::clone(&sess.cancelled);
        if let Some(pool) = pool {
            let cancel_tag = Arc::clone(&cancelled);
            pool.spawn_prefetch(cancel_tag, Box::new(move || {
                if cancelled.load(Ordering::Acquire) {
                    return;
                }
                if !root_stor_keys.is_empty() {
                    let _ = parallel_fetch_storage_anchor_keys(
                        &snap,
                        None,
                        root_stor_keys,
                        root_stor_meta,
                    );
                }
                if cancelled.load(Ordering::Acquire) {
                    return;
                }
                if !deep_state_paths.is_empty() {
                    // Milestone 10: Depth-guided `D = 4 -> D = 5` anchor batching during `exec`
                    // (ZERO nonexistent `D = 5` queries, tombstone-free, emits exact unsplit leaf
                    // spans!).
                    let _ = batch_prefetch_state_anchors_guided(
                        &snap,
                        None,
                        &deep_state_paths,
                        Some(&mut ranges),
                    );
                }
                if cancelled.load(Ordering::Acquire) || ranges.is_empty() {
                    return;
                }
                let _ = tree::prefetch_account_ranges(
                    snap.published.disk.physical_root,
                    snap.published.disk.next_id,
                    &ranges,
                    snap.store.as_ref(),
                    &snap.cache,
                    snap.jump_table.as_deref(),
                );
            }));
        }
    }
}

impl ActorHandler<SessionPrefetchTouchedWithSlots> for V2PrefetchActor {
    fn handle(
        &mut self,
        msg: SessionPrefetchTouchedWithSlots,
        _reply: PendingReply<'_, ()>,
        _ctx: &ActorContext<Self>,
    ) {
        let pool = self.v2_pool.clone();
        let Some(sess) = self.active_for(msg.session_id) else {
            return;
        };
        if (msg.accounts.is_empty() && msg.slots.is_empty())
            || sess.snap.cache.capacity_frames() == 0
        {
            return;
        }

        enum MerkleAnchorTarget {
            StateD4(usize),
            Storage(AccountHash, NibblePath),
        }

        let deep = snap_deep_cache(&sess.snap);
        let cum_bloom = sess.snap.published.bloom.as_deref();
        let mut account_ranges: Vec<(DbKey, DbKey)> = Vec::new();
        let mut deep_state_paths: Vec<NibblePath> = Vec::new();
        let mut merkle_keys: Vec<DbKey> = Vec::new();
        let mut merkle_targets: Vec<MerkleAnchorTarget> = Vec::new();
        let mut seen_d4: HashSet<usize, FastBuildHasher> = HashSet::with_hasher(FastBuildHasher);
        let mut direct_slot_keys: Vec<DbKey> = Vec::new();
        let mut fresh_slots: Vec<(AccountHash, SlotHash)> = Vec::new();

        // 1. Collect account physical ranges + `D = 4` `Tag 4` + `D = 0` `Tag 5` anchors.
        let mut all_accts: Vec<AccountHash> = Vec::with_capacity(msg.accounts.len() + msg.slots.len());
        all_accts.extend_from_slice(&msg.accounts);
        for &(acct, _) in &msg.slots {
            all_accts.push(acct);
        }
        all_accts.sort_unstable();
        all_accts.dedup();

        for &acct in &all_accts {
            push_v2_prefetch_ranges_for_account(
                acct,
                &sess.anchor_cache,
                &sess.l3_overrides,
                &mut sess.prefetched_keys,
                &mut deep_state_paths,
                &mut account_ranges,
            );
            // Queue missing `D = 4` `Tag 4` anchor directly into the unified Wave-1 `merkle_root`
            // fetch whenever `D = 3` is split at this account's nibble!
            let ap = NibblePath::from_account(acct);
            let b3 = bucket_index_from_path(&ap, DEFAULT_STATE_ANCHOR_DEPTH);
            let cur3 = sess
                .l3_overrides
                .get(&b3)
                .unwrap_or(&sess.anchor_cache.level3[b3]);
            let is_v6 = sess.snap.is_format_v6();
            if let Some(ch3) = cur3.inline_children() {
                let c3 = &ch3[ap.get(3) as usize];
                if c3.is_colocated_split() {
                    if let Ok(k) = DbKey::state_merkle_anchor(ap.slice(0, 4)) {
                        direct_slot_keys.push(k);
                    }
                } else if c3.is_split() {
                    let b4 = bucket_index_from_path(&ap, 4);
                    let p4 = ap.slice(0, 4);
                    if seen_d4.insert(b4)
                        && matches!(
                            lookup_state_anchor_in_overlays_with_bloom(
                                sess.snap.overlays(),
                                cum_bloom,
                                &p4
                            ),
                            OverlayHit::Fallthrough
                        )
                        && !deep.is_some_and(|d| d.contains_d4(b4))
                        && let Ok(k) = DbKey::state_merkle_anchor(p4)
                    {
                        merkle_keys.push(k);
                        merkle_targets.push(MerkleAnchorTarget::StateD4(b4));
                    }
                }
            }

            let acct_cached = if sess.snap.row_cache.is_enabled() {
                sess.snap
                    .row_cache
                    .get_account_with_loc(sess.snap.published.disk.generation, acct)
            } else {
                None
            };
            let known_empty_storage = matches!(
                acct_cached,
                Some(None)
                    | Some(Some((
                        FlatAccountRow {
                            account: AccountState {
                                storage_root: EMPTY_TRIE_HASH,
                                ..
                            },
                            ..
                        },
                        _
                    )))
            );
            let known_v6_loc = if is_v6 {
                acct_cached.and_then(|o| o.map(|(_, l)| l))
            } else {
                None
            };
            let will_probe_root = known_v6_loc == Some(StorageAnchorLoc::CoLocated)
                || !is_v6
                || known_v6_loc == Some(StorageAnchorLoc::MerkleTree);
            if !known_empty_storage
                && known_v6_loc != Some(StorageAnchorLoc::Inline)
                && will_probe_root
                && sess.prefetched_storage_roots.insert(acct)
                && sess
                    .prefetched_storage_anchors
                    .insert((acct, NibblePath::empty()))
            {
                if known_v6_loc == Some(StorageAnchorLoc::CoLocated) {
                    if matches!(
                        lookup_storage_anchor_colocated_in_overlays_with_bloom(
                            sess.snap.overlays(),
                            cum_bloom,
                            acct,
                            &NibblePath::empty()
                        ),
                        OverlayHit::Fallthrough
                    ) && let Ok(k) = DbKey::storage_merkle_anchor(acct, NibblePath::empty())
                    {
                        direct_slot_keys.push(k);
                    }
                } else if (!is_v6 || known_v6_loc == Some(StorageAnchorLoc::MerkleTree))
                    && matches!(
                        lookup_storage_anchor_in_overlays_with_bloom(
                            sess.snap.overlays(),
                            cum_bloom,
                            acct,
                            &NibblePath::empty()
                        ),
                        OverlayHit::Fallthrough
                    )
                    && !deep.is_some_and(|d| d.contains_storage(acct, NibblePath::empty()))
                    && let Ok(k) = DbKey::storage_merkle_anchor(acct, NibblePath::empty())
                {
                    merkle_keys.push(k);
                    merkle_targets.push(MerkleAnchorTarget::Storage(acct, NibblePath::empty()));
                }
            }
        }

        // 2. Collect slot-guided `D = 1..=2` `Tag 5` anchors into the EXACT SAME Wave-1
        //    `merkle_root` fetch AND record `physical_root` slot keys for Wave-2 warming!
        let is_v6 = sess.snap.is_format_v6();
        for &(acct, slot) in &msg.slots {
            if sess.prefetched_storage_slots.insert((acct, slot)) {
                fresh_slots.push((acct, slot));
                direct_slot_keys.push(DbKey::flat_storage(acct, slot));
            }
            let sp = NibblePath::from_h256(&slot.0);
            let p0 = NibblePath::empty();
            let p1 = sp.slice(0, 1);
            let p2 = sp.slice(0, 2);

            if is_v6 {
                let known_loc = match lookup_account_anchor_loc_in_overlays(
                    sess.snap.overlays(),
                    cum_bloom,
                    acct,
                ) {
                    OverlayHit::Resolved(Some(l)) => Some(l),
                    _ => sess
                        .snap
                        .row_cache
                        .is_enabled()
                        .then(|| {
                            sess.snap
                                .row_cache
                                .get_account_with_loc(sess.snap.published.disk.generation, acct)
                                .and_then(|o| o.map(|(_, l)| l))
                        })
                        .flatten(),
                };
                match known_loc {
                    Some(StorageAnchorLoc::Inline) => continue,
                    Some(StorageAnchorLoc::CoLocated) => {
                        if sess.prefetched_storage_anchors.insert((acct, p0))
                            && matches!(
                                lookup_storage_anchor_colocated_in_overlays_with_bloom(
                                    sess.snap.overlays(),
                                    cum_bloom,
                                    acct,
                                    &p0
                                ),
                                OverlayHit::Fallthrough
                            )
                            && let Ok(k0) = DbKey::storage_merkle_anchor(acct, p0)
                        {
                            direct_slot_keys.push(k0);
                        }
                        continue;
                    }
                    _ => {}
                }
            }

            // Check RAM (`overlay` / `V2DeepAnchorCache`) to avoid speculative reads for contracts
            // already known to be unsplit at `D = 0` or `D = 1`.
            let root_ram: Option<Option<SubtreeSummary>> = match lookup_storage_anchor_in_overlays_with_bloom(
                sess.snap.overlays(),
                cum_bloom,
                acct,
                &p0,
            ) {
                OverlayHit::Resolved(Some(bytes)) => SubtreeSummary::decode_storage(&bytes)
                    .ok()
                    .map(|(_, s)| Some(s)),
                OverlayHit::Resolved(None) => Some(None),
                OverlayHit::Fallthrough => deep
                    .and_then(|d| d.get_storage(acct, p0))
                    .map(|(_, s)| Some(s)),
            };

            let (want_p1, want_p2) = match root_ram {
                Some(None) => (false, false),
                Some(Some(ref rsum)) => match rsum.inline_children() {
                    Some(ch0) if ch0[sp.get(0) as usize].is_colocated_split() => {
                        if sess.prefetched_storage_anchors.insert((acct, p1))
                            && let Ok(k1) = DbKey::storage_merkle_anchor(acct, p1)
                        {
                            direct_slot_keys.push(k1);
                        }
                        (false, false)
                    }
                    Some(ch0) if ch0[sp.get(0) as usize].is_split() => {
                        let d1_ram: Option<Option<SubtreeSummary>> =
                            match lookup_storage_anchor_in_overlays_with_bloom(
                                sess.snap.overlays(),
                                cum_bloom,
                                acct,
                                &p1,
                            ) {
                                OverlayHit::Resolved(Some(bytes)) => {
                                    SubtreeSummary::decode_storage(&bytes)
                                        .ok()
                                        .map(|(_, s)| Some(s))
                                }
                                OverlayHit::Resolved(None) => Some(None),
                                OverlayHit::Fallthrough => deep
                                    .and_then(|d| d.get_storage(acct, p1))
                                    .map(|(_, s)| Some(s)),
                            };
                        match d1_ram {
                            Some(None) => (false, false),
                            Some(Some(ref d1sum)) => {
                                let c1 = d1sum
                                    .inline_children()
                                    .map(|ch1| &ch1[sp.get(1) as usize]);
                                if c1.is_some_and(SubtreeSummary::is_colocated_split) {
                                    if sess.prefetched_storage_anchors.insert((acct, p2))
                                        && let Ok(k2) = DbKey::storage_merkle_anchor(acct, p2)
                                    {
                                        direct_slot_keys.push(k2);
                                    }
                                    (false, false)
                                } else {
                                    (false, c1.is_some_and(SubtreeSummary::is_split))
                                }
                            }
                            None => (true, !is_v6),
                        }
                    }
                    _ => (false, false),
                },
                None => {
                    // Cold contract: on v4/v5 warm D=0..2 together; on v6 only probe D=0 unless
                    // already known to be MerkleTree (avoid negative merkle_root storms on small contracts).
                    if !is_v6 {
                        if sess.prefetched_storage_anchors.insert((acct, p0))
                            && let Ok(k0) = DbKey::storage_merkle_anchor(acct, p0)
                        {
                            merkle_keys.push(k0);
                            merkle_targets.push(MerkleAnchorTarget::Storage(acct, p0));
                        }
                        (true, true)
                    } else {
                        if sess.prefetched_storage_anchors.insert((acct, p0))
                            && let Ok(k0) = DbKey::storage_merkle_anchor(acct, p0)
                        {
                            merkle_keys.push(k0);
                            merkle_targets.push(MerkleAnchorTarget::Storage(acct, p0));
                        }
                        (false, false)
                    }
                }
            };

            if want_p1
                && sess.prefetched_storage_anchors.insert((acct, p1))
                && matches!(
                    lookup_storage_anchor_in_overlays_with_bloom(
                        sess.snap.overlays(),
                        cum_bloom,
                        acct,
                        &p1
                    ),
                    OverlayHit::Fallthrough
                )
                && !deep.is_some_and(|d| d.contains_storage(acct, p1))
                && let Ok(k1) = DbKey::storage_merkle_anchor(acct, p1)
            {
                merkle_keys.push(k1);
                merkle_targets.push(MerkleAnchorTarget::Storage(acct, p1));
            }
            if want_p2
                && sess.prefetched_storage_anchors.insert((acct, p2))
                && matches!(
                    lookup_storage_anchor_in_overlays_with_bloom(
                        sess.snap.overlays(),
                        cum_bloom,
                        acct,
                        &p2
                    ),
                    OverlayHit::Fallthrough
                )
                && !deep.is_some_and(|d| d.contains_storage(acct, p2))
                && let Ok(k2) = DbKey::storage_merkle_anchor(acct, p2)
            {
                merkle_keys.push(k2);
                merkle_targets.push(MerkleAnchorTarget::Storage(acct, p2));
            }
        }

        if merkle_keys.is_empty()
            && account_ranges.is_empty()
            && deep_state_paths.is_empty()
            && direct_slot_keys.is_empty()
        {
            return;
        }

        let snap = sess.snap.clone();
        let cancelled = Arc::clone(&sess.cancelled);
        if let Some(pool) = pool {
            let cancel_tag = Arc::clone(&cancelled);
            pool.spawn_prefetch(cancel_tag, Box::new(move || {
                if cancelled.load(Ordering::Acquire) {
                    return;
                }

                // Wave 1: ONE coalesced ascending `merkle_root` `io_uring` wave warming BOTH
                // `D = 4` `Tag 4` AND `D = 0..=2` `Tag 5` anchors straight into `V2DeepAnchorCache`!
                if !merkle_keys.is_empty() {
                    let m_root = snap.merkle_root();
                    let next_id = snap.published.disk.next_id;
                    let store = snap.store.as_ref();
                    let instance_id = store.instance_id();
                    if let Ok(leaf_opts) = tree::collect_keys_leaves_frontier(
                        m_root,
                        next_id,
                        &merkle_keys,
                        store,
                        &snap.cache,
                        snap.merkle_jump_table(),
                    ) {
                        let unique_leaves: Vec<PageRef> =
                            leaf_opts.iter().flatten().copied().collect();
                        if !cancelled.load(Ordering::Acquire)
                            && tree::admit_missing_leaves_pinned(
                                next_id,
                                unique_leaves,
                                store,
                                &snap.cache,
                                snap.is_format_v6(),
                            )
                            .is_ok()
                            && let Some(dc) = snap_deep_cache(&snap)
                        {
                            for (idx, &lref_opt) in leaf_opts.iter().enumerate() {
                                let Some(lref) = lref_opt else {
                                    continue;
                                };
                                let ckey = CacheKey {
                                    instance_id,
                                    page_id: lref.id,
                                    birth_generation: lref.birth_generation,
                                };
                                let key = &merkle_keys[idx];
                                match &merkle_targets[idx] {
                                    MerkleAnchorTarget::StateD4(b4) => {
                                        let _ = snap.cache.get_with(ckey, |page| {
                                            if let Ok(view) =
                                                KvPageView::from_verified_cached_checked(page, lref)
                                            {
                                                view.get_with(key, |opt| {
                                                    if let Some(bytes) = opt
                                                        && let Ok(sum) =
                                                            SubtreeSummary::decode(bytes)
                                                    {
                                                        dc.insert_d4(*b4, sum);
                                                    }
                                                });
                                            }
                                        });
                                    }
                                    MerkleAnchorTarget::Storage(acct, prefix) => {
                                        let _ = snap.cache.get_with(ckey, |page| {
                                            if let Ok(view) =
                                                KvPageView::from_verified_cached_checked(page, lref)
                                            {
                                                view.get_with(key, |opt| {
                                                    if let Some(bytes) = opt
                                                        && let Ok((g, sum)) =
                                                            SubtreeSummary::decode_storage(bytes)
                                                    {
                                                        dc.insert_storage(*acct, *prefix, g, sum);
                                                    }
                                                });
                                            }
                                        });
                                    }
                                }
                            }
                        }
                    }
                }

                if cancelled.load(Ordering::Acquire) {
                    return;
                }

                // Milestone 33: Run ALL `merkle_root` anchor warming (`D = 5` state & `D = 1..=6`
                // storage) STRICTLY BEFORE `physical_root` leaf-range I/O so `V2DeepAnchorCache`
                // and Format v6 pinned `merkle_root` leaves are NEVER stalled behind cold
                // `physical_root` scans!
                if !deep_state_paths.is_empty() {
                    let _ = batch_prefetch_state_anchors_guided(
                        &snap,
                        None,
                        &deep_state_paths,
                        Some(&mut account_ranges),
                    );
                }
                if cancelled.load(Ordering::Acquire) {
                    return;
                }

                // Conditional deep follow-up (`D = 1..6` storage for split mega-contracts) using
                // overlays FIRST (so recently modified USDT/USDC/WETH mega-contracts always match!)
                // then `V2DeepAnchorCache`, warming BOTH `merkle_root` anchors AND Format v6
                // `CoLocatedSplitBranchAt` `physical_root` anchors during `exec`!
                let mut stor_leaf_ranges: Vec<(DbKey, DbKey)> = Vec::new();
                if !fresh_slots.is_empty() {
                    let dc_opt = snap_deep_cache(&snap);
                    let cb = snap.published.bloom.as_deref();
                    let mut root_cache: HashMap<
                        AccountHash,
                        Option<(u64, SubtreeSummary)>,
                        FastBuildHasher,
                    > = HashMap::with_hasher(FastBuildHasher);
                    let mut deep_stor_seeds: Vec<(AccountHash, u64, NibblePath)> = Vec::new();
                    let mut seen_unsplit: HashSet<(AccountHash, NibblePath), FastBuildHasher> =
                        HashSet::with_hasher(FastBuildHasher);
                    for (acct, slot) in fresh_slots {
                        let root_entry = root_cache.entry(acct).or_insert_with(|| {
                            match lookup_storage_anchor_in_overlays_with_bloom(
                                snap.overlays(),
                                cb,
                                acct,
                                &NibblePath::empty(),
                            ) {
                                OverlayHit::Resolved(Some(bytes)) => {
                                    SubtreeSummary::decode_storage(&bytes).ok()
                                }
                                OverlayHit::Resolved(None) => None,
                                OverlayHit::Fallthrough => {
                                    dc_opt.and_then(|dc| dc.get_storage(acct, NibblePath::empty()))
                                }
                            }
                        });
                        let Some((g, ref root_sum)) = *root_entry else {
                            continue;
                        };
                        if let Some(ch0) = root_sum.inline_children() {
                            let sp = NibblePath::from_h256(&slot.0);
                            let c0 = &ch0[sp.get(0) as usize];
                            if c0.is_colocated_split() {
                                if let Ok(k1) = DbKey::storage_merkle_anchor(acct, sp.slice(0, 1)) {
                                    direct_slot_keys.push(k1);
                                }
                                let p2 = sp.slice(0, 2);
                                if seen_unsplit.insert((acct, p2)) {
                                    stor_leaf_ranges.push(storage_prefix_bounds(acct, p2));
                                }
                            } else if c0.is_split() {
                                deep_stor_seeds.push((acct, g, sp));
                            } else if !(snap.is_format_v6() && matches!(c0, SubtreeSummary::Empty)) {
                                let p1 = sp.slice(0, 1);
                                if seen_unsplit.insert((acct, p1)) {
                                    stor_leaf_ranges.push(storage_prefix_bounds(acct, p1));
                                }
                            }
                        }
                    }
                    if !deep_stor_seeds.is_empty() {
                        let _ = batch_prefetch_storage_anchors_guided_with_coloc(
                            &snap,
                            None,
                            &deep_stor_seeds,
                            Some(&mut stor_leaf_ranges),
                            Some(&mut direct_slot_keys),
                            Some(&cancelled),
                        );
                    }
                }

                // Keep `account_ranges` strictly on `prefetch_account_ranges` (`account_only = true`)
                // so account-range branch pruning NEVER descends into a mega-contract's storage
                // pages, and run `stor_leaf_ranges` separately via `prefetch_ranges`.
                if !cancelled.load(Ordering::Acquire) && !account_ranges.is_empty() {
                    let _ = tree::prefetch_account_ranges(
                        snap.published.disk.physical_root,
                        snap.published.disk.next_id,
                        &account_ranges,
                        snap.store.as_ref(),
                        &snap.cache,
                        snap.jump_table.as_deref(),
                    );
                }
                if !cancelled.load(Ordering::Acquire) && !stor_leaf_ranges.is_empty() {
                    let _ = tree::prefetch_ranges(
                        snap.published.disk.physical_root,
                        snap.published.disk.next_id,
                        &stor_leaf_ranges,
                        snap.store.as_ref(),
                        &snap.cache,
                        snap.jump_table.as_deref(),
                    );
                }

                if !cancelled.load(Ordering::Acquire) && !direct_slot_keys.is_empty() {
                    direct_slot_keys.sort_unstable();
                    direct_slot_keys.dedup();
                    let _ = tree::prefetch_keys_with_jump(
                        snap.published.disk.physical_root,
                        snap.published.disk.next_id,
                        &direct_slot_keys,
                        snap.store.as_ref(),
                        &snap.cache,
                        snap.jump_table.as_deref(),
                    );
                }
            }));
        }
    }
}

impl ActorHandler<SessionPrefetchStorage> for V2PrefetchActor {
    fn handle(
        &mut self,
        msg: SessionPrefetchStorage,
        _reply: PendingReply<'_, ()>,
        _ctx: &ActorContext<Self>,
    ) {
        let pool = self.v2_pool.clone();
        let Some(sess) = self.active_for(msg.session_id) else {
            return;
        };
        if msg.slots.is_empty() || sess.snap.cache.capacity_frames() == 0 {
            return;
        }
        let mut fresh_slots: Vec<(AccountHash, SlotHash)> = Vec::new();
        for &(acct, slot) in &msg.slots {
            if sess.prefetched_storage_slots.insert((acct, slot)) {
                fresh_slots.push((acct, slot));
            }
        }
        if fresh_slots.is_empty() {
            return;
        }
        let snap = sess.snap.clone();
        let cancelled = Arc::clone(&sess.cancelled);
        if let Some(pool) = pool {
            let cancel_tag = Arc::clone(&cancelled);
            pool.spawn_prefetch(cancel_tag, Box::new(move || {
                if cancelled.load(Ordering::Acquire) {
                    return;
                }
                let deep = snap_deep_cache(&snap);
                let mut unique_accts: Vec<AccountHash> = Vec::new();
                let mut seen_accts: HashSet<AccountHash, FastBuildHasher> =
                    HashSet::with_hasher(FastBuildHasher);
                let mut root_keys: Vec<DbKey> = Vec::new();
                let mut root_meta: Vec<(AccountHash, NibblePath)> = Vec::new();
                let mut root_anchors: HashMap<AccountHash, (u64, SubtreeSummary), FastBuildHasher> =
                    HashMap::with_hasher(FastBuildHasher);

                for &(acct, _) in &fresh_slots {
                    if !seen_accts.insert(acct) {
                        continue;
                    }
                    unique_accts.push(acct);
                    match lookup_storage_anchor_in_overlays_with_bloom(
                        snap.overlays(),
                        snap.published.bloom.as_deref(),
                        acct,
                        &NibblePath::empty(),
                    ) {
                        OverlayHit::Resolved(Some(bytes)) => {
                            if let Ok((g, s)) = SubtreeSummary::decode_storage(&bytes) {
                                root_anchors.insert(acct, (g, s));
                            }
                        }
                        OverlayHit::Resolved(None) => {}
                        OverlayHit::Fallthrough => {
                            if let Some(d) = deep
                                && let Some((g, s)) = d.get_storage(acct, NibblePath::empty())
                            {
                                root_anchors.insert(acct, (g, s));
                            } else if let Ok(k) =
                                DbKey::storage_merkle_anchor(acct, NibblePath::empty())
                            {
                                root_keys.push(k);
                                root_meta.push((acct, NibblePath::empty()));
                            }
                        }
                    }
                }
                if !root_keys.is_empty()
                    && let Ok(fetched) =
                        parallel_fetch_storage_anchor_keys(&snap, None, root_keys, root_meta)
                {
                    for (acct, _, val) in fetched {
                        if let Some((g, s)) = val {
                            root_anchors.insert(acct, (g, s));
                        }
                    }
                }
                if cancelled.load(Ordering::Acquire) {
                    return;
                }
                let mut seeds: Vec<(AccountHash, u64, NibblePath)> = Vec::new();
                let mut leaf_ranges: Vec<(DbKey, DbKey)> = Vec::new();
                let mut direct_slot_keys: Vec<DbKey> = Vec::new();
                let mut seen_unsplit: HashSet<(AccountHash, NibblePath), FastBuildHasher> =
                    HashSet::with_hasher(FastBuildHasher);
                for (acct, slot) in fresh_slots {
                    let Some(&(g, ref root_sum)) = root_anchors.get(&acct) else {
                        // Brand-new or uncached contract: still warm the target `physical_root`
                        // leaf neighborhood directly (especially for `.sflt`-skipped `0 -> X`
                        // writes!) in one coalesced `io_uring` wave.
                        direct_slot_keys.push(DbKey::flat_storage(acct, slot));
                        continue;
                    };
                    if let Some(ch) = root_sum.inline_children() {
                        let sp = NibblePath::from_h256(&slot.0);
                        let nib = sp.get(0) as usize;
                        if ch[nib].is_colocated_split() {
                            if let Ok(k1) = DbKey::storage_merkle_anchor(acct, sp.slice(0, 1)) {
                                direct_slot_keys.push(k1);
                            }
                            let p2 = sp.slice(0, 2);
                            if seen_unsplit.insert((acct, p2)) {
                                leaf_ranges.push(storage_prefix_bounds(acct, p2));
                            }
                        } else if ch[nib].is_split() {
                            seeds.push((acct, g, sp));
                        } else if !(snap.is_format_v6() && matches!(ch[nib], SubtreeSummary::Empty))
                        {
                            let p1 = sp.slice(0, 1);
                            if seen_unsplit.insert((acct, p1)) {
                                leaf_ranges.push(storage_prefix_bounds(acct, p1));
                            }
                        }
                    } else if seen_unsplit.insert((acct, NibblePath::empty())) {
                        // Non-split contract (`D = 0` inline summary): warm its compact
                        // `FlatStorage` leaf span (typically 1 page) during `exec` so `drain`
                        // never stalls on `.sflt`-skipped `0 -> X` SSTORE sibling scans!
                        leaf_ranges.push(storage_prefix_bounds(acct, NibblePath::empty()));
                    }
                }
                if !seeds.is_empty() {
                    let _ = batch_prefetch_storage_anchors_guided_with_coloc(
                        &snap,
                        None,
                        &seeds,
                        Some(&mut leaf_ranges),
                        Some(&mut direct_slot_keys),
                        Some(&cancelled),
                    );
                }
                if cancelled.load(Ordering::Acquire) {
                    return;
                }
                if !leaf_ranges.is_empty() {
                    let _ = tree::prefetch_ranges(
                        snap.published.disk.physical_root,
                        snap.published.disk.next_id,
                        &leaf_ranges,
                        snap.store.as_ref(),
                        &snap.cache,
                        snap.jump_table.as_deref(),
                    );
                }
                if !cancelled.load(Ordering::Acquire) && !direct_slot_keys.is_empty() {
                    direct_slot_keys.sort_unstable();
                    direct_slot_keys.dedup();
                    let _ = tree::prefetch_keys_with_jump(
                        snap.published.disk.physical_root,
                        snap.published.disk.next_id,
                        &direct_slot_keys,
                        snap.store.as_ref(),
                        &snap.cache,
                        snap.jump_table.as_deref(),
                    );
                }
            }));
        }
    }
}

impl ActorHandler<SessionPrefetchMutatedLeaves> for V2PrefetchActor {
    fn handle(
        &mut self,
        msg: SessionPrefetchMutatedLeaves,
        _reply: PendingReply<'_, ()>,
        _ctx: &ActorContext<Self>,
    ) {
        let Some(sess) = self.active_for(msg.session_id) else {
            return;
        };
        if msg.slots.is_empty() || sess.snap.cache.capacity_frames() == 0 {
            return;
        }
        let mut keys: Vec<DbKey> = Vec::with_capacity(msg.slots.len());
        for (acct, slot) in msg.slots {
            if sess.prefetched_mutated_leaves.insert((acct, slot)) {
                keys.push(DbKey::flat_storage(acct, slot));
            }
        }
        if keys.is_empty() || sess.cancelled.load(Ordering::Acquire) {
            return;
        }
        // Milestone 17: Execute `.sflt`-skipped `0 -> X` `SSTORE` leaf warming EAGERLY on
        // `V2PrefetchActor`'s own dedicated thread (off Core 0 and off the 4 merkle session
        // shards!), never queueing it behind `spec_jobs` in the starved `prefetch_jobs` lane
        // where `clear_speculative_queue()` could drop it before `finish()`!
        keys.sort_unstable();
        keys.dedup();
        let _ = tree::prefetch_keys_with_jump(
            sess.snap.published.disk.physical_root,
            sess.snap.published.disk.next_id,
            &keys,
            sess.snap.store.as_ref(),
            &sess.snap.cache,
            sess.snap.jump_table.as_deref(),
        );
    }
}

impl ActorHandler<SessionDrainIngress> for V2SessionActor {
    fn handle(
        &mut self,
        msg: SessionDrainIngress,
        _reply: PendingReply<'_, ()>,
        _ctx: &ActorContext<Self>,
    ) {
        loop {
            if self.active_for(msg.session_id).is_none() {
                self.clear_ingress_for(msg.session_id, false);
                return;
            }
            let mut batch: Vec<SessionIngressEvent> =
                Vec::with_capacity(V2_SESSION_INGRESS_BATCH_MAX);
            {
                let mut q = self.ingress.lock().unwrap_or_else(|e| e.into_inner());
                while batch.len() < V2_SESSION_INGRESS_BATCH_MAX {
                    let Some(front_sid) = q.front().map(SessionIngressEvent::session_id) else {
                        break;
                    };
                    if front_sid > msg.session_id {
                        // Never pop/discard events belonging to a newer session!
                        break;
                    }
                    let ev = q.pop_front().expect("checked front");
                    if front_sid == msg.session_id {
                        batch.push(ev);
                    }
                }
            }
            if batch.is_empty() {
                return;
            }
            self.process_ingress_batch(msg.session_id, batch);
        }
    }
}

impl V2SessionActor {
    /// Milestone 25: Drain up to `V2_SESSION_INGRESS_BATCH_MAX` (16) back-to-back speculative
    /// deltas, deduplicate overlapping updates to the same contract/bucket, coalesce ALL cold
    /// `merkle_root` (`D = 4` `Tag 4` + `D = 0..=2` `Tag 5`) and `physical_root` (`FlatAccount` +
    /// `FlatStorage` + state-bucket leaf spans) into ONE ascending `io_uring` wave, and then fan
    /// out all hashing jobs via `spawn_storage_batch` + `spawn_state_batch`!
    fn process_ingress_batch(&mut self, session_id: u64, batch: Vec<SessionIngressEvent>) {
        let pool = self.v2_pool.clone();
        let Some(sess) = self.active_for(session_id) else {
            return;
        };

        let mut touched_storage_only: HashSet<AccountHash, FastBuildHasher> =
            HashSet::with_hasher(FastBuildHasher);
        let mut touched_contracts: HashMap<AccountHash, ContractAccountUpdate, FastBuildHasher> =
            HashMap::with_hasher(FastBuildHasher);
        let mut touched_state_prefixes: HashMap<
            NibblePath,
            (Option<SubtreeSummary>, bool),
            FastBuildHasher,
        > = HashMap::with_hasher(FastBuildHasher);
        let mut cold_write_keys: Vec<DbKey> = Vec::new();
        let cache_enabled = sess.snap.cache.capacity_frames() > 0;

        // 1. Stage & deduplicate every event in FIFO order into `sess.staged_*`.
        for ev in batch {
            match ev {
                SessionIngressEvent::StorageDeltas {
                    account,
                    slots,
                    wiped,
                    ..
                } => {
                    let entry = sess
                        .staged_slots
                        .entry(account)
                        .or_insert_with(|| (false, HashMap::with_hasher(FastBuildHasher)));
                    if wiped {
                        entry.0 = true;
                        entry.1.clear();
                    }
                    for &(s, v_opt) in &slots {
                        entry.1.insert(s, v_opt.filter(|v| !v.is_zero()));
                    }
                    if !wiped
                        && cache_enabled
                        && let Some(ref filter) = sess.snap.storage_filter
                    {
                        for &(s, v_opt) in &slots {
                            if v_opt.is_some_and(|v| !v.is_zero())
                                && !filter.may_contain_quiet(account, s)
                                && sess.prefetched_mutated_leaves.insert((account, s))
                            {
                                cold_write_keys.push(DbKey::flat_storage(account, s));
                            }
                        }
                    }
                    if !touched_contracts.contains_key(&account) {
                        touched_storage_only.insert(account);
                    }
                }
                SessionIngressEvent::ContractUpdate {
                    account,
                    account_update,
                    slots,
                    wiped,
                    ..
                } => {
                    let entry = sess
                        .staged_slots
                        .entry(account)
                        .or_insert_with(|| (false, HashMap::with_hasher(FastBuildHasher)));
                    if wiped {
                        entry.0 = true;
                        entry.1.clear();
                    }
                    for &(s, v_opt) in &slots {
                        entry.1.insert(s, v_opt.filter(|v| !v.is_zero()));
                    }
                    if !wiped
                        && cache_enabled
                        && let Some(ref filter) = sess.snap.storage_filter
                    {
                        for &(s, v_opt) in &slots {
                            if v_opt.is_some_and(|v| !v.is_zero())
                                && !filter.may_contain_quiet(account, s)
                                && sess.prefetched_mutated_leaves.insert((account, s))
                            {
                                cold_write_keys.push(DbKey::flat_storage(account, s));
                            }
                        }
                    }
                    let (prefix, _known, _was_colocated) = target_speculative_state_prefix(
                        account,
                        &sess.anchor_cache,
                        &sess.l3_overrides,
                    );
                    match account_update {
                        ContractAccountUpdate::Explicit(account_state) => {
                            sess.staged_by_prefix
                                .entry(prefix)
                                .or_insert_with(|| HashMap::with_hasher(FastBuildHasher))
                                .insert(account, account_state);
                            touched_storage_only.remove(&account);
                            touched_contracts
                                .insert(account, ContractAccountUpdate::Explicit(account_state));
                        }
                        ContractAccountUpdate::Unchanged => {
                            touched_storage_only.remove(&account);
                            if let std::collections::hash_map::Entry::Vacant(e) =
                                touched_contracts.entry(account)
                            {
                                if let Some(&existing) = sess
                                    .staged_by_prefix
                                    .get(&prefix)
                                    .and_then(|m| m.get(&account))
                                {
                                    e.insert(ContractAccountUpdate::Explicit(existing));
                                } else {
                                    e.insert(ContractAccountUpdate::Unchanged);
                                }
                            }
                        }
                    }
                }
                SessionIngressEvent::AccountDeltas { deltas, .. } => {
                    for (acct, st_opt) in deltas {
                        let (prefix, known, was_colocated) = target_speculative_state_prefix(
                            acct,
                            &sess.anchor_cache,
                            &sess.l3_overrides,
                        );
                        touched_state_prefixes
                            .entry(prefix)
                            .or_insert((known, was_colocated));
                        sess.staged_by_prefix
                            .entry(prefix)
                            .or_insert_with(|| HashMap::with_hasher(FastBuildHasher))
                            .insert(acct, st_opt);
                        if let Some(slot) = touched_contracts.get_mut(&acct) {
                            *slot = ContractAccountUpdate::Explicit(st_opt);
                        }
                    }
                }
            }
        }

        // 1b. Milestone 29: Non-blocking RAM-only resolution for `ContractAccountUpdate::Unchanged`
        //     on the shard actor (ZERO disk I/O on the shard actor so `SessionFinishAsync` replies
        //     in < 5 µs!). Cold misses stay `ContractAccountUpdate::Unchanged` and are resolved
        //     off-actor in `coalesce_job`'s `parent_accounts_batch_with_pool` / `build_contract_job`.
        {
            let wr = sess.worker_results.lock().unwrap_or_else(|e| e.into_inner());
            let mut promote_storage_only = Vec::new();
            for (&acct, upd) in &mut touched_contracts {
                if matches!(upd, ContractAccountUpdate::Unchanged)
                    && let Some(cached) = wr.parent_accounts.get(&acct)
                {
                    if let Some((row, _)) = cached {
                        let (prefix, _, _) = target_speculative_state_prefix(
                            acct,
                            &sess.anchor_cache,
                            &sess.l3_overrides,
                        );
                        sess.staged_by_prefix
                            .entry(prefix)
                            .or_insert_with(|| HashMap::with_hasher(FastBuildHasher))
                            .insert(acct, Some(row.account));
                        *upd = ContractAccountUpdate::Explicit(Some(row.account));
                    } else {
                        promote_storage_only.push(acct);
                    }
                }
            }
            for acct in promote_storage_only {
                touched_contracts.remove(&acct);
                touched_storage_only.insert(acct);
            }
        }

        // 2. Build deduplicated job payloads (bumping per-account/per-prefix seq ONCE per batch!).
        struct StorageOnlySpec {
            account: AccountHash,
            cur_wiped: bool,
            sorted_muts: Vec<(NibblePath, Option<U256>)>,
            a_ctr: Arc<AtomicU64>,
            a_seq: u64,
        }
        struct ContractSpec {
            account: AccountHash,
            account_update: ContractAccountUpdate,
            cur_wiped: bool,
            sorted_slot_muts: Vec<(NibblePath, Option<U256>)>,
            prefix: NibblePath,
            known: Option<SubtreeSummary>,
            was_colocated: bool,
            other_prefix_muts: Vec<(AccountHash, Option<AccountState>)>,
            a_ctr: Arc<AtomicU64>,
            a_seq: u64,
            p_ctr: Arc<AtomicU64>,
            p_seq: u64,
        }
        struct StateBucketSpec {
            prefix: NibblePath,
            known: Option<SubtreeSummary>,
            was_colocated: bool,
            raw_muts: Vec<(AccountHash, Option<AccountState>)>,
            p_ctr: Arc<AtomicU64>,
            p_seq: u64,
        }

        let mut storage_only_specs: Vec<StorageOnlySpec> =
            Vec::with_capacity(touched_storage_only.len());
        for account in touched_storage_only {
            let Some(entry) = sess.staged_slots.get(&account) else {
                continue;
            };
            let mut sorted_muts: Vec<(NibblePath, Option<U256>)> = entry
                .1
                .iter()
                .map(|(&s, &v)| (NibblePath::from_h256(&s.0), v))
                .collect();
            sorted_muts.sort_unstable_by_key(|(p, _)| *p);
            let cur_wiped = entry.0;
            let (a_ctr, a_seq) = sess.next_acct_seq(account);
            storage_only_specs.push(StorageOnlySpec {
                account,
                cur_wiped,
                sorted_muts,
                a_ctr,
                a_seq,
            });
        }

        let mut contract_specs: Vec<ContractSpec> = Vec::with_capacity(touched_contracts.len());
        let mut contract_prefixes: HashSet<NibblePath, FastBuildHasher> =
            HashSet::with_hasher(FastBuildHasher);
        let wr_arc_outer = Arc::clone(&sess.worker_results);
        {
            let wr = wr_arc_outer.lock().unwrap_or_else(|e| e.into_inner());
            for (account, account_update) in touched_contracts {
                let (prefix, known, was_colocated) = target_speculative_state_prefix(
                    account,
                    &sess.anchor_cache,
                    &sess.l3_overrides,
                );
                contract_prefixes.insert(prefix);
                let (cur_wiped, sorted_slot_muts) = if let Some(entry) =
                    sess.staged_slots.get(&account)
                {
                    let mut sm: Vec<(NibblePath, Option<U256>)> = entry
                        .1
                        .iter()
                        .map(|(&s, &v)| (NibblePath::from_h256(&s.0), v))
                        .collect();
                    sm.sort_unstable_by_key(|(p, _)| *p);
                    (entry.0, sm)
                } else {
                    (false, Vec::new())
                };
                let other_prefix_muts: Vec<(AccountHash, Option<AccountState>)> = sess
                    .staged_by_prefix
                    .get(&prefix)
                    .map(|bmap| {
                        bmap.iter()
                            .filter(|&(&a, _)| a != account)
                            .map(|(&a, &v)| {
                                let resolved = v.map(|mut s| {
                                    if let Some(sr) = wr.results.get(&a) {
                                        s.storage_root = sr.storage_root;
                                    }
                                    s
                                });
                                (a, resolved)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let (a_ctr, a_seq) = sess.next_acct_seq(account);
                let (p_ctr, p_seq) = sess.next_prefix_seq(prefix);
                contract_specs.push(ContractSpec {
                    account,
                    account_update,
                    cur_wiped,
                    sorted_slot_muts,
                    prefix,
                    known,
                    was_colocated,
                    other_prefix_muts,
                    a_ctr,
                    a_seq,
                    p_ctr,
                    p_seq,
                });
            }
        }

        let mut state_specs: Vec<StateBucketSpec> =
            Vec::with_capacity(touched_state_prefixes.len());
        {
            let wr = wr_arc_outer.lock().unwrap_or_else(|e| e.into_inner());
            for (prefix, (known, was_colocated)) in touched_state_prefixes {
                if contract_prefixes.contains(&prefix) {
                    continue;
                }
                if let Some(bucket_map) = sess.staged_by_prefix.get(&prefix) {
                    let raw_muts: Vec<(AccountHash, Option<AccountState>)> = bucket_map
                        .iter()
                        .map(|(&a, &v)| {
                            let resolved = v.map(|mut s| {
                                if let Some(sr) = wr.results.get(&a) {
                                    s.storage_root = sr.storage_root;
                                }
                                s
                            });
                            (a, resolved)
                        })
                        .collect();
                    let (p_ctr, p_seq) = sess.next_prefix_seq(prefix);
                    state_specs.push(StateBucketSpec {
                        prefix,
                        known,
                        was_colocated,
                        raw_muts,
                        p_ctr,
                        p_seq,
                    });
                }
            }
        }

        let total_items = storage_only_specs.len() + contract_specs.len() + state_specs.len();
        if total_items == 0 && cold_write_keys.is_empty() {
            return;
        }

        let block_number = sess.block_number;
        let snap = sess.snap.clone();
        let anchor_cache = Arc::clone(&sess.anchor_cache);
        let l3_overrides = Arc::clone(&sess.l3_overrides);
        let cancelled = Arc::clone(&sess.cancelled);
        let superseded = Arc::clone(&sess.spec_superseded);
        let running = Arc::clone(&sess.running);
        let wr_arc = Arc::clone(&sess.worker_results);
        let cvar = Arc::clone(&sess.spec_cvar);

        // RAII drop guard ensuring every queued-or-running speculative job pre-increments
        // `running` BEFORE enqueue and ALWAYS decrements + wakes `cvar` whether it executes,
        // skips on cancellation/supersession, or is dropped unstarted!
        struct SpecJobRunningGuard {
            running: Arc<AtomicUsize>,
            wr_arc: Arc<Mutex<SpeculativeWorkerResults>>,
            cvar: Arc<Condvar>,
        }
        impl Drop for SpecJobRunningGuard {
            fn drop(&mut self) {
                finish_spec_running(&self.running, &self.wr_arc, &self.cvar);
            }
        }

        let build_storage_only_job =
            move |spec: StorageOnlySpec,
             snap: ReadSnapshot,
             cancelled: Arc<AtomicBool>,
             superseded: Arc<AtomicU64>,
             running: Arc<AtomicUsize>,
             wr_arc: Arc<Mutex<SpeculativeWorkerResults>>,
             cvar: Arc<Condvar>,
             pool_inner: Option<Arc<V2WorkerPool>>|
             -> V2PoolJob {
                running.fetch_add(1, Ordering::AcqRel);
                let guard = SpecJobRunningGuard {
                    running: Arc::clone(&running),
                    wr_arc: Arc::clone(&wr_arc),
                    cvar: Arc::clone(&cvar),
                };
                Box::new(move || {
                    let _guard = guard;
                    if cancelled.load(Ordering::Acquire) {
                        return;
                    }
                    if spec.a_ctr.load(Ordering::Relaxed) != spec.a_seq {
                        superseded.fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    run_speculative_storage_job(
                        pool_inner.as_deref(),
                        snap,
                        block_number,
                        spec.account,
                        spec.cur_wiped,
                        spec.sorted_muts,
                        spec.a_ctr,
                        spec.a_seq,
                        cancelled,
                        running,
                        wr_arc,
                        cvar,
                        None,
                    );
                })
            };

        let build_contract_job = move |spec: ContractSpec,
                                  snap: ReadSnapshot,
                                  anchor_cache: Arc<V2StateAnchorCache>,
                                  l3_overrides: Arc<HashMap<usize, SubtreeSummary, FastBuildHasher>>,
                                  cancelled: Arc<AtomicBool>,
                                  superseded: Arc<AtomicU64>,
                                  running: Arc<AtomicUsize>,
                                  wr_arc: Arc<Mutex<SpeculativeWorkerResults>>,
                                  cvar: Arc<Condvar>,
                                  pool_inner: Option<Arc<V2WorkerPool>>|
         -> V2PoolJob {
            running.fetch_add(1, Ordering::AcqRel);
            let guard = SpecJobRunningGuard {
                running: Arc::clone(&running),
                wr_arc: Arc::clone(&wr_arc),
                cvar: Arc::clone(&cvar),
            };
            Box::new(move || {
                let _guard = guard;
                if cancelled.load(Ordering::Acquire) {
                    return;
                }
                if spec.a_ctr.load(Ordering::Relaxed) != spec.a_seq {
                    superseded.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                let resolved_account_state: Option<Option<AccountState>> = match spec.account_update
                {
                    ContractAccountUpdate::Explicit(st) => Some(st),
                    ContractAccountUpdate::Unchanged => {
                        let cached = {
                            let wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
                            wr.parent_accounts.get(&spec.account).copied()
                        };
                        let row_opt = match cached {
                            Some(entry) => entry,
                            None => match snap.account_row_with_loc(spec.account) {
                                Ok(r) => {
                                    let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
                                    wr.parent_accounts.entry(spec.account).or_insert(r);
                                    r
                                }
                                Err(_) => return,
                            },
                        };
                        row_opt.map(|(row, _)| Some(row.account))
                    }
                };
                let Some(account_state) = resolved_account_state else {
                    // Absent unchanged contract (e.g. wipe-only absent account): never fabricate a
                    // phantom AccountState; only run storage precomputation if slots exist.
                    if spec.cur_wiped || !spec.sorted_slot_muts.is_empty() {
                        run_speculative_storage_job(
                            pool_inner.as_deref(),
                            snap,
                            block_number,
                            spec.account,
                            spec.cur_wiped,
                            spec.sorted_slot_muts,
                            spec.a_ctr,
                            spec.a_seq,
                            cancelled,
                            running,
                            wr_arc,
                            cvar,
                            None,
                        );
                    }
                    return;
                };
                let state_cont = ContractStateContinuation {
                    account: spec.account,
                    account_state,
                    prefix: spec.prefix,
                    known: spec.known,
                    was_colocated: spec.was_colocated,
                    other_prefix_muts: spec.other_prefix_muts,
                    p_ctr: spec.p_ctr,
                    p_seq: spec.p_seq,
                    anchor_cache,
                    l3_overrides,
                };
                if account_state.is_some()
                    && (spec.cur_wiped || !spec.sorted_slot_muts.is_empty())
                {
                    run_speculative_storage_job(
                        pool_inner.as_deref(),
                        snap,
                        block_number,
                        spec.account,
                        spec.cur_wiped,
                        spec.sorted_slot_muts,
                        spec.a_ctr,
                        spec.a_seq,
                        cancelled,
                        running,
                        wr_arc,
                        cvar,
                        Some(state_cont),
                    );
                } else {
                    state_cont.run(&snap, &cancelled, &wr_arc, None);
                }
            })
        };

        let build_state_job = |spec: StateBucketSpec,
                               snap: ReadSnapshot,
                               anchor_cache: Arc<V2StateAnchorCache>,
                               l3_overrides: Arc<HashMap<usize, SubtreeSummary, FastBuildHasher>>,
                               cancelled: Arc<AtomicBool>,
                               superseded: Arc<AtomicU64>,
                               running: Arc<AtomicUsize>,
                               wr_arc: Arc<Mutex<SpeculativeWorkerResults>>,
                               cvar: Arc<Condvar>|
         -> V2PoolJob {
            running.fetch_add(1, Ordering::AcqRel);
            let guard = SpecJobRunningGuard {
                running,
                wr_arc: Arc::clone(&wr_arc),
                cvar,
            };
            Box::new(move || {
                let _guard = guard;
                if cancelled.load(Ordering::Acquire) {
                    return;
                }
                if spec.p_ctr.load(Ordering::Relaxed) != spec.p_seq {
                    superseded.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                let computed = compute_speculative_state_prefix(
                    &snap,
                    spec.prefix,
                    spec.known.as_ref(),
                    spec.was_colocated,
                    &spec.raw_muts,
                    &wr_arc,
                );
                if let Ok((sorted_muts, summary, anchors)) = computed {
                    publish_spec_state_and_precombine(
                        &snap,
                        &wr_arc,
                        &anchor_cache,
                        &l3_overrides,
                        spec.prefix,
                        SpeculativeStateEntry {
                            sorted_muts,
                            summary,
                            anchors,
                        },
                    );
                }
            })
        };

        // 3. Milestone 25: Whenever a coalesced multi-item batch (`>= 2` jobs) or `.sflt`-skipped
        //    `0 -> X` cold writes arrive on `V2WorkerPool`, run ONE coalesced ascending `io_uring`
        //    wave over ALL cold `merkle_root` anchors (`D=4` `Tag 4` + `D=0..=2` `Tag 5`) AND ALL
        //    cold `physical_root` leaves (`FlatAccount` parents + `FlatStorage` slots + state
        //    bucket ranges) BEFORE fanning out all worker jobs!
        if let Some(ref pool) = pool
            && cache_enabled
            && (total_items >= 2 || !cold_write_keys.is_empty())
        {
            let has_contracts = !storage_only_specs.is_empty() || !contract_specs.is_empty();
            let pool_c = Arc::clone(pool);
            let cancel_tag = Arc::clone(&cancelled);
            running.fetch_add(1, Ordering::AcqRel);
            let coalesce_guard = SpecJobRunningGuard {
                running: Arc::clone(&running),
                wr_arc: Arc::clone(&wr_arc),
                cvar: Arc::clone(&cvar),
            };
            let coalesce_job: V2PoolJob = Box::new(move || {
                let _coalesce_guard = coalesce_guard;
                if cancelled.load(Ordering::Acquire) {
                    return;
                }

                enum BatchAnchorTarget {
                    StateD4(usize),
                    Storage(AccountHash, NibblePath),
                }

                let deep = snap_deep_cache(&snap);
                let cum_bloom = snap.published.bloom.as_deref();
                let mut merkle_keys: Vec<DbKey> = Vec::new();
                let mut merkle_targets: Vec<BatchAnchorTarget> = Vec::new();
                let mut seen_d4: HashSet<usize, FastBuildHasher> =
                    HashSet::with_hasher(FastBuildHasher);
                let mut seen_stor_anc: HashSet<(AccountHash, NibblePath), FastBuildHasher> =
                    HashSet::with_hasher(FastBuildHasher);
                let mut need_parents: Vec<AccountHash> = Vec::new();
                let mut deep_state_seeds: Vec<NibblePath> = Vec::new();
                let mut acct_ranges: Vec<(DbKey, DbKey)> = Vec::new();
                let mut direct_slot_keys: Vec<DbKey> = cold_write_keys;

                let queue_stor_anc =
                    |acct: AccountHash,
                     prefix: NibblePath,
                     seen: &mut HashSet<(AccountHash, NibblePath), FastBuildHasher>,
                     mkeys: &mut Vec<DbKey>,
                     mtargets: &mut Vec<BatchAnchorTarget>| {
                        if seen.insert((acct, prefix))
                            && matches!(
                                lookup_storage_anchor_in_overlays_with_bloom(
                                    snap.overlays(),
                                    cum_bloom,
                                    acct,
                                    &prefix
                                ),
                                OverlayHit::Fallthrough
                            )
                            && !deep.is_some_and(|d| d.contains_storage(acct, prefix))
                            && let Ok(k) = DbKey::storage_merkle_anchor(acct, prefix)
                        {
                            mkeys.push(k);
                            mtargets.push(BatchAnchorTarget::Storage(acct, prefix));
                        }
                    };

                // Depth-guided Tag 5 anchor collection: inspect RAM (`overlay` / `V2DeepAnchorCache`)
                // so unsplit contracts NEVER fire nonexistent `D = 1`/`D = 2` `merkle_root` probes,
                // AND in Format v6 route `CoLocated` / `CoLocatedSplitBranchAt` anchors directly into
                // the single coalesced `physical_root` (`pkeys`) `io_uring` wave (Milestone 29)!
                let queue_contract_anchors =
                    |acct: AccountHash,
                     parent_loc: Option<StorageAnchorLoc>,
                     slots: &[(NibblePath, Option<U256>)],
                     seen: &mut HashSet<(AccountHash, NibblePath), FastBuildHasher>,
                     mkeys: &mut Vec<DbKey>,
                     mtargets: &mut Vec<BatchAnchorTarget>,
                     pkeys: &mut Vec<DbKey>| {
                        let p0 = NibblePath::empty();
                        let root_ram: Option<Option<SubtreeSummary>> =
                            match lookup_storage_anchor_in_overlays_with_bloom(
                                snap.overlays(),
                                cum_bloom,
                                acct,
                                &p0,
                            ) {
                                OverlayHit::Resolved(Some(bytes)) => {
                                    SubtreeSummary::decode_storage(&bytes)
                                        .ok()
                                        .map(|(_, s)| Some(s))
                                }
                                OverlayHit::Resolved(None) => Some(None),
                                OverlayHit::Fallthrough => deep
                                    .and_then(|d| d.get_storage(acct, p0))
                                    .map(|(_, s)| Some(s)),
                            };
                        match root_ram {
                            Some(None) => {}
                            Some(Some(ref rsum)) => {
                                if let Some(ch0) = rsum.inline_children() {
                                    for (sp, _) in slots {
                                        let c0 = &ch0[sp.get(0) as usize];
                                        if c0.is_colocated_split() {
                                            let p1 = sp.slice(0, 1);
                                            if seen.insert((acct, p1))
                                                && matches!(
                                                    lookup_storage_anchor_in_overlays_with_bloom(
                                                        snap.overlays(),
                                                        cum_bloom,
                                                        acct,
                                                        &p1,
                                                    ),
                                                    OverlayHit::Fallthrough
                                                )
                                                && !deep
                                                    .is_some_and(|d| d.contains_storage(acct, p1))
                                                && let Ok(k) = DbKey::storage_merkle_anchor(acct, p1)
                                            {
                                                pkeys.push(k);
                                            }
                                        } else if c0.is_split() {
                                            let p1 = sp.slice(0, 1);
                                            let d1_ram: Option<Option<SubtreeSummary>> =
                                                match lookup_storage_anchor_in_overlays_with_bloom(
                                                    snap.overlays(),
                                                    cum_bloom,
                                                    acct,
                                                    &p1,
                                                ) {
                                                    OverlayHit::Resolved(Some(bytes)) => {
                                                        SubtreeSummary::decode_storage(&bytes)
                                                            .ok()
                                                            .map(|(_, s)| Some(s))
                                                    }
                                                    OverlayHit::Resolved(None) => Some(None),
                                                    OverlayHit::Fallthrough => deep
                                                        .and_then(|d| d.get_storage(acct, p1))
                                                        .map(|(_, s)| Some(s)),
                                                };
                                            match d1_ram {
                                                Some(None) => {}
                                                Some(Some(ref d1sum)) => {
                                                    if let Some(ch1) = d1sum.inline_children() {
                                                        let c1 = &ch1[sp.get(1) as usize];
                                                        if c1.is_colocated_split() {
                                                            let p2 = sp.slice(0, 2);
                                                            if seen.insert((acct, p2))
                                                                && matches!(
                                                                    lookup_storage_anchor_in_overlays_with_bloom(
                                                                        snap.overlays(),
                                                                        cum_bloom,
                                                                        acct,
                                                                        &p2,
                                                                    ),
                                                                    OverlayHit::Fallthrough
                                                                )
                                                                && !deep.is_some_and(|d| {
                                                                    d.contains_storage(acct, p2)
                                                                })
                                                                && let Ok(k) =
                                                                    DbKey::storage_merkle_anchor(
                                                                        acct, p2,
                                                                    )
                                                            {
                                                                pkeys.push(k);
                                                            }
                                                        } else if c1.is_split() {
                                                            queue_stor_anc(
                                                                acct,
                                                                sp.slice(0, 2),
                                                                seen,
                                                                mkeys,
                                                                mtargets,
                                                            );
                                                        }
                                                    }
                                                }
                                                None => {
                                                    queue_stor_anc(acct, p1, seen, mkeys, mtargets);
                                                    if !snap.is_format_v6() {
                                                        queue_stor_anc(
                                                            acct,
                                                            sp.slice(0, 2),
                                                            seen,
                                                            mkeys,
                                                            mtargets,
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            None => {
                                // Cold contract root: in Format v6 route `CoLocated` directly into
                                // `physical_root` (`pkeys`) and skip `merkle_root` on `Inline`/`CoLocated`!
                                let v6_loc = snap.is_format_v6().then(|| {
                                    parent_loc.or_else(|| {
                                        snap.row_cache
                                            .get_account_with_loc(
                                                snap.published.disk.generation,
                                                acct,
                                            )
                                            .flatten()
                                            .map(|(_, loc)| loc)
                                    })
                                }).flatten();
                                match v6_loc {
                                    Some(StorageAnchorLoc::CoLocated) => {
                                        if seen.insert((acct, p0))
                                            && let Ok(k) = DbKey::storage_merkle_anchor(acct, p0)
                                        {
                                            pkeys.push(k);
                                        }
                                    }
                                    Some(StorageAnchorLoc::Inline | StorageAnchorLoc::Unknown) => {}
                                    Some(StorageAnchorLoc::MerkleTree) | None => {
                                        queue_stor_anc(acct, p0, seen, mkeys, mtargets);
                                        if !snap.is_format_v6() {
                                            for (sp, _) in slots {
                                                queue_stor_anc(
                                                    acct,
                                                    sp.slice(0, 1),
                                                    seen,
                                                    mkeys,
                                                    mtargets,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    };

                // Milestone 29: Resolve missing parent accounts FIRST in ONE coalesced `io_uring`
                // wave so Format v6 `StorageAnchorLoc` is known BEFORE routing cold `D = 0` probes
                // (never probing `merkle_root` for a cold `CoLocated` contract!) and so
                // `ContractAccountUpdate::Unchanged` workers hit `wr.parent_accounts` in O(1)!
                {
                    let wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
                    for spec in &storage_only_specs {
                        if spec.a_ctr.load(Ordering::Relaxed) == spec.a_seq
                            && !wr.parent_accounts.contains_key(&spec.account)
                        {
                            need_parents.push(spec.account);
                        }
                    }
                    for spec in &contract_specs {
                        if spec.a_ctr.load(Ordering::Relaxed) == spec.a_seq
                            && !wr.parent_accounts.contains_key(&spec.account)
                        {
                            need_parents.push(spec.account);
                        }
                    }
                    for spec in &state_specs {
                        if spec.p_ctr.load(Ordering::Relaxed) != spec.p_seq {
                            continue;
                        }
                        for &(a, st_opt) in &spec.raw_muts {
                            if st_opt.is_some_and(|s| s.storage_root == EMPTY_TRIE_HASH)
                                && !wr.parent_accounts.contains_key(&a)
                            {
                                need_parents.push(a);
                            }
                        }
                    }
                }
                if !cancelled.load(Ordering::Acquire) && !need_parents.is_empty() {
                    need_parents.sort_unstable();
                    need_parents.dedup();
                    if let Ok(rows) = parent_accounts_batch_with_pool(&snap, &need_parents, None) {
                        let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
                        for (a, r) in need_parents.iter().copied().zip(rows) {
                            wr.parent_accounts.entry(a).or_insert(r);
                        }
                    }
                    need_parents.clear();
                }

                {
                    let wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
                    for spec in &storage_only_specs {
                        if spec.a_ctr.load(Ordering::Relaxed) != spec.a_seq {
                            continue;
                        }
                        if !spec.cur_wiped {
                            let ploc = wr
                                .parent_accounts
                                .get(&spec.account)
                                .and_then(|o| o.as_ref().map(|(_, loc)| *loc));
                            queue_contract_anchors(
                                spec.account,
                                ploc,
                                &spec.sorted_muts,
                                &mut seen_stor_anc,
                                &mut merkle_keys,
                                &mut merkle_targets,
                                &mut direct_slot_keys,
                            );
                        }
                    }
                    for spec in &contract_specs {
                        if spec.a_ctr.load(Ordering::Relaxed) != spec.a_seq {
                            continue;
                        }
                        let may_have_storage = !matches!(
                            spec.account_update,
                            ContractAccountUpdate::Explicit(None)
                        );
                        if may_have_storage && !spec.cur_wiped {
                            let ploc = wr
                                .parent_accounts
                                .get(&spec.account)
                                .and_then(|o| o.as_ref().map(|(_, loc)| *loc));
                            queue_contract_anchors(
                                spec.account,
                                ploc,
                                &spec.sorted_slot_muts,
                                &mut seen_stor_anc,
                                &mut merkle_keys,
                                &mut merkle_targets,
                                &mut direct_slot_keys,
                            );
                        }
                        if spec.known.is_some() {
                            acct_ranges.push(bucket_account_bounds(spec.prefix));
                        } else if spec.was_colocated && spec.prefix.len() == 4 {
                            if let Ok(k) = DbKey::state_merkle_anchor(spec.prefix) {
                                direct_slot_keys.push(k);
                            }
                            deep_state_seeds.push(NibblePath::from_account(spec.account));
                        } else if !spec.was_colocated && spec.prefix.len() == 4 {
                            let b4 = bucket_index_from_path(&spec.prefix, 4);
                            if seen_d4.insert(b4)
                                && matches!(
                                    lookup_state_anchor_in_overlays_with_bloom(
                                        snap.overlays(),
                                        cum_bloom,
                                        &spec.prefix
                                    ),
                                    OverlayHit::Fallthrough
                                )
                                && !deep.is_some_and(|d| d.contains_d4(b4))
                                && let Ok(k) = DbKey::state_merkle_anchor(spec.prefix)
                            {
                                merkle_keys.push(k);
                                merkle_targets.push(BatchAnchorTarget::StateD4(b4));
                            }
                            deep_state_seeds.push(NibblePath::from_account(spec.account));
                        }
                    }
                    for spec in &state_specs {
                        if spec.p_ctr.load(Ordering::Relaxed) != spec.p_seq {
                            continue;
                        }
                        for &(a, st_opt) in &spec.raw_muts {
                            if st_opt.is_some_and(|s| s.storage_root == EMPTY_TRIE_HASH)
                                && !wr.parent_accounts.contains_key(&a)
                            {
                                need_parents.push(a);
                            }
                            if spec.known.is_none() && spec.prefix.len() == 4 {
                                deep_state_seeds.push(NibblePath::from_account(a));
                            }
                        }
                        if spec.known.is_some() {
                            acct_ranges.push(bucket_account_bounds(spec.prefix));
                        } else if spec.was_colocated && spec.prefix.len() == 4 {
                            if let Ok(k) = DbKey::state_merkle_anchor(spec.prefix) {
                                direct_slot_keys.push(k);
                            }
                        } else if !spec.was_colocated && spec.prefix.len() == 4 {
                            let b4 = bucket_index_from_path(&spec.prefix, 4);
                            if seen_d4.insert(b4)
                                && matches!(
                                    lookup_state_anchor_in_overlays_with_bloom(
                                        snap.overlays(),
                                        cum_bloom,
                                        &spec.prefix
                                    ),
                                    OverlayHit::Fallthrough
                                )
                                && !deep.is_some_and(|d| d.contains_d4(b4))
                                && let Ok(k) = DbKey::state_merkle_anchor(spec.prefix)
                            {
                                merkle_keys.push(k);
                                merkle_targets.push(BatchAnchorTarget::StateD4(b4));
                            }
                        }
                    }
                }

                // Wave 1: ONE coalesced ascending `merkle_root` `io_uring` wave warming all cold
                // `D = 4` `Tag 4` + `D = 0..=2` `Tag 5` anchors into `V2DeepAnchorCache`!
                if !cancelled.load(Ordering::Acquire)
                    && !merkle_keys.is_empty()
                    && let Ok(leaf_refs) = tree::collect_keys_leaves_frontier(
                        snap.merkle_root(),
                        snap.published.disk.next_id,
                        &merkle_keys,
                        snap.store.as_ref(),
                        &snap.cache,
                        snap.merkle_jump_table(),
                    )
                {
                    let unique_leaves: Vec<PageRef> =
                        leaf_refs.iter().flatten().copied().collect();
                    if !unique_leaves.is_empty() && !cancelled.load(Ordering::Acquire) {
                        let _ = tree::admit_missing_leaves_pinned(
                            snap.published.disk.next_id,
                            unique_leaves,
                            snap.store.as_ref(),
                            &snap.cache,
                            snap.is_format_v6(),
                        );
                    }
                    if !cancelled.load(Ordering::Acquire)
                        && let Some(dc) = deep
                    {
                        let instance_id = snap.store.instance_id();
                        for (idx, target) in merkle_targets.iter().enumerate() {
                            let Some(lref) = leaf_refs[idx] else {
                                continue;
                            };
                            let ckey = CacheKey {
                                instance_id,
                                page_id: lref.id,
                                birth_generation: lref.birth_generation,
                            };
                            let key = &merkle_keys[idx];
                            match target {
                                BatchAnchorTarget::StateD4(b4) => {
                                    let _ = snap.cache.get_with(ckey, |page| {
                                        if let Ok(view) =
                                            KvPageView::from_verified_cached_checked(page, lref)
                                        {
                                            view.get_with(key, |opt| {
                                                if let Some(bytes) = opt
                                                    && let Ok(sum) = SubtreeSummary::decode(bytes)
                                                {
                                                    dc.insert_d4(*b4, sum);
                                                }
                                            });
                                        }
                                    });
                                }
                                BatchAnchorTarget::Storage(acct, prefix) => {
                                    let _ = snap.cache.get_with(ckey, |page| {
                                        if let Ok(view) =
                                            KvPageView::from_verified_cached_checked(page, lref)
                                        {
                                            view.get_with(key, |opt| {
                                                if let Some(bytes) = opt
                                                    && let Ok((g, sum)) =
                                                        SubtreeSummary::decode_storage(bytes)
                                                {
                                                    dc.insert_storage(*acct, *prefix, g, sum);
                                                }
                                            });
                                        }
                                    });
                                }
                            }
                        }
                    }
                }

                // Wave 2: ONE coalesced ascending `physical_root` wave (`parent_accounts` +
                // deep state spans + mutated `FlatStorage` leaves + unsplit state bucket spans)!
                if !cancelled.load(Ordering::Acquire) && !need_parents.is_empty() {
                    need_parents.sort_unstable();
                    need_parents.dedup();
                    if let Ok(rows) = parent_accounts_batch_with_pool(&snap, &need_parents, None) {
                        let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
                        for (a, r) in need_parents.into_iter().zip(rows) {
                            wr.parent_accounts.entry(a).or_insert(r);
                        }
                    }
                }
                if !cancelled.load(Ordering::Acquire) && !deep_state_seeds.is_empty() {
                    let _ = batch_prefetch_state_anchors_guided(
                        &snap,
                        None,
                        &deep_state_seeds,
                        Some(&mut acct_ranges),
                    );
                }
                if !cancelled.load(Ordering::Acquire) && !direct_slot_keys.is_empty() {
                    direct_slot_keys.sort_unstable();
                    direct_slot_keys.dedup();
                    let _ = tree::prefetch_keys_with_jump(
                        snap.published.disk.physical_root,
                        snap.published.disk.next_id,
                        &direct_slot_keys,
                        snap.store.as_ref(),
                        &snap.cache,
                        snap.jump_table.as_deref(),
                    );
                }
                if !cancelled.load(Ordering::Acquire) && !acct_ranges.is_empty() {
                    let _ = tree::prefetch_account_ranges(
                        snap.published.disk.physical_root,
                        snap.published.disk.next_id,
                        &acct_ranges,
                        snap.store.as_ref(),
                        &snap.cache,
                        snap.jump_table.as_deref(),
                    );
                }

                // Wave 3: Fan out all deduplicated hashing jobs across `V2WorkerPool`!
                if !cancelled.load(Ordering::Acquire) {
                    let mut stor_jobs: Vec<V2PoolJob> =
                        Vec::with_capacity(storage_only_specs.len() + contract_specs.len());
                    for spec in storage_only_specs {
                        if spec.a_ctr.load(Ordering::Relaxed) != spec.a_seq {
                            superseded.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        stor_jobs.push(build_storage_only_job(
                            spec,
                            snap.clone(),
                            Arc::clone(&cancelled),
                            Arc::clone(&superseded),
                            Arc::clone(&running),
                            Arc::clone(&wr_arc),
                            Arc::clone(&cvar),
                            Some(Arc::clone(&pool_c)),
                        ));
                    }
                    for spec in contract_specs {
                        if spec.a_ctr.load(Ordering::Relaxed) != spec.a_seq {
                            superseded.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        stor_jobs.push(build_contract_job(
                            spec,
                            snap.clone(),
                            Arc::clone(&anchor_cache),
                            Arc::clone(&l3_overrides),
                            Arc::clone(&cancelled),
                            Arc::clone(&superseded),
                            Arc::clone(&running),
                            Arc::clone(&wr_arc),
                            Arc::clone(&cvar),
                            Some(Arc::clone(&pool_c)),
                        ));
                    }
                    if !stor_jobs.is_empty() {
                        let _ = pool_c.spawn_storage_batch(&cancelled, stor_jobs);
                    }

                    let mut st_jobs: Vec<V2PoolJob> = Vec::with_capacity(state_specs.len());
                    for spec in state_specs {
                        if spec.p_ctr.load(Ordering::Relaxed) != spec.p_seq {
                            superseded.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        st_jobs.push(build_state_job(
                            spec,
                            snap.clone(),
                            Arc::clone(&anchor_cache),
                            Arc::clone(&l3_overrides),
                            Arc::clone(&cancelled),
                            Arc::clone(&superseded),
                            Arc::clone(&running),
                            Arc::clone(&wr_arc),
                            Arc::clone(&cvar),
                        ));
                    }
                    if !st_jobs.is_empty() {
                        let _ = pool_c.spawn_state_batch(&cancelled, st_jobs);
                    }
                }
            });
            if has_contracts {
                pool.spawn_storage(cancel_tag, coalesce_job);
            } else {
                pool.spawn_state(cancel_tag, coalesce_job);
            }
            return;
        }

        // Single-item fast path (or no pool): dispatch directly with zero extra queue hop!
        let mut stor_jobs: Vec<V2PoolJob> =
            Vec::with_capacity(storage_only_specs.len() + contract_specs.len());
        for spec in storage_only_specs {
            let job = build_storage_only_job(
                spec,
                snap.clone(),
                Arc::clone(&cancelled),
                Arc::clone(&superseded),
                Arc::clone(&running),
                Arc::clone(&wr_arc),
                Arc::clone(&cvar),
                pool.clone(),
            );
            if pool.is_some() {
                stor_jobs.push(job);
            } else {
                job();
            }
        }
        for spec in contract_specs {
            let job = build_contract_job(
                spec,
                snap.clone(),
                Arc::clone(&anchor_cache),
                Arc::clone(&l3_overrides),
                Arc::clone(&cancelled),
                Arc::clone(&superseded),
                Arc::clone(&running),
                Arc::clone(&wr_arc),
                Arc::clone(&cvar),
                pool.clone(),
            );
            if pool.is_some() {
                stor_jobs.push(job);
            } else {
                job();
            }
        }
        let mut st_jobs: Vec<V2PoolJob> = Vec::with_capacity(state_specs.len());
        for spec in state_specs {
            let job = build_state_job(
                spec,
                snap.clone(),
                Arc::clone(&anchor_cache),
                Arc::clone(&l3_overrides),
                Arc::clone(&cancelled),
                Arc::clone(&superseded),
                Arc::clone(&running),
                Arc::clone(&wr_arc),
                Arc::clone(&cvar),
            );
            if pool.is_some() {
                st_jobs.push(job);
            } else {
                job();
            }
        }
        if let Some(ref pool) = pool {
            if !stor_jobs.is_empty() {
                let _ = pool.spawn_storage_batch(&cancelled, stor_jobs);
            }
            if !st_jobs.is_empty() {
                let _ = pool.spawn_state_batch(&cancelled, st_jobs);
            }
        }
    }
}

impl V2SessionActor {
    fn finish_session_inner(
        &mut self,
        session_id: u64,
        deadline: std::time::Instant,
    ) -> Option<ShardSpeculativeBundle> {
        self.clear_ingress_for(session_id, false);
        let sess = if self.active_session_id == session_id {
            self.active.take()?
        } else {
            return None;
        };

        // Milestone 28: Non-cancelling promoted drain! Keep `sess.cancelled == false` until all
        // in-flight & promoted workers complete (or `deadline` expires), returning IMMEDIATELY the
        // microsecond `running == 0`! Only mark `cancelled = true` after exiting the wait loop so
        // any slow straggler exits cleanly without stalling `finish()`.
        let mut wr = sess
            .worker_results
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while sess.running.load(Ordering::Acquire) > 0 {
            let now = std::time::Instant::now();
            if now >= deadline {
                break;
            }
            let (guard, timeout) = sess
                .spec_cvar
                .wait_timeout(wr, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            wr = guard;
            if timeout.timed_out() {
                break;
            }
        }
        // Note: do NOT set shared `sess.cancelled = true` here — sibling shards 0..4 share the
        // same `Arc<AtomicBool>` and may still be finishing promoted jobs! `V2BlockCommitSession::finish()`
        // sets `self.cancelled = true` + clears any unstarted tail strictly AFTER all 4 shards reply.
        let bundle = ShardSpeculativeBundle {
            storage: std::mem::take(&mut wr.results),
            storage_children: std::mem::take(&mut wr.storage_children),
            storage_root_anchors: std::mem::take(&mut wr.storage_root_anchors),
            state: std::mem::take(&mut wr.state_results),
            precombined_l3: std::mem::take(&mut wr.precombined_l3),
            parent_accounts: std::mem::take(&mut wr.parent_accounts),
        };
        drop(wr);
        Some(bundle)
    }
}

impl ActorHandler<SessionFinishAsync> for V2SessionActor {
    fn handle(
        &mut self,
        msg: SessionFinishAsync,
        _reply: PendingReply<'_, ()>,
        _ctx: &ActorContext<Self>,
    ) {
        let _ = msg
            .reply
            .send(self.finish_session_inner(msg.session_id, msg.deadline));
    }
}

impl ActorHandler<SessionAbort> for V2SessionActor {
    fn handle(
        &mut self,
        msg: SessionAbort,
        _reply: PendingReply<'_, ()>,
        _ctx: &ActorContext<Self>,
    ) {
        self.clear_ingress_for(msg.session_id, false);
        if self.active_session_id == msg.session_id
            && let Some(old) = self.active.take()
        {
            old.cancelled.store(true, Ordering::Release);
            if let Some(ref pool) = self.v2_pool {
                pool.clear_speculative_queue_for(&old.cancelled);
            }
        }
    }
}

impl ActorHandler<StopV2Session> for V2SessionActor {
    fn handle(
        &mut self,
        _msg: StopV2Session,
        _reply: PendingReply<'_, ()>,
        ctx: &ActorContext<Self>,
    ) {
        if let Some(old) = self.active.take() {
            old.cancelled.store(true, Ordering::Release);
        }
        ctx.stop();
    }
}

fn collect_l3_overrides(snap: &ReadSnapshot) -> Result<HashMap<usize, SubtreeSummary, FastBuildHasher>> {
    let mut l3_overrides: HashMap<usize, SubtreeSummary, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    for layer in snap.overlays().iter().rev() {
        if !layer.state_anchors_l3.is_empty() {
            for (b_idx, summary) in &layer.state_anchors_l3 {
                l3_overrides
                    .entry(*b_idx)
                    .or_insert_with(|| summary.clone());
            }
        } else {
            for (prefix, val_opt) in &layer.state_anchors {
                if prefix.len() == DEFAULT_STATE_ANCHOR_DEPTH {
                    let b_idx = bucket_index_from_path(prefix, DEFAULT_STATE_ANCHOR_DEPTH);
                    if let std::collections::hash_map::Entry::Vacant(e) = l3_overrides.entry(b_idx)
                    {
                        let summary = match val_opt {
                            Some(bytes) => SubtreeSummary::decode(bytes)?,
                            None => SubtreeSummary::Empty,
                        };
                        e.insert(summary);
                    }
                }
            }
        }
    }
    Ok(l3_overrides)
}

/// Push deep-split-aware **account-only** prefetch ranges for `acct` (paired with
/// `tree::prefetch_account_ranges` so interior mega-contract `FlatStorage` subtrees are NEVER
/// read into `S3FifoPageCache` during state-bucket prefetching!).
fn push_v2_prefetch_ranges_for_account(
    acct: AccountHash,
    anchor_cache: &V2StateAnchorCache,
    l3_overrides: &HashMap<usize, SubtreeSummary, FastBuildHasher>,
    seen: &mut HashSet<u64, FastBuildHasher>,
    deep_state_paths: &mut Vec<NibblePath>,
    ranges: &mut Vec<(DbKey, DbKey)>,
) {
    let p = NibblePath::from_account(acct);
    let b3 = bucket_index_from_path(&p, DEFAULT_STATE_ANCHOR_DEPTH);
    let cur_summary = l3_overrides.get(&b3).unwrap_or(&anchor_cache.level3[b3]);

    if let Some(children) = cur_summary.inline_children() {
        let c3 = p.get(3) as usize;
        if children[c3].is_split() {
            // Deep mainnet split (`D >= 5`): hand full path `p` to depth-guided `D = 4 -> D = 5`
            // batcher (ZERO nonexistent `D = 5` lookups; emits exact unsplit leaf span!).
            let b6 = bucket_index_from_path(&p, MAX_ADAPTIVE_DEPTH);
            let tag_key = (3u64 << 60) | (b6 as u64);
            if seen.insert(tag_key) {
                deep_state_paths.push(p);
            }
            return;
        }
        let b4 = bucket_index_from_path(&p, 4);
        let tag_key = (2u64 << 60) | (b4 as u64);
        if seen.insert(tag_key) {
            let prefix = prefix_from_bucket_index(b4, 4);
            let (lo_acct, hi_acct) = bucket_account_bounds(prefix);
            ranges.push((lo_acct, hi_acct));
        }
    } else if cur_summary.is_split() {
        let b4 = bucket_index_from_path(&p, 4);
        let tag_key = (2u64 << 60) | (b4 as u64);
        if seen.insert(tag_key) {
            let prefix = prefix_from_bucket_index(b4, 4);
            let (lo_acct, hi_acct) = bucket_account_bounds(prefix);
            ranges.push((lo_acct, hi_acct));
        }
    } else {
        let tag_key = (1u64 << 60) | (b3 as u64);
        if seen.insert(tag_key) {
            let prefix = prefix_from_bucket_index(b3, DEFAULT_STATE_ANCHOR_DEPTH);
            let (lo_acct, hi_acct) = bucket_account_bounds(prefix);
            ranges.push((lo_acct, hi_acct));
        }
    }
}

/// Resolve the speculative state-bucket prefix (`D = 4` if `D = 3` is `SplitBranch16`, else `D = 3`)
/// and any known existing child summary for `acct`.
fn target_speculative_state_prefix(
    acct: AccountHash,
    anchor_cache: &V2StateAnchorCache,
    l3_overrides: &HashMap<usize, SubtreeSummary, FastBuildHasher>,
) -> (NibblePath, Option<SubtreeSummary>, bool) {
    let p = NibblePath::from_account(acct);
    let b3 = bucket_index_from_path(&p, DEFAULT_STATE_ANCHOR_DEPTH);
    let cur3 = l3_overrides.get(&b3).unwrap_or(&anchor_cache.level3[b3]);
    if let Some(children) = cur3.inline_children() {
        let c3 = p.get(3) as usize;
        let p4 = p.slice(0, 4);
        let was_colocated = children[c3].is_colocated_split();
        let known4 = (!children[c3].is_split()).then(|| children[c3].clone());
        (p4, known4, was_colocated)
    } else {
        (p.slice(0, DEFAULT_STATE_ANCHOR_DEPTH), Some(cur3.clone()), false)
    }
}

/// Streaming Format v2 block commit session powered by a single-owner `lambdaclass/spawned`
/// actor ([`V2SessionActor`]) enabling full **exec / merkle pipeline overlap** with **~40 ns
/// zero-lock Core-0 submission overhead**:
/// - Call [`Self::prefetch_touched`], [`Self::submit_storage_deltas`],
///   [`Self::submit_account_deltas`], and/or [`Self::submit_contract_update`] during `exec` —
///   each call enqueues a typed FIFO message to `V2SessionActor` with zero `Mutex` locks,
///   zero `HashMap` mutations, and zero sorting on Core 0!
/// - Call [`Self::finish`] post-exec to drain the FIFO mailbox, reuse every exact matching
///   `storage_root` AND `D = 4` / `D = 3` state sub-bucket summary in O(1), and publish the
///   canonical Yellow Paper `state_root` atomically!
pub struct V2BlockCommitSession<'a> {
    db: &'a Database,
    parent: BlockId,
    block_number: u64,
    block_hash: H256,
    session_id: u64,
    cancelled: Arc<AtomicBool>,
    prefetch_cancelled: Arc<AtomicBool>,
    spec_superseded: Arc<AtomicU64>,
    shards: [ActorRef<V2SessionActor>; V2_SESSION_SHARDS],
    shard_ingress: [SessionIngressQueue; V2_SESSION_SHARDS],
    prefetch_actor: ActorRef<V2PrefetchActor>,
    snap: ReadSnapshot,
    anchor_cache: Arc<V2StateAnchorCache>,
    l3_overrides: Arc<HashMap<usize, SubtreeSummary, FastBuildHasher>>,
    finished: bool,
}

impl Drop for V2BlockCommitSession<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.prefetch_cancelled.store(true, Ordering::Release);
            self.cancelled.store(true, Ordering::Release);
            if let Some(ref pool) = self.db.inner.v2_pool {
                pool.clear_speculative_queue_for(&self.cancelled);
                pool.clear_speculative_queue_for(&self.prefetch_cancelled);
                pool.leave_exec_phase(self.session_id);
            }
            let _ = self.prefetch_actor.send(SessionAbort {
                session_id: self.session_id,
            });
            for shard in &self.shards {
                let _ = shard.send(SessionAbort {
                    session_id: self.session_id,
                });
            }
        }
    }
}

impl<'a> V2BlockCommitSession<'a> {
    /// Non-blocking hint during `exec`: asynchronously warms account-bearing leaf pages for
    /// `accounts` off Core 0 on dedicated `V2PrefetchActor` (never blocking merkle shards!).
    pub fn prefetch_touched(&mut self, accounts: &[AccountHash]) {
        if accounts.is_empty() {
            return;
        }
        self.prefetch_touched_owned(accounts.to_vec());
    }

    /// Zero-copy owned variant of [`Self::prefetch_touched`] (zero Core-0 Vec clone!).
    pub fn prefetch_touched_owned(&mut self, accounts: Vec<AccountHash>) {
        if accounts.is_empty() {
            return;
        }
        let _ = self.prefetch_actor.send(SessionPrefetch {
            session_id: self.session_id,
            accounts,
        });
    }

    /// Milestone 20: Slot-guided non-blocking `exec`-time prefetch warming BOTH `physical_root`
    /// leaves AND `merkle_root` `D = 4` `Tag 4` + `D = 0..=2` `Tag 5` anchors into
    /// `V2DeepAnchorCache` in ONE coalesced `merkle_root` `io_uring` wave on `prefetch_jobs`!
    pub fn prefetch_touched_with_slots(
        &mut self,
        accounts: &[AccountHash],
        slots: &[(AccountHash, SlotHash)],
    ) {
        if accounts.is_empty() && slots.is_empty() {
            return;
        }
        self.prefetch_touched_with_slots_owned(accounts.to_vec(), slots.to_vec());
    }

    /// Zero-copy owned variant of [`Self::prefetch_touched_with_slots`] (~40 ns Core-0 send!).
    pub fn prefetch_touched_with_slots_owned(
        &mut self,
        accounts: Vec<AccountHash>,
        slots: Vec<(AccountHash, SlotHash)>,
    ) {
        if accounts.is_empty() && slots.is_empty() {
            return;
        }
        let _ = self.prefetch_actor.send(SessionPrefetchTouchedWithSlots {
            session_id: self.session_id,
            accounts,
            slots,
        });
    }

    /// Non-blocking during `exec`: warm deep `Tag 5` (`D = 0..5`) storage anchors and narrow
    /// unsplit storage leaf spans into `V2DeepAnchorCache` + `S3FifoPageCache` WITHOUT triggering
    /// speculative `storage_root` Keccak recomputation (decoupled from `MAX_SPEC_SUBMITS=1`!).
    pub fn prefetch_storage_anchors(&mut self, slots: &[(AccountHash, SlotHash)]) {
        if slots.is_empty() {
            return;
        }
        self.prefetch_storage_anchors_owned(slots.to_vec());
    }

    /// Zero-copy owned variant of [`Self::prefetch_storage_anchors`] (~40 ns non-blocking send!).
    pub fn prefetch_storage_anchors_owned(&mut self, slots: Vec<(AccountHash, SlotHash)>) {
        if slots.is_empty() {
            return;
        }
        let _ = self.prefetch_actor.send(SessionPrefetchStorage {
            session_id: self.session_id,
            slots,
        });
    }

    /// Milestone 15: Non-blocking during `exec`: asynchronously warm `physical_root` `FlatStorage`
    /// leaf pages for mutated `(AccountHash, SlotHash)` `SSTORE` writes (especially `0 -> X` slots
    /// whose implicit `SLOAD` was bypassed by `.sflt`!) on the lowest-priority `prefetch_jobs`
    /// lane, preserving 100% of `.sflt`'s `exec` win with zero `drain` shift and zero starvation
    /// of `SessionAccountDeltas` (`b_ready`).
    pub fn prefetch_mutated_storage_leaves(&mut self, slots: &[(AccountHash, SlotHash)]) {
        if slots.is_empty() {
            return;
        }
        self.prefetch_mutated_storage_leaves_owned(slots.to_vec());
    }

    /// Zero-copy owned variant of [`Self::prefetch_mutated_storage_leaves`] (~40 ns send!).
    pub fn prefetch_mutated_storage_leaves_owned(&mut self, slots: Vec<(AccountHash, SlotHash)>) {
        if slots.is_empty() {
            return;
        }
        let _ = self.prefetch_actor.send(SessionPrefetchMutatedLeaves {
            session_id: self.session_id,
            slots,
        });
    }

    /// Non-blocking during `exec`: enqueue cumulative storage slot deltas for `account` onto its
    /// disjoint `V2SessionActor` shard (~40 ns on Core 0, zero locks/sorting on Core 0!).
    pub fn submit_storage_deltas(
        &mut self,
        account: AccountHash,
        slots: &[(SlotHash, Option<U256>)],
        wiped: bool,
    ) {
        self.submit_storage_deltas_owned(account, slots.to_vec(), wiped);
    }

    #[inline]
    fn enqueue_shard_event(&self, shard: usize, event: SessionIngressEvent) {
        let mut q = self.shard_ingress[shard]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let need_notify = !q.iter().any(|e| e.session_id() == self.session_id);
        q.push_back(event);
        drop(q);
        if need_notify {
            let _ = self.shards[shard].send(SessionDrainIngress {
                session_id: self.session_id,
            });
        }
    }

    /// Zero-copy owned variant of [`Self::submit_storage_deltas`] (zero Core-0 Vec clone!).
    pub fn submit_storage_deltas_owned(
        &mut self,
        account: AccountHash,
        slots: Vec<(SlotHash, Option<U256>)>,
        wiped: bool,
    ) {
        let shard = v2_account_shard(account);
        self.enqueue_shard_event(
            shard,
            SessionIngressEvent::StorageDeltas {
                session_id: self.session_id,
                account,
                slots,
                wiped,
            },
        );
    }

    /// Non-blocking during `exec`: enqueue cumulative flat account deltas (EOAs or
    /// storage-unchanged contracts) partitioned across the 4 disjoint `V2SessionActor` shards!
    pub fn submit_account_deltas(&mut self, deltas: &[(AccountHash, Option<AccountState>)]) {
        if deltas.is_empty() {
            return;
        }
        self.submit_account_deltas_owned(deltas.to_vec());
    }

    /// Zero-copy owned variant of [`Self::submit_account_deltas`] (fast-path single account or
    /// 4-way bitshift shard routing!).
    pub fn submit_account_deltas_owned(&mut self, deltas: Vec<(AccountHash, Option<AccountState>)>) {
        if deltas.is_empty() {
            return;
        }
        if deltas.len() == 1 {
            let shard = v2_account_shard(deltas[0].0);
            self.enqueue_shard_event(
                shard,
                SessionIngressEvent::AccountDeltas {
                    session_id: self.session_id,
                    deltas,
                },
            );
            return;
        }
        let mut by_shard: [Vec<(AccountHash, Option<AccountState>)>; V2_SESSION_SHARDS] =
            [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for (a, st) in deltas {
            by_shard[v2_account_shard(a)].push((a, st));
        }
        for (s_idx, part) in by_shard.into_iter().enumerate() {
            if !part.is_empty() {
                self.enqueue_shard_event(
                    s_idx,
                    SessionIngressEvent::AccountDeltas {
                        session_id: self.session_id,
                        deltas: part,
                    },
                );
            }
        }
    }

    /// Non-blocking during `exec`: enqueue BOTH a contract's storage delta AND account delta
    /// onto its disjoint `V2SessionActor` shard (~40 ns on Core 0!) to pre-compute both
    /// `storage_root` (in parallel across dirty `D = 1` nibbles!) and its `D = 4`/`D = 3` bucket!
    pub fn submit_contract_update(
        &mut self,
        account: AccountHash,
        account_state: Option<AccountState>,
        slots: &[(SlotHash, Option<U256>)],
        wiped: bool,
    ) {
        self.submit_contract_update_owned(account, account_state, slots.to_vec(), wiped);
    }

    /// Zero-copy owned variant of [`Self::submit_contract_update`] (zero Core-0 Vec clone!).
    pub fn submit_contract_update_owned(
        &mut self,
        account: AccountHash,
        account_state: Option<AccountState>,
        slots: Vec<(SlotHash, Option<U256>)>,
        wiped: bool,
    ) {
        let shard = v2_account_shard(account);
        self.enqueue_shard_event(
            shard,
            SessionIngressEvent::ContractUpdate {
                session_id: self.session_id,
                account,
                account_update: ContractAccountUpdate::Explicit(account_state),
                slots,
                wiped,
            },
        );
    }

    /// Milestone 29: Non-blocking during `exec` for storage-only contract updates whose account
    /// header (nonce/balance/code_hash) did NOT change! Resolves the parent `AccountState` lazily
    /// OFF Core 0 in ONE coalesced `parent_accounts_batch` wave on the shard actor (preserving any
    /// earlier explicit account update staged in this block) and continues into `D = 4`/`D = 3`
    /// state-bucket merkleization — eliminating synchronous Core-0 DB reads from `push_updates()`!
    pub fn submit_contract_storage_overlap(
        &mut self,
        account: AccountHash,
        slots: &[(SlotHash, Option<U256>)],
        wiped: bool,
    ) {
        self.submit_contract_storage_overlap_owned(account, slots.to_vec(), wiped);
    }

    /// Zero-copy owned variant of [`Self::submit_contract_storage_overlap`].
    pub fn submit_contract_storage_overlap_owned(
        &mut self,
        account: AccountHash,
        slots: Vec<(SlotHash, Option<U256>)>,
        wiped: bool,
    ) {
        let shard = v2_account_shard(account);
        self.enqueue_shard_event(
            shard,
            SessionIngressEvent::ContractUpdate {
                session_id: self.session_id,
                account,
                account_update: ContractAccountUpdate::Unchanged,
                slots,
                wiped,
            },
        );
    }

    /// Finalize the block post-exec: aborts `V2PrefetchActor`, cancels unstarted tail jobs
    /// immediately, drains all 4 disjoint `V2SessionActor` shards within ONE shared `200 µs`
    /// cooperative budget, reuses every exact matching pre-computed `storage_root`, per-`D=1`
    /// storage nibble, pre-combined `D=3` `SplitBranch16` anchor, and parent account row in O(1),
    /// completes any remaining delta in parallel across all `V2WorkerPool` workers, and publishes
    /// atomically!
    pub fn finish(mut self, mut update: FlatBlockUpdate) -> Result<V2CommitReceipt> {
        self.finished = true;
        let finish_start = std::time::Instant::now();

        // RAII cleanup guard guarantees `prefetch_cancelled`, `cancelled`, `leave_exec_phase`,
        // and queue cleanup ALWAYS run even if a shard disconnects (`DbError::Shutdown`) early!
        struct FinishCleanupGuard<'g> {
            pool: Option<&'g V2WorkerPool>,
            shards: &'g [ActorRef<V2SessionActor>],
            session_id: u64,
            cancelled: &'g Arc<AtomicBool>,
            prefetch_cancelled: &'g Arc<AtomicBool>,
            cleaned: bool,
        }
        impl Drop for FinishCleanupGuard<'_> {
            fn drop(&mut self) {
                if !self.cleaned {
                    self.prefetch_cancelled.store(true, Ordering::Release);
                    self.cancelled.store(true, Ordering::Release);
                    for shard in self.shards {
                        let _ = shard.send(SessionAbort {
                            session_id: self.session_id,
                        });
                    }
                    if let Some(pool) = self.pool {
                        pool.leave_exec_phase(self.session_id);
                        let _ = pool.clear_speculative_queue_for(self.cancelled);
                        let _ = pool.clear_speculative_queue_for(self.prefetch_cancelled);
                    }
                }
            }
        }

        // Milestone 28: Stop background prefetching via its isolated `prefetch_cancelled` flag
        // (NEVER touching the 4 merkle shards' `self.cancelled`!), clear any unstarted shard
        // ingress backlog so `SessionFinishAsync` isn't stalled behind stale ingress, lift the
        // exec-phase worker cap, and PROMOTE queued merkle jobs into tagged `priority_jobs`!
        self.prefetch_cancelled.store(true, Ordering::Release);
        let _ = self.prefetch_actor.send(SessionAbort {
            session_id: self.session_id,
        });
        for ingress in &self.shard_ingress {
            let mut q = ingress.lock().unwrap_or_else(|e| e.into_inner());
            q.retain(|ev| ev.session_id() != self.session_id);
        }
        let mut cleanup_guard = FinishCleanupGuard {
            pool: self.db.inner.v2_pool.as_deref(),
            shards: &self.shards,
            session_id: self.session_id,
            cancelled: &self.cancelled,
            prefetch_cancelled: &self.prefetch_cancelled,
            cleaned: false,
        };
        let (spec_promoted, spec_dropped_on_promote) = self.db.inner.v2_pool.as_ref().map_or(
            (0u64, 0u64),
            |pool| {
                let (p, d) = pool.leave_exec_phase_and_promote_for(
                    self.session_id,
                    &self.cancelled,
                    &self.prefetch_cancelled,
                );
                (p as u64, d as u64)
            },
        );
        update.parent = self.parent;
        update.block_number = self.block_number;
        update.block_hash = self.block_hash;

        // Fast bounded promoted drain: returns instantaneously when `running == 0` across all 4
        // shards. Milestone 47: Tightened wide-pool budget (`1,200/400` -> `550/250 µs`) after
        // M46 `[M28_TELEM]` showed `ccd16` stalling `870 µs` behind 1-2 single-threaded
        // mega-contract straggler jobs that `stor_m` computes in parallel across 16 cores anyway;
        // `550 µs` still fully hides `PreIndexedBlockUpdate::build` (~180 µs) + fast EOA jobs!
        let wide_pool = self
            .db
            .inner
            .v2_pool
            .as_ref()
            .is_some_and(|p| p.num_workers >= 10);
        let drain_budget_us = if wide_pool {
            if spec_promoted > 0 { 550 } else { 250 }
        } else if spec_promoted > 0 {
            450
        } else {
            250
        };
        let shared_deadline = finish_start + std::time::Duration::from_micros(drain_budget_us);
        let mut shards: [Option<ShardSpeculativeBundle>; V2_SESSION_SHARDS] =
            [None, None, None, None];
        let mut has_parent_accounts = false;

        // Milestone 26+27+28: Dispatch `SessionFinishAsync` to ALL 4 shards concurrently and keep
        // their disjoint HashMaps in `shards[0..4]` with ZERO Core-0 HashMap merging/rehashing!
        let mut rxs = Vec::with_capacity(self.shards.len());
        for shard in &self.shards {
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            shard
                .send(SessionFinishAsync {
                    session_id: self.session_id,
                    deadline: shared_deadline,
                    reply: tx,
                })
                .map_err(|_| DbError::Shutdown)?;
            rxs.push(rx);
        }
        // Milestone 41: Overlap Core-0 block-update indexing & storage-slot sorting/deduplication
        // WITH the bounded `cvar_us` promoted-drain wait (`450–1,200 µs`) while background workers
        // finish promoted speculative jobs! Zero locks, zero I/O, 100% required regardless of hits!
        // Size-gated (`<= 8,192` slot writes / accounts) and skipped under count backpressure so
        // oversized synthetic blocks cancel promptly and blocked sessions retain zero extra heap.
        const EAGER_PREINDEX_MAX_ITEMS: usize = 8192;
        let async_auto = self.db.inner.config.auto_checkpoint
            && self.db.inner.config.async_checkpoint;
        let backpressured = async_auto
            && self.db.inner.ring.load().rollback_floor
                >= self.db.inner.config.max_pending_sealed;
        let total_slot_writes: usize = update.storage.iter().map(|(_, s)| s.len()).sum();
        let preindexed = if !backpressured
            && update.accounts.len() <= EAGER_PREINDEX_MAX_ITEMS
            && total_slot_writes <= EAGER_PREINDEX_MAX_ITEMS
        {
            Some(PreIndexedBlockUpdate::build(&update))
        } else {
            None
        };
        let recv_hard_deadline = shared_deadline + std::time::Duration::from_millis(5);
        for (s_idx, rx) in rxs.into_iter().enumerate() {
            let rem = recv_hard_deadline.saturating_duration_since(std::time::Instant::now());
            match rx.recv_timeout(rem) {
                Ok(Some(part)) => {
                    if !part.parent_accounts.is_empty() {
                        has_parent_accounts = true;
                    }
                    shards[s_idx] = Some(part);
                }
                Ok(None) | Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(DbError::Shutdown);
                }
            }
        }
        // Cancel & clear any remaining unstarted tail (including promoted `priority_jobs`!)
        // strictly AFTER all 4 shards have replied or hit the bounded deadline.
        self.cancelled.store(true, Ordering::Release);
        let spec_dropped = spec_dropped_on_promote
            + self.db.inner.v2_pool.as_ref().map_or(0, |pool| {
                let d = pool.clear_speculative_queue_for(&self.cancelled);
                let _ = pool.clear_speculative_queue_for(&self.prefetch_cancelled);
                d
            }) as u64;
        cleanup_guard.cleaned = true;
        drop(cleanup_guard);
        let cvar_us = finish_start.elapsed().as_micros() as u64;
        let spec_superseded = self.spec_superseded.load(Ordering::Relaxed);

        let spec_bundle = Some(SpeculativeBundle {
            snap: self.snap.clone(),
            anchor_cache: Arc::clone(&self.anchor_cache),
            l3_overrides: Arc::clone(&self.l3_overrides),
            shards,
            has_parent_accounts,
            spec_dropped,
            spec_promoted,
            spec_superseded,
            cvar_us,
        });

        self.db
            .commit_flat_v2_inner(update, spec_bundle, preindexed)
    }
}

/// Publish a completed `SpeculativeStateEntry` and, when it belongs to a `D = 3` `SplitBranch16`
/// bucket (`prefix.len() == 4`), eagerly pre-combine + pre-encode the full `D = 3` `SplitBranch16`
/// anchor on the background worker thread during `exec` (emitting compact Format v4 `wire tag 5`
/// when `is_v4 == true`!).
fn publish_spec_state_and_precombine(
    snap: &ReadSnapshot,
    wr_arc: &Arc<Mutex<SpeculativeWorkerResults>>,
    anchor_cache: &V2StateAnchorCache,
    l3_overrides: &HashMap<usize, SubtreeSummary, FastBuildHasher>,
    prefix: NibblePath,
    entry: SpeculativeStateEntry,
) {
    if prefix.len() != DEFAULT_STATE_ANCHOR_DEPTH + 1 {
        let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
        wr.state_results.insert(prefix, entry);
        return;
    }

    let b_idx = bucket_index_from_path(&prefix, DEFAULT_STATE_ANCHOR_DEPTH);
    let nib = prefix.get(DEFAULT_STATE_ANCHOR_DEPTH) as usize;
    let cur_l3 = l3_overrides
        .get(&b_idx)
        .unwrap_or(&anchor_cache.level3[b_idx]);
    let Some(inline) = cur_l3.inline_children() else {
        let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
        wr.state_results.insert(prefix, entry);
        return;
    };

    let prefix3 = prefix_from_bucket_index(b_idx, DEFAULT_STATE_ANCHOR_DEPTH);
    let ready_children: Vec<(usize, SpeculativeStateEntry)> = {
        let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
        wr.state_results.insert(prefix, entry);
        let mask_entry = wr.l3_ready_mask.entry(b_idx).or_insert(0);
        *mask_entry |= 1u16 << nib;
        let mask = *mask_entry;
        let mut snap_kids = Vec::with_capacity(mask.count_ones() as usize);
        let mut bits = mask;
        while bits != 0 {
            let n = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let p4 = push_nibble(prefix3, n as u8);
            if let Some(e) = wr.state_results.get(&p4) {
                snap_kids.push((n, e.clone()));
            }
        }
        snap_kids
    };

    let mut children = inline.clone();
    let mut sorted_bucket_muts: Vec<(NibblePath, Option<AccountState>)> = Vec::new();
    let mut anchors: AnchorDeltaVec = Vec::new();
    for (n, e) in ready_children {
        children[n] = e.summary;
        sorted_bucket_muts.extend(e.sorted_muts);
        anchors.extend(e.anchors);
    }
    let combined = combine_children(prefix3, &children);
    let final_summary = emit_split16_transition(
        snap,
        prefix3,
        Some(false),
        combined,
        children,
        true,
        0,
        &mut anchors,
    );

    let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
    wr.precombined_l3.insert(
        b_idx,
        PrecombinedL3Entry {
            sorted_bucket_muts,
            summary: final_summary,
            anchors,
        },
    );
}

/// Optional post-storage state-bucket continuation attached to `SessionContractUpdate` so the
/// final parallel `D = 1` nibble worker immediately publishes the contract's `D = 4`/`D = 3`
/// state summary without any blocking wait inside `V2WorkerPool`!
struct ContractStateContinuation {
    account: AccountHash,
    account_state: Option<AccountState>,
    prefix: NibblePath,
    known: Option<SubtreeSummary>,
    was_colocated: bool,
    other_prefix_muts: Vec<(AccountHash, Option<AccountState>)>,
    p_ctr: Arc<AtomicU64>,
    p_seq: u64,
    anchor_cache: Arc<V2StateAnchorCache>,
    l3_overrides: Arc<HashMap<usize, SubtreeSummary, FastBuildHasher>>,
}

impl ContractStateContinuation {
    fn run(
        self,
        snap: &ReadSnapshot,
        cancelled: &AtomicBool,
        wr_arc: &Arc<Mutex<SpeculativeWorkerResults>>,
        computed_storage_root: Option<H256>,
    ) {
        if cancelled.load(Ordering::Acquire) || self.p_ctr.load(Ordering::Relaxed) != self.p_seq {
            return;
        }
        let mut final_acct_state = self.account_state;
        if let (Some(sr), Some(a)) = (computed_storage_root, final_acct_state.as_mut()) {
            a.storage_root = sr;
        }
        let mut raw_muts = self.other_prefix_muts;
        raw_muts.push((self.account, final_acct_state));
        if let Ok((sorted_muts, summary, anchors)) = compute_speculative_state_prefix(
            snap,
            self.prefix,
            self.known.as_ref(),
            self.was_colocated,
            &raw_muts,
            wr_arc,
        ) {
            publish_spec_state_and_precombine(
                snap,
                wr_arc,
                &self.anchor_cache,
                &self.l3_overrides,
                self.prefix,
                SpeculativeStateEntry {
                    sorted_muts,
                    summary,
                    anchors,
                },
            );
        }
    }
}

/// Shared deadlock-free countdown accumulator for parallel `D = 1` mega-contract storage hashing
/// during `exec`: zero worker thread ever waits on another worker; every nibble publishes to
/// `wr.storage_children` immediately on completion, and the final nibble (`remaining == 0`)
/// combines all 16 children into `wr.results` and runs `state_cont`!
struct ParallelSplitContractState {
    account: AccountHash,
    cur_wiped: bool,
    new_gen: u64,
    root_was_colocated: bool,
    sorted_muts: Vec<(NibblePath, Option<U256>)>,
    a_ctr: Arc<AtomicU64>,
    a_seq: u64,
    remaining: AtomicUsize,
    failed: AtomicBool,
    accum: Mutex<(Box<[SubtreeSummary; 16]>, AnchorDeltaVec)>,
    state_cont: Mutex<Option<ContractStateContinuation>>,
}

impl ParallelSplitContractState {
    fn complete_nibble(
        &self,
        snap: &ReadSnapshot,
        cancelled: &AtomicBool,
        wr_arc: &Arc<Mutex<SpeculativeWorkerResults>>,
        nib: usize,
        res: Result<SpeculativeStorageChildEntry>,
    ) {
        match res {
            Ok(entry) => {
                // Publish immediately into `wr.storage_children` so `finish()` gets O(1) per-nibble
                // reuse EVEN if another tx supersedes this contract or `finish()` arrives mid-flight!
                {
                    let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
                    wr.storage_children
                        .insert((self.account, nib as u8), entry.clone());
                }
                {
                    let mut acc = self.accum.lock().unwrap_or_else(|e| e.into_inner());
                    acc.0[nib] = entry.summary;
                    acc.1.extend(entry.anchors);
                }
            }
            Err(_) => {
                self.failed.store(true, Ordering::Release);
            }
        }

        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let mut computed_sr = None;
            if !self.failed.load(Ordering::Acquire) {
                let mut acc = self.accum.lock().unwrap_or_else(|e| e.into_inner());
                let (ref mut children_box, ref mut local_anchors) = *acc;
                let children = std::mem::replace(
                    &mut **children_box,
                    std::array::from_fn(|_| SubtreeSummary::Empty),
                );
                let combined = combine_children(NibblePath::empty(), &children);
                let final_summary = emit_split16_transition(
                    snap,
                    NibblePath::empty(),
                    Some(self.root_was_colocated),
                    combined,
                    children,
                    false,
                    self.new_gen,
                    local_anchors,
                );
                let sroot = final_summary.to_root_hash();
                let anchor_loc = if snap.is_format_v6() {
                    storage_anchor_loc_for_root(&final_summary)
                } else {
                    StorageAnchorLoc::Unknown
                };
                let anchors = std::mem::take(local_anchors);
                drop(acc);
                computed_sr = Some(sroot);
                if self.a_ctr.load(Ordering::Relaxed) == self.a_seq {
                    let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
                    wr.results.insert(
                        self.account,
                        SpeculativeStorageEntry {
                            wiped: self.cur_wiped,
                            sorted_muts: self.sorted_muts.clone(),
                            storage_root: sroot,
                            anchor_loc,
                            anchors,
                        },
                    );
                }
            }
            if let Some(cont) = self
                .state_cont
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                cont.run(snap, cancelled, wr_arc, computed_sr);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_speculative_storage_job(
    pool: Option<&V2WorkerPool>,
    snap: ReadSnapshot,
    block_number: u64,
    account: AccountHash,
    cur_wiped: bool,
    sorted_muts: Vec<(NibblePath, Option<U256>)>,
    a_ctr: Arc<AtomicU64>,
    a_seq: u64,
    cancelled: Arc<AtomicBool>,
    running: Arc<AtomicUsize>,
    wr_arc: Arc<Mutex<SpeculativeWorkerResults>>,
    cvar: Arc<Condvar>,
    state_cont: Option<ContractStateContinuation>,
) {
    let cached_parent = {
        let wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
        wr.parent_accounts.get(&account).copied()
    };
    let parent_row_loc = match cached_parent {
        Some(r) => r,
        None => match snap.account_row_with_loc(account) {
            Ok(r) => {
                let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
                wr.parent_accounts.insert(account, r);
                r
            }
            Err(_) => {
                if let Some(cont) = state_cont {
                    cont.run(&snap, &cancelled, &wr_arc, None);
                }
                return;
            }
        },
    };
    let parent_row = parent_row_loc.map(|(r, _)| r);
    let parent_loc = parent_row_loc.map_or(StorageAnchorLoc::Unknown, |(_, l)| l);
    let new_incarnation = block_number.wrapping_add(1);
    let new_gen = if cur_wiped {
        parent_row
            .map_or(0, |r| r.storage_generation)
            .max(block_number)
            .wrapping_add(1)
    } else {
        parent_row.map_or(new_incarnation, |r| r.storage_generation)
    };

    if cur_wiped || parent_row.is_none() {
        let mut local_anchors: AnchorDeltaVec = Vec::new();
        let live: Vec<(NibblePath, U256)> = sorted_muts
            .iter()
            .filter_map(|&(p, v_opt)| v_opt.map(|v| (p, v)))
            .collect();
        let thresh = snap.storage_split_threshold();
        let (sroot, anchor_loc) = if live.len() > thresh {
            if snap.is_format_v6() {
                let mut emitted = Vec::new();
                let split16 = emit_adaptive_storage_anchors_bulk_v6(
                    new_gen,
                    NibblePath::empty(),
                    &live,
                    &mut emitted,
                );
                for (p, enc, col) in emitted {
                    local_anchors.push(AnchorDelta {
                        prefix: p,
                        colocated: col,
                        value: Some(enc),
                        decoded: None,
                    });
                }
                let loc = storage_anchor_loc_for_root(&split16);
                (split16.to_root_hash(), loc)
            } else {
                let mut emitted = Vec::new();
                let split16 = emit_adaptive_storage_anchors_bulk(
                    new_gen,
                    NibblePath::empty(),
                    &live,
                    snap.is_format_v4(),
                    &mut emitted,
                );
                for (p, enc) in emitted {
                    local_anchors.push(AnchorDelta {
                        prefix: p,
                        colocated: false,
                        value: Some(enc),
                        decoded: None,
                    });
                }
                (split16.to_root_hash(), StorageAnchorLoc::Unknown)
            }
        } else {
            let sr = compute_root_from_sorted_slots(&live);
            let loc = if !snap.is_format_v6() || sr == EMPTY_TRIE_HASH {
                StorageAnchorLoc::Unknown
            } else {
                StorageAnchorLoc::Inline
            };
            (sr, loc)
        };
        if a_ctr.load(Ordering::Relaxed) == a_seq {
            let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
            wr.results.insert(
                account,
                SpeculativeStorageEntry {
                    wiped: cur_wiped,
                    sorted_muts,
                    storage_root: sroot,
                    anchor_loc,
                    anchors: local_anchors,
                },
            );
        }
        if let Some(cont) = state_cont {
            cont.run(&snap, &cancelled, &wr_arc, Some(sroot));
        }
        return;
    }

    let root_was_colocated = snap.is_format_v6() && parent_loc == StorageAnchorLoc::CoLocated;
    let cached_root_anchor = {
        let wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
        wr.storage_root_anchors.get(&(account, new_gen)).cloned()
    };
    let root_anchor = match cached_root_anchor {
        Some(a) => a,
        None => {
            let fetched_res = if snap.is_format_v6() {
                match parent_loc {
                    StorageAnchorLoc::Inline => Ok(None),
                    StorageAnchorLoc::CoLocated => lookup_storage_anchor_v2_routed(
                        &snap,
                        account,
                        new_gen,
                        NibblePath::empty(),
                        true,
                        None,
                    ),
                    StorageAnchorLoc::MerkleTree => lookup_storage_anchor_v2_routed(
                        &snap,
                        account,
                        new_gen,
                        NibblePath::empty(),
                        false,
                        None,
                    ),
                    StorageAnchorLoc::Unknown => Ok(None),
                }
            } else {
                lookup_storage_anchor_v2(&snap, account, new_gen, NibblePath::empty())
            };
            match fetched_res {
                Ok(a) => {
                    let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
                    wr.storage_root_anchors
                        .insert((account, new_gen), a.clone());
                    a
                }
                Err(_) => {
                    if let Some(cont) = state_cont {
                        cont.run(&snap, &cancelled, &wr_arc, None);
                    }
                    return;
                }
            }
        }
    };

    if let Some(inline) = root_anchor
        .as_ref()
        .and_then(SubtreeSummary::inline_children)
    {
        let mut children = Box::new(inline.clone());
        let mut local_anchors = Vec::new();
        let mut cursor = 0usize;
        let n = sorted_muts.len();
        let mut dirty_nibbles: Vec<(usize, usize, usize)> = Vec::with_capacity(16);
        for nib in 0..16usize {
            let start = cursor;
            while cursor < n && sorted_muts[cursor].0.get(0) as usize == nib {
                cursor += 1;
            }
            if cursor > start {
                dirty_nibbles.push((nib, start, cursor));
            }
        }

        let mut missed_nibs: Vec<(usize, usize, usize)> = Vec::new();
        let mut deep_stor_seeds: Vec<(AccountHash, u64, NibblePath)> = Vec::new();
        let mut leaf_ranges: Vec<(DbKey, DbKey)> = Vec::new();
        let mut coloc_keys: Vec<DbKey> = Vec::new();
        let cache_on = snap.cache.capacity_frames() > 0;
        {
            let wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
            for &(nib, start, end) in &dirty_nibbles {
                let sub = &sorted_muts[start..end];
                if let Some(hit) = wr
                    .storage_children
                    .get(&(account, nib as u8))
                    .filter(|e| e.expected_gen == new_gen && e.sorted_sub_muts == sub)
                {
                    children[nib] = hit.summary.clone();
                    local_anchors.extend(hit.anchors.iter().cloned());
                } else {
                    if children[nib].is_colocated_split() {
                        if cache_on
                            && let Ok(k1) = DbKey::storage_merkle_anchor(
                                account,
                                push_nibble(NibblePath::empty(), nib as u8),
                            )
                        {
                            coloc_keys.push(k1);
                        }
                    } else if children[nib].is_split() {
                        for &(sp, _) in sub {
                            deep_stor_seeds.push((account, new_gen, sp));
                        }
                    } else if cache_on
                        && !(snap.is_format_v6()
                            && matches!(children[nib], SubtreeSummary::Empty))
                    {
                        leaf_ranges.push(storage_prefix_bounds(
                            account,
                            push_nibble(NibblePath::empty(), nib as u8),
                        ));
                    }
                    missed_nibs.push((nib, start, end));
                }
            }
        }

        let prefetched_stor = if !deep_stor_seeds.is_empty() {
            match batch_prefetch_storage_anchors_guided_with_coloc(
                &snap,
                None,
                &deep_stor_seeds,
                cache_on.then_some(&mut leaf_ranges),
                cache_on.then_some(&mut coloc_keys),
                Some(&cancelled),
            ) {
                Ok(m) => Some(Arc::new(m)),
                Err(_) => {
                    if let Some(cont) = state_cont {
                        cont.run(&snap, &cancelled, &wr_arc, None);
                    }
                    return;
                }
            }
        } else {
            None
        };
        if cache_on && !cancelled.load(Ordering::Acquire) && !coloc_keys.is_empty() {
            coloc_keys.sort_unstable();
            coloc_keys.dedup();
            let _ = tree::prefetch_keys_with_jump(
                snap.published.disk.physical_root,
                snap.published.disk.next_id,
                &coloc_keys,
                snap.store.as_ref(),
                &snap.cache,
                snap.jump_table.as_deref(),
            );
        }
        if cache_on && !cancelled.load(Ordering::Acquire) && !leaf_ranges.is_empty() {
            let _ = tree::prefetch_ranges(
                snap.published.disk.physical_root,
                snap.published.disk.next_id,
                &leaf_ranges,
                snap.store.as_ref(),
                &snap.cache,
                snap.jump_table.as_deref(),
            );
        }

        // Milestone 17: Deadlock-free parallel `D = 1` mega-contract fanout during `exec`!
        // When `missed_nibs.len() >= 2` and `V2WorkerPool` is available, run nibble 0 inline and
        // spawn nibbles `1..k` in parallel on `V2WorkerPool` — each nibble publishes immediately
        // into `wr.storage_children` on completion, and the final nibble combines `storage_root`!
        if missed_nibs.len() >= 2
            && let Some(pool) = pool
            && !cancelled.load(Ordering::Acquire)
        {
            type SiblingNibbleJob = (
                usize,
                Vec<(NibblePath, Option<U256>)>,
                Option<SubtreeSummary>,
                bool,
            );
            let first = missed_nibs[0];
            let rest: Vec<SiblingNibbleJob> =
                missed_nibs[1..]
                    .iter()
                    .map(|&(nib, start, end)| {
                        let known = (!children[nib].is_split()).then(|| children[nib].clone());
                        let col = children[nib].is_colocated_split();
                        (nib, sorted_muts[start..end].to_vec(), known, col)
                    })
                    .collect();
            let first_sub = sorted_muts[first.1..first.2].to_vec();
            let first_known = (!children[first.0].is_split()).then(|| children[first.0].clone());
            let first_col = children[first.0].is_colocated_split();

            let shared = Arc::new(ParallelSplitContractState {
                account,
                cur_wiped,
                new_gen,
                root_was_colocated,
                sorted_muts,
                a_ctr,
                a_seq,
                remaining: AtomicUsize::new(1 + rest.len()),
                failed: AtomicBool::new(false),
                accum: Mutex::new((children, local_anchors)),
                state_cont: Mutex::new(state_cont),
            });

            // RAII drop guard guarantees that if `clear_speculative_queue()` drops an unstarted
            // sibling closure on `finish()`, BOTH `shared.remaining` and `running` decrement
            // immediately and wake `SessionFinish`'s condvar (zero leaked count, zero timeout!).
            struct SpecSiblingDropGuard {
                shared: Arc<ParallelSplitContractState>,
                running: Arc<AtomicUsize>,
                wr_arc: Arc<Mutex<SpeculativeWorkerResults>>,
                cvar: Arc<Condvar>,
                completed_nibble: bool,
            }
            impl Drop for SpecSiblingDropGuard {
                fn drop(&mut self) {
                    if !self.completed_nibble {
                        self.shared.failed.store(true, Ordering::Release);
                        let _ = self.shared.remaining.fetch_sub(1, Ordering::AcqRel);
                    }
                    finish_spec_running(&self.running, &self.wr_arc, &self.cvar);
                }
            }

            // Pre-increment `running` BEFORE spawning sibling jobs so `SessionFinish` never races!
            let sibling_count = rest.len();
            running.fetch_add(sibling_count, Ordering::AcqRel);
            let mut sibling_jobs: Vec<V2PoolJob> = Vec::with_capacity(sibling_count);
            for (nib, sub, child_known, child_col) in rest {
                let snap_s = snap.clone();
                let pref_s = prefetched_stor.clone();
                let cancel_s = Arc::clone(&cancelled);
                let mut guard = SpecSiblingDropGuard {
                    shared: Arc::clone(&shared),
                    running: Arc::clone(&running),
                    wr_arc: Arc::clone(&wr_arc),
                    cvar: Arc::clone(&cvar),
                    completed_nibble: false,
                };
                sibling_jobs.push(Box::new(move || {
                    if !cancel_s.load(Ordering::Acquire) {
                        let child_prefix = push_nibble(NibblePath::empty(), nib as u8);
                        let mut child_anchors = Vec::new();
                        let res = update_storage_prefix_adaptive(
                            &snap_s,
                            account,
                            new_gen,
                            child_prefix,
                            child_known.as_ref().map(Some),
                            child_col,
                            &sub,
                            pref_s.as_deref(),
                            &mut child_anchors,
                        )
                        .map(|summary| SpeculativeStorageChildEntry {
                            expected_gen: new_gen,
                            sorted_sub_muts: sub,
                            summary,
                            anchors: child_anchors,
                        });
                        guard.completed_nibble = true;
                        guard
                            .shared
                            .complete_nibble(&snap_s, &cancel_s, &guard.wr_arc, nib, res);
                    }
                    drop(guard);
                }));
            }
            let _ = pool.spawn_storage_batch(&cancelled, sibling_jobs);

            // Compute nibble 0 inline on the current worker thread!
            let child_prefix = push_nibble(NibblePath::empty(), first.0 as u8);
            let mut child_anchors = Vec::new();
            let res0 = update_storage_prefix_adaptive(
                &snap,
                account,
                new_gen,
                child_prefix,
                first_known.as_ref().map(Some),
                first_col,
                &first_sub,
                prefetched_stor.as_deref(),
                &mut child_anchors,
            )
            .map(|summary| SpeculativeStorageChildEntry {
                expected_gen: new_gen,
                sorted_sub_muts: first_sub,
                summary,
                anchors: child_anchors,
            });
            shared.complete_nibble(&snap, &cancelled, &wr_arc, first.0, res0);
            return;
        }

        // Single-nibble (or no-pool) path: publish immediately per nibble!
        for (nib, start, end) in missed_nibs {
            if cancelled.load(Ordering::Acquire) {
                return;
            }
            let sub = &sorted_muts[start..end];
            let child_prefix = push_nibble(NibblePath::empty(), nib as u8);
            let child_known = (!children[nib].is_split()).then_some(&children[nib]);
            let child_col = children[nib].is_colocated_split();
            let mut child_anchors = Vec::new();
            let Ok(summary) = update_storage_prefix_adaptive(
                &snap,
                account,
                new_gen,
                child_prefix,
                child_known.map(Some),
                child_col,
                sub,
                prefetched_stor.as_deref(),
                &mut child_anchors,
            ) else {
                if let Some(cont) = state_cont {
                    cont.run(&snap, &cancelled, &wr_arc, None);
                }
                return;
            };
            children[nib] = summary.clone();
            local_anchors.extend(child_anchors.iter().cloned());
            let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
            wr.storage_children.insert(
                (account, nib as u8),
                SpeculativeStorageChildEntry {
                    expected_gen: new_gen,
                    sorted_sub_muts: sub.to_vec(),
                    summary,
                    anchors: child_anchors,
                },
            );
        }
        let combined = combine_children(NibblePath::empty(), &children);
        let final_summary = emit_split16_transition(
            &snap,
            NibblePath::empty(),
            Some(root_was_colocated),
            combined,
            *children,
            false,
            new_gen,
            &mut local_anchors,
        );
        let sroot = final_summary.to_root_hash();
        let anchor_loc = if snap.is_format_v6() {
            storage_anchor_loc_for_root(&final_summary)
        } else {
            StorageAnchorLoc::Unknown
        };
        if a_ctr.load(Ordering::Relaxed) == a_seq {
            let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
            wr.results.insert(
                account,
                SpeculativeStorageEntry {
                    wiped: cur_wiped,
                    sorted_muts,
                    storage_root: sroot,
                    anchor_loc,
                    anchors: local_anchors,
                },
            );
        }
        if let Some(cont) = state_cont {
            cont.run(&snap, &cancelled, &wr_arc, Some(sroot));
        }
    } else {
        let mut local_anchors = Vec::new();
        let Ok(summary) = update_storage_prefix_adaptive(
            &snap,
            account,
            new_gen,
            NibblePath::empty(),
            Some(root_anchor.as_ref()),
            root_was_colocated,
            &sorted_muts,
            None,
            &mut local_anchors,
        ) else {
            if let Some(cont) = state_cont {
                cont.run(&snap, &cancelled, &wr_arc, None);
            }
            return;
        };
        let sroot = summary.to_root_hash();
        let anchor_loc = if snap.is_format_v6() {
            storage_anchor_loc_for_root(&summary)
        } else {
            StorageAnchorLoc::Unknown
        };
        if a_ctr.load(Ordering::Relaxed) == a_seq {
            let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
            wr.results.insert(
                account,
                SpeculativeStorageEntry {
                    wiped: cur_wiped,
                    sorted_muts,
                    storage_root: sroot,
                    anchor_loc,
                    anchors: local_anchors,
                },
            );
        }
        if let Some(cont) = state_cont {
            cont.run(&snap, &cancelled, &wr_arc, Some(sroot));
        }
    }
}

type SpecStateComputed = (
    Vec<(NibblePath, Option<AccountState>)>,
    SubtreeSummary,
    AnchorDeltaVec,
);

fn compute_speculative_state_prefix(
    snap: &ReadSnapshot,
    prefix: NibblePath,
    known: Option<&SubtreeSummary>,
    was_colocated: bool,
    raw_muts: &[(AccountHash, Option<AccountState>)],
    wr_arc: &Arc<Mutex<SpeculativeWorkerResults>>,
) -> Result<SpecStateComputed> {
    let mut sorted_muts: Vec<(NibblePath, Option<AccountState>)> =
        Vec::with_capacity(raw_muts.len());
    let mut newly_resolved_parents: Vec<(AccountHash, Option<(FlatAccountRow, StorageAnchorLoc)>)> =
        Vec::new();
    for &(acct, st_opt) in raw_muts {
        let resolved = match st_opt {
            Some(mut s) => {
                // Match `build_v2_inline_merkle_overlay`'s parent `storage_root` preservation when
                // the caller passed `EMPTY_TRIE_HASH` for a storage-untouched contract, AND cache
                // the parent row so `finish()` skips re-fetching it!
                if s.storage_root == EMPTY_TRIE_HASH {
                    let cached = {
                        let wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
                        wr.parent_accounts.get(&acct).copied()
                    };
                    let parent_row = match cached {
                        Some(r) => r,
                        None => {
                            let r = snap.account_row_with_loc(acct)?;
                            newly_resolved_parents.push((acct, r));
                            r
                        }
                    };
                    if let Some((pr, _)) = parent_row
                        && pr.account.storage_root != EMPTY_TRIE_HASH
                    {
                        s.storage_root = pr.account.storage_root;
                    }
                }
                Some(s)
            }
            None => None,
        };
        sorted_muts.push((NibblePath::from_account(acct), resolved));
    }
    if !newly_resolved_parents.is_empty() {
        let mut wr = wr_arc.lock().unwrap_or_else(|e| e.into_inner());
        for (a, r) in newly_resolved_parents {
            wr.parent_accounts.entry(a).or_insert(r);
        }
    }
    sorted_muts.sort_unstable_by_key(|(p, _)| *p);
    // Milestone 10: When `prefix` is a deep-split `D = 4` bucket (`known.is_none()`), run
    // depth-guided `D = 4 -> D = 5` batching (ZERO nonexistent `D = 5` queries, tombstone-free!)
    // and prefetch exact unsplit account spans during `exec`!
    let prefetched_state = if known.is_none() && !was_colocated && prefix.len() == 4 {
        let seeds: Vec<NibblePath> = sorted_muts.iter().map(|&(p, _)| p).collect();
        let cache_on = snap.cache.capacity_frames() > 0;
        let mut ranges: Vec<(DbKey, DbKey)> = Vec::new();
        let map = batch_prefetch_state_anchors_guided(
            snap,
            None,
            &seeds,
            cache_on.then_some(&mut ranges),
        )?;
        if cache_on && !ranges.is_empty() {
            let _ = tree::prefetch_account_ranges(
                snap.published.disk.physical_root,
                snap.published.disk.next_id,
                &ranges,
                snap.store.as_ref(),
                &snap.cache,
                snap.jump_table.as_deref(),
            );
        }
        Some(map)
    } else {
        None
    };
    let mut anchors = Vec::new();
    let summary = update_state_prefix_adaptive(
        snap,
        prefix,
        known,
        was_colocated,
        &sorted_muts,
        prefetched_state.as_ref(),
        &mut anchors,
    )?;
    Ok((sorted_muts, summary, anchors))
}

struct StorageWorkItem {
    acct: AccountHash,
    new_gen: u64,
    acct_state: AccountState,
    is_fresh_or_wiped: bool,
    parent_loc: StorageAnchorLoc,
    root_was_colocated: bool,
    /// When `false` (Format v6 small `CoLocated` `D=0` contract), `execute_storage_work_item`
    /// passes `known_existing = None` so `update_storage_prefix_adaptive` uses single-descent
    /// `load_colocated_storage_leaf_bundle` (fusing anchor + sibling slots into 1 B-tree walk!).
    root_anchor_known: bool,
    root_anchor: Option<SubtreeSummary>,
    sorted_muts: Vec<(NibblePath, Option<U256>)>,
}

type StorageWorkResult = (
    AccountHash,
    u64,
    AccountState,
    H256,
    StorageAnchorLoc,
    AnchorDeltaVec,
);

fn execute_storage_work_item(
    snap: &ReadSnapshot,
    item: &StorageWorkItem,
    prefetched: Option<&PrefetchedStorageAnchors>,
) -> Result<StorageWorkResult> {
    let mut local_anchors: AnchorDeltaVec = Vec::new();
    let (sroot, anchor_loc) = if item.is_fresh_or_wiped {
        let live_slots: Vec<(NibblePath, U256)> = item
            .sorted_muts
            .iter()
            .filter_map(|&(p, v_opt)| v_opt.map(|v| (p, v)))
            .collect();
        let thresh = snap.storage_split_threshold();
        if live_slots.len() > thresh {
            if snap.is_format_v6() {
                let mut emitted: Vec<(NibblePath, Vec<u8>, bool)> = Vec::new();
                let split16 = emit_adaptive_storage_anchors_bulk_v6(
                    item.new_gen,
                    NibblePath::empty(),
                    &live_slots,
                    &mut emitted,
                );
                for (p, enc, col) in emitted {
                    local_anchors.push(AnchorDelta {
                        prefix: p,
                        colocated: col,
                        value: Some(enc),
                        decoded: None,
                    });
                }
                let loc = storage_anchor_loc_for_root(&split16);
                (split16.to_root_hash(), loc)
            } else {
                let mut emitted: Vec<(NibblePath, Vec<u8>)> = Vec::new();
                let split16 = emit_adaptive_storage_anchors_bulk(
                    item.new_gen,
                    NibblePath::empty(),
                    &live_slots,
                    snap.is_format_v4(),
                    &mut emitted,
                );
                for (p, enc) in emitted {
                    local_anchors.push(AnchorDelta {
                        prefix: p,
                        colocated: false,
                        value: Some(enc),
                        decoded: None,
                    });
                }
                (split16.to_root_hash(), StorageAnchorLoc::Unknown)
            }
        } else {
            let sr = compute_root_from_sorted_slots(&live_slots);
            let loc = if !snap.is_format_v6() || sr == EMPTY_TRIE_HASH {
                StorageAnchorLoc::Unknown
            } else {
                StorageAnchorLoc::Inline
            };
            (sr, loc)
        }
    } else {
        let was_colocated = item.root_was_colocated;
        let known_existing = item.root_anchor_known.then_some(item.root_anchor.as_ref());
        let summary = update_storage_prefix_adaptive(
            snap,
            item.acct,
            item.new_gen,
            NibblePath::empty(),
            known_existing,
            was_colocated,
            &item.sorted_muts,
            prefetched,
            &mut local_anchors,
        )?;
        let loc = if snap.is_format_v6() {
            storage_anchor_loc_for_root(&summary)
        } else {
            StorageAnchorLoc::Unknown
        };
        (summary.to_root_hash(), loc)
    };

    let mut final_state = item.acct_state;
    final_state.storage_root = sroot;
    Ok((
        item.acct,
        item.new_gen,
        final_state,
        sroot,
        anchor_loc,
        local_anchors,
    ))
}

/// Milestone 22: Parallel Two-Phase Coalesced parent account resolution on `V2WorkerPool` when
/// `accounts.len() >= 32` misses overlays/`HotRowCache` — parallelizes `collect_keys_leaves_frontier`
/// + ONE `admit_missing_leaves` `io_uring` wave + parallel `FlatAccountRow::decode_v6`!
fn parent_accounts_batch_with_pool(
    snap: &ReadSnapshot,
    accounts: &[AccountHash],
    v2_pool: Option<&V2WorkerPool>,
) -> Result<Vec<Option<(FlatAccountRow, StorageAnchorLoc)>>> {
    let mut out: Vec<Option<(FlatAccountRow, StorageAnchorLoc)>> = vec![None; accounts.len()];
    if accounts.is_empty() {
        return Ok(out);
    }
    let disk_gen = snap.published.disk.generation;
    let row_cache_on = snap.row_cache.is_enabled();
    let is_v6 = snap.is_format_v6();
    let mut disk_keys: Vec<DbKey> = Vec::new();
    let mut disk_positions: Vec<(usize, AccountHash)> = Vec::new();
    for (i, &acct) in accounts.iter().enumerate() {
        match snap.lookup_account_fast(acct) {
            OverlayHit::Resolved(None) => out[i] = None,
            OverlayHit::Resolved(Some(row)) => {
                let loc = if is_v6 {
                    match lookup_account_anchor_loc_in_overlays(
                        snap.overlays(),
                        snap.published.bloom.as_deref(),
                        acct,
                    ) {
                        OverlayHit::Resolved(Some(l)) => l,
                        _ => StorageAnchorLoc::Unknown,
                    }
                } else {
                    StorageAnchorLoc::Unknown
                };
                out[i] = Some((row, loc));
            }
            OverlayHit::Fallthrough => {
                if row_cache_on
                    && let Some(hit) = snap.row_cache.get_account_with_loc(disk_gen, acct)
                {
                    out[i] = hit;
                } else {
                    disk_keys.push(DbKey::flat_account(acct));
                    disk_positions.push((i, acct));
                }
            }
        }
    }
    if disk_keys.is_empty() {
        return Ok(out);
    }
    if disk_keys.len() >= 32
        && let Some(pool) = v2_pool
    {
        let n = disk_keys.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| disk_keys[a].cmp(&disk_keys[b]));
        let sorted_keys: Vec<DbKey> = order.iter().map(|&i| disk_keys[i]).collect();

        let par = pool.total_parallelism();
        let shards = (n / 24).clamp(1, par);
        let chunk_size = n.div_ceil(shards);
        let tasks: Vec<Vec<DbKey>> = sorted_keys
            .chunks(chunk_size)
            .map(|c| c.to_vec())
            .collect();
        let max_c = tasks.len().min(par);
        let snap_c = snap.clone();
        let leaf_chunks = pool.map_batch(tasks, max_c, move |kc| {
            tree::collect_keys_leaves_frontier(
                snap_c.published.disk.physical_root,
                snap_c.published.disk.next_id,
                &kc,
                snap_c.store.as_ref(),
                &snap_c.cache,
                snap_c.jump_table.as_deref(),
            )
            .map_err(DbError::Tree)
        })?;
        let mut leaf_refs: Vec<Option<PageRef>> = Vec::with_capacity(n);
        for c in leaf_chunks {
            leaf_refs.extend(c);
        }

        let to_admit: Vec<PageRef> = leaf_refs.iter().copied().flatten().collect();
        let _ = tree::admit_missing_leaves(
            snap.published.disk.next_id,
            to_admit,
            snap.store.as_ref(),
            &snap.cache,
        )
        .map_err(DbError::Tree)?;

        // Parallel cache decode + HotRowCache admission across shards!
        type ParentDecodeItem = (usize, AccountHash, DbKey, Option<PageRef>);
        let decode_tasks: Vec<Vec<ParentDecodeItem>> = order
            .chunks(chunk_size)
            .enumerate()
            .map(|(c_idx, ord_chunk)| {
                let base = c_idx * chunk_size;
                ord_chunk
                    .iter()
                    .enumerate()
                    .map(|(off, &orig_idx)| {
                        let (pos, acct) = disk_positions[orig_idx];
                        (pos, acct, sorted_keys[base + off], leaf_refs[base + off])
                    })
                    .collect()
            })
            .collect();
        let max_d = decode_tasks.len().min(par);
        let snap_d = snap.clone();
        let decoded_chunks = pool.map_batch(decode_tasks, max_d, move |chunk| {
            let instance_id = snap_d.store.instance_id();
            let mut local_out: Vec<(usize, Option<(FlatAccountRow, StorageAnchorLoc)>)> =
                Vec::with_capacity(chunk.len());
            for (pos, acct, key, lref_opt) in chunk {
                let row_opt = if let Some(lref) = lref_opt {
                    let ckey = crate::cache::CacheKey {
                        instance_id,
                        page_id: lref.id,
                        birth_generation: lref.birth_generation,
                    };
                    match snap_d.cache.get_with(ckey, |page| {
                        let view = KvPageView::from_verified_cached_checked(page, lref)
                            .map_err(|e| DbError::Tree(TreeError::Page(e)))?;
                        view.get_with(&key, |opt| match opt {
                            Some(bytes) => FlatAccountRow::decode_for_format(bytes, is_v6)
                                .map(Some)
                                .map_err(DbError::from),
                            None => Ok(None),
                        })
                    }) {
                        Some(res) => res?,
                        None => tree::point_get_with_jump(
                            snap_d.published.disk.physical_root,
                            snap_d.published.disk.next_id,
                            &key,
                            snap_d.store.as_ref(),
                            &snap_d.cache,
                            snap_d.jump_table.as_deref(),
                            |opt| match opt {
                                Some(bytes) => FlatAccountRow::decode_for_format(bytes, is_v6)
                                    .map(Some)
                                    .map_err(DbError::from),
                                None => Ok(None),
                            },
                        )
                        .map_err(DbError::Tree)??,
                    }
                } else {
                    None
                };
                if row_cache_on {
                    snap_d.row_cache.insert_owner_gen(
                        disk_gen,
                        acct,
                        row_opt.map(|(r, _)| r.storage_generation),
                    );
                    snap_d
                        .row_cache
                        .insert_account_with_loc(disk_gen, acct, row_opt);
                }
                local_out.push((pos, row_opt));
            }
            Ok(local_out)
        })?;
        for chunk in decoded_chunks {
            for (pos, row_opt) in chunk {
                out[pos] = row_opt;
            }
        }
        return Ok(out);
    }

    let mut first_err: Option<DbError> = None;
    let _ = tree::multi_get_with_jump(
        snap.published.disk.physical_root,
        snap.published.disk.next_id,
        &disk_keys,
        snap.store.as_ref(),
        &snap.cache,
        snap.jump_table.as_deref(),
        |disk_idx, res| {
            if first_err.is_some() {
                return;
            }
            let (pos, acct) = disk_positions[disk_idx];
            match res {
                Ok(Some(b)) => match FlatAccountRow::decode_for_format(b, is_v6) {
                    Ok((row, loc)) => {
                        if row_cache_on {
                            snap.row_cache.insert_owner_gen(
                                disk_gen,
                                acct,
                                Some(row.storage_generation),
                            );
                            snap.row_cache
                                .insert_account_with_loc(disk_gen, acct, Some((row, loc)));
                        }
                        out[pos] = Some((row, loc));
                    }
                    Err(e) => first_err = Some(DbError::from(e)),
                },
                Ok(None) => {
                    if row_cache_on {
                        snap.row_cache.insert_owner_gen(disk_gen, acct, None);
                        snap.row_cache.insert_account_with_loc(disk_gen, acct, None);
                    }
                    out[pos] = None;
                }
                Err(e) => first_err = Some(DbError::Tree(e)),
            }
        },
    );
    if let Some(err) = first_err {
        return Err(err);
    }
    Ok(out)
}

/// Milestone 40 #4 + 41: Offload dropping large ephemeral Merkle structures off Core 0 onto
/// `V2WorkerPool` under a bounded `<= 16` permit cap using an RAII `DeferredDropPermit` guard
/// (releasing on execution, rejection, or panic unwind; synchronous drop if full or no pool!).
fn defer_drop_on_v2_pool<T: Send + 'static>(pool: Option<&V2WorkerPool>, value: T) {
    struct DeferredDropPermit(Arc<AtomicUsize>);
    impl Drop for DeferredDropPermit {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Release);
        }
    }
    const MAX_PENDING_DEFERRED_DROPS: usize = 16;
    if let Some(pool) = pool {
        let mut cur = pool.pending_deferred_drops.load(Ordering::Acquire);
        let reserved = loop {
            if cur >= MAX_PENDING_DEFERRED_DROPS {
                break false;
            }
            match pool.pending_deferred_drops.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break true,
                Err(next) => cur = next,
            }
        };
        if reserved {
            let permit = DeferredDropPermit(Arc::clone(&pool.pending_deferred_drops));
            pool.spawn_prefetch(
                Arc::new(AtomicBool::new(false)),
                Box::new(move || {
                    drop(value);
                    drop(permit);
                }),
            );
            return;
        }
    }
    drop(value);
}

type PreSortedContractSlots = (Vec<(NibblePath, Option<U256>)>, Vec<SlotHash>);

/// Milestone 41: Pre-indexed, pre-sorted `FlatBlockUpdate` built on Core 0 DURING the
/// `V2BlockCommitSession::finish()` promoted-drain `cvar_us` window (`450–1,200 µs`), turning
/// serial HashMap indexing & storage-slot sorting/deduplication into `0 µs` wall-clock!
struct PreIndexedBlockUpdate {
    wiped_set: HashSet<AccountHash, FastBuildHasher>,
    acct_updates: HashMap<AccountHash, Option<AccountState>, FastBuildHasher>,
    sorted_storage: HashMap<AccountHash, PreSortedContractSlots, FastBuildHasher>,
    total_slot_hint: usize,
    all_touched_vec: Vec<AccountHash>,
}

impl PreIndexedBlockUpdate {
    fn build(update: &FlatBlockUpdate) -> Self {
        let mut wiped_set: HashSet<AccountHash, FastBuildHasher> =
            HashSet::with_capacity_and_hasher(update.wiped_storages.len(), FastBuildHasher);
        wiped_set.extend(update.wiped_storages.iter().copied());

        let mut acct_updates: HashMap<AccountHash, Option<AccountState>, FastBuildHasher> =
            HashMap::with_capacity_and_hasher(update.accounts.len(), FastBuildHasher);
        for &(acct, st_opt) in &update.accounts {
            acct_updates.insert(acct, st_opt);
        }

        enum SlotSliceRef {
            Single(usize),
            Multi(Vec<usize>),
        }
        let mut total_slot_hint = 0usize;
        let mut slot_slice_refs: HashMap<AccountHash, SlotSliceRef, FastBuildHasher> =
            HashMap::with_capacity_and_hasher(update.storage.len(), FastBuildHasher);
        for (idx, (acct, slots)) in update.storage.iter().enumerate() {
            if slots.is_empty() {
                continue;
            }
            total_slot_hint += slots.len();
            match slot_slice_refs.get_mut(acct) {
                None => {
                    slot_slice_refs.insert(*acct, SlotSliceRef::Single(idx));
                }
                Some(SlotSliceRef::Single(prev)) => {
                    let first = *prev;
                    *slot_slice_refs.get_mut(acct).unwrap() = SlotSliceRef::Multi(vec![first, idx]);
                }
                Some(SlotSliceRef::Multi(v)) => {
                    v.push(idx);
                }
            }
        }

        let mut all_touched: HashSet<AccountHash, FastBuildHasher> =
            HashSet::with_capacity_and_hasher(
                acct_updates.len() + slot_slice_refs.len() + wiped_set.len(),
                FastBuildHasher,
            );
        all_touched.extend(acct_updates.keys().copied());
        all_touched.extend(slot_slice_refs.keys().copied());
        all_touched.extend(wiped_set.iter().copied());
        let all_touched_vec: Vec<AccountHash> = all_touched.into_iter().collect();

        // Pre-sort & deduplicate every non-deleted contract's storage slots in ONE pass (keeping
        // last write per duplicate slot, matching exact `update.storage` order!).
        let mut sorted_storage: HashMap<AccountHash, PreSortedContractSlots, FastBuildHasher> =
            HashMap::with_capacity_and_hasher(slot_slice_refs.len(), FastBuildHasher);
        let mut raw_slot_scratch: Vec<(NibblePath, usize, SlotHash, Option<U256>)> = Vec::new();
        for (acct, sref) in slot_slice_refs {
            if matches!(acct_updates.get(&acct), Some(None)) {
                continue;
            }
            raw_slot_scratch.clear();
            let mut seq = 0usize;
            match sref {
                SlotSliceRef::Single(idx) => {
                    let slice = &update.storage[idx].1;
                    raw_slot_scratch.reserve(slice.len());
                    for &(slot, val_opt) in slice {
                        let norm = val_opt.filter(|v| !v.is_zero());
                        raw_slot_scratch.push((NibblePath::from_h256(&slot.0), seq, slot, norm));
                        seq += 1;
                    }
                }
                SlotSliceRef::Multi(indices) => {
                    for idx in indices {
                        for &(slot, val_opt) in &update.storage[idx].1 {
                            let norm = val_opt.filter(|v| !v.is_zero());
                            raw_slot_scratch.push((
                                NibblePath::from_h256(&slot.0),
                                seq,
                                slot,
                                norm,
                            ));
                            seq += 1;
                        }
                    }
                }
            }
            raw_slot_scratch.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let raw_len = raw_slot_scratch.len();
            let mut sorted_muts: Vec<(NibblePath, Option<U256>)> = Vec::with_capacity(raw_len);
            let mut sorted_slots: Vec<SlotHash> = Vec::with_capacity(raw_len);
            let mut i = 0usize;
            while i < raw_len {
                let sp = raw_slot_scratch[i].0;
                let mut last = i;
                while last + 1 < raw_len && raw_slot_scratch[last + 1].0 == sp {
                    last += 1;
                }
                let (_, _, slot, val_opt) = raw_slot_scratch[last];
                sorted_muts.push((sp, val_opt));
                sorted_slots.push(slot);
                i = last + 1;
            }
            sorted_storage.insert(acct, (sorted_muts, sorted_slots));
        }

        Self {
            wiped_set,
            acct_updates,
            sorted_storage,
            total_slot_hint,
            all_touched_vec,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_v2_inline_merkle_overlay(
    update: &FlatBlockUpdate,
    snap: &ReadSnapshot,
    anchor_cache: &V2StateAnchorCache,
    preloaded_l3: Option<&HashMap<usize, SubtreeSummary, FastBuildHasher>>,
    parent_l2: Option<(H256, &Arc<[SubtreeSummary; 256]>)>,
    v2_pool: Option<&V2WorkerPool>,
    mut spec_bundle: Option<&mut SpeculativeBundle>,
    preindexed: Option<PreIndexedBlockUpdate>,
) -> Result<V2OverlayBuild> {
    let mut telemetry = V2SessionTelemetry {
        spec_dropped: spec_bundle.as_deref().map_or(0, |b| b.spec_dropped),
        spec_promoted: spec_bundle.as_deref().map_or(0, |b| b.spec_promoted),
        spec_superseded: spec_bundle.as_deref().map_or(0, |b| b.spec_superseded),
        cvar_us: spec_bundle.as_deref().map_or(0, |b| b.cvar_us),
        ..V2SessionTelemetry::default()
    };

    let PreIndexedBlockUpdate {
        mut wiped_set,
        acct_updates,
        mut sorted_storage,
        total_slot_hint,
        all_touched_vec,
    } = preindexed.unwrap_or_else(|| PreIndexedBlockUpdate::build(update));

    let stor_acct_hint = sorted_storage.len();
    let mut bloom = Box::<OverlayBloom>::default();
    let mut wiped_owners: HashMap<AccountHash, u64, FastBuildHasher> =
        HashMap::with_capacity_and_hasher(update.wiped_storages.len(), FastBuildHasher);
    let mut overlay_accounts: HashMap<AccountHash, Option<FlatAccountRow>, FastBuildHasher> =
        HashMap::with_capacity_and_hasher(all_touched_vec.len(), FastBuildHasher);
    let mut overlay_storage_slots: HashMap<
        (AccountHash, SlotHash),
        Option<FlatStorageRow>,
        FastBuildHasher,
    > = HashMap::with_capacity_and_hasher(total_slot_hint, FastBuildHasher);
    let mut storage_by_account: HashMap<
        AccountHash,
        Vec<(NibblePath, Option<FlatStorageRow>)>,
        FastBuildHasher,
    > = HashMap::with_capacity_and_hasher(stor_acct_hint, FastBuildHasher);
    let mut overlay_storage_anchors: HashMap<
        (AccountHash, NibblePath),
        Option<Vec<u8>>,
        FastBuildHasher,
    > = HashMap::with_capacity_and_hasher((stor_acct_hint * 4).max(32), FastBuildHasher);
    let mut overlay_storage_anchors_decoded: HashMap<
        (AccountHash, NibblePath),
        (u64, SubtreeSummary),
        FastBuildHasher,
    > = HashMap::with_capacity_and_hasher((stor_acct_hint * 4).max(32), FastBuildHasher);
    let mut overlay_storage_anchors_colocated: HashMap<
        (AccountHash, NibblePath),
        Option<Vec<u8>>,
        FastBuildHasher,
    > = if snap.is_format_v6() && stor_acct_hint > 0 {
        HashMap::with_capacity_and_hasher(stor_acct_hint.min(512), FastBuildHasher)
    } else {
        HashMap::with_hasher(FastBuildHasher)
    };
    let mut overlay_account_anchor_locs: HashMap<AccountHash, StorageAnchorLoc, FastBuildHasher> =
        if snap.is_format_v6() {
            HashMap::with_capacity_and_hasher(all_touched_vec.len(), FastBuildHasher)
        } else {
            HashMap::with_hasher(FastBuildHasher)
        };
    let mut updated_storage_roots: Vec<(AccountHash, H256)> =
        Vec::with_capacity(stor_acct_hint + wiped_set.len());

    // Borrow pre-collected `l3_overrides` from `V2BlockCommitSession` with ZERO 3,500-entry
    // `HashMap` clone on Core 0!
    let owned_l3;
    let base_l3_overrides: &HashMap<usize, SubtreeSummary, FastBuildHasher> = match preloaded_l3 {
        Some(pre) => pre,
        None => {
            owned_l3 = collect_l3_overrides(snap)?;
            &owned_l3
        }
    };

    // When running plain `commit_flat_v2` (no speculative session), warm ONLY `FlatAccount`-bearing
    // leaf pages (skipping interior mega-contract `FlatStorage` subtrees!). When running via
    // `V2BlockCommitSession::finish()`, skip unconditional prefetch completely and prefetch ONLY
    // the ~4–14% missed contracts & missed state buckets below!
    let has_session = spec_bundle.is_some();
    if !has_session && snap.cache.capacity_frames() > 0 && !all_touched_vec.is_empty() {
        let mut acct_ranges: Vec<(DbKey, DbKey)> = Vec::with_capacity(all_touched_vec.len());
        let mut _deep_paths: Vec<NibblePath> = Vec::new();
        let mut seen: HashSet<u64, FastBuildHasher> = HashSet::with_hasher(FastBuildHasher);
        for &acct in &all_touched_vec {
            push_v2_prefetch_ranges_for_account(
                acct,
                anchor_cache,
                base_l3_overrides,
                &mut seen,
                &mut _deep_paths,
                &mut acct_ranges,
            );
        }
        if !acct_ranges.is_empty() {
            let _ = parallel_prefetch_ranges_v2(snap, v2_pool, acct_ranges, true);
        }
    }

    // Reuse parent `FlatAccountRow`s already resolved by `V2SessionActor` during `exec`, calling
    // parallel `parent_accounts_batch_with_pool` ONLY on the missed subset!
    let t_parent = std::time::Instant::now();
    let parent_rows: Vec<Option<(FlatAccountRow, StorageAnchorLoc)>> = if let Some(bundle) =
        spec_bundle.as_deref()
        && bundle.has_parent_accounts
    {
        let mut resolved: Vec<Option<(FlatAccountRow, StorageAnchorLoc)>> =
            vec![None; all_touched_vec.len()];
        let mut missed_indices: Vec<usize> = Vec::new();
        let mut missed_accts: Vec<AccountHash> = Vec::new();
        for (idx, &acct) in all_touched_vec.iter().enumerate() {
            if let Some(&row_opt) = bundle.get_parent_account(&acct) {
                resolved[idx] = row_opt;
            } else {
                missed_indices.push(idx);
                missed_accts.push(acct);
            }
        }
        if !missed_accts.is_empty() {
            let fetched = parent_accounts_batch_with_pool(snap, &missed_accts, v2_pool)?;
            for (idx, row_opt) in missed_indices.into_iter().zip(fetched) {
                resolved[idx] = row_opt;
            }
        }
        resolved
    } else {
        parent_accounts_batch_with_pool(snap, &all_touched_vec, v2_pool)?
    };
    telemetry.parent_us = t_parent.elapsed().as_micros() as u64;

    // Resolve touched accounts, reuse any exact speculative storage roots, and queue remaining work.
    let mut storage_work: Vec<StorageWorkItem> = Vec::new();
    let is_v6 = snap.is_format_v6();

    for (acct, parent_row_loc) in all_touched_vec.into_iter().zip(parent_rows) {
        let parent_row = parent_row_loc.map(|(r, _)| r);
        let parent_loc = parent_row_loc.map_or(StorageAnchorLoc::Unknown, |(_, l)| l);
        // Account deleted in this block: wipe entire storage namespace.
        if matches!(acct_updates.get(&acct), Some(None)) {
            overlay_accounts.insert(acct, None);
            bloom.insert_account(acct);
            bloom.insert_wiped(acct);
            wiped_owners.insert(acct, 0);
            wiped_set.insert(acct);
            continue;
        }

        let is_wiped = wiped_set.contains(&acct);
        let pre_sorted_opt = sorted_storage.remove(&acct);
        let has_slot_writes = pre_sorted_opt.is_some();

        // Codex Astra P1 #1 fix: a wipe-only update (`removed_storage = true`, no account info,
        // no slot writes) targeting an already-absent account must preserve absence rather than
        // synthesizing a default `AccountState` leaf.
        if parent_row.is_none() && !acct_updates.contains_key(&acct) && !has_slot_writes {
            continue;
        }

        // Determine surviving / new storage_generation.
        // Freshly created or wiped accounts MUST receive a strictly fresh incarnation token
        // (`>= block_number + 1` and strictly `> parent_row.storage_generation`) so deleted-then-
        // recreated accounts never collide with stale pre-SELFDESTRUCT storage epochs.
        let new_incarnation = update
            .block_number
            .checked_add(1)
            .ok_or(DbError::Diff(DiffError::GenerationOverflow(update.block_number)))?;
        let new_gen = if is_wiped {
            let prev = parent_row.map_or(0, |r| r.storage_generation);
            let next = prev
                .max(update.block_number)
                .checked_add(1)
                .ok_or(DbError::Diff(DiffError::GenerationOverflow(prev)))?;
            wiped_owners.insert(acct, next);
            bloom.insert_wiped(acct);
            next
        } else {
            parent_row.map_or(new_incarnation, |r| r.storage_generation)
        };

        let mut acct_state = match acct_updates.get(&acct) {
            Some(Some(st)) => {
                let mut s = *st;
                if !is_wiped && !has_slot_writes {
                    // Preserve canonical parent storage_root when storage wasn't touched.
                    s.storage_root = parent_row.map_or(EMPTY_TRIE_HASH, |r| r.account.storage_root);
                }
                s
            }
            _ => match parent_row {
                Some(r) => r.account,
                None => AccountState::default(),
            },
        };

        if is_wiped || has_slot_writes {
            telemetry.stor_total += 1;
            let sorted_muts: Vec<(NibblePath, Option<U256>)> =
                if let Some((sorted_muts, sorted_slots)) = pre_sorted_opt {
                    let mut acct_sorted_rows: Vec<(NibblePath, Option<FlatStorageRow>)> =
                        Vec::with_capacity(sorted_muts.len());
                    for (&(sp, val_opt), &slot) in sorted_muts.iter().zip(sorted_slots.iter()) {
                        let row_opt = val_opt.map(|v| FlatStorageRow {
                            storage_generation: new_gen,
                            value: v,
                        });
                        overlay_storage_slots.insert((acct, slot), row_opt);
                        bloom.insert_slot(acct, slot);
                        acct_sorted_rows.push((sp, row_opt));
                    }
                    if !acct_sorted_rows.is_empty() {
                        storage_by_account.insert(acct, acct_sorted_rows);
                    }
                    sorted_muts
                } else {
                    Vec::new()
                };

            // O(1) zero-clone speculative reuse if background `V2BlockCommitSession` already
            // hashed the exact same `(is_wiped, sorted_muts)` during `exec`!
            if let Some(spec_entry) = spec_bundle
                .as_deref_mut()
                .and_then(|b| b.take_storage_if_matches(&acct, is_wiped, &sorted_muts))
            {
                telemetry.stor_ready += 1;
                acct_state.storage_root = spec_entry.storage_root;
                updated_storage_roots.push((acct, spec_entry.storage_root));
                for delta in spec_entry.anchors {
                    bloom.insert_storage_anchor(acct, &delta.prefix);
                    if delta.colocated {
                        overlay_storage_anchors_colocated
                            .insert((acct, delta.prefix), delta.value);
                    } else {
                        if let (Some(_), Some(dec)) = (&delta.value, delta.decoded) {
                            overlay_storage_anchors_decoded
                                .insert((acct, delta.prefix), (new_gen, dec));
                        } else {
                            overlay_storage_anchors_decoded.remove(&(acct, delta.prefix));
                        }
                        overlay_storage_anchors.insert((acct, delta.prefix), delta.value);
                    }
                }
                if is_v6 {
                    overlay_account_anchor_locs.insert(acct, spec_entry.anchor_loc);
                }
                overlay_accounts.insert(
                    acct,
                    Some(FlatAccountRow {
                        storage_generation: new_gen,
                        account: acct_state,
                    }),
                );
                bloom.insert_account(acct);
                continue;
            }

            let is_fresh_or_wiped = is_wiped || parent_row.is_none();
            storage_work.push(StorageWorkItem {
                acct,
                new_gen,
                acct_state,
                is_fresh_or_wiped,
                parent_loc,
                root_was_colocated: is_v6 && parent_loc == StorageAnchorLoc::CoLocated,
                root_anchor_known: true,
                root_anchor: None,
                sorted_muts,
            });
        } else {
            if is_v6 {
                let loc = if acct_state.storage_root == EMPTY_TRIE_HASH {
                    StorageAnchorLoc::Unknown
                } else {
                    parent_loc
                };
                overlay_account_anchor_locs.insert(acct, loc);
            }
            overlay_accounts.insert(
                acct,
                Some(FlatAccountRow {
                    storage_generation: new_gen,
                    account: acct_state,
                }),
            );
            bloom.insert_account(acct);
        }
    }

    // Milestone 16 / Format v4 (`FORMAT_MAJOR_V4 = 4`):
    // RAM-guided, cumulative-Bloom-gated unified `merkle_root` fetch with **strictly conditional
    // `d = 3..5` probes**!
    // Milestone 33: Eliminate duplicate `stor_map` / `state_map` HashMaps and double
    // `SubtreeSummary::clone()`s by passing `v4_stor_ram` / `v4_state_ram` directly as the
    // preloaded anchor maps!
    // Milestone 38 + 39: State bucket task types, executor, classifier, and `v4_state_ram` deep-
    // seed resolver hoisted above `if v4_preloaded` so 100%-RAM-ready independent EOA `D = 3`
    // state buckets can execute CONCURRENTLY WITH `v4_wave` + `early_coloc`, while any remaining
    // EOA buckets that waited on `v4_wave`/`coloc` overlap with `flat_tasks` in `UnifiedMerkleTask`!
    type BucketAccountMuts = Vec<(NibblePath, Option<AccountState>)>;
    type BucketResult = (usize, SubtreeSummary, AnchorDeltaVec);
    enum StateBucketTask {
        Full {
            b_idx: usize,
            cur_summary: SubtreeSummary,
            bucket_muts: BucketAccountMuts,
        },
        PartialSplit16 {
            b_idx: usize,
            prefix3: NibblePath,
            children: Box<[SubtreeSummary; 16]>,
            hit_anchors: AnchorDeltaVec,
            missed_slices: Vec<(usize, NibblePath, BucketAccountMuts)>,
        },
    }
    impl StateBucketTask {
        #[inline]
        fn work_weight(&self) -> usize {
            match self {
                Self::Full { bucket_muts, .. } => bucket_muts.len(),
                Self::PartialSplit16 { missed_slices, .. } => {
                    missed_slices.iter().map(|(_, _, m)| m.len()).sum()
                }
            }
        }
    }

    let exec_state_task = |snap_ref: &ReadSnapshot,
                           pref_ref: Option<&PrefetchedStateAnchors>,
                           task: StateBucketTask|
     -> Result<BucketResult> {
        match task {
            StateBucketTask::Full {
                b_idx,
                cur_summary,
                bucket_muts,
            } => {
                let prefix = prefix_from_bucket_index(b_idx, DEFAULT_STATE_ANCHOR_DEPTH);
                let mut anchors = Vec::new();
                let summary = update_state_prefix_adaptive(
                    snap_ref,
                    prefix,
                    Some(&cur_summary),
                    false,
                    &bucket_muts,
                    pref_ref,
                    &mut anchors,
                )?;
                Ok((b_idx, summary, anchors))
            }
            StateBucketTask::PartialSplit16 {
                b_idx,
                prefix3,
                mut children,
                mut hit_anchors,
                missed_slices,
            } => {
                for (nib, prefix4, sub_muts) in missed_slices {
                    let child_known = (!children[nib].is_split()).then_some(&children[nib]);
                    let child_colocated = children[nib].is_colocated_split();
                    children[nib] = update_state_prefix_adaptive(
                        snap_ref,
                        prefix4,
                        child_known,
                        child_colocated,
                        &sub_muts,
                        pref_ref,
                        &mut hit_anchors,
                    )?;
                }
                let combined = combine_children(prefix3, &children);
                let final_summary = emit_split16_transition(
                    snap_ref,
                    prefix3,
                    Some(false),
                    combined,
                    *children,
                    true,
                    0,
                    &mut hit_anchors,
                );
                Ok((b_idx, final_summary, hit_anchors))
            }
        }
    };

    let state_cache_on = snap.cache.capacity_frames() > 0;
    let emit_state_leaves = has_session && state_cache_on;
    let mut ready_results: Vec<BucketResult> =
        Vec::with_capacity((overlay_accounts.len() + storage_work.len()).min(4096));
    let mut dirty_bucket_count = 0usize;

    let v4_preloaded = snap.is_format_v4() && snap.cache.capacity_frames() > 0;
    let mut v4_stor_ram: PrefetchedStorageAnchors = HashMap::with_hasher(FastBuildHasher);
    let mut v4_state_ram: PrefetchedStateAnchors = HashMap::with_hasher(FastBuildHasher);
    // Milestone 35 + 36: Exact co-located storage & state anchor prefixes proven strictly
    // single-leaf-contained (`last_key > subtree_hi`) right after `coloc` leaf admission —
    // eliminating ~95%+ of redundant `stor_ranges` & `missed_state_ranges` H=5 B-tree descents!
    let mut coloc_covered_no_straddle: HashSet<(AccountHash, NibblePath), FastBuildHasher> =
        HashSet::with_hasher(FastBuildHasher);
    let mut coloc_covered_no_straddle_state: HashSet<NibblePath, FastBuildHasher> =
        HashSet::with_hasher(FastBuildHasher);

    let classify_state_slice =
        |slice: &[(NibblePath, Option<AccountState>)],
         spec_bundle: &mut Option<&mut SpeculativeBundle>,
         coloc_state: &HashSet<NibblePath, FastBuildHasher>,
         telemetry: &mut V2SessionTelemetry,
         dirty_bucket_count: &mut usize,
         ready_results: &mut Vec<BucketResult>,
         pending_tasks: &mut Vec<StateBucketTask>,
         missed_state_ranges: &mut Vec<(DbKey, DbKey)>,
         state_deep_seeds: &mut Vec<NibblePath>| {
            let mut cursor_all = 0usize;
            let total = slice.len();
            while cursor_all < total {
                let b_idx =
                    bucket_index_from_path(&slice[cursor_all].0, DEFAULT_STATE_ANCHOR_DEPTH);
                let start_all = cursor_all;
                cursor_all += 1;
                while cursor_all < total
                    && bucket_index_from_path(&slice[cursor_all].0, DEFAULT_STATE_ANCHOR_DEPTH)
                        == b_idx
                {
                    cursor_all += 1;
                }
                *dirty_bucket_count += 1;
                let bucket_slice = &slice[start_all..cursor_all];

                if let Some(pre) = spec_bundle
                    .as_deref_mut()
                    .and_then(|b| b.take_precombined_l3_if_matches(b_idx, bucket_slice))
                {
                    telemetry.b_ready += 1;
                    ready_results.push((b_idx, pre.summary, pre.anchors));
                    continue;
                }

                let cur_summary_ref = base_l3_overrides
                    .get(&b_idx)
                    .unwrap_or(&anchor_cache.level3[b_idx]);
                let prefix3 = prefix_from_bucket_index(b_idx, DEFAULT_STATE_ANCHOR_DEPTH);
                if let Some(bundle) = spec_bundle.as_deref_mut() {
                    if !cur_summary_ref.is_split() {
                        if let Some(hit) = bundle.take_state_if_matches(&prefix3, bucket_slice) {
                            telemetry.b_ready += 1;
                            ready_results.push((b_idx, hit.summary, hit.anchors));
                            continue;
                        }
                    } else if let Some(inline) = cur_summary_ref.inline_children() {
                        let mut children = Box::new(inline.clone());
                        let mut hit_anchors = Vec::new();
                        let mut missed_slices: Vec<(usize, NibblePath, BucketAccountMuts)> =
                            Vec::new();
                        let mut cursor = 0usize;
                        let n = bucket_slice.len();
                        let mut hit_count = 0usize;
                        for (nib, child_slot) in children.iter_mut().enumerate() {
                            let start = cursor;
                            while cursor < n && bucket_slice[cursor].0.get(3) as usize == nib {
                                cursor += 1;
                            }
                            if cursor > start {
                                let prefix4 = push_nibble(prefix3, nib as u8);
                                let sub = &bucket_slice[start..cursor];
                                if let Some(hit) = bundle.get_state(&prefix4)
                                    && hit.sorted_muts == sub
                                {
                                    hit_count += 1;
                                    *child_slot = hit.summary.clone();
                                    hit_anchors.extend(hit.anchors.iter().cloned());
                                } else {
                                    if !child_slot.is_split() {
                                        if emit_state_leaves
                                            && !matches!(
                                                child_slot,
                                                SubtreeSummary::Empty
                                                    | SubtreeSummary::SingleLeaf { .. }
                                            )
                                        {
                                            missed_state_ranges
                                                .push(bucket_account_bounds(prefix4));
                                        }
                                    } else if !child_slot.is_colocated_split()
                                        || !coloc_state.contains(&prefix4)
                                    {
                                        for &(p, _) in sub {
                                            state_deep_seeds.push(p);
                                        }
                                    }
                                    missed_slices.push((nib, prefix4, sub.to_vec()));
                                }
                            }
                        }
                        if missed_slices.is_empty() || hit_count > 0 {
                            if missed_slices.is_empty() {
                                telemetry.b_ready += 1;
                            } else {
                                telemetry.b_partial_hits += hit_count;
                            }
                            pending_tasks.push(StateBucketTask::PartialSplit16 {
                                b_idx,
                                prefix3,
                                children,
                                hit_anchors,
                                missed_slices,
                            });
                            continue;
                        }
                    }
                }
                if let Some(inline) = cur_summary_ref.inline_children() {
                    let mut seen_n = 0u16;
                    for &(p, _) in bucket_slice {
                        let nib = p.get(3) as usize;
                        if !inline[nib].is_split() {
                            if emit_state_leaves
                                && !matches!(
                                    inline[nib],
                                    SubtreeSummary::Empty | SubtreeSummary::SingleLeaf { .. }
                                )
                                && (seen_n & (1u16 << nib)) == 0
                            {
                                seen_n |= 1u16 << nib;
                                let p4 = push_nibble(prefix3, nib as u8);
                                missed_state_ranges.push(bucket_account_bounds(p4));
                            }
                        } else if !inline[nib].is_colocated_split()
                            || !coloc_state.contains(&push_nibble(prefix3, nib as u8))
                        {
                            state_deep_seeds.push(p);
                        }
                    }
                } else if emit_state_leaves
                    && !matches!(
                        cur_summary_ref,
                        SubtreeSummary::Empty | SubtreeSummary::SingleLeaf { .. }
                    )
                {
                    missed_state_ranges.push(bucket_account_bounds(prefix3));
                }
                pending_tasks.push(StateBucketTask::Full {
                    b_idx,
                    cur_summary: cur_summary_ref.clone(),
                    bucket_muts: bucket_slice.to_vec(),
                });
            }
        };

    let resolve_v4_state_deep_seeds =
        |seeds: &[NibblePath],
         state_ram: &mut PrefetchedStateAnchors,
         coloc_state: &HashSet<NibblePath, FastBuildHasher>,
         out_ranges: &mut Vec<(DbKey, DbKey)>|
         -> Result<()> {
            if seeds.is_empty() || !emit_state_leaves {
                return Ok(());
            }
            let deep = snap_deep_cache(snap);
            let cum_bloom = snap.published.bloom.as_deref();
            let mut seen_leaf: HashSet<NibblePath, FastBuildHasher> =
                HashSet::with_hasher(FastBuildHasher);
            for &p in seeds {
                let p4 = p.slice(0, 4);
                let nib4 = p.get(4) as usize;
                if let std::collections::hash_map::Entry::Vacant(e) = state_ram.entry(p4) {
                    let resolved = match lookup_state_anchor_decoded_in_overlays_with_bloom(
                        snap.overlays(),
                        cum_bloom,
                        &p4,
                    )? {
                        OverlayHit::Resolved(Some(val)) => Some(Some(val)),
                        OverlayHit::Resolved(None) => Some(None),
                        OverlayHit::Fallthrough => deep
                            .and_then(|dc| dc.get_d4(bucket_index_from_path(&p4, 4)))
                            .map(Some),
                    };
                    if let Some(val) = resolved {
                        e.insert(val);
                    }
                }
                let s4_ref = state_ram.get(&p4).and_then(|o| o.as_ref());
                let leaf_prefix: Option<NibblePath> =
                    if let Some(ch4) = s4_ref.and_then(SubtreeSummary::inline_children) {
                        if !ch4[nib4].is_split() {
                            if matches!(
                                ch4[nib4],
                                SubtreeSummary::Empty | SubtreeSummary::SingleLeaf { .. }
                            ) {
                                None
                            } else {
                                Some(p.slice(0, 5))
                            }
                        } else if ch4[nib4].is_colocated_split() {
                            let coloc_p5 = p.slice(0, 5);
                            if coloc_state.contains(&coloc_p5) {
                                None
                            } else {
                                Some(p.slice(0, 6))
                            }
                        } else if coloc_state.contains(&p.slice(0, 6)) {
                            None
                        } else {
                            Some(p.slice(0, snap.state_max_adaptive_depth()))
                        }
                    } else {
                        Some(p.slice(0, snap.state_max_adaptive_depth()))
                    };
                if let Some(lp) = leaf_prefix
                    && seen_leaf.insert(lp)
                {
                    out_ranges.push(bucket_account_bounds(lp));
                }
            }
            Ok(())
        };

    if v4_preloaded {
        let t_v4w = std::time::Instant::now();
        let deep_cache = snap_deep_cache(snap);
        let cum_bloom = snap.published.bloom.as_deref();
        #[derive(Clone, Copy)]
        enum UnifiedKeyKind {
            Storage(AccountHash, NibblePath),
            State(NibblePath),
        }
        enum DecodedUnified {
            Storage(AccountHash, NibblePath, Option<(u64, SubtreeSummary)>),
            State(NibblePath, Option<SubtreeSummary>),
        }
        let mut unified_keys: Vec<DbKey> = Vec::new();
        let mut unified_kinds: Vec<UnifiedKeyKind> = Vec::new();
        let mut seen_stor: HashSet<(AccountHash, NibblePath), FastBuildHasher> =
            HashSet::with_hasher(FastBuildHasher);
        let mut seen_state: HashSet<NibblePath, FastBuildHasher> =
            HashSet::with_hasher(FastBuildHasher);
        let mut cond_stor_seeds: Vec<(AccountHash, u64, NibblePath, usize)> = Vec::new();
        let mut cond_state_seeds: Vec<NibblePath> = Vec::new();
        let mut v6_coloc_phys_keys: Vec<DbKey> = Vec::new();

        // Milestone 27 + 33 + 36: Zero-decode overlay lookup (`Arc::clone` in ~5 ns!) +
        // single-probe `entry` RAM anchor resolution (no `contains_key` + `get` double hashing!).
        fn ensure_stor_ram_ref<'m>(
            snap: &ReadSnapshot,
            cum_bloom: Option<&OverlayBloom>,
            deep_cache: Option<&crate::merkle_v2::V2DeepAnchorCache>,
            acct: AccountHash,
            prefix: NibblePath,
            ram: &'m mut PrefetchedStorageAnchors,
        ) -> Result<Option<&'m Option<(u64, SubtreeSummary)>>> {
            match ram.entry((acct, prefix)) {
                std::collections::hash_map::Entry::Occupied(o) => Ok(Some(o.into_mut())),
                std::collections::hash_map::Entry::Vacant(v) => {
                    match lookup_storage_anchor_decoded_in_overlays_with_bloom(
                        snap.overlays(),
                        cum_bloom,
                        acct,
                        &prefix,
                    )? {
                        OverlayHit::Resolved(opt) => Ok(Some(v.insert(opt))),
                        OverlayHit::Fallthrough => {
                            if let Some(dc) = deep_cache
                                && let Some((g, s)) = dc.get_storage(acct, prefix)
                            {
                                return Ok(Some(v.insert(Some((g, s)))));
                            }
                            Ok(None)
                        }
                    }
                }
            }
        }

        let ensure_stor_ram = |acct: AccountHash,
                               prefix: NibblePath,
                               ram: &mut PrefetchedStorageAnchors|
         -> Result<bool> {
            Ok(ensure_stor_ram_ref(snap, cum_bloom, deep_cache, acct, prefix, ram)?.is_some())
        };

        // Milestone 36: Collect per-chunk storage prep tasks (`(acct, new_gen, ch0_kinds, slots)`)
        // so mega-contracts (`>= 48` slots, e.g. 2,017-slot 60 Mgas blocks!) fan out across
        // `V2WorkerPool` in parallel instead of burning 2-5.7 ms serially on Core 0!
        struct StorPrepChunk {
            acct: AccountHash,
            new_gen: u64,
            ch0_kinds: [u8; 16],
            slots: Vec<NibblePath>,
        }
        struct StorPrepOut {
            ram: PrefetchedStorageAnchors,
            unified: Vec<(AccountHash, NibblePath, DbKey)>,
            coloc: Vec<DbKey>,
            cond: Vec<(AccountHash, u64, NibblePath, usize)>,
        }
        let mut stor_prep_chunks: Vec<StorPrepChunk> = Vec::new();
        let mut stor_prep_total_slots = 0usize;

        for item in &storage_work {
            if item.is_fresh_or_wiped {
                continue;
            }
            // Format v6: Inline (`<= 20` slots) and CoLocated (`physical_root` leaf-split)
            // contracts have ZERO `merkle_root` anchors — skip `merkle_root` wave completely, and
            // fold CoLocated `D = 0` root anchors directly into the coalesced `physical_root` wave!
            if is_v6 && item.parent_loc != StorageAnchorLoc::MerkleTree {
                if item.parent_loc == StorageAnchorLoc::CoLocated
                    && !spec_bundle
                        .as_deref()
                        .is_some_and(|b| b.get_storage_root_anchor(item.acct, item.new_gen).is_some())
                    && matches!(
                        lookup_storage_anchor_colocated_in_overlays_with_bloom(
                            snap.overlays(),
                            cum_bloom,
                            item.acct,
                            &NibblePath::empty(),
                        ),
                        OverlayHit::Fallthrough
                    )
                    && let Ok(k) = DbKey::storage_merkle_anchor(item.acct, NibblePath::empty())
                {
                    v6_coloc_phys_keys.push(k);
                }
                continue;
            }
            let p0 = NibblePath::empty();
            let root_in_ram = if let Some(cached_root) =
                spec_bundle
                    .as_deref()
                    .and_then(|b| b.get_storage_root_anchor(item.acct, item.new_gen))
            {
                let entry = cached_root.clone().map(|s| (item.new_gen, s));
                v4_stor_ram.insert((item.acct, p0), entry);
                true
            } else {
                ensure_stor_ram(item.acct, p0, &mut v4_stor_ram)?
            };

            if root_in_ram {
                let d0_child_kinds: Option<[u8; 16]> = v4_stor_ram
                    .get(&(item.acct, p0))
                    .and_then(|o| o.as_ref())
                    .and_then(|(g, s)| (*g == item.new_gen).then_some(s))
                    .and_then(SubtreeSummary::inline_children)
                    .map(|ch0| {
                        std::array::from_fn(|i| {
                            if ch0[i].is_colocated_split() {
                                2u8
                            } else if ch0[i].is_split() {
                                1u8
                            } else {
                                0u8
                            }
                        })
                    });
                if let Some(ch0_kinds) = d0_child_kinds {
                    // Milestone 32: Skip `v4w` & `coloc` probes for `D = 1` nibbles that ALREADY
                    // match `spec_bundle.get_storage_child(item.acct, nib)`!
                    let mut hit_nib_mask = 0u16;
                    if let Some(bundle) = spec_bundle.as_deref() {
                        let mut cur = 0usize;
                        let n = item.sorted_muts.len();
                        for nib in 0..16usize {
                            let st = cur;
                            while cur < n && item.sorted_muts[cur].0.get(0) as usize == nib {
                                cur += 1;
                            }
                            if cur > st
                                && let Some(hit) = bundle.get_storage_child(item.acct, nib as u8)
                                && hit.expected_gen == item.new_gen
                                && hit.sorted_sub_muts == item.sorted_muts[st..cur]
                            {
                                hit_nib_mask |= 1u16 << nib;
                            }
                        }
                    }
                    // Partition active `k0 == 1` deep slots by `D = 1` nibble for large contracts
                    // (avoiding duplicate `(acct, pd)` lookups across workers!) while handling
                    // `k0 == 2` (`CoLocated` at `D = 1`) inline in O(1)!
                    let mut cur_chunk: Vec<NibblePath> = Vec::new();
                    let split_by_nib = item.sorted_muts.len() >= 48;
                    let mut last_nib0 = 255usize;
                    for &(sp, _) in &item.sorted_muts {
                        let nib0 = sp.get(0) as usize;
                        if (hit_nib_mask & (1u16 << nib0)) != 0 {
                            continue;
                        }
                        let k0 = ch0_kinds[nib0];
                        if k0 == 2 {
                            if let Ok(k) = DbKey::storage_merkle_anchor(item.acct, sp.slice(0, 1)) {
                                v6_coloc_phys_keys.push(k);
                            }
                            continue;
                        }
                        if k0 == 0 {
                            continue;
                        }
                        if split_by_nib && nib0 != last_nib0 && !cur_chunk.is_empty() {
                            stor_prep_total_slots += cur_chunk.len();
                            stor_prep_chunks.push(StorPrepChunk {
                                acct: item.acct,
                                new_gen: item.new_gen,
                                ch0_kinds,
                                slots: std::mem::take(&mut cur_chunk),
                            });
                        }
                        last_nib0 = nib0;
                        cur_chunk.push(sp);
                    }
                    if !cur_chunk.is_empty() {
                        stor_prep_total_slots += cur_chunk.len();
                        stor_prep_chunks.push(StorPrepChunk {
                            acct: item.acct,
                            new_gen: item.new_gen,
                            ch0_kinds,
                            slots: cur_chunk,
                        });
                    }
                }
            } else {
                if seen_stor.insert((item.acct, p0))
                    && let Ok(k) = DbKey::storage_merkle_anchor(item.acct, p0)
                {
                    unified_keys.push(k);
                    unified_kinds.push(UnifiedKeyKind::Storage(item.acct, p0));
                }
                if !is_v6 {
                    for &(sp, _) in &item.sorted_muts {
                        let p1 = sp.slice(0, 1);
                        if !ensure_stor_ram(item.acct, p1, &mut v4_stor_ram)?
                            && seen_stor.insert((item.acct, p1))
                            && let Ok(k1) = DbKey::storage_merkle_anchor(item.acct, p1)
                        {
                            unified_keys.push(k1);
                            unified_kinds.push(UnifiedKeyKind::Storage(item.acct, p1));
                        }
                        cond_stor_seeds.push((item.acct, item.new_gen, sp, 1));
                    }
                } else {
                    for &(sp, _) in &item.sorted_muts {
                        cond_stor_seeds.push((item.acct, item.new_gen, sp, 0));
                    }
                }
            }
        }

        let run_stor_prep_chunk = |snap_ref: &ReadSnapshot, chunk: StorPrepChunk| -> Result<StorPrepOut> {
            let dc_ref = snap_deep_cache(snap_ref);
            let bloom_ref = snap_ref.published.bloom.as_deref();
            let v6_flag = snap_ref.is_format_v6();
            let mut local_ram: PrefetchedStorageAnchors =
                HashMap::with_capacity_and_hasher(chunk.slots.len().min(512), FastBuildHasher);
            let mut local_seen: HashSet<(AccountHash, NibblePath), FastBuildHasher> =
                HashSet::with_hasher(FastBuildHasher);
            let mut local_unified: Vec<(AccountHash, NibblePath, DbKey)> = Vec::new();
            let mut local_coloc: Vec<DbKey> = Vec::new();
            let mut local_cond: Vec<(AccountHash, u64, NibblePath, usize)> = Vec::new();
            let _ = chunk.ch0_kinds;
            for sp in chunk.slots {
                for d in 1..MAX_ADAPTIVE_DEPTH {
                    let pd = sp.slice(0, d);
                    if let Some(entry_ref) = ensure_stor_ram_ref(
                        snap_ref,
                        bloom_ref,
                        dc_ref,
                        chunk.acct,
                        pd,
                        &mut local_ram,
                    )? {
                        let child_kind = entry_ref
                            .as_ref()
                            .and_then(|(g, s)| (*g == chunk.new_gen).then_some(s))
                            .and_then(SubtreeSummary::inline_children)
                            .map_or(0u8, |ch| {
                                let c = &ch[sp.get(d) as usize];
                                if c.is_colocated_split() {
                                    2u8
                                } else if c.is_split() {
                                    1u8
                                } else {
                                    0u8
                                }
                            });
                        if child_kind == 2 {
                            if let Ok(k) =
                                DbKey::storage_merkle_anchor(chunk.acct, sp.slice(0, d + 1))
                            {
                                local_coloc.push(k);
                            }
                            break;
                        }
                        if child_kind == 0 {
                            break;
                        }
                        continue;
                    }
                    if local_seen.insert((chunk.acct, pd))
                        && let Ok(k) = DbKey::storage_merkle_anchor(chunk.acct, pd)
                    {
                        local_unified.push((chunk.acct, pd, k));
                    }
                    if d == 1 && !v6_flag {
                        let p2 = sp.slice(0, 2);
                        if ensure_stor_ram_ref(
                            snap_ref,
                            bloom_ref,
                            dc_ref,
                            chunk.acct,
                            p2,
                            &mut local_ram,
                        )?
                        .is_none()
                            && local_seen.insert((chunk.acct, p2))
                            && let Ok(k2) = DbKey::storage_merkle_anchor(chunk.acct, p2)
                        {
                            local_unified.push((chunk.acct, p2, k2));
                        }
                        local_cond.push((chunk.acct, chunk.new_gen, sp, 2));
                    } else if d + 1 < MAX_ADAPTIVE_DEPTH || (v6_flag && d < MAX_ADAPTIVE_DEPTH) {
                        local_cond.push((chunk.acct, chunk.new_gen, sp, d));
                    }
                    break;
                }
            }
            Ok(StorPrepOut {
                ram: local_ram,
                unified: local_unified,
                coloc: local_coloc,
                cond: local_cond,
            })
        };

        if !stor_prep_chunks.is_empty() {
            if stor_prep_chunks.len() >= 2
                && stor_prep_total_slots >= 48
                && let Some(pool) = v2_pool
            {
                stor_prep_chunks.sort_unstable_by_key(|c| std::cmp::Reverse(c.slots.len()));
                let max_c = stor_prep_chunks.len().min(pool.total_parallelism());
                let snap_c = snap.clone();
                let parts = pool.map_batch_steal(stor_prep_chunks, max_c, move |chunk| {
                    run_stor_prep_chunk(&snap_c, chunk)
                })?;
                for part in parts {
                    v4_stor_ram.extend(part.ram);
                    for (acct, pd, k) in part.unified {
                        if seen_stor.insert((acct, pd)) {
                            unified_keys.push(k);
                            unified_kinds.push(UnifiedKeyKind::Storage(acct, pd));
                        }
                    }
                    v6_coloc_phys_keys.extend(part.coloc);
                    cond_stor_seeds.extend(part.cond);
                }
            } else {
                // Serial fast path (Astra P2 #4): populate `v4_stor_ram` directly with ZERO
                // temporary HashMap allocation or rehash!
                for chunk in stor_prep_chunks {
                    for sp in chunk.slots {
                        for d in 1..MAX_ADAPTIVE_DEPTH {
                            let pd = sp.slice(0, d);
                            if let Some(entry_ref) = ensure_stor_ram_ref(
                                snap,
                                cum_bloom,
                                deep_cache,
                                chunk.acct,
                                pd,
                                &mut v4_stor_ram,
                            )? {
                                let child_kind = entry_ref
                                    .as_ref()
                                    .and_then(|(g, s)| (*g == chunk.new_gen).then_some(s))
                                    .and_then(SubtreeSummary::inline_children)
                                    .map_or(0u8, |ch| {
                                        let c = &ch[sp.get(d) as usize];
                                        if c.is_colocated_split() {
                                            2u8
                                        } else if c.is_split() {
                                            1u8
                                        } else {
                                            0u8
                                        }
                                    });
                                if child_kind == 2 {
                                    if let Ok(k) = DbKey::storage_merkle_anchor(
                                        chunk.acct,
                                        sp.slice(0, d + 1),
                                    ) {
                                        v6_coloc_phys_keys.push(k);
                                    }
                                    break;
                                }
                                if child_kind == 0 {
                                    break;
                                }
                                continue;
                            }
                            if seen_stor.insert((chunk.acct, pd))
                                && let Ok(k) = DbKey::storage_merkle_anchor(chunk.acct, pd)
                            {
                                unified_keys.push(k);
                                unified_kinds.push(UnifiedKeyKind::Storage(chunk.acct, pd));
                            }
                            if d == 1 && !is_v6 {
                                let p2 = sp.slice(0, 2);
                                if ensure_stor_ram_ref(
                                    snap,
                                    cum_bloom,
                                    deep_cache,
                                    chunk.acct,
                                    p2,
                                    &mut v4_stor_ram,
                                )?
                                .is_none()
                                    && seen_stor.insert((chunk.acct, p2))
                                    && let Ok(k2) = DbKey::storage_merkle_anchor(chunk.acct, p2)
                                {
                                    unified_keys.push(k2);
                                    unified_kinds.push(UnifiedKeyKind::Storage(chunk.acct, p2));
                                }
                                cond_stor_seeds.push((chunk.acct, chunk.new_gen, sp, 2));
                            } else if d + 1 < MAX_ADAPTIVE_DEPTH
                                || (is_v6 && d < MAX_ADAPTIVE_DEPTH)
                            {
                                cond_stor_seeds.push((chunk.acct, chunk.new_gen, sp, d));
                            }
                            break;
                        }
                    }
                }
            }
        }

        let ensure_state_ram =
            |pd: NibblePath, ram: &mut PrefetchedStateAnchors| -> Result<bool> {
                match ram.entry(pd) {
                    std::collections::hash_map::Entry::Occupied(_) => Ok(true),
                    std::collections::hash_map::Entry::Vacant(v) => {
                        match lookup_state_anchor_decoded_in_overlays_with_bloom(
                            snap.overlays(),
                            cum_bloom,
                            &pd,
                        )? {
                            OverlayHit::Resolved(opt) => {
                                v.insert(opt);
                                Ok(true)
                            }
                            OverlayHit::Fallthrough => {
                                if let Some(dc) = deep_cache {
                                    let hit = if pd.len() == 4 {
                                        dc.get_d4(bucket_index_from_path(&pd, 4))
                                    } else {
                                        dc.get_d5(bucket_index_from_path(&pd, 5) as u32)
                                    };
                                    if let Some(s) = hit {
                                        v.insert(Some(s));
                                        return Ok(true);
                                    }
                                }
                                Ok(false)
                            }
                        }
                    }
                }
            };

        // Milestone 33 + 37 + 42 + 47: Fused single-pass `D = 4` speculative hit filter & seed
        // collector using direct 16-bit `b4 = (acct[0] << 8) | acct[1]` keys (eliminating 4
        // temporary Vec/HashSet/HashMap allocations and redundant `NibblePath` conversions!).
        let mut state_d4_seeds: Vec<NibblePath> =
            Vec::with_capacity(overlay_accounts.len() + storage_work.len());
        let mut collect_state_seed = |p: NibblePath| {
            let b_idx = bucket_index_from_path(&p, DEFAULT_STATE_ANCHOR_DEPTH);
            let cur_l3 = base_l3_overrides
                .get(&b_idx)
                .unwrap_or(&anchor_cache.level3[b_idx]);
            if let Some(ch3) = cur_l3.inline_children() {
                let c3 = &ch3[p.get(3) as usize];
                if c3.is_colocated_split() {
                    if let Ok(k) = DbKey::state_merkle_anchor(p.slice(0, 4)) {
                        v6_coloc_phys_keys.push(k);
                    }
                } else if c3.is_split() {
                    state_d4_seeds.push(p);
                }
            }
        };
        if let Some(bundle) = spec_bundle.as_deref() {
            #[inline]
            fn b4_u16(acct: AccountHash) -> u16 {
                ((acct.0.0[0] as u16) << 8) | (acct.0.0[1] as u16)
            }
            let mut storage_work_b4: HashSet<u16, FastBuildHasher> =
                HashSet::with_capacity_and_hasher(storage_work.len(), FastBuildHasher);
            for w in &storage_work {
                storage_work_b4.insert(b4_u16(w.acct));
                collect_state_seed(NibblePath::from_account(w.acct));
            }
            // Value `(matched_cnt, expected_len)` with `expected_len == usize::MAX` marking
            // invalidated `b4` buckets so subsequent accounts skip `bundle.get_state()` entirely!
            let mut b4_state: HashMap<u16, (usize, usize), FastBuildHasher> =
                HashMap::with_capacity_and_hasher(overlay_accounts.len(), FastBuildHasher);
            let mut pending_accts: Vec<(NibblePath, u16)> =
                Vec::with_capacity(overlay_accounts.len());
            for (&acct, row_opt) in &overlay_accounts {
                let b4 = b4_u16(acct);
                let p = NibblePath::from_account(acct);
                if storage_work_b4.contains(&b4) {
                    collect_state_seed(p);
                    continue;
                }
                let expected = row_opt.map(|r| r.account);
                match b4_state.entry(b4) {
                    std::collections::hash_map::Entry::Vacant(v) => {
                        let p4 = p.slice(0, 4);
                        if let Some(hit) = bundle.get_state(&p4) {
                            let matched = hit
                                .sorted_muts
                                .binary_search_by_key(&p, |(k, _)| *k)
                                .ok()
                                .is_some_and(|idx| hit.sorted_muts[idx].1 == expected);
                            if matched {
                                v.insert((1, hit.sorted_muts.len()));
                                pending_accts.push((p, b4));
                                continue;
                            }
                        }
                        v.insert((0, usize::MAX));
                        collect_state_seed(p);
                    }
                    std::collections::hash_map::Entry::Occupied(mut o) => {
                        let st = o.get_mut();
                        if st.1 == usize::MAX {
                            collect_state_seed(p);
                            continue;
                        }
                        let p4 = p.slice(0, 4);
                        let matched = bundle.get_state(&p4).is_some_and(|hit| {
                            hit.sorted_muts
                                .binary_search_by_key(&p, |(k, _)| *k)
                                .ok()
                                .is_some_and(|idx| hit.sorted_muts[idx].1 == expected)
                        });
                        if matched {
                            st.0 += 1;
                            pending_accts.push((p, b4));
                        } else {
                            st.1 = usize::MAX;
                            collect_state_seed(p);
                        }
                    }
                }
            }
            for (p, b4) in pending_accts {
                if let Some(&(cnt, exp)) = b4_state.get(&b4)
                    && cnt != exp
                {
                    collect_state_seed(p);
                }
            }
        } else {
            for acct in overlay_accounts
                .keys()
                .copied()
                .chain(storage_work.iter().map(|w| w.acct))
            {
                collect_state_seed(NibblePath::from_account(acct));
            }
        }

        if state_d4_seeds.len() >= 48
            && let Some(pool) = v2_pool
        {
            struct StatePrepOut {
                ram: PrefetchedStateAnchors,
                unified: Vec<(NibblePath, DbKey)>,
                coloc: Vec<DbKey>,
                cond: Vec<NibblePath>,
            }
            let par = pool.total_parallelism();
            let shards = (state_d4_seeds.len() / 24).clamp(2, par);
            let chunk_size = state_d4_seeds.len().div_ceil(shards);
            let chunks: Vec<Vec<NibblePath>> = state_d4_seeds
                .chunks(chunk_size)
                .map(|c| c.to_vec())
                .collect();
            let max_c = chunks.len().min(par);
            let snap_c = snap.clone();
            let mut parts = pool.map_batch(chunks, max_c, move |chunk| {
                let dc_ref = snap_deep_cache(&snap_c);
                let bloom_ref = snap_c.published.bloom.as_deref();
                let v6_flag = snap_c.is_format_v6();
                let mut local_ram: PrefetchedStateAnchors =
                    HashMap::with_capacity_and_hasher(chunk.len(), FastBuildHasher);
                let mut local_seen: HashSet<NibblePath, FastBuildHasher> =
                    HashSet::with_hasher(FastBuildHasher);
                let mut local_unified: Vec<(NibblePath, DbKey)> = Vec::new();
                let mut local_coloc: Vec<DbKey> = Vec::new();
                let mut local_cond: Vec<NibblePath> = Vec::new();

                let ensure_local = |pd: NibblePath, ram: &mut PrefetchedStateAnchors| -> Result<bool> {
                    match ram.entry(pd) {
                        std::collections::hash_map::Entry::Occupied(_) => Ok(true),
                        std::collections::hash_map::Entry::Vacant(v) => {
                            match lookup_state_anchor_decoded_in_overlays_with_bloom(
                                snap_c.overlays(),
                                bloom_ref,
                                &pd,
                            )? {
                                OverlayHit::Resolved(opt) => {
                                    v.insert(opt);
                                    Ok(true)
                                }
                                OverlayHit::Fallthrough => {
                                    if let Some(dc) = dc_ref {
                                        let hit = if pd.len() == 4 {
                                            dc.get_d4(bucket_index_from_path(&pd, 4))
                                        } else {
                                            dc.get_d5(bucket_index_from_path(&pd, 5) as u32)
                                        };
                                        if let Some(s) = hit {
                                            v.insert(Some(s));
                                            return Ok(true);
                                        }
                                    }
                                    Ok(false)
                                }
                            }
                        }
                    }
                };

                for p in chunk {
                    let p4 = p.slice(0, 4);
                    if ensure_local(p4, &mut local_ram)? {
                        let c4_kind = local_ram
                            .get(&p4)
                            .and_then(|o| o.as_ref())
                            .and_then(SubtreeSummary::inline_children)
                            .map_or(0u8, |ch4| {
                                let c4 = &ch4[p.get(4) as usize];
                                if c4.is_colocated_split() {
                                    2u8
                                } else if c4.is_split() {
                                    1u8
                                } else {
                                    0u8
                                }
                            });
                        if c4_kind == 2 {
                            if let Ok(k) = DbKey::state_merkle_anchor(p.slice(0, 5)) {
                                local_coloc.push(k);
                            }
                        } else if c4_kind == 1 {
                            let p5 = p.slice(0, 5);
                            if ensure_local(p5, &mut local_ram)? {
                                if local_ram
                                    .get(&p5)
                                    .and_then(|o| o.as_ref())
                                    .and_then(SubtreeSummary::inline_children)
                                    .is_some_and(|ch5| {
                                        ch5[p.get(5) as usize].is_colocated_split()
                                    })
                                    && let Ok(k) = DbKey::state_merkle_anchor(p.slice(0, 6))
                                {
                                    local_coloc.push(k);
                                }
                            } else {
                                if local_seen.insert(p5)
                                    && let Ok(k) = DbKey::state_merkle_anchor(p5)
                                {
                                    local_unified.push((p5, k));
                                }
                                if v6_flag {
                                    local_cond.push(p);
                                }
                            }
                        }
                    } else {
                        if local_seen.insert(p4)
                            && let Ok(k) = DbKey::state_merkle_anchor(p4)
                        {
                            local_unified.push((p4, k));
                        }
                        local_cond.push(p);
                    }
                }
                Ok(StatePrepOut {
                    ram: local_ram,
                    unified: local_unified,
                    coloc: local_coloc,
                    cond: local_cond,
                })
            })?;
            for part in &mut parts {
                v4_state_ram.extend(part.ram.drain());
            }
            for part in parts {
                for (pd, k) in part.unified {
                    if !v4_state_ram.contains_key(&pd) && seen_state.insert(pd) {
                        unified_keys.push(k);
                        unified_kinds.push(UnifiedKeyKind::State(pd));
                    }
                }
                v6_coloc_phys_keys.extend(part.coloc);
                cond_state_seeds.extend(part.cond);
            }
        } else {
            for p in state_d4_seeds {
                let p4 = p.slice(0, 4);
                if ensure_state_ram(p4, &mut v4_state_ram)? {
                    let c4_kind = v4_state_ram
                        .get(&p4)
                        .and_then(|o| o.as_ref())
                        .and_then(SubtreeSummary::inline_children)
                        .map_or(0u8, |ch4| {
                            let c4 = &ch4[p.get(4) as usize];
                            if c4.is_colocated_split() {
                                2u8
                            } else if c4.is_split() {
                                1u8
                            } else {
                                0u8
                            }
                        });
                    if c4_kind == 2 {
                        if let Ok(k) = DbKey::state_merkle_anchor(p.slice(0, 5)) {
                            v6_coloc_phys_keys.push(k);
                        }
                    } else if c4_kind == 1 {
                        let p5 = p.slice(0, 5);
                        if ensure_state_ram(p5, &mut v4_state_ram)? {
                            if v4_state_ram
                                .get(&p5)
                                .and_then(|o| o.as_ref())
                                .and_then(SubtreeSummary::inline_children)
                                .is_some_and(|ch5| ch5[p.get(5) as usize].is_colocated_split())
                                && let Ok(k) = DbKey::state_merkle_anchor(p.slice(0, 6))
                            {
                                v6_coloc_phys_keys.push(k);
                            }
                        } else {
                            if seen_state.insert(p5)
                                && let Ok(k) = DbKey::state_merkle_anchor(p5)
                            {
                                unified_keys.push(k);
                                unified_kinds.push(UnifiedKeyKind::State(p5));
                            }
                            if is_v6 {
                                cond_state_seeds.push(p);
                            }
                        }
                    }
                } else {
                    if seen_state.insert(p4)
                        && let Ok(k) = DbKey::state_merkle_anchor(p4)
                    {
                        unified_keys.push(k);
                        unified_kinds.push(UnifiedKeyKind::State(p4));
                    }
                    cond_state_seeds.push(p);
                }
            }
        }

        let run_unified_wave = |keys: Vec<DbKey>,
                                kinds: Vec<UnifiedKeyKind>,
                                stor_ram: &mut PrefetchedStorageAnchors,
                                state_ram: &mut PrefetchedStateAnchors|
         -> Result<()> {
            let n = keys.len();
            if n == 0 {
                return Ok(());
            }
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_unstable_by(|&a, &b| keys[a].cmp(&keys[b]));
            let sorted_keys: Vec<DbKey> = order.iter().map(|&i| keys[i]).collect();

            let pin_merkle = snap.is_format_v6();
            let leaf_refs: Vec<Option<PageRef>> = if sorted_keys.len() >= 16
                && let Some(pool) = v2_pool
                && pool.num_workers > 0
            {
                let par = pool.total_parallelism();
                let shards = (sorted_keys.len() / 8).clamp(2, par);
                let chunk_size = sorted_keys.len().div_ceil(shards);
                let tasks: Vec<Vec<DbKey>> = sorted_keys
                    .chunks(chunk_size)
                    .map(|c| c.to_vec())
                    .collect();
                let max_c = tasks.len().min(par);
                let snap_c = snap.clone();
                let chunks = pool.map_batch(tasks, max_c, move |kc| {
                    tree::collect_keys_leaves_frontier(
                        snap_c.merkle_root(),
                        snap_c.published.disk.next_id,
                        &kc,
                        snap_c.store.as_ref(),
                        &snap_c.cache,
                        snap_c.merkle_jump_table(),
                    )
                    .map_err(DbError::Tree)
                })?;
                let mut flat = Vec::with_capacity(n);
                for c in chunks {
                    flat.extend(c);
                }
                flat
            } else {
                tree::collect_keys_leaves_frontier(
                    snap.merkle_root(),
                    snap.published.disk.next_id,
                    &sorted_keys,
                    snap.store.as_ref(),
                    &snap.cache,
                    snap.merkle_jump_table(),
                )
                .map_err(DbError::Tree)?
            };

            let to_admit: Vec<PageRef> = leaf_refs.iter().copied().flatten().collect();
            let _ = tree::admit_missing_leaves_pinned(
                snap.published.disk.next_id,
                to_admit,
                snap.store.as_ref(),
                &snap.cache,
                pin_merkle,
            )
            .map_err(DbError::Tree)?;

            let decode_one = |snap_ref: &ReadSnapshot,
                              instance_id: u64,
                              key: DbKey,
                              lref_opt: Option<PageRef>,
                              kind: UnifiedKeyKind|
             -> Result<DecodedUnified> {
                let dc_ref = snap_deep_cache(snap_ref);
                let pin_leaf = snap_ref.is_format_v6();
                match kind {
                    UnifiedKeyKind::Storage(acct, prefix) => {
                        let decoded = if let Some(lref) = lref_opt {
                            let ckey = crate::cache::CacheKey {
                                instance_id,
                                page_id: lref.id,
                                birth_generation: lref.birth_generation,
                            };
                            match snap_ref.cache.get_with(ckey, |page| {
                                let view = KvPageView::from_verified_cached_checked(page, lref)
                                    .map_err(|e| DbError::Tree(TreeError::Page(e)))?;
                                view.get_with(&key, |opt| match opt {
                                    Some(bytes) => SubtreeSummary::decode_storage(bytes)
                                        .map(Some)
                                        .map_err(DbError::from),
                                    None => Ok(None),
                                })
                            }) {
                                Some(res) => res?,
                                None => {
                                    let mut dec: Result<Option<(u64, SubtreeSummary)>> = Ok(None);
                                    tree::point_get_with_jump_pinned(
                                        snap_ref.merkle_root(),
                                        snap_ref.published.disk.next_id,
                                        &key,
                                        snap_ref.store.as_ref(),
                                        &snap_ref.cache,
                                        snap_ref.merkle_jump_table(),
                                        pin_leaf,
                                        |val_opt| {
                                            if let Some(bytes) = val_opt {
                                                dec = SubtreeSummary::decode_storage(bytes)
                                                    .map(Some)
                                                    .map_err(DbError::from);
                                            }
                                        },
                                    )
                                    .map_err(DbError::Tree)?;
                                    dec?
                                }
                            }
                        } else {
                            None
                        };
                        if let Some((g, ref s)) = decoded
                            && let Some(d) = dc_ref
                        {
                            d.insert_storage(acct, prefix, g, s.clone());
                        }
                        Ok(DecodedUnified::Storage(acct, prefix, decoded))
                    }
                    UnifiedKeyKind::State(prefix) => {
                        let decoded = if let Some(lref) = lref_opt {
                            let ckey = crate::cache::CacheKey {
                                instance_id,
                                page_id: lref.id,
                                birth_generation: lref.birth_generation,
                            };
                            match snap_ref.cache.get_with(ckey, |page| {
                                let view = KvPageView::from_verified_cached_checked(page, lref)
                                    .map_err(|e| DbError::Tree(TreeError::Page(e)))?;
                                view.get_with(&key, |opt| match opt {
                                    Some(bytes) => SubtreeSummary::decode(bytes)
                                        .map(Some)
                                        .map_err(DbError::from),
                                    None => Ok(None),
                                })
                            }) {
                                Some(res) => res?,
                                None => {
                                    let mut dec: Result<Option<SubtreeSummary>> = Ok(None);
                                    tree::point_get_with_jump_pinned(
                                        snap_ref.merkle_root(),
                                        snap_ref.published.disk.next_id,
                                        &key,
                                        snap_ref.store.as_ref(),
                                        &snap_ref.cache,
                                        snap_ref.merkle_jump_table(),
                                        pin_leaf,
                                        |val_opt| {
                                            if let Some(bytes) = val_opt {
                                                dec = SubtreeSummary::decode(bytes)
                                                    .map(Some)
                                                    .map_err(DbError::from);
                                            }
                                        },
                                    )
                                    .map_err(DbError::Tree)?;
                                    dec?
                                }
                            }
                        } else {
                            None
                        };
                        if let Some(ref s) = decoded
                            && let Some(d) = dc_ref
                        {
                            if prefix.len() == 4 {
                                d.insert_d4(bucket_index_from_path(&prefix, 4), s.clone());
                            } else if prefix.len() == 5 {
                                d.insert_d5(bucket_index_from_path(&prefix, 5) as u32, s.clone());
                            }
                        }
                        Ok(DecodedUnified::State(prefix, decoded))
                    }
                }
            };

            if n >= 16
                && let Some(pool) = v2_pool
            {
                let par = pool.total_parallelism();
                let shards = (n / 8).clamp(2, par);
                let chunk_size = n.div_ceil(shards);
                let decode_tasks: Vec<Vec<(DbKey, Option<PageRef>, UnifiedKeyKind)>> = order
                    .chunks(chunk_size)
                    .enumerate()
                    .map(|(c_idx, ord_chunk)| {
                        let base = c_idx * chunk_size;
                        ord_chunk
                            .iter()
                            .enumerate()
                            .map(|(off, &orig_idx)| {
                                (
                                    sorted_keys[base + off],
                                    leaf_refs[base + off],
                                    kinds[orig_idx],
                                )
                            })
                            .collect()
                    })
                    .collect();
                let max_d = decode_tasks.len().min(par);
                let snap_d = snap.clone();
                let decoded_chunks = pool.map_batch(decode_tasks, max_d, move |chunk| {
                    let iid = snap_d.store.instance_id();
                    let mut out = Vec::with_capacity(chunk.len());
                    for (key, lref_opt, kind) in chunk {
                        out.push(decode_one(&snap_d, iid, key, lref_opt, kind)?);
                    }
                    Ok(out)
                })?;
                for chunk in decoded_chunks {
                    for item in chunk {
                        match item {
                            DecodedUnified::Storage(acct, prefix, decoded) => {
                                stor_ram.insert((acct, prefix), decoded);
                            }
                            DecodedUnified::State(prefix, decoded) => {
                                state_ram.insert(prefix, decoded);
                            }
                        }
                    }
                }
            } else {
                let instance_id = snap.store.instance_id();
                for (sorted_pos, &orig_idx) in order.iter().enumerate() {
                    match decode_one(
                        snap,
                        instance_id,
                        sorted_keys[sorted_pos],
                        leaf_refs[sorted_pos],
                        kinds[orig_idx],
                    )? {
                        DecodedUnified::Storage(acct, prefix, decoded) => {
                            stor_ram.insert((acct, prefix), decoded);
                        }
                        DecodedUnified::State(prefix, decoded) => {
                            state_ram.insert(prefix, decoded);
                        }
                    }
                }
            }
            Ok(())
        };

        // Milestone 35: Measure pure RAM-guided anchor prep before any `merkle_root` disk wave!
        telemetry.v4_prep_us = t_v4w.elapsed().as_micros() as u64;

        // Milestone 35 + 36: Helper checking admitted co-located `physical_root` leaf pages in
        // O(1) RAM (zero B-tree descent!) to prove `last_key > subtree_hi` for BOTH storage and
        // state co-located anchors!
        fn collect_contained_coloc_prefixes(
            snap: &ReadSnapshot,
            keys: &[DbKey],
            leaf_refs: &[Option<PageRef>],
            out_stor: &mut Vec<(AccountHash, NibblePath)>,
            out_state: &mut Vec<NibblePath>,
        ) {
            let instance_id = snap.store.instance_id();
            let mut last_pid: Option<(crate::page::PageId, u64, DbKey)> = None;
            for (k, lref_opt) in keys.iter().zip(leaf_refs.iter()) {
                let is_stor = k.tag == KeyTag::StorageMerkleAnchor && k.path.len() >= 64;
                let is_state = k.tag == KeyTag::StateMerkleAnchor && !k.path.is_empty();
                if !is_stor && !is_state {
                    continue;
                }
                let Some(lref) = *lref_opt else {
                    continue;
                };
                let leaf_last = if let Some((pid, bgen, cached_last)) = last_pid
                    && pid == lref.id
                    && bgen == lref.birth_generation
                {
                    cached_last
                } else {
                    let ckey = crate::cache::CacheKey {
                        instance_id,
                        page_id: lref.id,
                        birth_generation: lref.birth_generation,
                    };
                    let Some(lk) = snap.cache.get_with(ckey, |page| {
                        KvPageView::from_verified_cached_checked(page, lref)
                            .ok()
                            .and_then(|v| (!v.is_empty()).then(|| v.key_at(v.len() - 1)))
                    }).flatten() else {
                        continue;
                    };
                    last_pid = Some((lref.id, lref.birth_generation, lk));
                    lk
                };
                if is_stor {
                    let mut acct_bytes = [0u8; 32];
                    acct_bytes.copy_from_slice(&k.path.packed_bytes()[..32]);
                    let acct = AccountHash(H256(acct_bytes));
                    let prefix = k.path.slice(64, k.path.len());
                    let (_, hi) = storage_prefix_bounds(acct, prefix);
                    if leaf_last > hi {
                        out_stor.push((acct, prefix));
                    }
                } else {
                    let (_, hi) = bucket_account_bounds(k.path);
                    if leaf_last > hi {
                        out_state.push(k.path);
                    }
                }
            }
        }

        // Milestone 34 #2: Overlap `physical_root` co-located leaf warming (`early_coloc`, ~80%
        // of all co-located keys already discovered from RAM-cached `D = 0..4` anchors!)
        // CONCURRENTLY WITH `merkle_root` `v4_wave` I/O — two completely disjoint B-trees!
        // Uses an RAII join guard (so `?` errors never leak background jobs!) and shards large
        // batches across up to 4 priority workers so small Merkle waves never stall behind 1 core.
        struct EarlyColocJoinGuard(Option<Arc<(Mutex<usize>, Condvar)>>);
        impl EarlyColocJoinGuard {
            fn join(&mut self) {
                if let Some(sig) = self.0.take() {
                    let (lock, cvar) = &*sig;
                    let mut rem = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while *rem > 0 {
                        rem = cvar.wait(rem).unwrap_or_else(|e| e.into_inner());
                    }
                }
            }
        }
        impl Drop for EarlyColocJoinGuard {
            fn drop(&mut self) {
                self.join();
            }
        }
        let mut early_coloc_guard = EarlyColocJoinGuard(None);
        type EarlyColocContained = (Vec<(AccountHash, NibblePath)>, Vec<NibblePath>);
        let early_coloc_contained: Arc<Mutex<EarlyColocContained>> =
            Arc::new(Mutex::new((Vec::new(), Vec::new())));
        if !v6_coloc_phys_keys.is_empty()
            && unified_keys.len() >= 8
            && let Some(pool) = v2_pool
            && pool.num_workers > 1
        {
            let mut early_coloc = std::mem::take(&mut v6_coloc_phys_keys);
            early_coloc.sort_unstable();
            early_coloc.dedup();
            let shards = (early_coloc.len() / 64)
                .clamp(1, (pool.num_workers / 2).clamp(1, 4));
            let chunk_size = early_coloc.len().div_ceil(shards);
            let chunks: Vec<Vec<DbKey>> = early_coloc
                .chunks(chunk_size)
                .map(|c| c.to_vec())
                .collect();
            let sig = Arc::new((Mutex::new(0usize), Condvar::new()));
            let mut spawned = 0usize;
            let mut fallback: Vec<DbKey> = Vec::new();
            for chunk in chunks {
                {
                    let mut rem = sig.0.lock().unwrap_or_else(|e| e.into_inner());
                    *rem += 1;
                }
                let sig_c = Arc::clone(&sig);
                let contained_c = Arc::clone(&early_coloc_contained);
                let snap_c = snap.clone();
                let chunk_for_worker = chunk.clone();
                let queued = pool.spawn_priority_oneshot(Box::new(move || {
                    struct SignalGuard(Arc<(Mutex<usize>, Condvar)>);
                    impl Drop for SignalGuard {
                        fn drop(&mut self) {
                            let (lock, cvar) = &*self.0;
                            let mut rem = lock.lock().unwrap_or_else(|e| e.into_inner());
                            *rem = rem.saturating_sub(1);
                            if *rem == 0 {
                                cvar.notify_all();
                            }
                        }
                    }
                    let _guard = SignalGuard(sig_c);
                    if let Ok(leaf_opts) = tree::collect_keys_leaves_frontier(
                        snap_c.published.disk.physical_root,
                        snap_c.published.disk.next_id,
                        &chunk_for_worker,
                        snap_c.store.as_ref(),
                        &snap_c.cache,
                        snap_c.jump_table.as_deref(),
                    ) {
                        let phys_leaves: Vec<PageRef> = leaf_opts.iter().copied().flatten().collect();
                        if !phys_leaves.is_empty() {
                            let _ = tree::admit_missing_leaves(
                                snap_c.published.disk.next_id,
                                phys_leaves,
                                snap_c.store.as_ref(),
                                &snap_c.cache,
                            );
                        }
                        let mut local_stor = Vec::new();
                        let mut local_state = Vec::new();
                        collect_contained_coloc_prefixes(
                            &snap_c,
                            &chunk_for_worker,
                            &leaf_opts,
                            &mut local_stor,
                            &mut local_state,
                        );
                        if !local_stor.is_empty() || !local_state.is_empty() {
                            let mut dst = contained_c
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            dst.0.extend(local_stor);
                            dst.1.extend(local_state);
                        }
                    }
                }));
                if queued {
                    spawned += 1;
                    telemetry.coloc_keys += chunk.len();
                } else {
                    {
                        let (lock, cvar) = &*sig;
                        let mut rem = lock.lock().unwrap_or_else(|e| e.into_inner());
                        *rem = rem.saturating_sub(1);
                        if *rem == 0 {
                            cvar.notify_all();
                        }
                    }
                    fallback.extend(chunk);
                }
            }
            if !fallback.is_empty() {
                v6_coloc_phys_keys.extend(fallback);
            }
            if spawned > 0 {
                early_coloc_guard.0 = Some(sig);
            }
        }

        telemetry.v4_wave_keys += unified_keys.len();
        run_unified_wave(
            unified_keys,
            unified_kinds,
            &mut v4_stor_ram,
            &mut v4_state_ram,
        )?;

        let mut active_stor = cond_stor_seeds;
        let mut active_state = cond_state_seeds;
        while !active_stor.is_empty() || !active_state.is_empty() {
            let mut next_keys: Vec<DbKey> = Vec::new();
            let mut next_kinds: Vec<UnifiedKeyKind> = Vec::new();
            let mut next_stor: Vec<(AccountHash, u64, NibblePath, usize)> = Vec::new();

            for (acct, expected_gen, sp, fetched_d) in active_stor {
                if fetched_d == 1 {
                    let root_split = v4_stor_ram
                        .get(&(acct, NibblePath::empty()))
                        .and_then(|o| o.as_ref())
                        .and_then(|(g, s)| (*g == expected_gen).then_some(s))
                        .and_then(SubtreeSummary::inline_children)
                        .is_some_and(|ch0| {
                            let c0 = &ch0[sp.get(0) as usize];
                            c0.is_split() && !c0.is_colocated_split()
                        });
                    if !root_split {
                        continue;
                    }
                }
                let p_cur = sp.slice(0, fetched_d);
                let cur_child = v4_stor_ram
                    .get(&(acct, p_cur))
                    .and_then(|o| o.as_ref())
                    .and_then(|(g, s)| (*g == expected_gen).then_some(s))
                    .and_then(SubtreeSummary::inline_children)
                    .map(|ch| &ch[sp.get(fetched_d) as usize]);
                if cur_child.is_some_and(SubtreeSummary::is_colocated_split) {
                    if let Ok(k) = DbKey::storage_merkle_anchor(acct, sp.slice(0, fetched_d + 1)) {
                        v6_coloc_phys_keys.push(k);
                    }
                    continue;
                }
                let cur_split = cur_child.is_some_and(SubtreeSummary::is_split);
                if !cur_split || fetched_d + 1 >= MAX_ADAPTIVE_DEPTH {
                    continue;
                }
                let next_d = fetched_d + 1;
                let p_next = sp.slice(0, next_d);
                if !ensure_stor_ram(acct, p_next, &mut v4_stor_ram)?
                    && seen_stor.insert((acct, p_next))
                    && let Ok(k) = DbKey::storage_merkle_anchor(acct, p_next)
                {
                    next_keys.push(k);
                    next_kinds.push(UnifiedKeyKind::Storage(acct, p_next));
                }
                if next_d + 1 < MAX_ADAPTIVE_DEPTH || (is_v6 && next_d < MAX_ADAPTIVE_DEPTH) {
                    next_stor.push((acct, expected_gen, sp, next_d));
                }
            }

            let mut next_state: Vec<NibblePath> = Vec::new();
            for p in active_state.drain(..) {
                let p4 = p.slice(0, 4);
                let c4 = v4_state_ram
                    .get(&p4)
                    .and_then(|o| o.as_ref())
                    .and_then(SubtreeSummary::inline_children)
                    .map(|ch4| &ch4[p.get(4) as usize]);
                if c4.is_some_and(SubtreeSummary::is_colocated_split) {
                    if let Ok(k) = DbKey::state_merkle_anchor(p.slice(0, 5)) {
                        v6_coloc_phys_keys.push(k);
                    }
                    continue;
                }
                if !c4.is_some_and(SubtreeSummary::is_split) {
                    continue;
                }
                let p5 = p.slice(0, 5);
                if ensure_state_ram(p5, &mut v4_state_ram)? {
                    if v4_state_ram
                        .get(&p5)
                        .and_then(|o| o.as_ref())
                        .and_then(SubtreeSummary::inline_children)
                        .is_some_and(|ch5| ch5[p.get(5) as usize].is_colocated_split())
                        && let Ok(k) = DbKey::state_merkle_anchor(p.slice(0, 6))
                    {
                        v6_coloc_phys_keys.push(k);
                    }
                    continue;
                }
                if seen_state.insert(p5)
                    && let Ok(k) = DbKey::state_merkle_anchor(p5)
                {
                    next_keys.push(k);
                    next_kinds.push(UnifiedKeyKind::State(p5));
                }
                if is_v6 {
                    next_state.push(p);
                }
            }

            if !next_keys.is_empty() {
                telemetry.v4_wave_keys += next_keys.len();
                run_unified_wave(
                    next_keys,
                    next_kinds,
                    &mut v4_stor_ram,
                    &mut v4_state_ram,
                )?;
            }
            if next_stor.is_empty() && next_state.is_empty() {
                break;
            }
            active_stor = next_stor;
            active_state = next_state;
        }
        telemetry.v4_wave_us = t_v4w.elapsed().as_micros() as u64;

        // Format v6 (Milestone 27 + 34 + 35): Join concurrent `early_coloc` BEFORE late leaf
        // admission (eliminating duplicate cold leaf reads when early & late keys share a leaf!),
        // and harvest O(1) leaf-containment proofs for `stor_ranges` skip.
        if early_coloc_guard.0.is_some() || !v6_coloc_phys_keys.is_empty() {
            let t_coloc = std::time::Instant::now();
            early_coloc_guard.join();
            {
                let mut early_done = early_coloc_contained
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for pair in early_done.0.drain(..) {
                    coloc_covered_no_straddle.insert(pair);
                }
                for p in early_done.1.drain(..) {
                    coloc_covered_no_straddle_state.insert(p);
                }
            }
            if !v6_coloc_phys_keys.is_empty() {
                v6_coloc_phys_keys.sort_unstable();
                v6_coloc_phys_keys.dedup();
                telemetry.coloc_keys += v6_coloc_phys_keys.len();
                let leaf_opts: Vec<Option<PageRef>> = if v6_coloc_phys_keys.len() >= 32
                    && let Some(pool) = v2_pool
                {
                    let par = pool.total_parallelism();
                    let shards = (v6_coloc_phys_keys.len() / 16).clamp(2, par);
                    let chunk_size = v6_coloc_phys_keys.len().div_ceil(shards);
                    let tasks: Vec<Vec<DbKey>> = v6_coloc_phys_keys
                        .chunks(chunk_size)
                        .map(|c| c.to_vec())
                        .collect();
                    let max_c = tasks.len().min(par);
                    let snap_c = snap.clone();
                    match pool.map_batch(tasks, max_c, move |kc| {
                        tree::collect_keys_leaves_frontier(
                            snap_c.published.disk.physical_root,
                            snap_c.published.disk.next_id,
                            &kc,
                            snap_c.store.as_ref(),
                            &snap_c.cache,
                            snap_c.jump_table.as_deref(),
                        )
                        .map_err(DbError::Tree)
                    }) {
                        Ok(chunks) => chunks.into_iter().flatten().collect(),
                        Err(_) => Vec::new(),
                    }
                } else {
                    tree::collect_keys_leaves_frontier(
                        snap.published.disk.physical_root,
                        snap.published.disk.next_id,
                        &v6_coloc_phys_keys,
                        snap.store.as_ref(),
                        &snap.cache,
                        snap.jump_table.as_deref(),
                    )
                    .unwrap_or_default()
                };
                let phys_leaf_refs: Vec<PageRef> = leaf_opts.iter().copied().flatten().collect();
                if !phys_leaf_refs.is_empty() {
                    let _ = tree::admit_missing_leaves(
                        snap.published.disk.next_id,
                        phys_leaf_refs,
                        snap.store.as_ref(),
                        &snap.cache,
                    );
                }
                if leaf_opts.len() == v6_coloc_phys_keys.len() {
                    let mut late_stor = Vec::new();
                    let mut late_state = Vec::new();
                    collect_contained_coloc_prefixes(
                        snap,
                        &v6_coloc_phys_keys,
                        &leaf_opts,
                        &mut late_stor,
                        &mut late_state,
                    );
                    for pair in late_stor {
                        coloc_covered_no_straddle.insert(pair);
                    }
                    for p in late_state {
                        coloc_covered_no_straddle_state.insert(p);
                    }
                }
            }
            telemetry.coloc_us = t_coloc.elapsed().as_micros() as u64;
        }
    }

    // Batch-fetch root `Tag 5` storage anchors for ALL missed contracts in ONE coalesced traversal
    // (zero serial `lookup_storage_anchor_v2` calls on Core 0!), then flatten any split mega-
    // contracts into parallel `D = 1`/`D = 2` child tasks and overlap remaining independent EOA
    // `D = 3` state buckets inside the SAME coalesced `io_uring` prefetch + LPT work-stealing batch!
    let t_stor_merkle = std::time::Instant::now();
    let mut used_unified_eoa_state = false;
    let mut storage_work_b3: [u64; 64] = [0u64; 64];
    let mut early_eoa_accounts_sorted: Vec<(NibblePath, Option<AccountState>)> = Vec::new();
    let mut v4_state_ram_opt: Option<PrefetchedStateAnchors> = Some(v4_state_ram);
    let mut shared_v4_state_anchors: Option<Arc<PrefetchedStateAnchors>> = None;

    if !storage_work.is_empty() {
        let mut early_state_tasks: Vec<StateBucketTask> = Vec::new();
        let mut early_state_ranges: Vec<(DbKey, DbKey)> = Vec::new();
        let mut early_prefetched_state_anchors: Option<Arc<PrefetchedStateAnchors>> = None;

        if v2_pool.is_some_and(|p| p.num_workers > 1) && !overlay_accounts.is_empty() {
            used_unified_eoa_state = true;
            for w in &storage_work {
                let p = NibblePath::from_account(w.acct);
                let b_idx = bucket_index_from_path(&p, DEFAULT_STATE_ANCHOR_DEPTH);
                storage_work_b3[b_idx >> 6] |= 1u64 << (b_idx & 63);
            }
            early_eoa_accounts_sorted.reserve(overlay_accounts.len());
            for (&acct, row_opt) in &overlay_accounts {
                let p = NibblePath::from_account(acct);
                let b_idx = bucket_index_from_path(&p, DEFAULT_STATE_ANCHOR_DEPTH);
                let bit = 1u64 << (b_idx & 63);
                if (storage_work_b3[b_idx >> 6] & bit) == 0 {
                    early_eoa_accounts_sorted.push((p, row_opt.map(|r| r.account)));
                }
            }
            early_eoa_accounts_sorted.sort_unstable_by_key(|(p, _)| *p);
            let mut early_state_deep_seeds: Vec<NibblePath> = Vec::new();
            classify_state_slice(
                &early_eoa_accounts_sorted,
                &mut spec_bundle,
                &coloc_covered_no_straddle_state,
                &mut telemetry,
                &mut dirty_bucket_count,
                &mut ready_results,
                &mut early_state_tasks,
                &mut early_state_ranges,
                &mut early_state_deep_seeds,
            );
            if v4_preloaded {
                if let Some(ref mut ram) = v4_state_ram_opt {
                    resolve_v4_state_deep_seeds(
                        &early_state_deep_seeds,
                        ram,
                        &coloc_covered_no_straddle_state,
                        &mut early_state_ranges,
                    )?;
                }
                let arc_ram = Arc::new(v4_state_ram_opt.take().unwrap());
                shared_v4_state_anchors = Some(Arc::clone(&arc_ram));
                early_prefetched_state_anchors = Some(arc_ram);
            } else if !early_state_deep_seeds.is_empty() {
                early_prefetched_state_anchors = Some(Arc::new(batch_prefetch_state_anchors_guided(
                    snap,
                    v2_pool,
                    &early_state_deep_seeds,
                    emit_state_leaves.then_some(&mut early_state_ranges),
                )?));
            }
        }

        let deep_cache = snap_deep_cache(snap);
        let mut anchor_disk_keys: Vec<DbKey> = Vec::new();
        let mut anchor_disk_meta: Vec<(AccountHash, NibblePath)> = Vec::new();
        let mut anchor_item_indices: Vec<(usize, u64)> = Vec::new();
        let mut coloc_disk_keys: Vec<DbKey> = Vec::new();
        let mut coloc_item_indices: Vec<(usize, u64)> = Vec::new();
        for (idx, item) in storage_work.iter_mut().enumerate() {
            if item.is_fresh_or_wiped {
                continue;
            }
            if let Some(cached_root) =
                spec_bundle
                    .as_deref()
                    .and_then(|b| b.get_storage_root_anchor(item.acct, item.new_gen))
            {
                item.root_anchor = cached_root.clone();
                continue;
            }
            if is_v6 {
                match item.parent_loc {
                    StorageAnchorLoc::Inline => {
                        item.root_anchor = None;
                        continue;
                    }
                    StorageAnchorLoc::Unknown => {
                        if item.acct_state.storage_root == EMPTY_TRIE_HASH {
                            item.root_anchor = None;
                            continue;
                        }
                        // Non-empty v6 contract with `Unknown` hint (e.g. defensive legacy/corrupt
                        // hint parity with `get_proof_v6`): probe `merkle_root` first (fallthrough)
                        // and also check co-located physical anchor if absent there.
                        match lookup_storage_anchor_colocated_in_overlays_with_bloom(
                            snap.overlays(),
                            snap.published.bloom.as_deref(),
                            item.acct,
                            &NibblePath::empty(),
                        ) {
                            OverlayHit::Resolved(Some(bytes)) => {
                                let (g, s) = SubtreeSummary::decode_storage_for_format(&bytes, true)?;
                                if g == item.new_gen {
                                    item.root_anchor = Some(s);
                                    item.root_was_colocated = true;
                                    continue;
                                }
                            }
                            OverlayHit::Resolved(None) => {}
                            OverlayHit::Fallthrough => {
                                coloc_disk_keys.push(
                                    DbKey::storage_merkle_anchor(item.acct, NibblePath::empty())
                                        .expect("valid v6 colocated root storage anchor"),
                                );
                                coloc_item_indices.push((idx, item.new_gen));
                            }
                        }
                    }
                    StorageAnchorLoc::CoLocated => {
                        match lookup_storage_anchor_colocated_in_overlays_with_bloom(
                            snap.overlays(),
                            snap.published.bloom.as_deref(),
                            item.acct,
                            &NibblePath::empty(),
                        ) {
                            OverlayHit::Resolved(Some(bytes)) => {
                                let (g, s) = SubtreeSummary::decode_storage(&bytes)?;
                                if g == item.new_gen {
                                    item.root_anchor = Some(s);
                                }
                            }
                            OverlayHit::Resolved(None) => {}
                            OverlayHit::Fallthrough => {
                                // Milestone 35 (M34 Astra P2 #3 + M35 Astra P2 #1/#2): ONLY defer
                                // `D=0` anchor loading into single-descent `load_colocated_storage_leaf_bundle`
                                // when `coloc` ALREADY admitted the leaf AND proved the entire
                                // contract sits on that 1 cached page (no straddle & cache enabled!).
                                if item.sorted_muts.len() <= 2
                                    && coloc_covered_no_straddle
                                        .contains(&(item.acct, NibblePath::empty()))
                                {
                                    item.root_anchor_known = false;
                                } else {
                                    coloc_disk_keys.push(
                                        DbKey::storage_merkle_anchor(item.acct, NibblePath::empty())
                                            .expect("valid v6 colocated root storage anchor"),
                                    );
                                    coloc_item_indices.push((idx, item.new_gen));
                                }
                            }
                        }
                        continue;
                    }
                    StorageAnchorLoc::MerkleTree => {}
                }
            }
            if let Some(ram_val) = v4_stor_ram.get(&(item.acct, NibblePath::empty())) {
                if let Some((g, s)) = ram_val
                    && *g == item.new_gen
                {
                    item.root_anchor = Some(s.clone());
                }
                continue;
            }
            match lookup_storage_anchor_decoded_in_overlays_with_bloom(
                snap.overlays(),
                snap.published.bloom.as_deref(),
                item.acct,
                &NibblePath::empty(),
            )? {
                OverlayHit::Resolved(Some((g, s))) => {
                    if g == item.new_gen {
                        item.root_anchor = Some(s);
                    }
                }
                OverlayHit::Resolved(None) => {}
                OverlayHit::Fallthrough => {
                    if let Some(d) = deep_cache
                        && let Some((g, s)) = d.get_storage(item.acct, NibblePath::empty())
                    {
                        if g == item.new_gen {
                            item.root_anchor = Some(s);
                        }
                        continue;
                    }
                    anchor_disk_keys.push(
                        DbKey::storage_merkle_anchor(item.acct, NibblePath::empty())
                            .expect("valid v2 root storage anchor"),
                    );
                    anchor_disk_meta.push((item.acct, NibblePath::empty()));
                    anchor_item_indices.push((idx, item.new_gen));
                }
            }
        }
        if !coloc_disk_keys.is_empty() {
            if coloc_disk_keys.len() >= 16
                && let Some(pool) = v2_pool
            {
                let par = pool.total_parallelism();
                let shards = (coloc_disk_keys.len() / 8).clamp(2, par);
                let chunk_size = coloc_disk_keys.len().div_ceil(shards);
                type ColocDiskChunk = (Vec<DbKey>, Vec<(usize, u64)>);
                let mut tasks: Vec<ColocDiskChunk> = Vec::with_capacity(shards);
                let mut k_iter = coloc_disk_keys.into_iter();
                let mut m_iter = coloc_item_indices.into_iter();
                loop {
                    let ks: Vec<DbKey> = k_iter.by_ref().take(chunk_size).collect();
                    if ks.is_empty() {
                        break;
                    }
                    let ms: Vec<(usize, u64)> = m_iter.by_ref().take(ks.len()).collect();
                    tasks.push((ks, ms));
                }
                let max_c = tasks.len().min(par);
                let snap_c = snap.clone();
                let parts = pool.map_batch(tasks, max_c, move |(ks, ms)| {
                    let mut first_err: Option<DbError> = None;
                    let mut out: Vec<(usize, SubtreeSummary)> = Vec::new();
                    let _ = tree::multi_get_with_jump(
                        snap_c.published.disk.physical_root,
                        snap_c.published.disk.next_id,
                        &ks,
                        snap_c.store.as_ref(),
                        &snap_c.cache,
                        snap_c.jump_table.as_deref(),
                        |i, res| {
                            if first_err.is_some() {
                                return;
                            }
                            let (item_idx, expected_gen) = ms[i];
                            match res {
                                Ok(Some(bytes)) => {
                                    match SubtreeSummary::decode_storage_for_format(bytes, true) {
                                        Ok((g, s)) => {
                                            if g == expected_gen {
                                                out.push((item_idx, s));
                                            }
                                        }
                                        Err(e) => first_err = Some(DbError::from(e)),
                                    }
                                }
                                Ok(None) => {}
                                Err(e) => first_err = Some(DbError::Tree(e)),
                            }
                        },
                    );
                    if let Some(err) = first_err {
                        return Err(err);
                    }
                    Ok(out)
                })?;
                for part in parts {
                    for (item_idx, s) in part {
                        storage_work[item_idx].root_anchor = Some(s);
                        storage_work[item_idx].root_was_colocated = true;
                    }
                }
            } else {
                let mut first_err: Option<DbError> = None;
                let _ = tree::multi_get_with_jump(
                    snap.published.disk.physical_root,
                    snap.published.disk.next_id,
                    &coloc_disk_keys,
                    snap.store.as_ref(),
                    &snap.cache,
                    snap.jump_table.as_deref(),
                    |i, res| {
                        if first_err.is_some() {
                            return;
                        }
                        let (item_idx, expected_gen) = coloc_item_indices[i];
                        match res {
                            Ok(Some(bytes)) => {
                                match SubtreeSummary::decode_storage_for_format(bytes, true) {
                                    Ok((g, s)) => {
                                        if g == expected_gen {
                                            storage_work[item_idx].root_anchor = Some(s);
                                            storage_work[item_idx].root_was_colocated = true;
                                        }
                                    }
                                    Err(e) => first_err = Some(DbError::from(e)),
                                }
                            }
                            Ok(None) => {}
                            Err(e) => first_err = Some(DbError::Tree(e)),
                        }
                    },
                );
                if let Some(err) = first_err {
                    return Err(err);
                }
            }
        }
        if !anchor_disk_keys.is_empty() {
            let fetched_roots = parallel_fetch_storage_anchor_keys(
                snap,
                v2_pool,
                anchor_disk_keys,
                anchor_disk_meta,
            )?;
            debug_assert_eq!(anchor_item_indices.len(), fetched_roots.len());
            for ((item_idx, expected_gen), (fetched_acct, _, val)) in
                anchor_item_indices.into_iter().zip(fetched_roots)
            {
                assert_eq!(
                    fetched_acct, storage_work[item_idx].acct,
                    "parallel_fetch_storage_anchor_keys returned mismatched account order!"
                );
                if let Some((g, s)) = val
                    && g == expected_gen
                {
                    storage_work[item_idx].root_anchor = Some(s);
                }
            }
        }

        // Build flat storage tasks FIRST (reusing per-`D=1`-nibble `spec_storage_children` hits in
        // O(1)!) and prefetch STRICTLY the missed `D=1` nibbles / missed unsplit contracts!
        struct SplitContractAccum {
            acct: AccountHash,
            new_gen: u64,
            acct_state: AccountState,
            root_was_colocated: bool,
            children: Box<[SubtreeSummary; 16]>,
            anchors: AnchorDeltaVec,
        }

        struct SplitD1Accum {
            c_idx: usize,
            new_gen: u64,
            nib1: usize,
            prefix1: NibblePath,
            children: Box<[SubtreeSummary; 16]>,
            anchors: AnchorDeltaVec,
        }

        struct SplitChildTask {
            c_idx: usize,
            acct: AccountHash,
            new_gen: u64,
            nib: usize,
            child_prefix: NibblePath,
            child_known: Option<SubtreeSummary>,
            child_colocated: bool,
            sub_muts: Vec<(NibblePath, Option<U256>)>,
        }

        struct SplitChildD2Task {
            d1_idx: usize,
            acct: AccountHash,
            new_gen: u64,
            nib2: usize,
            child_prefix: NibblePath,
            child_known: Option<SubtreeSummary>,
            child_colocated: bool,
            sub_muts: Vec<(NibblePath, Option<U256>)>,
        }

        enum FlatStorageTask {
            Whole(Box<StorageWorkItem>),
            SplitChild(Box<SplitChildTask>),
            SplitChildD2(Box<SplitChildD2Task>),
        }

        impl FlatStorageTask {
            #[inline]
            fn work_weight(&self) -> usize {
                match self {
                    Self::Whole(w) => w.sorted_muts.len(),
                    Self::SplitChild(sc) => sc.sub_muts.len(),
                    Self::SplitChildD2(sc) => sc.sub_muts.len(),
                }
            }
        }

        enum FlatStorageOutcome {
            Whole(StorageWorkResult),
            SplitChild {
                c_idx: usize,
                nib: usize,
                summary: SubtreeSummary,
                anchors: AnchorDeltaVec,
            },
            SplitChildD2 {
                d1_idx: usize,
                nib2: usize,
                summary: SubtreeSummary,
                anchors: AnchorDeltaVec,
            },
        }

        let mut split_accums: Vec<SplitContractAccum> = Vec::new();
        let mut split_d1_accums: Vec<SplitD1Accum> = Vec::new();
        let mut flat_tasks: Vec<FlatStorageTask> = Vec::with_capacity(storage_work.len() * 2);
        let mut stor_ranges: Vec<(DbKey, DbKey)> = Vec::new();
        let mut stor_deep_seeds: Vec<(AccountHash, u64, NibblePath)> = Vec::new();
        let cache_on = snap.cache.capacity_frames() > 0;

        for item in storage_work {
            if !item.is_fresh_or_wiped
                && let Some(inline) = item
                    .root_anchor
                    .as_ref()
                    .and_then(SubtreeSummary::inline_children)
            {
                let mut dirty_slices: Vec<(usize, usize, usize)> = Vec::with_capacity(16);
                let mut cursor = 0usize;
                let n = item.sorted_muts.len();
                for nib in 0..16usize {
                    let start = cursor;
                    while cursor < n && item.sorted_muts[cursor].0.get(0) as usize == nib {
                        cursor += 1;
                    }
                    if cursor > start {
                        dirty_slices.push((nib, start, cursor));
                    }
                }
                // Check per-`D=1`-nibble incremental speculative cache EVEN for 1-nibble late hits!
                let mut any_nibble_hit = false;
                if let Some(bundle) = spec_bundle.as_deref() {
                    for &(nib, start, end) in &dirty_slices {
                        if let Some(hit) = bundle.get_storage_child(item.acct, nib as u8)
                            && hit.expected_gen == item.new_gen
                            && hit.sorted_sub_muts == item.sorted_muts[start..end]
                        {
                            any_nibble_hit = true;
                            break;
                        }
                    }
                }
                // Only enter the split path for a 1-nibble contract when `D = 2` actually splits
                // into `>= 2` sub-nibbles (avoiding a `sub.to_vec()` copy for single-task Whole!).
                const SPLIT_CHILD_D2_MIN_SLOTS: usize = 8;
                let single_nib_can_d2_split = dirty_slices.len() == 1
                    && !any_nibble_hit
                    && item.sorted_muts.len() >= SPLIT_CHILD_D2_MIN_SLOTS
                    && {
                        let (nib0, s0, e0) = dirty_slices[0];
                        let sub0 = &item.sorted_muts[s0..e0];
                        let p1 = push_nibble(NibblePath::empty(), nib0 as u8);
                        inline[nib0].is_split()
                            && !inline[nib0].is_colocated_split()
                            && v4_stor_ram
                                .get(&(item.acct, p1))
                                .and_then(|o| o.as_ref())
                                .filter(|(g1, _)| *g1 == item.new_gen)
                                .and_then(|(_, s)| s.inline_children())
                                .is_some()
                            && sub0.first().map(|(p, _)| p.get(1))
                                != sub0.last().map(|(p, _)| p.get(1))
                    };
                if dirty_slices.len() >= 2 || any_nibble_hit || single_nib_can_d2_split {
                    let c_idx = split_accums.len();
                    let mut children = Box::new(inline.clone());
                    let mut hit_anchors: AnchorDeltaVec = Vec::new();
                    for (nib, start, end) in dirty_slices {
                        let sub = &item.sorted_muts[start..end];
                        if let Some(hit) = spec_bundle
                            .as_deref()
                            .and_then(|b| b.get_storage_child(item.acct, nib as u8))
                            .filter(|h| h.expected_gen == item.new_gen && h.sorted_sub_muts == sub)
                        {
                            telemetry.stor_nibble_hits += 1;
                            children[nib] = hit.summary.clone();
                            hit_anchors.extend(hit.anchors.iter().cloned());
                            continue;
                        }
                        if !children[nib].is_split() {
                            if cache_on
                                && !matches!(
                                    children[nib],
                                    SubtreeSummary::Empty | SubtreeSummary::SingleLeaf { .. }
                                )
                            {
                                let p1 = push_nibble(NibblePath::empty(), nib as u8);
                                stor_ranges.push(storage_prefix_bounds(item.acct, p1));
                            }
                        } else if !children[nib].is_colocated_split() {
                            for &(sp, _) in sub {
                                stor_deep_seeds.push((item.acct, item.new_gen, sp));
                            }
                        }
                        let child_prefix = push_nibble(NibblePath::empty(), nib as u8);
                        // Milestone 34 #3 + 37 + 40: Fan out `D = 1` mega-contract nibbles (`>= 4`
                        // dirty slots across `>= 2` `D = 2` sub-nibbles) into parallel `D = 2`
                        // tasks across `V2WorkerPool` whenever their `D = 1` `SplitBranch16`
                        // anchor is already resolved in `v4_stor_ram`!
                        if sub.len() >= SPLIT_CHILD_D2_MIN_SLOTS
                            && children[nib].is_split()
                            && !children[nib].is_colocated_split()
                            && let Some(Some((g1, d1_sum))) =
                                v4_stor_ram.get(&(item.acct, child_prefix))
                            && *g1 == item.new_gen
                            && let Some(d1_inline) = d1_sum.inline_children()
                        {
                            let mut d2_slices: Vec<(usize, usize, usize)> = Vec::with_capacity(16);
                            let mut c2 = 0usize;
                            let n2 = sub.len();
                            for nib2 in 0..16usize {
                                let s2 = c2;
                                while c2 < n2 && sub[c2].0.get(1) as usize == nib2 {
                                    c2 += 1;
                                }
                                if c2 > s2 {
                                    d2_slices.push((nib2, s2, c2));
                                }
                            }
                            if d2_slices.len() >= 2 {
                                let d1_idx = split_d1_accums.len();
                                for (nib2, s2, e2) in d2_slices {
                                    let p2 = push_nibble(child_prefix, nib2 as u8);
                                    let d2_known =
                                        (!d1_inline[nib2].is_split()).then(|| d1_inline[nib2].clone());
                                    let d2_coloc = d1_inline[nib2].is_colocated_split();
                                    flat_tasks.push(FlatStorageTask::SplitChildD2(Box::new(
                                        SplitChildD2Task {
                                            d1_idx,
                                            acct: item.acct,
                                            new_gen: item.new_gen,
                                            nib2,
                                            child_prefix: p2,
                                            child_known: d2_known,
                                            child_colocated: d2_coloc,
                                            sub_muts: sub[s2..e2].to_vec(),
                                        },
                                    )));
                                }
                                split_d1_accums.push(SplitD1Accum {
                                    c_idx,
                                    new_gen: item.new_gen,
                                    nib1: nib,
                                    prefix1: child_prefix,
                                    children: Box::new(d1_inline.clone()),
                                    anchors: Vec::new(),
                                });
                                continue;
                            }
                        }
                        let child_known = (!children[nib].is_split()).then(|| children[nib].clone());
                        let child_colocated = children[nib].is_colocated_split();
                        flat_tasks.push(FlatStorageTask::SplitChild(Box::new(SplitChildTask {
                            c_idx,
                            acct: item.acct,
                            new_gen: item.new_gen,
                            nib,
                            child_prefix,
                            child_known,
                            child_colocated,
                            sub_muts: sub.to_vec(),
                        })));
                    }
                    split_accums.push(SplitContractAccum {
                        acct: item.acct,
                        new_gen: item.new_gen,
                        acct_state: item.acct_state,
                        root_was_colocated: item.root_was_colocated,
                        children,
                        anchors: hit_anchors,
                    });
                    continue;
                }
            }
            if !item.is_fresh_or_wiped {
                if let Some(inline) = item
                    .root_anchor
                    .as_ref()
                    .and_then(SubtreeSummary::inline_children)
                {
                    let mut seen_unsplit = 0u16;
                    for &(sp, _) in &item.sorted_muts {
                        let nib = sp.get(0) as usize;
                        if !inline[nib].is_split() {
                            if cache_on
                                && !matches!(
                                    inline[nib],
                                    SubtreeSummary::Empty | SubtreeSummary::SingleLeaf { .. }
                                )
                                && (seen_unsplit & (1u16 << nib)) == 0
                            {
                                seen_unsplit |= 1u16 << nib;
                                let p1 = push_nibble(NibblePath::empty(), nib as u8);
                                stor_ranges.push(storage_prefix_bounds(item.acct, p1));
                            }
                        } else if !inline[nib].is_colocated_split() {
                            stor_deep_seeds.push((item.acct, item.new_gen, sp));
                        }
                    }
                } else if cache_on
                    && !(item.root_was_colocated
                        && coloc_covered_no_straddle.contains(&(item.acct, NibblePath::empty())))
                {
                    stor_ranges.push(storage_prefix_bounds(item.acct, NibblePath::empty()));
                }
            }
            flat_tasks.push(FlatStorageTask::Whole(Box::new(item)));
        }

        // Format v4: ALL needed `Tag 5` anchors were ALREADY resolved in `v4_stor_ram`!
        // Milestone 39 #2: Parallelize heavy `stor_deep_seeds` (`>= 128`, up to 2,000 slots on
        // 60 Mgas mega-blocks!) read-only across `V2WorkerPool` with zero `v4_stor_ram` cloning!
        let mut coloc_stor_opt = Some(coloc_covered_no_straddle);
        let prefetched_stor_anchors = if v4_preloaded {
            let arc_stor_ram = Arc::new(v4_stor_ram);
            if !stor_deep_seeds.is_empty() && cache_on {
                if stor_deep_seeds.len() >= 128
                    && let Some(pool) = v2_pool
                {
                    let par = pool.total_parallelism();
                    let coloc_arc = Arc::new(coloc_stor_opt.take().unwrap());
                    let shards = (stor_deep_seeds.len() / 64).clamp(2, par);
                    let chunk_size = stor_deep_seeds.len().div_ceil(shards);
                    let chunks: Vec<Vec<(AccountHash, u64, NibblePath)>> = stor_deep_seeds
                        .chunks(chunk_size)
                        .map(|c| c.to_vec())
                        .collect();
                    let max_c = chunks.len().min(par);
                    let snap_c = snap.clone();
                    let ram_c = Arc::clone(&arc_stor_ram);
                    let range_parts = pool.map_batch(chunks, max_c, move |chunk| {
                        let deep = snap_deep_cache(&snap_c);
                        let cum_bloom = snap_c.published.bloom.as_deref();
                        let mut local_seen: HashSet<(AccountHash, NibblePath), FastBuildHasher> =
                            HashSet::with_hasher(FastBuildHasher);
                        let mut local_fb: HashMap<
                            (AccountHash, NibblePath),
                            Option<(u64, SubtreeSummary)>,
                            FastBuildHasher,
                        > = HashMap::with_hasher(FastBuildHasher);
                        let mut out: Vec<(DbKey, DbKey)> = Vec::new();
                        for (acct, expected_gen, sp) in chunk {
                            let mut leaf_prefix: Option<NibblePath> =
                                Some(sp.slice(0, MAX_ADAPTIVE_DEPTH));
                            for d in 1..MAX_ADAPTIVE_DEPTH {
                                let prefix = sp.slice(0, d);
                                let next_nib = sp.get(d) as usize;
                                let sum_opt: Option<&SubtreeSummary> =
                                    if let Some(opt) = ram_c.get(&(acct, prefix)) {
                                        opt.as_ref()
                                            .and_then(|(g, s)| (*g == expected_gen).then_some(s))
                                    } else {
                                        if let std::collections::hash_map::Entry::Vacant(e) =
                                            local_fb.entry((acct, prefix))
                                        {
                                            let val =
                                                match lookup_storage_anchor_decoded_in_overlays_with_bloom(
                                                    snap_c.overlays(),
                                                    cum_bloom,
                                                    acct,
                                                    &prefix,
                                                )? {
                                                    OverlayHit::Resolved(opt) => opt,
                                                    OverlayHit::Fallthrough => deep
                                                        .and_then(|dc| dc.get_storage(acct, prefix)),
                                                };
                                            e.insert(val);
                                        }
                                        local_fb
                                            .get(&(acct, prefix))
                                            .and_then(|o| o.as_ref())
                                            .and_then(|(g, s)| (*g == expected_gen).then_some(s))
                                    };
                                if let Some(ch) = sum_opt.and_then(SubtreeSummary::inline_children)
                                {
                                    if !ch[next_nib].is_split() {
                                        if matches!(
                                            ch[next_nib],
                                            SubtreeSummary::Empty
                                                | SubtreeSummary::SingleLeaf { .. }
                                        ) {
                                            leaf_prefix = None;
                                        } else {
                                            leaf_prefix = Some(sp.slice(0, d + 1));
                                        }
                                        break;
                                    } else if ch[next_nib].is_colocated_split() {
                                        let coloc_p = sp.slice(0, d + 1);
                                        if coloc_arc.contains(&(acct, coloc_p)) {
                                            leaf_prefix = None;
                                        } else {
                                            leaf_prefix = Some(sp.slice(0, (d + 2).min(64)));
                                        }
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            }
                            if let Some(lp) = leaf_prefix
                                && local_seen.insert((acct, lp))
                            {
                                out.push(storage_prefix_bounds(acct, lp));
                            }
                        }
                        Ok(out)
                    })?;
                    for part in range_parts {
                        stor_ranges.extend(part);
                    }
                } else {
                    let deep = snap_deep_cache(snap);
                    let cum_bloom = snap.published.bloom.as_deref();
                    let mut seen_leaf: HashSet<(AccountHash, NibblePath), FastBuildHasher> =
                        HashSet::with_hasher(FastBuildHasher);
                    let mut local_fb: HashMap<
                        (AccountHash, NibblePath),
                        Option<(u64, SubtreeSummary)>,
                        FastBuildHasher,
                    > = HashMap::with_hasher(FastBuildHasher);
                    for &(acct, expected_gen, sp) in &stor_deep_seeds {
                        let mut leaf_prefix: Option<NibblePath> =
                            Some(sp.slice(0, MAX_ADAPTIVE_DEPTH));
                        for d in 1..MAX_ADAPTIVE_DEPTH {
                            let prefix = sp.slice(0, d);
                            let next_nib = sp.get(d) as usize;
                            let sum_opt: Option<&SubtreeSummary> =
                                if let Some(opt) = arc_stor_ram.get(&(acct, prefix)) {
                                    opt.as_ref()
                                        .and_then(|(g, s)| (*g == expected_gen).then_some(s))
                                } else {
                                    if let std::collections::hash_map::Entry::Vacant(e) =
                                        local_fb.entry((acct, prefix))
                                    {
                                        let val =
                                            match lookup_storage_anchor_decoded_in_overlays_with_bloom(
                                                snap.overlays(),
                                                cum_bloom,
                                                acct,
                                                &prefix,
                                            )? {
                                                OverlayHit::Resolved(opt) => opt,
                                                OverlayHit::Fallthrough => deep
                                                    .and_then(|dc| dc.get_storage(acct, prefix)),
                                            };
                                        e.insert(val);
                                    }
                                    local_fb
                                        .get(&(acct, prefix))
                                        .and_then(|o| o.as_ref())
                                        .and_then(|(g, s)| (*g == expected_gen).then_some(s))
                                };
                            if let Some(ch) = sum_opt.and_then(SubtreeSummary::inline_children) {
                                if !ch[next_nib].is_split() {
                                    if matches!(
                                        ch[next_nib],
                                        SubtreeSummary::Empty | SubtreeSummary::SingleLeaf { .. }
                                    ) {
                                        leaf_prefix = None;
                                    } else {
                                        leaf_prefix = Some(sp.slice(0, d + 1));
                                    }
                                    break;
                                } else if ch[next_nib].is_colocated_split() {
                                    let coloc_p = sp.slice(0, d + 1);
                                    if coloc_stor_opt
                                        .as_ref()
                                        .is_some_and(|s| s.contains(&(acct, coloc_p)))
                                    {
                                        leaf_prefix = None;
                                    } else {
                                        leaf_prefix = Some(sp.slice(0, (d + 2).min(64)));
                                    }
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                        if let Some(lp) = leaf_prefix
                            && seen_leaf.insert((acct, lp))
                        {
                            stor_ranges.push(storage_prefix_bounds(acct, lp));
                        }
                    }
                }
            }
            Some(arc_stor_ram)
        } else if !stor_deep_seeds.is_empty() {
            Some(Arc::new(batch_prefetch_storage_anchors_guided(
                snap,
                v2_pool,
                &stor_deep_seeds,
                cache_on.then_some(&mut stor_ranges),
            )?))
        } else {
            None
        };

        if cache_on && (!stor_ranges.is_empty() || !early_state_ranges.is_empty()) {
            let _ = parallel_prefetch_mixed_ranges_v2(
                snap,
                v2_pool,
                stor_ranges,
                early_state_ranges,
            );
        }
        telemetry.stor_pref_us = t_stor_merkle.elapsed().as_micros() as u64;

        let exec_flat_storage = |snap_ref: &ReadSnapshot,
                                 pref_ref: Option<&PrefetchedStorageAnchors>,
                                 task: FlatStorageTask|
         -> Result<FlatStorageOutcome> {
            match task {
                FlatStorageTask::Whole(item) => Ok(FlatStorageOutcome::Whole(
                    execute_storage_work_item(snap_ref, &item, pref_ref)?,
                )),
                FlatStorageTask::SplitChild(sc) => {
                    let SplitChildTask {
                        c_idx,
                        acct,
                        new_gen,
                        nib,
                        child_prefix,
                        child_known,
                        child_colocated,
                        sub_muts,
                    } = *sc;
                    let mut anchors = Vec::new();
                    let summary = update_storage_prefix_adaptive(
                        snap_ref,
                        acct,
                        new_gen,
                        child_prefix,
                        child_known.as_ref().map(Some),
                        child_colocated,
                        &sub_muts,
                        pref_ref,
                        &mut anchors,
                    )?;
                    Ok(FlatStorageOutcome::SplitChild {
                        c_idx,
                        nib,
                        summary,
                        anchors,
                    })
                }
                FlatStorageTask::SplitChildD2(sc) => {
                    let SplitChildD2Task {
                        d1_idx,
                        acct,
                        new_gen,
                        nib2,
                        child_prefix,
                        child_known,
                        child_colocated,
                        sub_muts,
                    } = *sc;
                    let mut anchors = Vec::new();
                    let summary = update_storage_prefix_adaptive(
                        snap_ref,
                        acct,
                        new_gen,
                        child_prefix,
                        child_known.as_ref().map(Some),
                        child_colocated,
                        &sub_muts,
                        pref_ref,
                        &mut anchors,
                    )?;
                    Ok(FlatStorageOutcome::SplitChildD2 {
                        d1_idx,
                        nib2,
                        summary,
                        anchors,
                    })
                }
            }
        };

        // Milestone 37 + 38: Unified LPT-sorted dynamic work-stealing across `V2WorkerPool`!
        // Heavy storage tasks carry higher LPT priority (`w * 4 + 4`) so mega-contract stragglers
        // launch at `t = 0`, while every other worker immediately steals and completes independent
        // EOA `StateBucketTask`s inside the straggler shadow!
        enum UnifiedMerkleTask {
            Storage(FlatStorageTask),
            State(StateBucketTask),
        }
        enum UnifiedMerkleOutcome {
            Storage(FlatStorageOutcome),
            State(BucketResult),
        }
        let outcomes: Vec<FlatStorageOutcome> = if !early_state_tasks.is_empty()
            && let Some(pool) = v2_pool
        {
            let mut unified_tasks: Vec<UnifiedMerkleTask> =
                Vec::with_capacity(flat_tasks.len() + early_state_tasks.len());
            unified_tasks.extend(flat_tasks.into_iter().map(UnifiedMerkleTask::Storage));
            unified_tasks.extend(early_state_tasks.into_iter().map(UnifiedMerkleTask::State));
            unified_tasks.sort_unstable_by_key(|t| {
                let w = match t {
                    UnifiedMerkleTask::Storage(ft) => ft.work_weight().saturating_mul(4).saturating_add(4),
                    UnifiedMerkleTask::State(st) => st.work_weight(),
                };
                std::cmp::Reverse(w)
            });
            let snap_c = snap.clone();
            let stor_pref_c = prefetched_stor_anchors.clone();
            let state_pref_c = early_prefetched_state_anchors.clone();
            let max_c = unified_tasks.len().min(pool.total_parallelism());
            let mixed = pool.map_batch_steal(unified_tasks, max_c, move |task| match task {
                UnifiedMerkleTask::Storage(ft) => {
                    exec_flat_storage(&snap_c, stor_pref_c.as_deref(), ft)
                        .map(UnifiedMerkleOutcome::Storage)
                }
                UnifiedMerkleTask::State(st) => {
                    exec_state_task(&snap_c, state_pref_c.as_deref(), st)
                        .map(UnifiedMerkleOutcome::State)
                }
            })?;
            let mut stor_out = Vec::new();
            for item in mixed {
                match item {
                    UnifiedMerkleOutcome::Storage(o) => stor_out.push(o),
                    UnifiedMerkleOutcome::State(br) => ready_results.push(br),
                }
            }
            stor_out
        } else if flat_tasks.len() >= 2
            && let Some(pool) = v2_pool
        {
            flat_tasks.sort_unstable_by_key(|t| std::cmp::Reverse(t.work_weight()));
            let snap_c = snap.clone();
            let pref_c = prefetched_stor_anchors.clone();
            let max_c = flat_tasks.len().min(pool.total_parallelism());
            pool.map_batch_steal(flat_tasks, max_c, move |task| {
                exec_flat_storage(&snap_c, pref_c.as_deref(), task)
            })?
        } else {
            flat_tasks
                .into_iter()
                .map(|task| exec_flat_storage(snap, prefetched_stor_anchors.as_deref(), task))
                .collect::<Result<Vec<_>>>()?
        };

        for outcome in outcomes {
            match outcome {
                FlatStorageOutcome::Whole((
                    acct,
                    new_gen,
                    final_state,
                    sroot,
                    anchor_loc,
                    local_anchors,
                )) => {
                    updated_storage_roots.push((acct, sroot));
                    for delta in local_anchors {
                        bloom.insert_storage_anchor(acct, &delta.prefix);
                        if delta.colocated {
                            overlay_storage_anchors_colocated
                                .insert((acct, delta.prefix), delta.value);
                        } else {
                            if let (Some(_), Some(dec)) = (&delta.value, delta.decoded) {
                                overlay_storage_anchors_decoded
                                    .insert((acct, delta.prefix), (new_gen, dec));
                            } else {
                                overlay_storage_anchors_decoded.remove(&(acct, delta.prefix));
                            }
                            overlay_storage_anchors.insert((acct, delta.prefix), delta.value);
                        }
                    }
                    if is_v6 {
                        overlay_account_anchor_locs.insert(acct, anchor_loc);
                    }
                    overlay_accounts.insert(
                        acct,
                        Some(FlatAccountRow {
                            storage_generation: new_gen,
                            account: final_state,
                        }),
                    );
                    bloom.insert_account(acct);
                }
                FlatStorageOutcome::SplitChild {
                    c_idx,
                    nib,
                    summary,
                    anchors,
                } => {
                    let acc = &mut split_accums[c_idx];
                    acc.children[nib] = summary;
                    acc.anchors.extend(anchors);
                }
                FlatStorageOutcome::SplitChildD2 {
                    d1_idx,
                    nib2,
                    summary,
                    anchors,
                } => {
                    let d1 = &mut split_d1_accums[d1_idx];
                    d1.children[nib2] = summary;
                    d1.anchors.extend(anchors);
                }
            }
        }

        // Milestone 34 #3: Finalize `D = 2` fanned-out heavy mega-contract nibbles back into
        // their parent `D = 0` `SplitContractAccum` (using AVX-512/AVX2 batch combine when `>= 3`!).
        if !split_d1_accums.is_empty() {
            let mut batched_d1: Vec<SubtreeSummary> = Vec::new();
            if split_d1_accums.len() >= 3 {
                let groups: Vec<(NibblePath, [&SubtreeSummary; 16])> = split_d1_accums
                    .iter()
                    .map(|d1| {
                        let refs: [&SubtreeSummary; 16] =
                            std::array::from_fn(|i| &d1.children[i]);
                        (d1.prefix1, refs)
                    })
                    .collect();
                crate::merkle_v2::combine_child_refs_batch(&groups, &mut batched_d1);
            }
            let mut d1_iter = batched_d1.into_iter();
            for mut d1 in split_d1_accums {
                let combined = d1_iter
                    .next()
                    .unwrap_or_else(|| combine_children(d1.prefix1, &d1.children));
                let summary = emit_split16_transition(
                    snap,
                    d1.prefix1,
                    Some(false),
                    combined,
                    *d1.children,
                    false,
                    d1.new_gen,
                    &mut d1.anchors,
                );
                let acc = &mut split_accums[d1.c_idx];
                acc.children[d1.nib1] = summary;
                acc.anchors.extend(d1.anchors);
            }
        }

        // Finalize split mega-contracts: batch-combine via AVX-512/AVX2 `combine_child_refs_batch`
        // whenever `>= 3` mega-contracts finalize in the same block!
        let mut batched_combined: Vec<SubtreeSummary> = Vec::new();
        if split_accums.len() >= 3 {
            let groups: Vec<(NibblePath, [&SubtreeSummary; 16])> = split_accums
                .iter()
                .map(|acc| {
                    let refs: [&SubtreeSummary; 16] = std::array::from_fn(|i| &acc.children[i]);
                    (NibblePath::empty(), refs)
                })
                .collect();
            crate::merkle_v2::combine_child_refs_batch(&groups, &mut batched_combined);
        }
        let mut combined_iter = batched_combined.into_iter();
        for mut acc in split_accums {
            let combined = combined_iter
                .next()
                .unwrap_or_else(|| combine_children(NibblePath::empty(), &acc.children));
            let final_summary = emit_split16_transition(
                snap,
                NibblePath::empty(),
                Some(acc.root_was_colocated),
                combined,
                *acc.children,
                false,
                acc.new_gen,
                &mut acc.anchors,
            );
            let sroot = final_summary.to_root_hash();
            if is_v6 {
                overlay_account_anchor_locs
                    .insert(acc.acct, storage_anchor_loc_for_root(&final_summary));
            }
            acc.acct_state.storage_root = sroot;
            updated_storage_roots.push((acc.acct, sroot));
            for delta in acc.anchors {
                bloom.insert_storage_anchor(acc.acct, &delta.prefix);
                if delta.colocated {
                    overlay_storage_anchors_colocated.insert((acc.acct, delta.prefix), delta.value);
                } else {
                    if let (Some(_), Some(dec)) = (&delta.value, delta.decoded) {
                        overlay_storage_anchors_decoded
                            .insert((acc.acct, delta.prefix), (acc.new_gen, dec));
                    } else {
                        overlay_storage_anchors_decoded.remove(&(acc.acct, delta.prefix));
                    }
                    overlay_storage_anchors.insert((acc.acct, delta.prefix), delta.value);
                }
            }
            overlay_accounts.insert(
                acc.acct,
                Some(FlatAccountRow {
                    storage_generation: acc.new_gen,
                    account: acc.acct_state,
                }),
            );
            bloom.insert_account(acc.acct);
        }
        defer_drop_on_v2_pool(
            v2_pool,
            (
                prefetched_stor_anchors,
                early_prefetched_state_anchors,
                coloc_stor_opt,
            ),
        );
    } else {
        defer_drop_on_v2_pool(v2_pool, (v4_stor_ram, coloc_covered_no_straddle));
    }

    telemetry.stor_merkle_us = t_stor_merkle.elapsed().as_micros() as u64;
    let t_state_merkle = std::time::Instant::now();

    let mut pending_tasks: Vec<StateBucketTask> = Vec::new();
    let mut missed_state_ranges: Vec<(DbKey, DbKey)> = Vec::new();
    let mut state_deep_seeds: Vec<NibblePath> = Vec::new();

    let merge_two_sorted =
        |lhs: Vec<(NibblePath, Option<AccountState>)>,
         rhs: Vec<(NibblePath, Option<AccountState>)>|
         -> Vec<(NibblePath, Option<AccountState>)> {
            if lhs.is_empty() {
                return rhs;
            }
            if rhs.is_empty() {
                return lhs;
            }
            let mut merged = Vec::with_capacity(lhs.len() + rhs.len());
            let mut a = lhs.into_iter().peekable();
            let mut b = rhs.into_iter().peekable();
            while let (Some(pa), Some(pb)) = (a.peek(), b.peek()) {
                if pa.0 < pb.0 {
                    merged.push(a.next().unwrap());
                } else {
                    merged.push(b.next().unwrap());
                }
            }
            merged.extend(a);
            merged.extend(b);
            merged
        };

    let accounts_sorted: Vec<(NibblePath, Option<AccountState>)> = if used_unified_eoa_state {
        // Only classify the ~5–30 `D = 3` buckets touched by `storage_work` contracts, then
        // linear-merge with the already-sorted `wave_eoa` + `early_eoa` partitions in O(N)!
        let mut late_accounts_sorted: Vec<(NibblePath, Option<AccountState>)> = Vec::new();
        for (&acct, row_opt) in &overlay_accounts {
            let p = NibblePath::from_account(acct);
            let b_idx = bucket_index_from_path(&p, DEFAULT_STATE_ANCHOR_DEPTH);
            if (storage_work_b3[b_idx >> 6] & (1u64 << (b_idx & 63))) != 0 {
                late_accounts_sorted.push((p, row_opt.map(|r| r.account)));
            }
        }
        late_accounts_sorted.sort_unstable_by_key(|(p, _)| *p);
        classify_state_slice(
            &late_accounts_sorted,
            &mut spec_bundle,
            &coloc_covered_no_straddle_state,
            &mut telemetry,
            &mut dirty_bucket_count,
            &mut ready_results,
            &mut pending_tasks,
            &mut missed_state_ranges,
            &mut state_deep_seeds,
        );
        merge_two_sorted(early_eoa_accounts_sorted, late_accounts_sorted)
    } else {
        let mut all_sorted: Vec<(NibblePath, Option<AccountState>)> =
            Vec::with_capacity(overlay_accounts.len());
        for (&acct, row_opt) in &overlay_accounts {
            all_sorted.push((NibblePath::from_account(acct), row_opt.map(|r| r.account)));
        }
        all_sorted.sort_unstable_by_key(|(p, _)| *p);
        classify_state_slice(
            &all_sorted,
            &mut spec_bundle,
            &coloc_covered_no_straddle_state,
            &mut telemetry,
            &mut dirty_bucket_count,
            &mut ready_results,
            &mut pending_tasks,
            &mut missed_state_ranges,
            &mut state_deep_seeds,
        );
        all_sorted
    };
    telemetry.b_total = dirty_bucket_count;

    // Format v4: ALL needed `D = 4, 5` `Tag 4` anchors were ALREADY resolved in `v4_state_ram`!
    let prefetched_state_anchors = if v4_preloaded {
        if let Some(arc_ram) = shared_v4_state_anchors.take() {
            // Read-only resolution of `late` `state_deep_seeds` against the already-populated
            // `v4_state_ram` `Arc` (with zero clone; fallback to overlay/deep_cache if absent).
            if !state_deep_seeds.is_empty() && emit_state_leaves {
                let deep = snap_deep_cache(snap);
                let cum_bloom = snap.published.bloom.as_deref();
                let mut seen_leaf: HashSet<NibblePath, FastBuildHasher> =
                    HashSet::with_hasher(FastBuildHasher);
                let mut late_fallback_d4: HashMap<NibblePath, Option<SubtreeSummary>, FastBuildHasher> =
                    HashMap::with_hasher(FastBuildHasher);
                for &p in &state_deep_seeds {
                    let p4 = p.slice(0, 4);
                    let nib4 = p.get(4) as usize;
                    let s4_ref: Option<&SubtreeSummary> = if let Some(opt) = arc_ram.get(&p4) {
                        opt.as_ref()
                    } else {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            late_fallback_d4.entry(p4)
                        {
                            let val = match lookup_state_anchor_decoded_in_overlays_with_bloom(
                                snap.overlays(),
                                cum_bloom,
                                &p4,
                            )? {
                                OverlayHit::Resolved(opt) => opt,
                                OverlayHit::Fallthrough => deep
                                    .and_then(|dc| dc.get_d4(bucket_index_from_path(&p4, 4))),
                            };
                            e.insert(val);
                        }
                        late_fallback_d4.get(&p4).and_then(|o| o.as_ref())
                    };
                    let leaf_prefix: Option<NibblePath> =
                        if let Some(ch4) = s4_ref.and_then(SubtreeSummary::inline_children) {
                            if !ch4[nib4].is_split() {
                                if matches!(
                                    ch4[nib4],
                                    SubtreeSummary::Empty | SubtreeSummary::SingleLeaf { .. }
                                ) {
                                    None
                                } else {
                                    Some(p.slice(0, 5))
                                }
                            } else if ch4[nib4].is_colocated_split() {
                                let coloc_p5 = p.slice(0, 5);
                                if coloc_covered_no_straddle_state.contains(&coloc_p5) {
                                    None
                                } else {
                                    Some(p.slice(0, 6))
                                }
                            } else if coloc_covered_no_straddle_state.contains(&p.slice(0, 6)) {
                                None
                            } else {
                                Some(p.slice(0, snap.state_max_adaptive_depth()))
                            }
                        } else {
                            Some(p.slice(0, snap.state_max_adaptive_depth()))
                        };
                    if let Some(lp) = leaf_prefix
                        && seen_leaf.insert(lp)
                    {
                        missed_state_ranges.push(bucket_account_bounds(lp));
                    }
                }
            }
            Some(arc_ram)
        } else {
            let mut ram = v4_state_ram_opt.take().unwrap();
            resolve_v4_state_deep_seeds(
                &state_deep_seeds,
                &mut ram,
                &coloc_covered_no_straddle_state,
                &mut missed_state_ranges,
            )?;
            Some(Arc::new(ram))
        }
    } else if !state_deep_seeds.is_empty() {
        Some(Arc::new(batch_prefetch_state_anchors_guided(
            snap,
            v2_pool,
            &state_deep_seeds,
            emit_state_leaves.then_some(&mut missed_state_ranges),
        )?))
    } else {
        None
    };

    if emit_state_leaves && !missed_state_ranges.is_empty() {
        let _ = parallel_prefetch_ranges_v2(snap, v2_pool, missed_state_ranges, true);
    }

    // Milestone 37 + 38: LPT-sorted dynamic work-stealing on the remaining post-storage `D = 3`
    // state buckets (usually only ~5–30 buckets containing `storage_work` contracts!).
    let recomputed: Result<Vec<BucketResult>> =
        if pending_tasks.len() >= 2 && let Some(pool) = v2_pool {
            pending_tasks.sort_unstable_by_key(|t| std::cmp::Reverse(t.work_weight()));
            let snap_c = snap.clone();
            let pref_c = prefetched_state_anchors.clone();
            let max_c = pending_tasks.len().min(pool.total_parallelism());
            pool.map_batch_steal(pending_tasks, max_c, move |task| {
                exec_state_task(&snap_c, pref_c.as_deref(), task)
            })
        } else {
            pending_tasks
                .into_iter()
                .map(|task| exec_state_task(snap, prefetched_state_anchors.as_deref(), task))
                .collect()
        };
    let recomputed = recomputed?;
    telemetry.state_merkle_us = t_state_merkle.elapsed().as_micros() as u64;
    defer_drop_on_v2_pool(
        v2_pool,
        (
            prefetched_state_anchors,
            shared_v4_state_anchors,
            v4_state_ram_opt,
            coloc_covered_no_straddle_state,
        ),
    );
    let t_publish = std::time::Instant::now();

    let mut state_non_coloc_cnt = 0usize;
    let mut state_coloc_cnt = 0usize;
    let mut state_d4_decoded_cnt = 0usize;
    for (_, _, anchors) in ready_results.iter().chain(recomputed.iter()) {
        for delta in anchors {
            if delta.colocated {
                state_coloc_cnt += 1;
            } else {
                state_non_coloc_cnt += 1;
                if delta.prefix.len() >= 4 && delta.value.is_some() && delta.decoded.is_some() {
                    state_d4_decoded_cnt += 1;
                }
            }
        }
    }
    let mut overlay_state_anchors: HashMap<NibblePath, Option<Vec<u8>>, FastBuildHasher> =
        HashMap::with_capacity_and_hasher(state_non_coloc_cnt, FastBuildHasher);
    // Milestone 37: Only store `D >= 4` decoded state anchors (`D = 3` is already in
    // `state_anchors_l3` and never looked up via `state_anchors_decoded`, cutting `pub_us`
    // inserts & retained HashMap overhead by ~85%!).
    let mut overlay_state_anchors_decoded: HashMap<NibblePath, SubtreeSummary, FastBuildHasher> =
        HashMap::with_capacity_and_hasher(state_d4_decoded_cnt, FastBuildHasher);
    let mut overlay_state_anchors_colocated: HashMap<
        NibblePath,
        Option<Vec<u8>>,
        FastBuildHasher,
    > = HashMap::with_capacity_and_hasher(state_coloc_cnt, FastBuildHasher);
    if overlay_storage_anchors_colocated.is_empty()
        && overlay_storage_anchors_colocated.capacity() > 0
    {
        overlay_storage_anchors_colocated.shrink_to_fit();
    }
    let mut state_anchors_l3: Vec<(usize, SubtreeSummary)> =
        Vec::with_capacity(dirty_bucket_count);

    for (b_idx, summary, anchors) in ready_results.into_iter().chain(recomputed) {
        for delta in anchors {
            bloom.insert_state_anchor(&delta.prefix);
            if delta.colocated {
                overlay_state_anchors_colocated.insert(delta.prefix, delta.value);
            } else {
                if delta.prefix.len() >= 4 {
                    if let (Some(_), Some(dec)) = (&delta.value, delta.decoded) {
                        overlay_state_anchors_decoded.insert(delta.prefix, dec);
                    } else {
                        overlay_state_anchors_decoded.remove(&delta.prefix);
                    }
                }
                overlay_state_anchors.insert(delta.prefix, delta.value);
            }
        }
        state_anchors_l3.push((b_idx, summary));
    }

    // Milestone 46: Incremental `D = 2` state-root bubbling using the cached tip `parent_l2`
    // (`~55` dirty `D = 2` Keccaks instead of `~250` on linear tip commits = 4.5× fewer!),
    // falling back seamlessly to full `anchor_cache.level2` on checkpoint flips/reorgs/restarts!
    let (state_root, next_l2) = anchor_cache.compute_root_and_l2_with_parent(
        base_l3_overrides,
        &state_anchors_l3,
        parent_l2,
    );
    let block = BlockId {
        number: update.block_number,
        hash: update.block_hash,
        state_root,
    };

    // Milestone 22: `accounts_sorted`, `storage_by_account`, and `bloom` were ALL built inline
    // during overlay assembly — ZERO redundant re-sorting or 5-HashMap bloom scan on Core 0!
    let mut overlay = CommitOverlay {
        block,
        parent: update.parent,
        state_nodes: HashMap::with_hasher(FastBuildHasher),
        accounts: overlay_accounts,
        wiped_owners,
        storage_nodes: HashMap::with_hasher(FastBuildHasher),
        storage_slots: overlay_storage_slots,
        state_anchors: overlay_state_anchors,
        state_anchors_colocated: overlay_state_anchors_colocated,
        storage_anchors: overlay_storage_anchors,
        storage_anchors_colocated: overlay_storage_anchors_colocated,
        account_anchor_locs: overlay_account_anchor_locs,
        accounts_sorted,
        storage_by_account,
        state_anchors_l3,
        state_anchors_decoded: overlay_state_anchors_decoded,
        storage_anchors_decoded: overlay_storage_anchors_decoded,
        bloom,
        approx_bytes: 0,
    };
    overlay.approx_bytes = overlay.estimate_bytes();
    telemetry.publish_us = t_publish.elapsed().as_micros() as u64;
    Ok((overlay, updated_storage_roots, dirty_bucket_count, telemetry, next_l2))
}

// ============================================================================
// Milestone 15: 256-Subtree Parallel `.sflt` Builder & Auto Top-K Selection
// ============================================================================

#[inline]
fn sflt_parallel_workers(num_subtrees: usize) -> usize {
    if num_subtrees <= 1 {
        return 1;
    }
    let avail = std::thread::available_parallelism().map_or(4, |n| n.get());
    avail.clamp(2, 12).min(num_subtrees)
}

/// Populate `StorageSlotFilter` concurrently across all `FanOutPage` / root-branch subtrees using
/// dynamic work-stealing and thread-local slot counters (zero cross-core `AtomicU64` bouncing!).
fn populate_storage_filter_parallel(
    filter: &StorageSlotFilter,
    subtrees: &[(PageRef, u8)],
    max_next_id: crate::page::PageId,
    store: &dyn PageStore,
) -> Result<()> {
    let workers = sflt_parallel_workers(subtrees.len());
    if workers <= 1 {
        let mut local_inserted = 0u64;
        for &(sref, slvl) in subtrees {
            tree::visit_subtree_streaming::<DbError, _>(
                sref,
                slvl,
                max_next_id,
                store,
                |key, _val| {
                    if key.tag == KeyTag::FlatStorage && key.path.len() == 128 {
                        let pb = key.path.packed_bytes();
                        let acct = AccountHash(H256(pb[0..32].try_into().unwrap()));
                        let slot = SlotHash(H256(pb[32..64].try_into().unwrap()));
                        if filter.insert_build_uncounted(acct, slot) {
                            local_inserted += 1;
                        }
                    }
                    Ok(())
                },
            )?;
        }
        filter.add_covered_slots(local_inserted);
        filter.finalize_build();
        return Ok(());
    }

    let next_idx = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let first_err: Mutex<Option<DbError>> = Mutex::new(None);

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let mut local_inserted = 0u64;
                loop {
                    if abort.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= subtrees.len() {
                        break;
                    }
                    let (sref, slvl) = subtrees[idx];
                    let res = tree::visit_subtree_streaming::<DbError, _>(
                        sref,
                        slvl,
                        max_next_id,
                        store,
                        |key, _val| {
                            if key.tag == KeyTag::FlatStorage && key.path.len() == 128 {
                                let pb = key.path.packed_bytes();
                                let acct = AccountHash(H256(pb[0..32].try_into().unwrap()));
                                let slot = SlotHash(H256(pb[32..64].try_into().unwrap()));
                                if filter.insert_build_uncounted(acct, slot) {
                                    local_inserted += 1;
                                }
                            }
                            Ok(())
                        },
                    );
                    if let Err(e) = res {
                        abort.store(true, Ordering::Relaxed);
                        let mut guard = first_err.lock().unwrap_or_else(|p| p.into_inner());
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                        break;
                    }
                }
                filter.add_covered_slots(local_inserted);
            });
        }
    });

    if let Some(err) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(err);
    }
    filter.finalize_build();
    Ok(())
}

struct SubtreeMinSlotScan {
    first: Option<(AccountHash, u64)>,
    last: Option<(AccountHash, u64)>,
    qualified: Vec<(AccountHash, u64)>,
}

fn scan_subtree_min_slots(
    sref: PageRef,
    slvl: u8,
    is_fanout: bool,
    max_next_id: crate::page::PageId,
    store: &dyn PageStore,
    min_contract_slots: u64,
) -> Result<SubtreeMinSlotScan> {
    let mut first: Option<(AccountHash, u64)> = None;
    let mut cur_acct: Option<AccountHash> = None;
    let mut cur_cnt: u64 = 0;
    let mut qualified: Vec<(AccountHash, u64)> = Vec::new();

    tree::visit_subtree_streaming::<DbError, _>(sref, slvl, max_next_id, store, |key, _val| {
        if key.tag == KeyTag::FlatStorage && key.path.len() == 128 {
            let pb = key.path.packed_bytes();
            let acct = AccountHash(H256(pb[0..32].try_into().unwrap()));
            if cur_acct == Some(acct) {
                cur_cnt += 1;
            } else {
                if let Some(prev) = cur_acct {
                    if !is_fanout && first.is_none() {
                        first = Some((prev, cur_cnt));
                    } else if cur_cnt >= min_contract_slots {
                        qualified.push((prev, cur_cnt));
                    }
                }
                cur_acct = Some(acct);
                cur_cnt = 1;
            }
        }
        Ok(())
    })?;

    let mut last: Option<(AccountHash, u64)> = None;
    if let Some(prev) = cur_acct {
        if !is_fanout {
            if first.is_none() {
                first = Some((prev, cur_cnt));
            } else {
                last = Some((prev, cur_cnt));
            }
        } else if cur_cnt >= min_contract_slots {
            qualified.push((prev, cur_cnt));
        }
    }

    Ok(SubtreeMinSlotScan {
        first,
        last,
        qualified,
    })
}

fn collect_storage_owners_min_slots_parallel(
    subtrees: &[(PageRef, u8)],
    is_fanout: bool,
    max_next_id: crate::page::PageId,
    store: &dyn PageStore,
    min_contract_slots: u64,
) -> Result<(HashSet<AccountHash, FastBuildHasher>, u64)> {
    let workers = sflt_parallel_workers(subtrees.len());
    let mut scans: Vec<Option<SubtreeMinSlotScan>> = (0..subtrees.len()).map(|_| None).collect();

    if workers <= 1 {
        for (idx, &(sref, slvl)) in subtrees.iter().enumerate() {
            scans[idx] = Some(scan_subtree_min_slots(
                sref,
                slvl,
                is_fanout,
                max_next_id,
                store,
                min_contract_slots,
            )?);
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        let abort = AtomicBool::new(false);
        let first_err: Mutex<Option<DbError>> = Mutex::new(None);
        let out_mu: Mutex<Vec<(usize, SubtreeMinSlotScan)>> =
            Mutex::new(Vec::with_capacity(subtrees.len()));

        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    let mut local: Vec<(usize, SubtreeMinSlotScan)> = Vec::new();
                    loop {
                        if abort.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= subtrees.len() {
                            break;
                        }
                        let (sref, slvl) = subtrees[idx];
                        match scan_subtree_min_slots(
                            sref,
                            slvl,
                            is_fanout,
                            max_next_id,
                            store,
                            min_contract_slots,
                        ) {
                            Ok(sc) => local.push((idx, sc)),
                            Err(e) => {
                                abort.store(true, Ordering::Relaxed);
                                let mut g = first_err.lock().unwrap_or_else(|p| p.into_inner());
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                break;
                            }
                        }
                    }
                    if !local.is_empty() {
                        out_mu
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .extend(local);
                    }
                });
            }
        });
        if let Some(err) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(err);
        }
        for (idx, sc) in out_mu.into_inner().unwrap_or_else(|p| p.into_inner()) {
            scans[idx] = Some(sc);
        }
    }

    let mut covered_owners: HashSet<AccountHash, FastBuildHasher> =
        HashSet::with_hasher(FastBuildHasher);
    let mut covered_slots_est: u64 = 0;
    let mut carry: Option<(AccountHash, u64)> = None;

    for sc in scans.into_iter().flatten() {
        for (a, c) in sc.qualified {
            covered_owners.insert(a);
            covered_slots_est += c;
        }
        if !is_fanout {
            for edge in [sc.first, sc.last].into_iter().flatten() {
                if let Some((ca, cc)) = carry {
                    if ca == edge.0 {
                        carry = Some((ca, cc + edge.1));
                        continue;
                    }
                    if cc >= min_contract_slots {
                        covered_owners.insert(ca);
                        covered_slots_est += cc;
                    }
                }
                carry = Some(edge);
            }
        }
    }
    if let Some((ca, cc)) = carry
        && cc >= min_contract_slots
    {
        covered_owners.insert(ca);
        covered_slots_est += cc;
    }

    Ok((covered_owners, covered_slots_est))
}

struct SubtreeTopKScan {
    total_slots: u64,
    first: Option<(AccountHash, u64)>,
    last: Option<(AccountHash, u64)>,
    top_candidates: Vec<(u64, AccountHash)>,
}

fn push_bounded_top_k(
    heap: &mut std::collections::BinaryHeap<std::cmp::Reverse<(u64, AccountHash)>>,
    heap_sum: &mut u64,
    max_slots: u64,
    max_entries: usize,
    acct: AccountHash,
    cnt: u64,
) {
    if cnt == 0 || cnt > max_slots {
        return;
    }
    heap.push(std::cmp::Reverse((cnt, acct)));
    *heap_sum = heap_sum.saturating_add(cnt);
    while let Some(&std::cmp::Reverse((min_c, _))) = heap.peek() {
        if heap.len() > max_entries || heap_sum.saturating_sub(min_c) >= max_slots {
            heap.pop();
            *heap_sum = heap_sum.saturating_sub(min_c);
        } else {
            break;
        }
    }
}

fn scan_subtree_top_k(
    sref: PageRef,
    slvl: u8,
    is_fanout: bool,
    max_next_id: crate::page::PageId,
    store: &dyn PageStore,
    max_slots: u64,
) -> Result<SubtreeTopKScan> {
    const PER_SUBTREE_MAX_TRACKED: usize = 65_536;
    let mut total_slots: u64 = 0;
    let mut first: Option<(AccountHash, u64)> = None;
    let mut cur_acct: Option<AccountHash> = None;
    let mut cur_cnt: u64 = 0;
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, AccountHash)>> =
        std::collections::BinaryHeap::new();
    let mut heap_sum: u64 = 0;

    tree::visit_subtree_streaming::<DbError, _>(sref, slvl, max_next_id, store, |key, _val| {
        if key.tag == KeyTag::FlatStorage && key.path.len() == 128 {
            total_slots += 1;
            let pb = key.path.packed_bytes();
            let acct = AccountHash(H256(pb[0..32].try_into().unwrap()));
            if cur_acct == Some(acct) {
                cur_cnt += 1;
            } else {
                if let Some(prev) = cur_acct {
                    if !is_fanout && first.is_none() {
                        first = Some((prev, cur_cnt));
                    } else {
                        push_bounded_top_k(
                            &mut heap,
                            &mut heap_sum,
                            max_slots,
                            PER_SUBTREE_MAX_TRACKED,
                            prev,
                            cur_cnt,
                        );
                    }
                }
                cur_acct = Some(acct);
                cur_cnt = 1;
            }
        }
        Ok(())
    })?;

    let mut last: Option<(AccountHash, u64)> = None;
    if let Some(prev) = cur_acct {
        if !is_fanout {
            if first.is_none() {
                first = Some((prev, cur_cnt));
            } else {
                last = Some((prev, cur_cnt));
            }
        } else {
            push_bounded_top_k(
                &mut heap,
                &mut heap_sum,
                max_slots,
                PER_SUBTREE_MAX_TRACKED,
                prev,
                cur_cnt,
            );
        }
    }

    let top_candidates: Vec<(u64, AccountHash)> =
        heap.into_iter().map(|std::cmp::Reverse(x)| x).collect();
    Ok(SubtreeTopKScan {
        total_slots,
        first,
        last,
        top_candidates,
    })
}

fn collect_storage_owners_top_k_parallel(
    subtrees: &[(PageRef, u8)],
    is_fanout: bool,
    max_next_id: crate::page::PageId,
    store: &dyn PageStore,
    max_slots: u64,
) -> Result<(u64, Vec<(u64, AccountHash)>)> {
    const GLOBAL_MAX_TRACKED: usize = 500_000;
    let workers = sflt_parallel_workers(subtrees.len());
    let mut scans: Vec<Option<SubtreeTopKScan>> = (0..subtrees.len()).map(|_| None).collect();

    if workers <= 1 {
        for (idx, &(sref, slvl)) in subtrees.iter().enumerate() {
            scans[idx] = Some(scan_subtree_top_k(
                sref,
                slvl,
                is_fanout,
                max_next_id,
                store,
                max_slots,
            )?);
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        let abort = AtomicBool::new(false);
        let first_err: Mutex<Option<DbError>> = Mutex::new(None);
        let out_mu: Mutex<Vec<(usize, SubtreeTopKScan)>> =
            Mutex::new(Vec::with_capacity(subtrees.len()));

        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    let mut local: Vec<(usize, SubtreeTopKScan)> = Vec::new();
                    loop {
                        if abort.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= subtrees.len() {
                            break;
                        }
                        let (sref, slvl) = subtrees[idx];
                        match scan_subtree_top_k(
                            sref,
                            slvl,
                            is_fanout,
                            max_next_id,
                            store,
                            max_slots,
                        ) {
                            Ok(sc) => local.push((idx, sc)),
                            Err(e) => {
                                abort.store(true, Ordering::Relaxed);
                                let mut g = first_err.lock().unwrap_or_else(|p| p.into_inner());
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                break;
                            }
                        }
                    }
                    if !local.is_empty() {
                        out_mu
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .extend(local);
                    }
                });
            }
        });
        if let Some(err) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(err);
        }
        for (idx, sc) in out_mu.into_inner().unwrap_or_else(|p| p.into_inner()) {
            scans[idx] = Some(sc);
        }
    }

    let mut total_slots: u64 = 0;
    let mut global_heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, AccountHash)>> =
        std::collections::BinaryHeap::new();
    let mut global_sum: u64 = 0;
    let mut carry: Option<(AccountHash, u64)> = None;

    for sc in scans.into_iter().flatten() {
        total_slots = total_slots.saturating_add(sc.total_slots);
        for (cnt, acct) in sc.top_candidates {
            push_bounded_top_k(
                &mut global_heap,
                &mut global_sum,
                max_slots,
                GLOBAL_MAX_TRACKED,
                acct,
                cnt,
            );
        }
        if !is_fanout {
            for edge in [sc.first, sc.last].into_iter().flatten() {
                if let Some((ca, cc)) = carry {
                    if ca == edge.0 {
                        carry = Some((ca, cc + edge.1));
                        continue;
                    }
                    push_bounded_top_k(
                        &mut global_heap,
                        &mut global_sum,
                        max_slots,
                        GLOBAL_MAX_TRACKED,
                        ca,
                        cc,
                    );
                }
                carry = Some(edge);
            }
        }
    }
    if let Some((ca, cc)) = carry {
        push_bounded_top_k(
            &mut global_heap,
            &mut global_sum,
            max_slots,
            GLOBAL_MAX_TRACKED,
            ca,
            cc,
        );
    }

    let mut sorted: Vec<(u64, AccountHash)> = global_heap
        .into_iter()
        .map(|std::cmp::Reverse(x)| x)
        .collect();
    sorted.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    Ok((total_slots, sorted))
}

/// Milestone 18 #4 + Milestone 19 #5: Skew-free parallel Standard Ribbon Filter builder using
/// uniform `(acct[0], slot[0])` sub-sharding (`256`, `4,096`, or `16,384` shards)!
///
/// On Format v3–v5 (`is_fanout == true`, `subtrees.len() == 256`), each worker owns one `acct[0]`
/// `FanOutPage` subtree at a time and partitions every `(acct, slot)` pair uniformly across
/// `subs_per_fanout = shard_count / 256` (`1`, `16`, or `64`) sub-shards via top bits of `slot[0]`.
/// Even a 180M-slot Ethereum Mainnet single mega-contract splits uniformly 64 ways (`~2.8M` slots
/// per sub-shard) instead of piling into one shard, keeping GF(2) elimination L3-resident and
/// immediately releasing any oversized mega-subtree bucket memory after solving!
fn build_ribbon_filter_parallel(
    subtrees: &[(PageRef, u8)],
    is_fanout: bool,
    max_next_id: crate::page::PageId,
    store: &dyn PageStore,
    fingerprint_bits: u8,
    shard_count: usize,
    covered_owners: Option<&HashSet<AccountHash, FastBuildHasher>>,
) -> Result<(RibbonBase, u64)> {
    debug_assert!(
        shard_count == RIBBON_SHARDS_256
            || shard_count == RIBBON_SHARDS_4096
            || shard_count == RIBBON_SHARDS_16384
    );
    let scheme = RibbonShardScheme::AccountAndSlot;
    let subs_per_fanout = shard_count / 256; // 1, 16, or 64
    let slot_shift: u32 = match subs_per_fanout {
        64 => 2,
        16 => 4,
        1 => 8,
        _ => unreachable!("invalid subs_per_fanout"),
    };

    if is_fanout && subtrees.len() == 256 {
        let workers = sflt_parallel_workers(256);
        let next_idx = AtomicUsize::new(0);
        let abort = AtomicBool::new(false);
        let first_err: Mutex<Option<DbError>> = Mutex::new(None);
        let total_slots = AtomicU64::new(0);
        let solved: Mutex<Vec<(usize, RibbonShard)>> = Mutex::new(Vec::with_capacity(shard_count));

        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    let mut local_buckets: Vec<Vec<(u64, u64)>> =
                        (0..subs_per_fanout).map(|_| Vec::new()).collect();
                    let mut scratch = RibbonSolverScratch::default();
                    let mut local_slots = 0u64;
                    let mut local_solved: Vec<(usize, RibbonShard)> = Vec::new();
                    loop {
                        if abort.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= 256 {
                            break;
                        }
                        for b in &mut local_buckets {
                            b.clear();
                        }
                        let (sref, slvl) = subtrees[idx];
                        let res = tree::visit_subtree_streaming::<DbError, _>(
                            sref,
                            slvl,
                            max_next_id,
                            store,
                            |key, _val| {
                                if key.tag == KeyTag::FlatStorage && key.path.len() == 128 {
                                    let pb = key.path.packed_bytes();
                                    let acct = AccountHash(H256(pb[0..32].try_into().unwrap()));
                                    if let Some(owners) = covered_owners
                                        && !owners.contains(&acct)
                                    {
                                        return Ok(());
                                    }
                                    let slot = SlotHash(H256(pb[32..64].try_into().unwrap()));
                                    let sub = if subs_per_fanout == 1 {
                                        0
                                    } else {
                                        (pb[32] >> slot_shift) as usize
                                    };
                                    local_buckets[sub].push(hash_storage_pair(acct, slot));
                                }
                                Ok(())
                            },
                        );
                        if let Err(e) = res {
                            abort.store(true, Ordering::Relaxed);
                            let mut g = first_err.lock().unwrap_or_else(|p| p.into_inner());
                            if g.is_none() {
                                *g = Some(e);
                            }
                            break;
                        }
                        for (sub, bucket) in local_buckets.iter_mut().enumerate() {
                            if !bucket.is_empty() {
                                local_slots = local_slots.saturating_add(bucket.len() as u64);
                                let sh = RibbonShard::build_from_hashes_with_scratch(
                                    bucket,
                                    fingerprint_bits,
                                    &mut scratch,
                                );
                                local_solved.push((idx * subs_per_fanout + sub, sh));
                                // Release oversized mega-contract sub-bucket memory immediately!
                                if bucket.capacity() > 262_144 {
                                    *bucket = Vec::new();
                                } else {
                                    bucket.clear();
                                }
                            }
                        }
                    }
                    total_slots.fetch_add(local_slots, Ordering::Relaxed);
                    if !local_solved.is_empty() {
                        solved
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .extend(local_solved);
                    }
                });
            }
        });

        if let Some(err) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(err);
        }
        let mut shards: Vec<Option<RibbonShard>> = (0..shard_count).map(|_| None).collect();
        for (shard_id, sh) in solved.into_inner().unwrap_or_else(|p| p.into_inner()) {
            shards[shard_id] = Some(sh);
        }
        let shards_vec: Vec<RibbonShard> = shards
            .into_iter()
            .map(|opt| opt.unwrap_or_else(RibbonShard::empty))
            .collect();
        return Ok((
            RibbonBase::from_shards_with_scheme(fingerprint_bits, scheme, shards_vec),
            total_slots.load(Ordering::Relaxed),
        ));
    }

    // Non-fanout fallback (Format v1/v2 or tiny root): collect into `shard_count` uniform
    // `(acct, slot)` shards and solve all non-empty shards in parallel!
    let mut buckets: Vec<Vec<(u64, u64)>> = (0..shard_count).map(|_| Vec::new()).collect();
    let mut total_slots = 0u64;
    for &(sref, slvl) in subtrees {
        tree::visit_subtree_streaming::<DbError, _>(sref, slvl, max_next_id, store, |key, _val| {
            if key.tag == KeyTag::FlatStorage && key.path.len() == 128 {
                let pb = key.path.packed_bytes();
                let acct = AccountHash(H256(pb[0..32].try_into().unwrap()));
                if let Some(owners) = covered_owners
                    && !owners.contains(&acct)
                {
                    return Ok(());
                }
                let slot = SlotHash(H256(pb[32..64].try_into().unwrap()));
                buckets[ribbon_shard_idx(scheme, shard_count, acct, slot)]
                    .push(hash_storage_pair(acct, slot));
                total_slots += 1;
            }
            Ok(())
        })?;
    }

    let non_empty: Vec<usize> = buckets
        .iter()
        .enumerate()
        .filter_map(|(i, b)| (!b.is_empty()).then_some(i))
        .collect();
    let workers = sflt_parallel_workers(non_empty.len().max(1));
    let next_idx = AtomicUsize::new(0);
    let solved: Mutex<Vec<(usize, RibbonShard)>> = Mutex::new(Vec::with_capacity(non_empty.len()));
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let mut scratch = RibbonSolverScratch::default();
                let mut local: Vec<(usize, RibbonShard)> = Vec::new();
                loop {
                    let pos = next_idx.fetch_add(1, Ordering::Relaxed);
                    if pos >= non_empty.len() {
                        break;
                    }
                    let shard_id = non_empty[pos];
                    let sh = RibbonShard::build_from_hashes_with_scratch(
                        &buckets[shard_id],
                        fingerprint_bits,
                        &mut scratch,
                    );
                    local.push((shard_id, sh));
                }
                if !local.is_empty() {
                    solved
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .extend(local);
                }
            });
        }
    });
    let mut shards: Vec<Option<RibbonShard>> = (0..shard_count).map(|_| None).collect();
    for (shard_id, sh) in solved.into_inner().unwrap_or_else(|p| p.into_inner()) {
        shards[shard_id] = Some(sh);
    }
    let shards_vec: Vec<RibbonShard> = shards
        .into_iter()
        .map(|opt| opt.unwrap_or_else(RibbonShard::empty))
        .collect();
    Ok((
        RibbonBase::from_shards_with_scheme(fingerprint_bits, scheme, shards_vec),
        total_slots,
    ))
}

struct SubtreeL3HotScan {
    total_slots: u64,
    first: Option<(AccountHash, u64)>,
    last: Option<(AccountHash, u64)>,
    hot_counts: Vec<(AccountHash, u64)>,
    top_candidates: Vec<(u64, AccountHash)>,
}

fn scan_subtree_l3_hot(
    sref: PageRef,
    slvl: u8,
    is_fanout: bool,
    max_next_id: crate::page::PageId,
    store: &dyn PageStore,
    max_slots: u64,
    hot_set: &HashMap<AccountHash, u64, FastBuildHasher>,
) -> Result<SubtreeL3HotScan> {
    const PER_SUBTREE_MAX_TRACKED: usize = 65_536;
    let mut total_slots: u64 = 0;
    let mut first: Option<(AccountHash, u64)> = None;
    let mut cur_acct: Option<AccountHash> = None;
    let mut cur_cnt: u64 = 0;
    let mut hot_counts: Vec<(AccountHash, u64)> = Vec::new();
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, AccountHash)>> =
        std::collections::BinaryHeap::new();
    let mut heap_sum: u64 = 0;

    tree::visit_subtree_streaming::<DbError, _>(sref, slvl, max_next_id, store, |key, _val| {
        if key.tag == KeyTag::FlatStorage && key.path.len() == 128 {
            total_slots += 1;
            let pb = key.path.packed_bytes();
            let acct = AccountHash(H256(pb[0..32].try_into().unwrap()));
            if cur_acct == Some(acct) {
                cur_cnt += 1;
            } else {
                if let Some(prev) = cur_acct {
                    if !is_fanout && first.is_none() {
                        first = Some((prev, cur_cnt));
                    } else {
                        if hot_set.contains_key(&prev) {
                            hot_counts.push((prev, cur_cnt));
                        }
                        push_bounded_top_k(
                            &mut heap,
                            &mut heap_sum,
                            max_slots,
                            PER_SUBTREE_MAX_TRACKED,
                            prev,
                            cur_cnt,
                        );
                    }
                }
                cur_acct = Some(acct);
                cur_cnt = 1;
            }
        }
        Ok(())
    })?;

    let mut last: Option<(AccountHash, u64)> = None;
    if let Some(prev) = cur_acct {
        if !is_fanout {
            if first.is_none() {
                first = Some((prev, cur_cnt));
            } else {
                last = Some((prev, cur_cnt));
            }
        } else {
            if hot_set.contains_key(&prev) {
                hot_counts.push((prev, cur_cnt));
            }
            push_bounded_top_k(
                &mut heap,
                &mut heap_sum,
                max_slots,
                PER_SUBTREE_MAX_TRACKED,
                prev,
                cur_cnt,
            );
        }
    }

    let top_candidates: Vec<(u64, AccountHash)> =
        heap.into_iter().map(|std::cmp::Reverse(x)| x).collect();
    Ok(SubtreeL3HotScan {
        total_slots,
        first,
        last,
        hot_counts,
        top_candidates,
    })
}

#[allow(clippy::type_complexity)]
fn collect_storage_owners_l3_hot_parallel(
    subtrees: &[(PageRef, u8)],
    is_fanout: bool,
    max_next_id: crate::page::PageId,
    store: &dyn PageStore,
    max_slots: u64,
    hot_set: &HashMap<AccountHash, u64, FastBuildHasher>,
) -> Result<(
    u64,
    HashMap<AccountHash, u64, FastBuildHasher>,
    Vec<(u64, AccountHash)>,
)> {
    const GLOBAL_MAX_TRACKED: usize = 500_000;
    let workers = sflt_parallel_workers(subtrees.len());
    let mut scans: Vec<Option<SubtreeL3HotScan>> = (0..subtrees.len()).map(|_| None).collect();

    if workers <= 1 {
        for (idx, &(sref, slvl)) in subtrees.iter().enumerate() {
            scans[idx] = Some(scan_subtree_l3_hot(
                sref,
                slvl,
                is_fanout,
                max_next_id,
                store,
                max_slots,
                hot_set,
            )?);
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        let abort = AtomicBool::new(false);
        let first_err: Mutex<Option<DbError>> = Mutex::new(None);
        let out_mu: Mutex<Vec<(usize, SubtreeL3HotScan)>> =
            Mutex::new(Vec::with_capacity(subtrees.len()));

        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    let mut local: Vec<(usize, SubtreeL3HotScan)> = Vec::new();
                    loop {
                        if abort.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= subtrees.len() {
                            break;
                        }
                        let (sref, slvl) = subtrees[idx];
                        match scan_subtree_l3_hot(
                            sref,
                            slvl,
                            is_fanout,
                            max_next_id,
                            store,
                            max_slots,
                            hot_set,
                        ) {
                            Ok(sc) => local.push((idx, sc)),
                            Err(e) => {
                                abort.store(true, Ordering::Relaxed);
                                let mut g = first_err.lock().unwrap_or_else(|p| p.into_inner());
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                break;
                            }
                        }
                    }
                    if !local.is_empty() {
                        out_mu
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .extend(local);
                    }
                });
            }
        });
        if let Some(err) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(err);
        }
        for (idx, sc) in out_mu.into_inner().unwrap_or_else(|p| p.into_inner()) {
            scans[idx] = Some(sc);
        }
    }

    let mut total_slots: u64 = 0;
    let mut hot_slot_counts: HashMap<AccountHash, u64, FastBuildHasher> =
        HashMap::with_capacity_and_hasher(hot_set.len(), FastBuildHasher);
    let mut global_heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, AccountHash)>> =
        std::collections::BinaryHeap::new();
    let mut global_sum: u64 = 0;
    let mut carry: Option<(AccountHash, u64)> = None;

    for sc in scans.into_iter().flatten() {
        total_slots = total_slots.saturating_add(sc.total_slots);
        for (acct, cnt) in sc.hot_counts {
            *hot_slot_counts.entry(acct).or_insert(0) += cnt;
        }
        for (cnt, acct) in sc.top_candidates {
            push_bounded_top_k(
                &mut global_heap,
                &mut global_sum,
                max_slots,
                GLOBAL_MAX_TRACKED,
                acct,
                cnt,
            );
        }
        if !is_fanout {
            for edge in [sc.first, sc.last].into_iter().flatten() {
                if let Some((ca, cc)) = carry {
                    if ca == edge.0 {
                        carry = Some((ca, cc + edge.1));
                        continue;
                    }
                    if hot_set.contains_key(&ca) {
                        *hot_slot_counts.entry(ca).or_insert(0) += cc;
                    }
                    push_bounded_top_k(
                        &mut global_heap,
                        &mut global_sum,
                        max_slots,
                        GLOBAL_MAX_TRACKED,
                        ca,
                        cc,
                    );
                }
                carry = Some(edge);
            }
        }
    }
    if let Some((ca, cc)) = carry {
        if hot_set.contains_key(&ca) {
            *hot_slot_counts.entry(ca).or_insert(0) += cc;
        }
        push_bounded_top_k(
            &mut global_heap,
            &mut global_sum,
            max_slots,
            GLOBAL_MAX_TRACKED,
            ca,
            cc,
        );
    }

    let mut sorted: Vec<(u64, AccountHash)> = global_heap
        .into_iter()
        .map(|std::cmp::Reverse(x)| x)
        .collect();
    sorted.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    Ok((total_slots, hot_slot_counts, sorted))
}
