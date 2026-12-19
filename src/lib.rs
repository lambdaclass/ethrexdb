#![deny(unsafe_code)]

//! `ethrexdb` v0.4 — Ethereum-native 4 KiB CoW + Linux `io_uring` `O_DIRECT` live-state database.

pub mod alloc;
pub mod block_journal;
pub mod bulk;
pub mod cache;
pub mod code_slab;
pub mod codec;
pub mod db;
pub(crate) mod delta_run;
pub mod diff;
pub mod ethrex_adapter;
pub mod hot_subtree_cache;
pub mod io;
pub mod keccak_simd;
pub mod key;
pub mod leaf_dir;
pub mod merkle_v2;
pub mod page;
pub mod ring;
pub mod row_cache;
pub mod sim;
pub mod storage_filter;
pub mod tree;

pub use alloc::{
    AllocError, AuditReport, FIRST_ORDINARY_PAGE_ID, MIN_EPOCH_QUARANTINE_DISTANCE, PageLifetime,
};
pub use block_journal::{
    BlockJournal, BlockJournalStats, DEFAULT_JOURNAL_RING_CAPACITY, JOURNAL_ALIGN,
    JOURNAL_HEADER_LEN, JOURNAL_MAGIC_V1, JOURNAL_VERSION_V1, JournalEntry, JournalError,
    JournalIdentity, JournalScrubReport, MAX_JOURNAL_PAYLOAD_LEN, MIN_JOURNAL_RING_CAPACITY,
    SUPERBLOCK_LEN, default_journal_path,
};
pub use bulk::{
    BulkConfig, BulkError, BulkLoadStats, BulkRecord, DEFAULT_BULK_BRANCH_FILL,
    DEFAULT_BULK_LEAF_FILL, DEFAULT_BULK_WORKERS, DEFAULT_BULK_WRITE_BATCH_PAGES, SHARD_RANGES_16,
    SHARD_RANGES_256,
};
pub use cache::{
    CacheStats, HotPageHintSnapshot, PageFramePool, PageFramePoolStats, S3FifoPageCache,
    UpperTreePinSnapshot,
};
pub use code_slab::{CodeScrubReport, CodeSlab, CodeSlabStats, VisitCodeSlabError};
pub use codec::{AccountState, CodecError, NodeKind, NodeValue, StorageAnchorLoc};
pub use db::{
    AccountStorageDelta, At, Batch, BranchError, BranchExecutor, BranchLimits, BulkFlatAccount,
    CheckpointTimings, Config, Database, DbError, Durable, FlatBlockUpdate,
    MAX_HOT_PAGES_HINT_ENTRIES, MigrateReport, Mithril, MithrilBlock, MithrilStats,
    PreparedProofsV2, PrewarmStats, ReadSnapshot, Result, SaveHintsOutcome, ScrubRangeReport,
    ScrubReport, SimArenaLimits, SimChainError, SimChainStep, SimStepRoots, SimulationMerkleArena,
    SnapshotReport, StateBranch, StateBranchCursor, V2BlockCommitSession, V2CommitReceipt,
    V2SessionPrefetchHandle, V2SessionTelemetry, V6ShardedBulkSession, Visible, WarmBatchReport,
    WarmStats, default_hot_pages_path,
};
pub use delta_run::{
    MAX_MANIFEST_RUNS as MAX_DURABLE_DELTA_RUNS, cleanup_all_files as remove_delta_run_sidecars,
    is_delta_sidecar_destination, is_owned_delta_sidecar_name,
};
pub use diff::{
    DiffError, NodeKey, PathUpdate, StateDiff, TranslatedEthrexKey, translate_ethrex_key,
};
pub use ethrex_adapter::{
    AccountWithCode, Address, EthrexAccountUpdate, EthrexSessionPrefetchHandle, EthrexStateStore,
    EthrexStateView, EthrexTrieBatch, EthrexTrieDb, PreparedReadStats,
    build_flat_block_update_from_account_updates, build_state_diff_from_account_updates,
    encode_ethrex_flat_account_key, encode_ethrex_flat_storage_key, encode_ethrex_storage_node_key,
};
pub use hot_subtree_cache::{
    HotBucketEntry, HotStateBucketCache, HotStateBucketEntry, HotStateBucketStats,
    HotStorageBucketCache, HotStorageBucketStats,
};
pub use io::fault::{FaultInjectingMemoryStore, InjectedFault};
pub use io::posix::PosixFileStore;
#[cfg(target_os = "linux")]
pub use io::uring::{
    DEFAULT_URING_QUEUE_DEPTH, IoUringDirectStore, RECOMMENDED_ETHREX_BATCH_QUEUE_DEPTH,
    RECOMMENDED_ETHREX_QUEUE_DEPTH, RECOMMENDED_ETHREX_WORKERS, UringCapabilities,
};
pub use io::{IoError, IoStatsSnapshot, PageStore, ReadBatch, WritePage};
pub use keccak_simd::{keccak256_batch, simd_keccak_lanes};
pub use key::{
    AccountHash, CompactAnchorPrefix, CompactPath, DbKey, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256,
    KeyError, KeyTag, NibblePath, SlotHash, U256, hash_address, hash_slot, keccak256,
};
pub use leaf_dir::{
    CompactLeafEntry, DeltaLeafOverlay, DeltaLeafSpan, LIDX_MAGIC_V1, LIDX_VERSION_V1,
    LeafDirError, LeafDirIdentity, LeafDirStats, LeafDirectory, MAX_DELTA_LEAF_SPANS,
    MAX_RETIRED_LEAVES, MultiOwnerSpan, PublishedLeafDir, RetireUpdate, RetiredLeafSet,
    default_lidx_path,
};
pub use merkle_v2::{
    AccountProofV2, ProofError, StorageProofV2, V2DeepAnchorStats, verify_mpt_proof,
};
pub use page::{
    AlignedPage, DATA_V5_SLOT_BYTES, FORMAT_MAJOR, FORMAT_MAJOR_V2, FORMAT_MAJOR_V3,
    FORMAT_MAJOR_V4, FORMAT_MAJOR_V5, FORMAT_MAJOR_V6, FanOutPage, FanOutPageView, FreeExtent,
    MAX_FORMAT_MAJOR, MAX_ROOT_SLOTS, PAGE_SIZE, PageError, PageId, PageKind, PageRef,
    ParsedBranch, ROOT_HEADER_LEN, ROOT_HEADER_LEN_V4, RootPage, SUPPORTED_FORMAT_MAJORS,
};
pub use ring::{BlockId, OverlayPressure, RingError};
pub use row_cache::{HotRowCache, RowCacheStats};
pub use storage_filter::{EmptySloadTracker, StorageFilterStats, StorageSlotFilter};
pub use tree::{CompactionReport, MutationMetrics, TraversalStats, TreeError, TreeStats};
