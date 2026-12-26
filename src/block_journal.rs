#![forbid(unsafe_code)]

//! Optional crash-safe, 4 KiB-aligned, pre-zeroed **L2 Recycled WAL Ring Journal**
//! (`ethrexdb.dat.journal`).
//!
//! Designed for L2 sequencers and fast-block rollup nodes that issue low-latency soft
//! confirmations / preconfirmations while keeping `ethrexdb`'s CoW state tree on asynchronous
//! batched background checkpoints (`async_checkpoint = true`, `checkpoint_lag >= 1`,
//! `checkpoint_batch_blocks >= 1`):
//!
//! - **Zero impact on L1 hot paths:** This module is 100% opt-in and lives strictly outside
//!   `ethrexdb`'s L1 read, Merkle, cache, and CoW checkpoint hot paths. When not attached, L1 reads
//!   and Merkle commits execute zero extra instructions, zero extra allocations, and zero extra
//!   syscalls (`EthrexStateStore::checkpoint_through`, `rollback*`, and `shutdown` perform only a
//!   single lock-free `ArcSwapOption` load).
//! - **Pre-zeroed 4 KiB-aligned circular WAL ring (zero `ext4` `jbd2` extent-extension stalls):**
//!   - Unlike a growing append-only file (or `fallocate` unwritten extents, which still trigger
//!     `ext4` `jbd2` metadata commits on every `fdatasync`), the ring is pre-initialized with real
//!     zeroed extents once on creation (`8 KiB` dual superblocks + `16 MiB` default circular data
//!     ring). Normal block appends overwrite already-allocated 4 KiB-aligned sectors via positional
//!     `pwrite(2)` + `sync_data()`, cutting NVMe `fdatasync` latency by ~3.5× on Linux `ext4` while
//!     eliminating cross-record 4 KiB sector sharing on non-PLP drives.
//!   - Every record carries monotonic `(epoch, seq)` authenticated under a 64-bit keyed Keccak256
//!     header MAC and a domain-separated hardware CRC32C payload checksum.
//! - **Dual 4 KiB crash-safe superblocks & O(1) `prune_through`:**
//!   - Offsets `[0..4096)` (even `generation`) and `[4096..8192)` (odd `generation`) store
//!     alternating 4 KiB superblocks bound to `(db_uuid, genesis_hash, ring_capacity,
//!     base_block_number, base_block_hash, head_offset, head_epoch, head_seq)` under CRC32C +
//!     64-bit keyed Keccak256 MAC.
//!   - Advancing `base` in [`BlockJournal::prune_through`] writes a single alternating 4 KiB
//!     superblock + `sync_data()` (~2 ms O(1), zero payload copy, zero `.tmp` / `rename`, zero 2×
//!     disk amplification).
//!   - Wrap-around writes a synced 4 KiB `WRAP` barrier before writing at `JOURNAL_DATA_OFFSET`
//!     with `epoch + 1`, strictly maintaining a 4 KiB guard page before `head_offset` so recycled
//!     writes can **never** overwrite live unpruned entries. If active unpruned records ever fill
//!     the ring, the ring grows atomically via `<path>.tmp` (`O_CREAT|O_EXCL|O_NOFOLLOW`, `0o600`,
//!     exclusive `flock`, `sync_all`, `rename`, `sync_parent_dir`).
//! - **Crash, writeback, & mid-ring bit-rot recovery (strictly fail-closed):**
//!   - Every OS I/O error (`EIO`, etc.) propagates as `DbError::Io` — never swallowed as EOF.
//!   - Single-slot torn superblocks fall back to the intact alternate slot on open; writable
//!     reopen repairs the degraded slot, re-dirties active records in place (defeating Linux
//!     clean-page-cache writeback hazards after prior failed `fsync`), zeros any torn tail page,
//!     and calls `sync_all()`.
//!   - When scanning stops at an unexpected/corrupt record expecting `(exp_epoch, exp_seq)`, a
//!     4 KiB-aligned circular lookahead scans the ring for any MAC-authenticated header with
//!     `(epoch > exp_epoch) || (epoch == exp_epoch && seq > exp_seq)`. Old recycled epochs and
//!     pruned records (`seq < exp_seq`) are cleanly ignored, while any mid-log bit-rot followed by
//!     a newer record fails closed with [`JournalError::CorruptRecord`].
//! - **Fail-closed writer tainting & reorg-safe rollback markers:**
//!   - Any ambiguous `sync_data()` / superblock-sync / post-rename failure taints the writer
//!     ([`JournalError::Tainted`]).
//!   - Appending a synced 4 KiB `Rollback` marker ensures rolled-back blocks can never resurrect
//!     after a crash.

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bytes::Bytes;
use thiserror::Error;

use crate::db::{DbError, Result};
use crate::io::IoError;
use crate::io::posix::{lock_exclusive, lock_shared, sync_parent_dir};
use crate::key::{H256, keccak256};
use crate::ring::BlockId;

/// On-disk magic bytes for `ethrexdb.dat.journal` v1 files.
pub const JOURNAL_MAGIC_V1: &[u8; 8] = b"EDBJRNL1";
/// On-disk format version for `ethrexdb.dat.journal`.
pub const JOURNAL_VERSION_V1: u32 = 1;
/// Physical sector / page alignment for superblocks and records (`4 KiB`).
pub const JOURNAL_ALIGN: usize = 4096;
/// Size of each alternating superblock slot (`4 KiB`).
pub const SUPERBLOCK_LEN: usize = JOURNAL_ALIGN;
/// Total header region occupied by the two alternating 4 KiB superblock slots (`8 KiB`).
pub const JOURNAL_HEADER_LEN: usize = SUPERBLOCK_LEN * 2;
/// Byte offset where the pre-zeroed circular record ring begins (`8192`).
const JOURNAL_DATA_OFFSET: u64 = JOURNAL_HEADER_LEN as u64;
/// Minimum allowed circular data ring capacity (`64 KiB`, multiple of `4 KiB`).
pub const MIN_JOURNAL_RING_CAPACITY: u64 = 64 * 1024;
/// Default pre-zeroed circular data ring capacity (`16 MiB`).
pub const DEFAULT_JOURNAL_RING_CAPACITY: u64 = 16 * 1024 * 1024;
/// Maximum allowed circular data ring capacity (`4 GiB`).
const MAX_JOURNAL_RING_CAPACITY: u64 = 4 * 1024 * 1024 * 1024;

/// Per-record magic bytes.
const RECORD_MAGIC: &[u8; 4] = b"JREC";
/// Fixed per-record header size in bytes (`152 B`):
/// `[0..4]` magic, `[4]` kind, `[5..8]` reserved, `[8..16]` epoch, `[16..24]` seq,
/// `[24..32]` synced_seq (highest `seq` durably synced before this record was written),
/// `[32..40]` block_number, `[40..72]` block_hash, `[72..104]` parent_hash,
/// `[104..136]` state_root, `[136..140]` payload_len, `[140..144]` payload_crc32c,
/// `[144..152]` keyed header_mac.
const RECORD_HEADER_LEN: usize = 152;
/// Record kind for a sequenced/committed L2 block payload.
const RECORD_KIND_BLOCK: u8 = 1;
/// Record kind for a synced rollback / reorg truncation marker.
const RECORD_KIND_ROLLBACK: u8 = 2;
/// Record kind for a synced circular ring wrap barrier (advances scanner to `JOURNAL_DATA_OFFSET`
/// with `epoch + 1`).
const RECORD_KIND_WRAP: u8 = 3;

/// Maximum accepted payload size per journal block (`64 MiB`), protecting against OOM on
/// corrupted length headers while comfortably accommodating high-gas L2 blocks.
pub const MAX_JOURNAL_PAYLOAD_LEN: usize = 64 * 1024 * 1024;
/// Restrictive Unix permissions (`rw-------`) for newly created journal files containing `db_uuid`.
const JOURNAL_FILE_MODE: u32 = 0o600;
/// `O_NOFOLLOW` flag bit for symlink-safe file opens on Unix.
const O_NOFOLLOW_FLAGS: i32 = rustix::fs::OFlags::NOFOLLOW.bits() as i32;
/// Reusable zero page for 4 KiB padding & torn-tail scrubbing (zero heap allocation).
const ZERO_PAGE: [u8; JOURNAL_ALIGN] = [0u8; JOURNAL_ALIGN];
/// Chunk size used when pre-zeroing a newly created/grown ring (`256 KiB`).
const PREZERO_CHUNK_LEN: usize = 256 * 1024;
/// Domain tag separating superblock MACs from record header MACs.
const SUPERBLOCK_MAC_DOMAIN: &[u8; 11] = b"EDBJRNL1-SB";
/// Populated byte prefix length inside a 4 KiB superblock slot (`[160..4096]` must be zero).
const SUPERBLOCK_USED_LEN: usize = 160;

#[inline]
const fn align_up_4k_u64(n: u64) -> u64 {
    (n + (JOURNAL_ALIGN as u64 - 1)) & !(JOURNAL_ALIGN as u64 - 1)
}

#[inline]
const fn aligned_record_len(payload_len: usize) -> u64 {
    align_up_4k_u64(RECORD_HEADER_LEN as u64 + payload_len as u64)
}

#[inline]
fn normalize_ring_capacity(cap: u64) -> u64 {
    let clamped = cap.clamp(MIN_JOURNAL_RING_CAPACITY, MAX_JOURNAL_RING_CAPACITY);
    align_up_4k_u64(clamped).min(MAX_JOURNAL_RING_CAPACITY)
}

/// Default journal sidecar path for a database file (e.g. `ethrexdb.dat` -> `ethrexdb.dat.journal`).
pub fn default_journal_path(db_path: &Path) -> PathBuf {
    let mut os: OsString = db_path.as_os_str().to_os_string();
    os.push(".journal");
    PathBuf::from(os)
}

/// Cryptographic database identity binding a [`BlockJournal`] strictly to one [`crate::Database`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JournalIdentity {
    pub db_uuid: [u8; 16],
    pub genesis_hash: H256,
}

/// Deterministic one-shot I/O fault injection hooks for `BlockJournal` crash/taint/cleanup tests
/// (compiled ONLY under `#[cfg(any(test, feature = "soundness-test-hooks"))]`; zero production
/// overhead).
#[cfg(any(test, feature = "soundness-test-hooks"))]
pub mod fault_hooks {
    use std::cell::{Cell, RefCell};

    #[repr(u8)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum JournalFault {
        None = 0,
        FailWritePartial = 1,
        FailWriteAndCleanup = 2,
        FailSyncAppend = 3,
        FailSyncRollback = 4,
        FailPostRenameDirSync = 5,
        FailSyncSuperblock = 6,
    }

    thread_local! {
        static ARMED_FAULT: Cell<u8> = const { Cell::new(0) };
        static BEFORE_SYNC_CALLBACK: RefCell<Option<Box<dyn FnOnce() + Send>>> = const { RefCell::new(None) };
    }

    pub fn arm_fault(fault: JournalFault) {
        ARMED_FAULT.with(|f| f.set(fault as u8));
    }

    pub fn arm_before_sync_callback(cb: impl FnOnce() + Send + 'static) {
        BEFORE_SYNC_CALLBACK.with(|cell| *cell.borrow_mut() = Some(Box::new(cb)));
    }

    pub fn clear_fault() {
        ARMED_FAULT.with(|f| f.set(0));
        BEFORE_SYNC_CALLBACK.with(|cell| *cell.borrow_mut() = None);
    }

    pub(crate) fn run_before_sync_callback() {
        let cb = BEFORE_SYNC_CALLBACK.with(|cell| cell.borrow_mut().take());
        if let Some(cb) = cb {
            cb();
        }
    }

    pub(crate) fn take_if(expected: JournalFault) -> bool {
        ARMED_FAULT.with(|f| {
            if f.get() == expected as u8 {
                f.set(0);
                true
            } else {
                false
            }
        })
    }
}

/// Errors specific to the optional L2 [`BlockJournal`].
#[derive(Debug, Error)]
pub enum JournalError {
    #[error("block journal is not attached; call attach_block_journal() first")]
    NotAttached,
    #[error("block journal was opened read-only")]
    ReadOnly,
    #[error("block journal writer tainted after ambiguous sync/rename failure; reopen to recover")]
    Tainted,
    #[error("block journal header is corrupt: {0}")]
    CorruptHeader(String),
    #[error("block journal record at offset {offset} is corrupt: {reason}")]
    CorruptRecord { offset: u64, reason: String },
    #[error("block journal identity mismatch (db_uuid or genesis_hash differs from database)")]
    IdentityMismatch,
    #[error(
        "block journal payload length {len} exceeds maximum allowed ({MAX_JOURNAL_PAYLOAD_LEN})"
    )]
    PayloadTooLarge { len: usize },
    #[error(
        "block journal continuity error: expected child of ({expected_number}, {expected_hash:?}), got block {got_number} with parent {got_parent:?}"
    )]
    ContinuityError {
        expected_number: u64,
        expected_hash: H256,
        got_number: u64,
        got_parent: H256,
    },
    #[error(
        "block journal fork mismatch at durable block {block_number}: database hash {durable_hash:?} != journal hash {journal_hash:?}"
    )]
    ForkMismatch {
        block_number: u64,
        durable_hash: H256,
        journal_hash: H256,
    },
    #[error(
        "block journal base {base} is ahead of database block {durable} (pruned blocks missing from database)"
    )]
    BaseAheadOfDurable { base: u64, durable: u64 },
    #[error(
        "block journal tip {journal_head} lags behind database block {db_block} (missing journal payload)"
    )]
    JournalBehindDatabase { journal_head: u64, db_block: u64 },
    #[error(
        "block journal has unreplayed blocks (journal head {journal_head} > database head {db_head}); replay or use rollback_l2_to_block"
    )]
    ReplayIncomplete { db_head: u64, journal_head: u64 },
    #[error(
        "block journal requires effective checkpoint_lag >= 1 (ring window > 0) so in-flight commits cannot be sealed before journaling"
    )]
    UnsafeCheckpointLag,
    #[error(
        "block journal rollback target ({target_number}, {target_hash:?}) not found in journal"
    )]
    InvalidRollbackTarget {
        target_number: u64,
        target_hash: H256,
    },
    #[error(
        "L2 commit diverged at block {block_number}: journal append failed ({reason}) and database overlay could not be rolled back"
    )]
    CommitDiverged { block_number: u64, reason: String },
    #[error(
        "block journal RAM payload budget exceeded ({current} bytes > limit {limit}); call prune_block_journal() (or checkpoint_through() + prune_block_journal_to_durable_head() if limit is below the dual-root window)"
    )]
    CapacityExceeded { current: u64, limit: u64 },
    #[error(
        "L1 rollback called while a writable L2 block journal is attached; use rollback_l2() or rollback_l2_to_block()"
    )]
    RollbackBypassesJournal,
}

/// Single active block entry stored in the [`BlockJournal`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JournalEntry {
    /// Block identity (`number`, `hash`, and optional `state_root` — may be `H256::ZERO` if
    /// journaled pre-execution as a pure command WAL).
    pub block: BlockId,
    /// Hash of the parent block (`block.number - 1`).
    pub parent_hash: H256,
    /// Opaque caller-defined block payload (e.g. RLP-encoded block or ordered tx list).
    pub payload: Bytes,
}

/// Live telemetry snapshot for [`BlockJournal`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockJournalStats {
    pub base_block_number: u64,
    pub base_block_hash: H256,
    pub entries: usize,
    pub payload_bytes: u64,
    pub file_bytes: u64,
    pub ring_capacity: u64,
    pub head_offset: u64,
    pub write_offset: u64,
    pub cur_epoch: u64,
    pub appends: u64,
    pub rollbacks: u64,
    pub prunes: u64,
    pub wraps: u64,
    pub growths: u64,
    pub recovered_entries: usize,
    pub truncated_tail_bytes: u64,
    /// `true` if open recovered via fallback from a single torn/corrupt superblock slot.
    pub superblock_fallback_repaired: bool,
}

/// Deep scrub verification report returned by [`BlockJournal::scrub`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JournalScrubReport {
    pub records_verified: u64,
    pub active_entries: usize,
    pub bytes_verified: u64,
    pub file_len: u64,
}

#[derive(Clone, Debug)]
struct StoredEntry {
    entry: JournalEntry,
    offset: u64,
    aligned_len: u64,
    epoch: u64,
    seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Superblock {
    generation: u64,
    ring_capacity: u64,
    base_block_number: u64,
    base_block_hash: H256,
    head_offset: u64,
    head_epoch: u64,
    head_seq: u64,
}

struct JournalState {
    file: File,
    ring_capacity: u64,
    sb_generation: u64,
    base_block_number: u64,
    base_block_hash: H256,
    head_offset: u64,
    head_epoch: u64,
    head_seq: u64,
    write_offset: u64,
    cur_epoch: u64,
    next_seq: u64,
    /// Highest `seq` known to have completed `sync_data()` / `sync_all()` (`0` if none yet).
    synced_seq: u64,
    entries: Vec<StoredEntry>,
    payload_bytes: u64,
}

impl JournalState {
    #[inline]
    fn ring_end(&self) -> u64 {
        JOURNAL_DATA_OFFSET + self.ring_capacity
    }

    #[inline]
    fn head_number(&self) -> u64 {
        self.entries
            .last()
            .map_or(self.base_block_number, |e| e.entry.block.number)
    }

    #[inline]
    fn ring_is_empty(&self) -> bool {
        self.next_seq == self.head_seq
    }
}

/// Crash-safe, identity-bound, 4 KiB-aligned pre-zeroed L2 Logical Block Journal
/// (`ethrexdb.dat.journal`).
///
/// **Operational notes:**
/// - `entries` keeps all unpruned payloads in RAM; monitor [`BlockJournalStats::payload_bytes`]
///   and call `prune_through` / `prune_block_journal` periodically off the critical path.
/// - Alert operators if [`BlockJournalStats::truncated_tail_bytes`] is non-zero after restart
///   (while expected after mid-append `SIGKILL`, bit-rot in the very last record at EOF is
///   indistinguishable from a torn tail).
/// - Keep the data directory `0o700` so local unprivileged users cannot read `db_uuid` from
///   `ethrexdb.dat`.
pub struct BlockJournal {
    path: PathBuf,
    identity: JournalIdentity,
    read_only: bool,
    tainted: AtomicBool,
    max_payload_bytes: AtomicU64,
    state: Mutex<JournalState>,
    appends: AtomicU64,
    rollbacks: AtomicU64,
    prunes: AtomicU64,
    wraps: AtomicU64,
    growths: AtomicU64,
    recovered_entries: usize,
    truncated_tail_bytes: u64,
    superblock_fallback_repaired: bool,
}

impl BlockJournal {
    /// Open an existing `ethrexdb.dat.journal` sidecar or create a new pre-zeroed ring bound to
    /// `identity` with initial base `(0, identity.genesis_hash)` and [`DEFAULT_JOURNAL_RING_CAPACITY`].
    pub fn open_or_create(path: &Path, identity: JournalIdentity) -> Result<Self> {
        let genesis_base = BlockId {
            number: 0,
            hash: identity.genesis_hash,
            state_root: H256::ZERO,
        };
        Self::open_or_create_at_base(path, identity, genesis_base)
    }

    /// Open an existing `ethrexdb.dat.journal` sidecar or create a new pre-zeroed ring whose
    /// initial superblocks record `initial_base` (e.g. `db.durable_head().block` when enabling L2
    /// mode on an already-synced database). Ignored when opening an existing non-empty journal.
    pub fn open_or_create_at_base(
        path: &Path,
        identity: JournalIdentity,
        initial_base: BlockId,
    ) -> Result<Self> {
        Self::open_writable_inner(
            path,
            identity,
            Some((initial_base, DEFAULT_JOURNAL_RING_CAPACITY)),
            &[],
            None,
        )
    }

    /// Open an existing `ethrexdb.dat.journal` sidecar or create a new pre-zeroed ring with an
    /// explicit initial `ring_capacity` (rounded up to a 4 KiB multiple and clamped to
    /// `[MIN_JOURNAL_RING_CAPACITY, 4 GiB]`). Ignored when opening an existing non-empty journal.
    pub fn open_or_create_at_base_with_capacity(
        path: &Path,
        identity: JournalIdentity,
        initial_base: BlockId,
        ring_capacity: u64,
    ) -> Result<Self> {
        Self::open_writable_inner(
            path,
            identity,
            Some((initial_base, normalize_ring_capacity(ring_capacity))),
            &[],
            None,
        )
    }

    /// Crate-internal variant of [`Self::open_or_create_at_base`] that verifies `lineage`
    /// (typically `&[durable, head]`) *before* mutating disk, so a rejected attach never mutates a
    /// mismatched journal or overwrites a 0-byte file.
    ///
    /// When `prune_floor` is `Some(pf)`, payloads for blocks `<= pf.number` are CRC/MAC-verified
    /// in streaming O(1) RAM without being retained in memory and reopen compacts the superblock
    /// base directly to `pf` in O(1).
    pub(crate) fn open_or_create_at_base_verified(
        path: &Path,
        identity: JournalIdentity,
        initial_base: BlockId,
        lineage: &[BlockId],
        prune_floor: Option<BlockId>,
    ) -> Result<Self> {
        Self::open_writable_inner(
            path,
            identity,
            Some((initial_base, DEFAULT_JOURNAL_RING_CAPACITY)),
            lineage,
            prune_floor,
        )
    }

    /// Open an **existing** non-empty `ethrexdb.dat.journal` sidecar for writing. Fails closed if
    /// the file is missing or 0 bytes (recommended on sequencer restarts so a misconfigured path
    /// or unmounted volume can never silently start with an empty journal).
    pub fn open_existing(path: &Path, identity: JournalIdentity) -> Result<Self> {
        Self::open_writable_inner(path, identity, None, &[], None)
    }

    /// Crate-internal variant of [`Self::open_existing`] that verifies `lineage` *before*
    /// mutating disk and optionally streams/compacts payloads `<= prune_floor`.
    pub(crate) fn open_existing_verified(
        path: &Path,
        identity: JournalIdentity,
        lineage: &[BlockId],
        prune_floor: Option<BlockId>,
    ) -> Result<Self> {
        Self::open_writable_inner(path, identity, None, lineage, prune_floor)
    }

    fn open_writable_inner(
        path: &Path,
        identity: JournalIdentity,
        create_params: Option<(BlockId, u64)>,
        lineage: &[BlockId],
        prune_floor: Option<BlockId>,
    ) -> Result<Self> {
        if let Some((initial_base, _)) = create_params
            && initial_base.number == 0
            && initial_base.hash != identity.genesis_hash
        {
            return Err(JournalError::CorruptHeader(
                "base block 0 hash must match genesis_hash".into(),
            )
            .into());
        }

        let existed_before = path.symlink_metadata().is_ok();
        let mut opts = OpenOptions::new();
        opts.read(true)
            .write(true)
            .truncate(false)
            .mode(JOURNAL_FILE_MODE)
            .custom_flags(O_NOFOLLOW_FLAGS);
        if create_params.is_some() {
            opts.create(true);
        }
        let old_file = opts.open(path).map_err(|e| DbError::Io(IoError::Os(e)))?;

        // Acquire exclusive `flock` FIRST so a second process can NEVER delete an active writer's
        // in-flight `<path>.tmp` file during ring creation or ring growth!
        lock_exclusive(&old_file).map_err(DbError::Io)?;
        // Close the POSIX `flock` + `rename` inode-swap race: verify `old_file` is still the live
        // non-symlink directory entry at `path` BEFORE touching `<path>.tmp` or mutating disk.
        verify_locked_inode_matches_path(&old_file, path)?;

        // Safe to clean up any stale `.tmp` left by an interrupted create/grow now that we own the lock.
        let tmp_path = temp_path_for(path);
        if tmp_path.symlink_metadata().is_ok() {
            let _ = std::fs::remove_file(&tmp_path);
        }

        let file_len = old_file
            .metadata()
            .map_err(|e| DbError::Io(IoError::Os(e)))?
            .len();

        // Branch 1: Fresh creation (`file_len == 0`) -> build pre-zeroed ring atomically via `.tmp`.
        if file_len == 0 {
            let Some((initial_base, ring_capacity)) = create_params else {
                let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
                return Err(JournalError::CorruptHeader("empty journal file".into()).into());
            };
            // Verify caller-supplied lineage against initial_base BEFORE writing disk!
            for &block in lineage {
                if let Err(err) = check_lineage(initial_base.number, initial_base.hash, &[], block)
                {
                    if !existed_before {
                        let _ = std::fs::remove_file(path);
                    }
                    let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
                    return Err(err);
                }
            }
            let sb = Superblock {
                generation: 1,
                ring_capacity,
                base_block_number: initial_base.number,
                base_block_hash: initial_base.hash,
                head_offset: JOURNAL_DATA_OFFSET,
                head_epoch: 1,
                head_seq: 1,
            };
            let fresh = match write_fresh_ring_file(path, identity, sb, &[]) {
                Ok(ok) => ok,
                Err(GrowthError::PreRename(err)) => {
                    if !existed_before {
                        let _ = std::fs::remove_file(path);
                    }
                    let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
                    return Err(err);
                }
                Err(GrowthError::PostRename(post)) => {
                    let _ = rustix::fs::flock(&post.file, rustix::fs::FlockOperation::Unlock);
                    let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
                    return Err(post.err);
                }
            };
            let new_file = fresh.file;
            let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
            drop(old_file);

            return Ok(Self {
                path: path.to_path_buf(),
                identity,
                read_only: false,
                tainted: AtomicBool::new(false),
                max_payload_bytes: AtomicU64::new(0),
                state: Mutex::new(JournalState {
                    file: new_file,
                    ring_capacity,
                    sb_generation: 1,
                    base_block_number: initial_base.number,
                    base_block_hash: initial_base.hash,
                    head_offset: JOURNAL_DATA_OFFSET,
                    head_epoch: 1,
                    head_seq: 1,
                    write_offset: JOURNAL_DATA_OFFSET,
                    cur_epoch: 1,
                    next_seq: 1,
                    synced_seq: 0,
                    entries: Vec::new(),
                    payload_bytes: 0,
                }),
                appends: AtomicU64::new(0),
                rollbacks: AtomicU64::new(0),
                prunes: AtomicU64::new(0),
                wraps: AtomicU64::new(0),
                growths: AtomicU64::new(0),
                recovered_entries: 0,
                truncated_tail_bytes: 0,
                superblock_fallback_repaired: false,
            });
        }

        // Branch 2: Existing ring (`file_len > 0`) -> validate superblocks, scan active arc,
        // verify lineage BEFORE mutating a single byte on disk, then re-dirty active records in
        // place + zero any torn tail / unsynced orphans + two-barrier superblock sync (`sync_all`
        // on selected slot first, then alternate slot + `sync_all`!).
        let (sb, alt_corrupt) = validate_superblocks(&old_file, file_len, identity, false)?;
        let retain_after = prune_floor.map(|b| b.number);
        let scan = scan_ring_records(&old_file, identity, sb, false, true, retain_after, None)?;

        let mut base_number = sb.base_block_number;
        let mut base_hash = sb.base_block_hash;
        let mut head_offset = sb.head_offset;
        let mut head_epoch = sb.head_epoch;
        let mut head_seq = sb.head_seq;
        let mut entries = scan.entries;

        for &block in lineage {
            if let Err(err) = check_lineage(base_number, base_hash, &entries, block) {
                let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
                return Err(err);
            }
        }
        if let Some(pf) = prune_floor
            && pf.number > base_number
        {
            if let Err(err) = check_lineage(base_number, base_hash, &entries, pf) {
                let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
                return Err(err);
            }
            let drop_n = entries
                .iter()
                .take_while(|e| e.entry.block.number <= pf.number)
                .count();
            entries.drain(..drop_n);
            base_number = pf.number;
            base_hash = pf.hash;
            if let Some(first) = entries.first() {
                head_offset = first.offset;
                head_epoch = first.epoch;
                head_seq = first.seq;
            } else {
                head_offset = scan.write_offset;
                head_epoch = scan.cur_epoch;
                head_seq = scan.next_seq;
            }
        }

        // Defeat Linux clean-page-cache writeback hazards (H3) with strict two-barrier ordering:
        // 1. Re-dirty ALL active records reachable from the on-disk selected superblock `sb`
        //    (`[sb.head_offset .. scan.write_offset)` — including any entries in
        //    `[sb.head_offset .. head_offset)` that `prune_floor` is about to drop, because on-disk
        //    `sb` still points to `sb.head_offset` until Barrier 2 completes!), zero any torn tail
        //    page (strictly respecting `sb.head_offset`) and any unsynced out-of-order orphans,
        //    ensure `scan.write_offset` holds a clean zero terminator sentinel, and `sync_all()`.
        //    NEVER overwrite the active on-disk superblock `sb` in place before Barrier 2, because
        //    when `alt_corrupt == true` (or when the alternate slot's `head_offset` was recycled
        //    after wraparound) a power cut tearing that 4 KiB write would destroy the sole valid
        //    superblock.
        // 2. Write `new_sb` (`generation = sb.generation + 1`) to the ALTERNATE superblock slot +
        //    `sync_all()` to repair any degraded slot and atomically persist any `prune_floor`
        //    compaction without ever risking the active slot.
        let ring_end = JOURNAL_DATA_OFFSET + sb.ring_capacity;
        if scan.next_seq > sb.head_seq {
            redirty_circular_arc(
                &old_file,
                sb.head_offset,
                scan.write_offset,
                sb.head_epoch,
                scan.cur_epoch,
                ring_end,
            )?;
        }
        if scan.truncated_tail_bytes > 0 {
            zero_torn_tail_in_ring(
                &old_file,
                scan.write_offset,
                sb.head_offset,
                scan.next_seq == sb.head_seq,
                ring_end,
                scan.truncated_tail_bytes,
            )?;
        } else {
            // Guarantee clean zeroed terminator sentinel at `scan.write_offset` so subsequent
            // clean reopens and read-only scrubs never see stale payload continuation pages.
            old_file
                .write_all_at(&ZERO_PAGE, scan.write_offset)
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
        }
        for &orphan_off in &scan.unsynced_orphan_offsets {
            old_file
                .write_all_at(&ZERO_PAGE, orphan_off)
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
        }
        // Barrier 1: Flush all re-dirtied records, torn-tail zeros, and orphan scrubs BEFORE
        // advancing the alternating superblock slot.
        old_file
            .sync_all()
            .map_err(|e| DbError::Io(IoError::Os(e)))?;

        // Barrier 2: Advance alternating superblock slot + `sync_all()`.
        let next_gen = sb
            .generation
            .checked_add(1)
            .ok_or_else(|| JournalError::CorruptHeader("superblock generation overflow".into()))?;
        let new_sb = Superblock {
            generation: next_gen,
            ring_capacity: sb.ring_capacity,
            base_block_number: base_number,
            base_block_hash: base_hash,
            head_offset,
            head_epoch,
            head_seq,
        };
        write_superblock_slot(&old_file, identity, new_sb)?;
        old_file
            .sync_all()
            .map_err(|e| DbError::Io(IoError::Os(e)))?;

        let payload_bytes: u64 = entries.iter().map(|e| e.entry.payload.len() as u64).sum();
        let recovered_entries = entries.len();
        let synced_seq = scan.next_seq.saturating_sub(1);

        Ok(Self {
            path: path.to_path_buf(),
            identity,
            read_only: false,
            tainted: AtomicBool::new(false),
            max_payload_bytes: AtomicU64::new(0),
            state: Mutex::new(JournalState {
                file: old_file,
                ring_capacity: sb.ring_capacity,
                sb_generation: next_gen,
                base_block_number: base_number,
                base_block_hash: base_hash,
                head_offset,
                head_epoch,
                head_seq,
                write_offset: scan.write_offset,
                cur_epoch: scan.cur_epoch,
                next_seq: scan.next_seq,
                synced_seq,
                entries,
                payload_bytes,
            }),
            appends: AtomicU64::new(0),
            rollbacks: AtomicU64::new(0),
            prunes: AtomicU64::new(0),
            wraps: AtomicU64::new(0),
            growths: AtomicU64::new(0),
            recovered_entries,
            truncated_tail_bytes: scan.truncated_tail_bytes,
            superblock_fallback_repaired: alt_corrupt,
        })
    }

    /// Open an existing `ethrexdb.dat.journal` sidecar strictly read-only (`O_RDONLY | O_NOFOLLOW`)
    /// under a non-blocking shared `flock(LOCK_SH | LOCK_NB)`. Never creates, modifies, or
    /// truncates.
    pub fn open_read_only(path: &Path, identity: JournalIdentity) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW_FLAGS)
            .open(path)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;

        lock_shared(&file).map_err(DbError::Io)?;
        verify_locked_inode_matches_path(&file, path)?;

        let file_len = file
            .metadata()
            .map_err(|e| DbError::Io(IoError::Os(e)))?
            .len();

        if file_len == 0 {
            return Err(JournalError::CorruptHeader("empty journal file".into()).into());
        }
        let (sb, alt_corrupt) = validate_superblocks(&file, file_len, identity, false)?;
        let scan = scan_ring_records(&file, identity, sb, false, true, None, None)?;

        let payload_bytes: u64 = scan
            .entries
            .iter()
            .map(|e| e.entry.payload.len() as u64)
            .sum();
        let recovered_entries = scan.entries.len();
        let synced_seq = scan.next_seq.saturating_sub(1);

        Ok(Self {
            path: path.to_path_buf(),
            identity,
            read_only: true,
            tainted: AtomicBool::new(false),
            max_payload_bytes: AtomicU64::new(0),
            state: Mutex::new(JournalState {
                file,
                ring_capacity: sb.ring_capacity,
                sb_generation: sb.generation,
                base_block_number: sb.base_block_number,
                base_block_hash: sb.base_block_hash,
                head_offset: sb.head_offset,
                head_epoch: sb.head_epoch,
                head_seq: sb.head_seq,
                write_offset: scan.write_offset,
                cur_epoch: scan.cur_epoch,
                next_seq: scan.next_seq,
                synced_seq,
                entries: scan.entries,
                payload_bytes,
            }),
            appends: AtomicU64::new(0),
            rollbacks: AtomicU64::new(0),
            prunes: AtomicU64::new(0),
            wraps: AtomicU64::new(0),
            growths: AtomicU64::new(0),
            recovered_entries,
            truncated_tail_bytes: scan.truncated_tail_bytes,
            superblock_fallback_repaired: alt_corrupt,
        })
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn identity(&self) -> JournalIdentity {
        self.identity
    }

    #[inline]
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    #[inline]
    pub fn is_tainted(&self) -> bool {
        self.tainted.load(Ordering::Acquire)
    }

    /// Configure an optional in-memory payload byte cap (`0` = unlimited). When non-zero,
    /// `append_block*` fails closed with [`JournalError::CapacityExceeded`] before writing to
    /// disk once retained unpruned payloads would exceed `limit`.
    #[inline]
    pub fn set_max_payload_bytes(&self, limit: u64) {
        self.max_payload_bytes.store(limit, Ordering::Release);
    }

    /// Return the configured in-memory payload byte cap (`0` = unlimited).
    #[inline]
    pub fn max_payload_bytes(&self) -> u64 {
        self.max_payload_bytes.load(Ordering::Acquire)
    }

    /// Return the current superblock `base_block_number`.
    #[inline]
    pub fn base_block_number(&self) -> u64 {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.base_block_number
    }

    /// Mark this writer fail-closed tainted (used by `EthrexStateStore` when `Database` already
    /// mutated and a subsequent journal append/rollback failed).
    #[inline]
    pub(crate) fn mark_tainted(&self) {
        self.tainted.store(true, Ordering::Release);
    }

    fn check_writable(&self) -> Result<()> {
        if self.read_only {
            return Err(JournalError::ReadOnly.into());
        }
        if self.tainted.load(Ordering::Acquire) {
            return Err(JournalError::Tainted.into());
        }
        Ok(())
    }

    /// Verify that `block` lies on this journal's exact canonical lineage (matching either the
    /// superblock base `(base_block_number, base_block_hash)` or an active entry at `block.number`).
    pub fn verify_lineage(&self, block: BlockId) -> Result<()> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        verify_lineage_inner(&st, block)
    }

    /// Pre-validate that appending `(block_number, parent_hash, payload_len)` will satisfy
    /// writability, taint, size, RAM payload cap, and strict chain-continuity invariants *before*
    /// mutating `Database`.
    pub fn validate_next_block(
        &self,
        block_number: u64,
        parent_hash: H256,
        payload_len: usize,
    ) -> Result<()> {
        self.check_writable()?;
        if payload_len > MAX_JOURNAL_PAYLOAD_LEN {
            return Err(JournalError::PayloadTooLarge { len: payload_len }.into());
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let limit = self.max_payload_bytes.load(Ordering::Acquire);
        if limit > 0
            && st
                .payload_bytes
                .saturating_add(payload_len as u64)
                > limit
        {
            return Err(JournalError::CapacityExceeded {
                current: st.payload_bytes,
                limit,
            }
            .into());
        }
        check_next_block_continuity(
            &st.entries,
            st.base_block_number,
            st.base_block_hash,
            block_number,
            parent_hash,
        )
    }

    /// Pre-validate a rollback target against active journal entries *before* mutating `Database`.
    pub fn validate_rollback_target(&self, target_head: BlockId) -> Result<bool> {
        self.check_writable()?;
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let new_len = compute_rollback_len(
            &st.entries,
            st.base_block_number,
            st.base_block_hash,
            target_head,
        )?;
        Ok(new_len < st.entries.len())
    }

    /// Append a sequenced/committed L2 block payload to the pre-zeroed circular ring and
    /// immediately call `fdatasync` (`sync_data`) so the entry survives `SIGKILL` and power loss
    /// before a soft confirmation is returned to callers.
    pub fn append_block(&self, block: BlockId, parent_hash: H256, payload: &[u8]) -> Result<()> {
        self.append_block_inner(block, parent_hash, payload, None, true)
    }

    /// Zero-copy variant of [`BlockJournal::append_block`] for callers already owning a [`Bytes`]
    /// buffer.
    pub fn append_block_bytes(
        &self,
        block: BlockId,
        parent_hash: H256,
        payload: Bytes,
    ) -> Result<()> {
        let len = payload.len();
        if len > MAX_JOURNAL_PAYLOAD_LEN {
            return Err(JournalError::PayloadTooLarge { len }.into());
        }
        let slice_copy = payload.clone();
        self.append_block_inner(block, parent_hash, &slice_copy, Some(payload), true)
    }

    /// Append a block payload without syncing immediately. Call [`BlockJournal::sync`] before
    /// acknowledging durability to external callers.
    pub fn append_block_nosync(
        &self,
        block: BlockId,
        parent_hash: H256,
        payload: &[u8],
    ) -> Result<()> {
        self.append_block_inner(block, parent_hash, payload, None, false)
    }

    /// Zero-copy non-syncing variant of [`BlockJournal::append_block_bytes`].
    pub fn append_block_bytes_nosync(
        &self,
        block: BlockId,
        parent_hash: H256,
        payload: Bytes,
    ) -> Result<()> {
        let len = payload.len();
        if len > MAX_JOURNAL_PAYLOAD_LEN {
            return Err(JournalError::PayloadTooLarge { len }.into());
        }
        let slice_copy = payload.clone();
        self.append_block_inner(block, parent_hash, &slice_copy, Some(payload), false)
    }

    /// Ensure `[st.write_offset .. st.write_offset + rec_len)` is a safe, non-overlapping 4 KiB-
    /// aligned slot preserving Invariant R1 (`cur_epoch <= head_epoch + 1`) and Invariant R2
    /// (`>= 1` free 4 KiB guard page before `head_offset` whenever non-empty).
    ///
    /// Performs one of:
    /// 1. Fast path: slot already fits in place (0 extra I/O).
    /// 2. Circular wrap: writes a synced 4 KiB `RECORD_KIND_WRAP` barrier at `write_offset` and
    ///    advances to `(JOURNAL_DATA_OFFSET, cur_epoch + 1, next_seq + 1)`.
    /// 3. Empty-ring head reset: when the ring is completely empty (`next_seq == head_seq`) and
    ///    `rec_len + 4096 <= ring_capacity` but straddles `ring_end`, flips the alternating
    ///    superblock to `head_offset = JOURNAL_DATA_OFFSET` with `epoch + 1`.
    /// 4. Atomic ring growth: builds a larger pre-zeroed ring via `.tmp` + `flock` + `sync_all` +
    ///    `rename` + `sync_parent_dir`.
    fn ensure_ring_space(&self, st: &mut JournalState, rec_len: u64) -> Result<()> {
        let ring_end = st.ring_end();
        debug_assert_eq!(rec_len % JOURNAL_ALIGN as u64, 0);
        debug_assert!(st.cur_epoch == st.head_epoch || st.cur_epoch == st.head_epoch + 1);

        if st.cur_epoch == st.head_epoch {
            // Not wrapped yet: active region is `[head_offset .. write_offset)`.
            let fits_in_tail = st
                .write_offset
                .checked_add(rec_len)
                .is_some_and(|end| end < ring_end || (end == ring_end && st.head_offset > JOURNAL_DATA_OFFSET));
            if fits_in_tail {
                return Ok(());
            }

            // Doesn't fit before `ring_end`. Check if we can wrap cleanly to `JOURNAL_DATA_OFFSET`
            // leaving at least one 4 KiB guard page before `head_offset`.
            if !st.ring_is_empty()
                && JOURNAL_DATA_OFFSET
                    .checked_add(rec_len)
                    .and_then(|v| v.checked_add(JOURNAL_ALIGN as u64))
                    .is_some_and(|end_with_guard| end_with_guard <= st.head_offset)
            {
                let wrap_hdr =
                    encode_wrap_record(self.identity, st.cur_epoch, st.next_seq, st.synced_seq);
                let wrap_off = st.write_offset;
                if let Err(err) =
                    write_aligned_record_at(&st.file, wrap_off, ring_end, &wrap_hdr, &[], Some(JOURNAL_DATA_OFFSET))
                {
                    if st.file.write_all_at(&ZERO_PAGE, wrap_off).is_err()
                        || st.file.sync_all().is_err()
                    {
                        self.tainted.store(true, Ordering::Release);
                    }
                    return Err(DbError::Io(IoError::Os(err)));
                }
                // Sync the `WRAP` barrier BEFORE writing at `JOURNAL_DATA_OFFSET` so an out-of-
                // order disk writeback on power loss can NEVER persist the wrapped record without
                // `WRAP` (which would otherwise trip mid-log bit-rot detection).
                if let Err(err) = st.file.sync_data() {
                    self.tainted.store(true, Ordering::Release);
                    return Err(DbError::Io(IoError::Os(err)));
                }
                let wrap_seq = st.next_seq;
                st.write_offset = JOURNAL_DATA_OFFSET;
                st.cur_epoch = st.cur_epoch.checked_add(1).ok_or_else(|| {
                    JournalError::CorruptHeader("journal epoch overflow".into())
                })?;
                st.next_seq = wrap_seq.checked_add(1).ok_or_else(|| {
                    JournalError::CorruptHeader("journal sequence overflow".into())
                })?;
                st.synced_seq = wrap_seq;
                self.wraps.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }

            // Empty ring that doesn't fit in `[head_offset .. ring_end)` but DOES fit in the ring
            // starting at `JOURNAL_DATA_OFFSET`: write a clean zero sentinel at `JOURNAL_DATA_OFFSET`
            // and flip superblock head to `JOURNAL_DATA_OFFSET`!
            if st.ring_is_empty()
                && rec_len
                    .checked_add(JOURNAL_ALIGN as u64)
                    .is_some_and(|need| need <= st.ring_capacity)
            {
                let next_epoch = st.cur_epoch.checked_add(1).ok_or_else(|| {
                    JournalError::CorruptHeader("journal epoch overflow".into())
                })?;
                let next_gen = st.sb_generation.checked_add(1).ok_or_else(|| {
                    JournalError::CorruptHeader("superblock generation overflow".into())
                })?;
                let new_sb = Superblock {
                    generation: next_gen,
                    ring_capacity: st.ring_capacity,
                    base_block_number: st.base_block_number,
                    base_block_hash: st.base_block_hash,
                    head_offset: JOURNAL_DATA_OFFSET,
                    head_epoch: next_epoch,
                    head_seq: st.next_seq,
                };
                if let Err(err) = st.file.write_all_at(&ZERO_PAGE, JOURNAL_DATA_OFFSET) {
                    self.tainted.store(true, Ordering::Release);
                    return Err(DbError::Io(IoError::Os(err)));
                }
                if let Err(err) = write_superblock_slot(&st.file, self.identity, new_sb) {
                    self.tainted.store(true, Ordering::Release);
                    return Err(err);
                }
                if let Err(err) = st.file.sync_data() {
                    self.tainted.store(true, Ordering::Release);
                    return Err(DbError::Io(IoError::Os(err)));
                }
                st.sb_generation = next_gen;
                st.head_offset = JOURNAL_DATA_OFFSET;
                st.head_epoch = next_epoch;
                st.write_offset = JOURNAL_DATA_OFFSET;
                st.cur_epoch = next_epoch;
                st.synced_seq = st.next_seq.saturating_sub(1);
                self.wraps.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
        } else {
            // Already wrapped (`cur_epoch == head_epoch + 1`): free gap is `[write_offset .. head_offset)`
            // keeping at least one 4 KiB guard page before `head_offset`.
            if st
                .write_offset
                .checked_add(rec_len)
                .and_then(|v| v.checked_add(JOURNAL_ALIGN as u64))
                .is_some_and(|end_with_guard| end_with_guard <= st.head_offset)
            {
                return Ok(());
            }
        }

        // Ring is genuinely full -> grow atomically via `<path>.tmp`.
        self.grow_ring_locked(st, rec_len)
    }

    fn grow_ring_locked(&self, st: &mut JournalState, incoming_rec_len: u64) -> Result<()> {
        let active_aligned_bytes: u64 = st.entries.iter().map(|e| e.aligned_len).sum();
        let min_needed = active_aligned_bytes
            .saturating_add(incoming_rec_len)
            .saturating_add(JOURNAL_ALIGN as u64);
        if min_needed > MAX_JOURNAL_RING_CAPACITY {
            return Err(JournalError::CapacityExceeded {
                current: active_aligned_bytes,
                limit: MAX_JOURNAL_RING_CAPACITY,
            }
            .into());
        }
        let target_cap = st
            .ring_capacity
            .saturating_mul(2)
            .max(min_needed.saturating_mul(2))
            .clamp(MIN_JOURNAL_RING_CAPACITY, MAX_JOURNAL_RING_CAPACITY);
        let new_capacity = align_up_4k_u64(target_cap).min(MAX_JOURNAL_RING_CAPACITY);

        // Keep superblock generation monotonic and epoch/seq monotonically increasing across growth.
        let new_sb_gen = st.sb_generation.checked_add(2).ok_or_else(|| {
            JournalError::CorruptHeader("superblock generation overflow".into())
        })?;
        let new_epoch = st.cur_epoch.checked_add(1).ok_or_else(|| {
            JournalError::CorruptHeader("journal epoch overflow".into())
        })?;
        let start_seq = st.next_seq;
        let sb = Superblock {
            generation: new_sb_gen,
            ring_capacity: new_capacity,
            base_block_number: st.base_block_number,
            base_block_hash: st.base_block_hash,
            head_offset: JOURNAL_DATA_OFFSET,
            head_epoch: new_epoch,
            head_seq: start_seq,
        };
        let active_plain: Vec<JournalEntry> = st.entries.iter().map(|e| e.entry.clone()).collect();

        match write_fresh_ring_file(&self.path, self.identity, sb, &active_plain) {
            Ok(fresh) => {
                let old_file = std::mem::replace(&mut st.file, fresh.file);
                let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
                drop(old_file);

                st.ring_capacity = new_capacity;
                st.sb_generation = new_sb_gen;
                st.head_offset = JOURNAL_DATA_OFFSET;
                st.head_epoch = new_epoch;
                st.head_seq = start_seq;
                st.write_offset = fresh.write_offset;
                st.cur_epoch = new_epoch;
                st.next_seq = fresh.next_seq;
                st.synced_seq = fresh.next_seq.saturating_sub(1);
                st.entries = fresh.stored;
                self.growths.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(GrowthError::PreRename(err)) => Err(err),
            Err(GrowthError::PostRename(post)) => {
                let old_file = std::mem::replace(&mut st.file, post.file);
                let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
                drop(old_file);
                st.ring_capacity = new_capacity;
                st.sb_generation = new_sb_gen;
                st.head_offset = JOURNAL_DATA_OFFSET;
                st.head_epoch = new_epoch;
                st.head_seq = start_seq;
                st.write_offset = post.write_offset;
                st.cur_epoch = new_epoch;
                st.next_seq = post.next_seq;
                st.entries = post.stored;
                self.tainted.store(true, Ordering::Release);
                Err(post.err)
            }
        }
    }

    /// Ensure all earlier unsynced records (`< rec_seq`) are flushed to media and recorded in
    /// `st.synced_seq` before writing a synced record at `rec_seq`, so the new record's header
    /// `synced_seq` watermark accurately protects prior durably-synced batches from being
    /// misclassified as unsynced orphans on future bit-rot.
    fn sync_prior_unsynced(&self, st: &mut JournalState, rec_seq: u64) -> Result<()> {
        let prev_seq = rec_seq.saturating_sub(1);
        if st.synced_seq < prev_seq {
            if let Err(err) = st.file.sync_data() {
                self.tainted.store(true, Ordering::Release);
                return Err(DbError::Io(IoError::Os(err)));
            }
            st.synced_seq = prev_seq;
        }
        Ok(())
    }

    fn append_block_inner(
        &self,
        block: BlockId,
        parent_hash: H256,
        payload: &[u8],
        owned_bytes: Option<Bytes>,
        sync: bool,
    ) -> Result<()> {
        self.check_writable()?;
        if payload.len() > MAX_JOURNAL_PAYLOAD_LEN {
            return Err(JournalError::PayloadTooLarge { len: payload.len() }.into());
        }

        // Prepare owned `Bytes` BEFORE acquiring `self.state` so mutex hold time excludes payload
        // allocation/copying.
        let payload_bytes = owned_bytes.unwrap_or_else(|| Bytes::copy_from_slice(payload));
        let rec_len = aligned_record_len(payload_bytes.len());

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        // Re-check taint under `self.state` so a concurrent thread cannot execute a write/fdatasync
        // after another thread's failed sync tainted this journal.
        self.check_writable()?;
        let limit = self.max_payload_bytes.load(Ordering::Acquire);
        if limit > 0
            && st
                .payload_bytes
                .saturating_add(payload_bytes.len() as u64)
                > limit
        {
            return Err(JournalError::CapacityExceeded {
                current: st.payload_bytes,
                limit,
            }
            .into());
        }
        check_next_block_continuity(
            &st.entries,
            st.base_block_number,
            st.base_block_hash,
            block.number,
            parent_hash,
        )?;

        self.ensure_ring_space(&mut st, rec_len)?;

        let start_off = st.write_offset;
        let ring_end = st.ring_end();
        let rec_epoch = st.cur_epoch;
        let rec_seq = st.next_seq;
        if sync {
            self.sync_prior_unsynced(&mut st, rec_seq)?;
        }
        let hdr = encode_block_header(
            self.identity,
            rec_epoch,
            rec_seq,
            st.synced_seq,
            block,
            parent_hash,
            &payload_bytes,
        );

        #[cfg(any(test, feature = "soundness-test-hooks"))]
        let mut fail_cleanup_injected = false;
        let write_res = {
            #[cfg(any(test, feature = "soundness-test-hooks"))]
            {
                if fault_hooks::take_if(fault_hooks::JournalFault::FailWritePartial) {
                    let _ = st.file.write_all_at(&hdr[..17], start_off);
                    Err(std::io::Error::other("injected partial write fault"))
                } else if fault_hooks::take_if(fault_hooks::JournalFault::FailWriteAndCleanup) {
                    let _ = st.file.write_all_at(&hdr[..17], start_off);
                    fail_cleanup_injected = true;
                    Err(std::io::Error::other("injected write+cleanup fault"))
                } else {
                    write_aligned_record_at(&st.file, start_off, ring_end, &hdr, &payload_bytes, None)
                }
            }
            #[cfg(not(any(test, feature = "soundness-test-hooks")))]
            {
                write_aligned_record_at(&st.file, start_off, ring_end, &hdr, &payload_bytes, None)
            }
        };
        if let Err(err) = write_res {
            // Scrub the partial header page back to clean zeros (NEVER `set_len` on a pre-zeroed
            // ring!). If cleanup fails, taint fail-closed.
            #[cfg(any(test, feature = "soundness-test-hooks"))]
            let cleanup_failed = fail_cleanup_injected
                || st.file.write_all_at(&ZERO_PAGE, start_off).is_err()
                || st.file.sync_all().is_err();
            #[cfg(not(any(test, feature = "soundness-test-hooks")))]
            let cleanup_failed = st.file.write_all_at(&ZERO_PAGE, start_off).is_err()
                || st.file.sync_all().is_err();
            if cleanup_failed {
                self.tainted.store(true, Ordering::Release);
            }
            return Err(DbError::Io(IoError::Os(err)));
        }

        if sync {
            let sync_res = {
                #[cfg(any(test, feature = "soundness-test-hooks"))]
                {
                    fault_hooks::run_before_sync_callback();
                    if fault_hooks::take_if(fault_hooks::JournalFault::FailSyncAppend) {
                        Err(std::io::Error::other("injected sync_data append fault"))
                    } else {
                        st.file.sync_data()
                    }
                }
                #[cfg(not(any(test, feature = "soundness-test-hooks")))]
                {
                    st.file.sync_data()
                }
            };
            if let Err(err) = sync_res {
                // Record bytes are already in the OS page cache at `start_off`; taint fail-closed
                // so subsequent appends cannot overwrite from a stale cursor.
                self.tainted.store(true, Ordering::Release);
                return Err(DbError::Io(IoError::Os(err)));
            }
        }

        let end_off = start_off + rec_len;
        if end_off == ring_end {
            st.write_offset = JOURNAL_DATA_OFFSET;
            st.cur_epoch = st.cur_epoch.saturating_add(1);
            self.wraps.fetch_add(1, Ordering::Relaxed);
        } else {
            st.write_offset = end_off;
        }
        st.next_seq = rec_seq.saturating_add(1);
        if sync {
            st.synced_seq = rec_seq;
        }
        st.payload_bytes += payload_bytes.len() as u64;
        st.entries.push(StoredEntry {
            entry: JournalEntry {
                block,
                parent_hash,
                payload: payload_bytes,
            },
            offset: start_off,
            aligned_len: rec_len,
            epoch: rec_epoch,
            seq: rec_seq,
        });
        drop(st);

        self.appends.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Flush and `sync_data()` all previously written un-synced journal records.
    pub fn sync(&self) -> Result<()> {
        self.check_writable()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.check_writable()?;
        if let Err(err) = st.file.sync_data() {
            self.tainted.store(true, Ordering::Release);
            return Err(DbError::Io(IoError::Os(err)));
        }
        st.synced_seq = st.next_seq.saturating_sub(1);
        Ok(())
    }

    /// Persist a synced 4 KiB `Rollback` marker truncating active journal entries back to
    /// `target_head` so rolled-back blocks can never resurrect after a subsequent crash.
    pub fn record_rollback(&self, target_head: BlockId) -> Result<()> {
        self.check_writable()?;

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.check_writable()?;
        let new_len = compute_rollback_len(
            &st.entries,
            st.base_block_number,
            st.base_block_hash,
            target_head,
        )?;
        if new_len == st.entries.len() {
            // Target is already the current tip: idempotent no-op without writing a redundant marker.
            return Ok(());
        }

        let rec_len = aligned_record_len(0);
        self.ensure_ring_space(&mut st, rec_len)?;

        let start_off = st.write_offset;
        let ring_end = st.ring_end();
        let rec_epoch = st.cur_epoch;
        let rec_seq = st.next_seq;
        self.sync_prior_unsynced(&mut st, rec_seq)?;
        let hdr = encode_rollback_record(self.identity, rec_epoch, rec_seq, st.synced_seq, target_head);

        if let Err(err) = write_aligned_record_at(&st.file, start_off, ring_end, &hdr, &[], None) {
            if st.file.write_all_at(&ZERO_PAGE, start_off).is_err() || st.file.sync_all().is_err() {
                self.tainted.store(true, Ordering::Release);
            }
            return Err(DbError::Io(IoError::Os(err)));
        }
        let sync_res = {
            #[cfg(any(test, feature = "soundness-test-hooks"))]
            {
                if fault_hooks::take_if(fault_hooks::JournalFault::FailSyncRollback) {
                    Err(std::io::Error::other("injected sync_data rollback fault"))
                } else {
                    st.file.sync_data()
                }
            }
            #[cfg(not(any(test, feature = "soundness-test-hooks")))]
            {
                st.file.sync_data()
            }
        };
        if let Err(err) = sync_res {
            self.tainted.store(true, Ordering::Release);
            return Err(DbError::Io(IoError::Os(err)));
        }

        let end_off = start_off + rec_len;
        if end_off == st.ring_end() {
            st.write_offset = JOURNAL_DATA_OFFSET;
            st.cur_epoch = st.cur_epoch.saturating_add(1);
            self.wraps.fetch_add(1, Ordering::Relaxed);
        } else {
            st.write_offset = end_off;
        }
        st.next_seq = rec_seq.saturating_add(1);
        st.synced_seq = rec_seq;
        let dropped_bytes: u64 = st
            .entries
            .drain(new_len..)
            .map(|e| e.entry.payload.len() as u64)
            .sum();
        st.payload_bytes = st.payload_bytes.saturating_sub(dropped_bytes);
        drop(st);

        self.rollbacks.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Return the exact ordered suffix of journaled blocks that are newer than `durable` and must
    /// be replayed on startup after a crash to achieve zero data loss.
    pub fn pending_replay_after(&self, durable: BlockId) -> Result<Vec<JournalEntry>> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        verify_lineage_inner(&st, durable)?;

        let mut out = Vec::new();
        let mut prev_num = durable.number;
        let mut prev_hash = durable.hash;

        for stored in &st.entries {
            let entry = &stored.entry;
            if entry.block.number <= durable.number {
                continue;
            }
            let Some(expected_num) = prev_num.checked_add(1) else {
                return Err(JournalError::ContinuityError {
                    expected_number: prev_num,
                    expected_hash: prev_hash,
                    got_number: entry.block.number,
                    got_parent: entry.parent_hash,
                }
                .into());
            };
            if entry.block.number != expected_num || entry.parent_hash != prev_hash {
                return Err(JournalError::ContinuityError {
                    expected_number: prev_num,
                    expected_hash: prev_hash,
                    got_number: entry.block.number,
                    got_parent: entry.parent_hash,
                }
                .into());
            }
            prev_num = entry.block.number;
            prev_hash = entry.block.hash;
            out.push(entry.clone());
        }

        Ok(out)
    }

    /// Advance the journal base to `durable` in **O(1)** time by writing a single alternating
    /// 4 KiB superblock slot + `sync_data()`, reclaiming all pruned ring space for circular reuse
    /// with zero payload copying and zero `.tmp`/`rename`.
    ///
    /// Fails closed if `durable` violates lineage (`BaseAheadOfDurable`, `JournalBehindDatabase`,
    /// or `ForkMismatch`). Returns the number of pruned active entries.
    pub fn prune_through(&self, durable: BlockId) -> Result<usize> {
        self.check_writable()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.check_writable()?;

        // Strictly verify lineage (`base <= durable <= head` and exact hash match).
        verify_lineage_inner(&st, durable)?;

        let prune_count = st
            .entries
            .iter()
            .take_while(|e| e.entry.block.number <= durable.number)
            .count();

        let (new_head_offset, new_head_epoch, new_head_seq) =
            if let Some(first) = st.entries.get(prune_count) {
                (first.offset, first.epoch, first.seq)
            } else {
                (st.write_offset, st.cur_epoch, st.next_seq)
            };

        // Skip redundant I/O if neither base nor head pointer would advance.
        if prune_count == 0
            && st.base_block_number == durable.number
            && st.head_offset == new_head_offset
            && st.head_epoch == new_head_epoch
            && st.head_seq == new_head_seq
        {
            return Ok(0);
        }

        let next_gen = st.sb_generation.checked_add(1).ok_or_else(|| {
            JournalError::CorruptHeader("superblock generation overflow".into())
        })?;
        let new_sb = Superblock {
            generation: next_gen,
            ring_capacity: st.ring_capacity,
            base_block_number: durable.number,
            base_block_hash: durable.hash,
            head_offset: new_head_offset,
            head_epoch: new_head_epoch,
            head_seq: new_head_seq,
        };

        if let Err(err) = write_superblock_slot(&st.file, self.identity, new_sb) {
            self.tainted.store(true, Ordering::Release);
            return Err(err);
        }
        let sync_res = {
            #[cfg(any(test, feature = "soundness-test-hooks"))]
            {
                if fault_hooks::take_if(fault_hooks::JournalFault::FailSyncSuperblock) {
                    Err(std::io::Error::other("injected sync_data superblock fault"))
                } else {
                    st.file.sync_data()
                }
            }
            #[cfg(not(any(test, feature = "soundness-test-hooks")))]
            {
                st.file.sync_data()
            }
        };
        if let Err(err) = sync_res {
            self.tainted.store(true, Ordering::Release);
            return Err(DbError::Io(IoError::Os(err)));
        }

        let dropped_bytes: u64 = st
            .entries
            .drain(..prune_count)
            .map(|e| e.entry.payload.len() as u64)
            .sum();
        st.payload_bytes = st.payload_bytes.saturating_sub(dropped_bytes);
        st.sb_generation = next_gen;
        st.base_block_number = durable.number;
        st.base_block_hash = durable.hash;
        st.head_offset = new_head_offset;
        st.head_epoch = new_head_epoch;
        st.head_seq = new_head_seq;
        st.synced_seq = st.next_seq.saturating_sub(1);
        drop(st);

        self.prunes.fetch_add(1, Ordering::Relaxed);
        Ok(prune_count)
    }

    /// Return a cloned snapshot of all currently active journal entries in ascending block order.
    pub fn entries(&self) -> Vec<JournalEntry> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.entries.iter().map(|e| e.entry.clone()).collect()
    }

    /// Return the latest active journaled [`BlockId`], if any.
    pub fn head(&self) -> Option<BlockId> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.entries.last().map(|e| e.entry.block)
    }

    /// Return the highest block number covered by this journal (`entries.last()` or `base_block_number`).
    pub(crate) fn head_number(&self) -> u64 {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.head_number()
    }

    /// Return live journal statistics.
    pub fn stats(&self) -> BlockJournalStats {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        BlockJournalStats {
            base_block_number: st.base_block_number,
            base_block_hash: st.base_block_hash,
            entries: st.entries.len(),
            payload_bytes: st.payload_bytes,
            file_bytes: JOURNAL_DATA_OFFSET + st.ring_capacity,
            ring_capacity: st.ring_capacity,
            head_offset: st.head_offset,
            write_offset: st.write_offset,
            cur_epoch: st.cur_epoch,
            appends: self.appends.load(Ordering::Relaxed),
            rollbacks: self.rollbacks.load(Ordering::Relaxed),
            prunes: self.prunes.load(Ordering::Relaxed),
            wraps: self.wraps.load(Ordering::Relaxed),
            growths: self.growths.load(Ordering::Relaxed),
            recovered_entries: self.recovered_entries,
            truncated_tail_bytes: self.truncated_tail_bytes,
            superblock_fallback_repaired: self.superblock_fallback_repaired,
        }
    }

    /// Strictly verify both 4 KiB superblock slots and every active record's keyed MAC + CRC32C
    /// directly from the locked file inode using positional `pread(2)` (`FileExt::read_at`) on a
    /// cloned fd, so scrubbing holds `self.state` only long enough to capture a consistent snapshot
    /// watermark and never stalls concurrent L2 commits.
    ///
    /// Note: Because `pread(2)` reads through the OS page cache, operators scheduling periodic
    /// cold-media scrubs should drop page cache or verify a separate read-only handle on raw media.
    pub fn scrub(&self) -> Result<JournalScrubReport> {
        const MAX_SCRUB_RETRIES: usize = 8;
        for attempt in 0..MAX_SCRUB_RETRIES {
            let (cloned_file, file_len, snap_sb_gen, snap_head_seq, snap_next_seq) = {
                let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let file_len = st
                    .file
                    .metadata()
                    .map_err(|e| DbError::Io(IoError::Os(e)))?
                    .len();
                let cloned = st
                    .file
                    .try_clone()
                    .map_err(|e| DbError::Io(IoError::Os(e)))?;
                (cloned, file_len, st.sb_generation, st.head_seq, st.next_seq)
            };

            let stop_at_seq = (!self.read_only).then_some(snap_next_seq);
            let sb_res = validate_superblocks(&cloned_file, file_len, self.identity, true);
            let res = match sb_res {
                Ok((sb, _)) => {
                    if !self.read_only
                        && (sb.generation != snap_sb_gen || sb.head_seq != snap_head_seq)
                    {
                        // Concurrent `prune_through` advanced the superblock after our snapshot
                        // (so `sb.head_seq` could even exceed `snap_next_seq`, which would make
                        // `scan_ring_records` exit after 0 iterations!). Retry if `self.state`
                        // genuinely moved; otherwise fail closed on on-disk superblock tampering.
                        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        let state_moved = st.sb_generation != snap_sb_gen
                            || st.head_seq != snap_head_seq
                            || (JOURNAL_DATA_OFFSET + st.ring_capacity) != file_len;
                        drop(st);
                        if state_moved {
                            if attempt + 1 < MAX_SCRUB_RETRIES {
                                continue;
                            }
                            return Err(DbError::Io(IoError::Os(std::io::Error::new(
                                std::io::ErrorKind::Interrupted,
                                "block journal ring mutated concurrently during scrub",
                            ))));
                        }
                        return Err(JournalError::CorruptHeader(format!(
                            "on-disk superblock (gen {}, head_seq {}) diverged from live state (gen {}, head_seq {})",
                            sb.generation, sb.head_seq, snap_sb_gen, snap_head_seq
                        ))
                        .into());
                    }
                    scan_ring_records(
                        &cloned_file,
                        self.identity,
                        sb,
                        true,
                        false,
                        None,
                        stop_at_seq,
                    )
                    .and_then(|scan| {
                        if self.read_only && scan.next_seq < snap_next_seq {
                            return Err(JournalError::CorruptRecord {
                                offset: scan.write_offset,
                                reason: format!(
                                    "missing committed record seq {} (expected through {})",
                                    scan.next_seq, snap_next_seq
                                ),
                            }
                            .into());
                        }
                        Ok(JournalScrubReport {
                            records_verified: scan.records_seen,
                            active_entries: scan.entries.len(),
                            bytes_verified: scan.bytes_verified,
                            file_len,
                        })
                    })
                }
                Err(err) => Err(err),
            };

            match res {
                Ok(report) => return Ok(report),
                Err(err) if !self.read_only && attempt + 1 < MAX_SCRUB_RETRIES => {
                    // Check whether a concurrent prune/wrap/growth moved the ring while we ran
                    // lock-free; if NOT, this is genuine on-disk corruption -> fail closed!
                    let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    let state_moved = st.sb_generation != snap_sb_gen
                        || st.head_seq != snap_head_seq
                        || (JOURNAL_DATA_OFFSET + st.ring_capacity) != file_len;
                    drop(st);
                    if state_moved {
                        continue;
                    }
                    return Err(err);
                }
                Err(err) => return Err(err),
            }
        }
        unreachable!("loop returns on final attempt")
    }
}

impl Drop for BlockJournal {
    fn drop(&mut self) {
        if let Ok(st) = self.state.get_mut() {
            let _ = rustix::fs::flock(&st.file, rustix::fs::FlockOperation::Unlock);
        }
    }
}

/// Abstract positional reader used by superblock/ring validation so both `File` (`pread(2)`) and
/// deterministic fault-injection unit tests share the exact same verification code path.
trait PositionedRead {
    fn read_exact_at_pos(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()>;
}

impl PositionedRead for File {
    #[inline]
    fn read_exact_at_pos(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        self.read_exact_at(buf, offset)
    }
}

struct FreshRingResult {
    file: File,
    stored: Vec<StoredEntry>,
    write_offset: u64,
    next_seq: u64,
}

enum GrowthError {
    PreRename(DbError),
    PostRename(Box<GrowthPostRenameError>),
}

struct GrowthPostRenameError {
    file: File,
    stored: Vec<StoredEntry>,
    write_offset: u64,
    next_seq: u64,
    err: DbError,
}

/// Create a brand-new pre-zeroed circular ring file at `<path>.tmp` (`O_CREAT|O_EXCL|O_NOFOLLOW`,
/// `0o600`), acquire exclusive `flock`, write BOTH valid superblocks (`generation - 1` and
/// `generation`), pack `entries` contiguously from `JOURNAL_DATA_OFFSET`, pre-zero the entire
/// remaining ring with real zero buffers (never `fallocate`), `sync_all`, atomic `rename`, and
/// `sync_parent_dir`.
fn write_fresh_ring_file(
    path: &Path,
    identity: JournalIdentity,
    sb: Superblock,
    entries: &[JournalEntry],
) -> std::result::Result<FreshRingResult, GrowthError> {
    let tmp_path = temp_path_for(path);
    let _ = std::fs::remove_file(&tmp_path);
    let mut tmp_file = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .mode(JOURNAL_FILE_MODE)
        .custom_flags(O_NOFOLLOW_FLAGS)
        .open(&tmp_path)
        .map_err(|e| GrowthError::PreRename(DbError::Io(IoError::Os(e))))?;

    if let Err(err) = lock_exclusive(&tmp_file) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(GrowthError::PreRename(DbError::Io(err)));
    }

    let backup_sb = Superblock {
        generation: sb.generation - 1,
        ..sb
    };
    let (slot0_sb, slot1_sb) = if (sb.generation & 1) == 0 {
        (sb, backup_sb)
    } else {
        (backup_sb, sb)
    };
    let slot0_bytes = encode_superblock(identity, slot0_sb);
    let slot1_bytes = encode_superblock(identity, slot1_sb);

    let mut stored = Vec::with_capacity(entries.len());
    let mut cursor = JOURNAL_DATA_OFFSET;
    let mut next_seq = sb.head_seq;
    let ring_end = JOURNAL_DATA_OFFSET + sb.ring_capacity;

    let write_res: std::io::Result<()> = (|| {
        tmp_file.write_all(&slot0_bytes)?;
        tmp_file.write_all(&slot1_bytes)?;
        for entry in entries {
            let rec_len = aligned_record_len(entry.payload.len());
            let hdr = encode_block_header(
                identity,
                sb.head_epoch,
                next_seq,
                next_seq.saturating_sub(1),
                entry.block,
                entry.parent_hash,
                &entry.payload,
            );
            write_aligned_record_stream(&mut tmp_file, &hdr, &entry.payload)?;
            stored.push(StoredEntry {
                entry: entry.clone(),
                offset: cursor,
                aligned_len: rec_len,
                epoch: sb.head_epoch,
                seq: next_seq,
            });
            cursor += rec_len;
            next_seq = next_seq
                .checked_add(1)
                .ok_or_else(|| std::io::Error::other("journal sequence overflow"))?;
        }
        // Pre-zero the remaining ring bytes with REAL writes so Linux `ext4` allocates initialized
        // extents (avoiding unwritten-extent `jbd2` stalls on every subsequent `fdatasync`).
        let mut rem = ring_end.saturating_sub(cursor);
        let zero_chunk = vec![0u8; PREZERO_CHUNK_LEN];
        while rem > 0 {
            let n = (rem as usize).min(PREZERO_CHUNK_LEN);
            tmp_file.write_all(&zero_chunk[..n])?;
            rem -= n as u64;
        }
        tmp_file.sync_all()
    })();

    if let Err(err) = write_res {
        let _ = rustix::fs::flock(&tmp_file, rustix::fs::FlockOperation::Unlock);
        drop(tmp_file);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(GrowthError::PreRename(DbError::Io(IoError::Os(err))));
    }

    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = rustix::fs::flock(&tmp_file, rustix::fs::FlockOperation::Unlock);
        drop(tmp_file);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(GrowthError::PreRename(DbError::Io(IoError::Os(err))));
    }

    let dir_sync_res = {
        #[cfg(any(test, feature = "soundness-test-hooks"))]
        {
            if fault_hooks::take_if(fault_hooks::JournalFault::FailPostRenameDirSync) {
                Err(IoError::Os(std::io::Error::other(
                    "injected post-rename dir sync fault",
                )))
            } else {
                sync_parent_dir(path)
            }
        }
        #[cfg(not(any(test, feature = "soundness-test-hooks")))]
        {
            sync_parent_dir(path)
        }
    };
    if let Err(err) = dir_sync_res {
        return Err(GrowthError::PostRename(Box::new(GrowthPostRenameError {
            file: tmp_file,
            stored,
            write_offset: cursor,
            next_seq,
            err: DbError::Io(err),
        })));
    }

    Ok(FreshRingResult {
        file: tmp_file,
        stored,
        write_offset: cursor,
        next_seq,
    })
}

fn temp_path_for(path: &Path) -> PathBuf {
    let mut os: OsString = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

/// Verify that the already-`flock`'d file descriptor still refers to the live non-symlink inode at
/// `path`, closing the classic POSIX `flock` + `rename` race during ring growth.
fn verify_locked_inode_matches_path(file: &File, path: &Path) -> Result<()> {
    let fd_meta = file.metadata().map_err(|e| DbError::Io(IoError::Os(e)))?;
    let Ok(path_meta) = std::fs::symlink_metadata(path) else {
        let _ = rustix::fs::flock(file, rustix::fs::FlockOperation::Unlock);
        return Err(DbError::Io(IoError::FileLocked));
    };
    if !path_meta.is_file() || fd_meta.dev() != path_meta.dev() || fd_meta.ino() != path_meta.ino()
    {
        let _ = rustix::fs::flock(file, rustix::fs::FlockOperation::Unlock);
        return Err(DbError::Io(IoError::FileLocked));
    }
    Ok(())
}

/// Write a 4 KiB-aligned zero-padded record sequentially during fresh ring creation/growth.
fn write_aligned_record_stream(
    file: &mut File,
    hdr: &[u8; RECORD_HEADER_LEN],
    payload: &[u8],
) -> std::io::Result<()> {
    let total = RECORD_HEADER_LEN + payload.len();
    let aligned = aligned_record_len(payload.len()) as usize;
    let pad = aligned - total;
    file.write_all(hdr)?;
    if !payload.is_empty() {
        file.write_all(payload)?;
    }
    if pad > 0 {
        file.write_all(&ZERO_PAGE[..pad])?;
    }
    Ok(())
}

/// Write a 4 KiB-aligned, zero-padded record at `offset` PLUS a clean 4 KiB zeroed terminator
/// sentinel at the immediately following ring slot (`sentinel_override` for `WRAP` ->
/// `JOURNAL_DATA_OFFSET`, else `(offset + aligned_len)` wrapping to `JOURNAL_DATA_OFFSET` at
/// `ring_end`) via positional `pwrite(2)` with zero heap allocation.
///
/// Because Invariant R2 guarantees a free guard slot after every record, the zeroed terminator
/// never touches live entries and ensures recycled rings never confuse old multi-page payload
/// continuation pages with torn tails or corruption.
fn write_aligned_record_at(
    file: &File,
    offset: u64,
    ring_end: u64,
    hdr: &[u8; RECORD_HEADER_LEN],
    payload: &[u8],
    sentinel_override: Option<u64>,
) -> std::io::Result<()> {
    debug_assert_eq!(offset % JOURNAL_ALIGN as u64, 0);
    let total = RECORD_HEADER_LEN + payload.len();
    let rec_len = aligned_record_len(payload.len());
    let next_sentinel_off = sentinel_override.unwrap_or_else(|| {
        let end = offset + rec_len;
        if end == ring_end {
            JOURNAL_DATA_OFFSET
        } else {
            end
        }
    });

    if total <= JOURNAL_ALIGN && next_sentinel_off == offset + JOURNAL_ALIGN as u64 {
        // Common L2 fast path (payload <= 3,944 B, Rollback, non-wrapping): write record + zero
        // terminator sentinel in ONE single contiguous 8 KiB `pwrite` syscall (zero heap alloc)!
        let mut two_pages = [0u8; JOURNAL_ALIGN * 2];
        two_pages[..RECORD_HEADER_LEN].copy_from_slice(hdr);
        two_pages[RECORD_HEADER_LEN..total].copy_from_slice(payload);
        return file.write_all_at(&two_pages, offset);
    }

    if total <= JOURNAL_ALIGN {
        let mut page = [0u8; JOURNAL_ALIGN];
        page[..RECORD_HEADER_LEN].copy_from_slice(hdr);
        page[RECORD_HEADER_LEN..total].copy_from_slice(payload);
        file.write_all_at(&page, offset)?;
        return file.write_all_at(&ZERO_PAGE, next_sentinel_off);
    }

    // Multi-page record: write first 4 KiB page `[hdr | payload_head]`, middle payload bytes
    // directly without extra copying, final zero-padded 4 KiB page, and zeroed terminator page.
    let first_pay_len = JOURNAL_ALIGN - RECORD_HEADER_LEN;
    let mut first_page = [0u8; JOURNAL_ALIGN];
    first_page[..RECORD_HEADER_LEN].copy_from_slice(hdr);
    first_page[RECORD_HEADER_LEN..].copy_from_slice(&payload[..first_pay_len]);
    file.write_all_at(&first_page, offset)?;

    let rem_pay = &payload[first_pay_len..];
    let full_mid_len = rem_pay.len() & !(JOURNAL_ALIGN - 1);
    let mut cur_off = offset + JOURNAL_ALIGN as u64;
    if full_mid_len > 0 {
        file.write_all_at(&rem_pay[..full_mid_len], cur_off)?;
        cur_off += full_mid_len as u64;
    }
    let tail = &rem_pay[full_mid_len..];
    if !tail.is_empty() {
        let mut last_page = [0u8; JOURNAL_ALIGN];
        last_page[..tail.len()].copy_from_slice(tail);
        file.write_all_at(&last_page, cur_off)?;
    }
    file.write_all_at(&ZERO_PAGE, next_sentinel_off)
}

/// Re-dirty every page in `[start .. end)` (non-wrapping span) via `pread` + `pwrite` so Linux
/// marks them dirty in page cache before `sync_all()`.
fn redirty_span(file: &File, start: u64, end: u64) -> Result<()> {
    if start >= end {
        return Ok(());
    }
    let mut buf = vec![0u8; 64 * 1024];
    let mut pos = start;
    while pos < end {
        let n = ((end - pos) as usize).min(buf.len());
        file.read_exact_at(&mut buf[..n], pos)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;
        file.write_all_at(&buf[..n], pos)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;
        pos += n as u64;
    }
    Ok(())
}

fn redirty_circular_arc(
    file: &File,
    head_offset: u64,
    write_offset: u64,
    head_epoch: u64,
    cur_epoch: u64,
    ring_end: u64,
) -> Result<()> {
    if cur_epoch == head_epoch {
        redirty_span(file, head_offset, write_offset)
    } else {
        redirty_span(file, head_offset, ring_end)?;
        redirty_span(file, JOURNAL_DATA_OFFSET, write_offset)
    }
}

/// Zero torn-tail page(s) starting at `write_offset`, strictly respecting `head_offset` so live
/// records are never touched.
fn zero_torn_tail_in_ring(
    file: &File,
    write_offset: u64,
    head_offset: u64,
    ring_empty: bool,
    ring_end: u64,
    torn_bytes: u64,
) -> Result<()> {
    let max_contiguous = if ring_empty || write_offset >= head_offset {
        ring_end - write_offset
    } else {
        head_offset.saturating_sub(write_offset)
    };
    let to_zero = align_up_4k_u64(torn_bytes).min(max_contiguous);
    let mut off = write_offset;
    let end = write_offset + to_zero;
    while off < end {
        file.write_all_at(&ZERO_PAGE, off)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;
        off += JOURNAL_ALIGN as u64;
    }
    Ok(())
}

fn check_lineage(
    base_block_number: u64,
    base_block_hash: H256,
    entries: &[StoredEntry],
    block: BlockId,
) -> Result<()> {
    let journal_head = entries
        .last()
        .map_or(base_block_number, |e| e.entry.block.number);
    if block.number < base_block_number {
        return Err(JournalError::BaseAheadOfDurable {
            base: base_block_number,
            durable: block.number,
        }
        .into());
    }
    if block.number == base_block_number {
        if block.hash != base_block_hash {
            return Err(JournalError::ForkMismatch {
                block_number: block.number,
                durable_hash: block.hash,
                journal_hash: base_block_hash,
            }
            .into());
        }
        return Ok(());
    }
    let offset = block.number - base_block_number - 1;
    let Ok(idx) = usize::try_from(offset) else {
        return Err(JournalError::JournalBehindDatabase {
            journal_head,
            db_block: block.number,
        }
        .into());
    };
    let Some(stored) = entries.get(idx) else {
        return Err(JournalError::JournalBehindDatabase {
            journal_head,
            db_block: block.number,
        }
        .into());
    };
    let entry = &stored.entry;
    if entry.block.number != block.number
        || entry.block.hash != block.hash
        || (block.state_root != H256::ZERO
            && entry.block.state_root != H256::ZERO
            && entry.block.state_root != block.state_root)
    {
        return Err(JournalError::ForkMismatch {
            block_number: block.number,
            durable_hash: block.hash,
            journal_hash: entry.block.hash,
        }
        .into());
    }
    Ok(())
}

fn verify_lineage_inner(st: &JournalState, block: BlockId) -> Result<()> {
    check_lineage(st.base_block_number, st.base_block_hash, &st.entries, block)
}

fn check_next_block_continuity(
    entries: &[StoredEntry],
    base_block_number: u64,
    base_block_hash: H256,
    block_number: u64,
    parent_hash: H256,
) -> Result<()> {
    let (expected_parent_num, expected_parent_hash) = match entries.last() {
        Some(tip) => (tip.entry.block.number, tip.entry.block.hash),
        None => (base_block_number, base_block_hash),
    };
    let Some(expected_num) = expected_parent_num.checked_add(1) else {
        return Err(JournalError::ContinuityError {
            expected_number: expected_parent_num,
            expected_hash: expected_parent_hash,
            got_number: block_number,
            got_parent: parent_hash,
        }
        .into());
    };
    if block_number == 0 || block_number != expected_num || parent_hash != expected_parent_hash {
        return Err(JournalError::ContinuityError {
            expected_number: expected_parent_num,
            expected_hash: expected_parent_hash,
            got_number: block_number,
            got_parent: parent_hash,
        }
        .into());
    }
    Ok(())
}

#[inline]
fn superblock_mac(identity: JournalIdentity, prefix_152: &[u8]) -> [u8; 8] {
    let mut preimage = [0u8; 11 + 16 + 32 + 152];
    preimage[0..11].copy_from_slice(SUPERBLOCK_MAC_DOMAIN);
    preimage[11..27].copy_from_slice(&identity.db_uuid);
    preimage[27..59].copy_from_slice(identity.genesis_hash.as_bytes());
    preimage[59..211].copy_from_slice(prefix_152);
    let digest = keccak256(&preimage);
    let mut mac = [0u8; 8];
    mac.copy_from_slice(&digest.as_bytes()[..8]);
    mac
}

fn encode_superblock(identity: JournalIdentity, sb: Superblock) -> [u8; SUPERBLOCK_LEN] {
    let mut buf = [0u8; SUPERBLOCK_LEN];
    buf[0..8].copy_from_slice(JOURNAL_MAGIC_V1);
    buf[8..12].copy_from_slice(&JOURNAL_VERSION_V1.to_le_bytes());
    // [12..16] flags = 0
    buf[16..32].copy_from_slice(&identity.db_uuid);
    buf[32..64].copy_from_slice(identity.genesis_hash.as_bytes());
    buf[64..72].copy_from_slice(&sb.generation.to_le_bytes());
    buf[72..80].copy_from_slice(&sb.ring_capacity.to_le_bytes());
    buf[80..88].copy_from_slice(&sb.base_block_number.to_le_bytes());
    buf[88..120].copy_from_slice(sb.base_block_hash.as_bytes());
    buf[120..128].copy_from_slice(&sb.head_offset.to_le_bytes());
    buf[128..136].copy_from_slice(&sb.head_epoch.to_le_bytes());
    buf[136..144].copy_from_slice(&sb.head_seq.to_le_bytes());
    // [144..148] reserved = 0
    let crc = crc32c::crc32c(&buf[..148]);
    buf[148..152].copy_from_slice(&crc.to_le_bytes());
    let mac = superblock_mac(identity, &buf[..152]);
    buf[152..160].copy_from_slice(&mac);
    buf
}

fn write_superblock_slot(file: &File, identity: JournalIdentity, sb: Superblock) -> Result<()> {
    let slot_offset = (sb.generation & 1) * SUPERBLOCK_LEN as u64;
    let buf = encode_superblock(identity, sb);
    file.write_all_at(&buf, slot_offset)
        .map_err(|e| DbError::Io(IoError::Os(e)))
}

enum SlotDecode {
    Valid(Superblock),
    IdentityMismatch,
    /// CRC+MAC-valid slot with unsupported version/flags/reserved/invalid geometry (cannot come
    /// from a torn write -> MUST fail closed immediately without falling back to the alternate slot).
    Incompatible(String),
    Corrupt(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotReject {
    InvalidMagic,
    CrcMismatch { stored: u32, computed: u32 },
    IdentityMismatch,
    MacMismatch,
    NonZeroPadding,
    UnsupportedVersion(u32),
    UnsupportedFlags(u32),
    NonZeroReserved,
    MisplacedGeneration(u64),
    InvalidRingCapacity(u64),
    FileLenMismatch(u64),
    BaseZeroHashMismatch,
    InvalidHeadOffset(u64),
    ZeroEpochOrSeq { epoch: u64, seq: u64 },
}

/// Zero-allocation structural + cryptographic superblock slot validator shared between runtime
/// recovery (`decode_superblock_slot`) and Kani Rust MIR proofs.
fn parse_superblock_fields(
    slot_idx: u64,
    buf: &[u8; SUPERBLOCK_LEN],
    file_len: u64,
    expected: JournalIdentity,
) -> std::result::Result<Superblock, SlotReject> {
    if &buf[0..8] != JOURNAL_MAGIC_V1 {
        return Err(SlotReject::InvalidMagic);
    }
    let stored_crc = u32::from_le_bytes(buf[148..152].try_into().unwrap());
    let computed_crc = crc32c::crc32c(&buf[..148]);
    if stored_crc != computed_crc {
        return Err(SlotReject::CrcMismatch {
            stored: stored_crc,
            computed: computed_crc,
        });
    }

    let mut db_uuid = [0u8; 16];
    db_uuid.copy_from_slice(&buf[16..32]);
    let mut genesis_bytes = [0u8; 32];
    genesis_bytes.copy_from_slice(&buf[32..64]);
    let genesis_hash = H256(genesis_bytes);
    if db_uuid != expected.db_uuid || genesis_hash != expected.genesis_hash {
        return Err(SlotReject::IdentityMismatch);
    }

    let expected_mac = superblock_mac(expected, &buf[..152]);
    if expected_mac != buf[152..160] {
        return Err(SlotReject::MacMismatch);
    }
    if !crate::page::is_all_zero_fast(&buf[SUPERBLOCK_USED_LEN..]) {
        return Err(SlotReject::NonZeroPadding);
    }

    // Slot is both CRC32C- and keyed-MAC-authenticated: any version, flag, reserved, or geometry
    // violation is structural incompatibility (not a torn write) and MUST fail closed!
    let version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
    if version != JOURNAL_VERSION_V1 {
        return Err(SlotReject::UnsupportedVersion(version));
    }
    let flags = u32::from_le_bytes(buf[12..16].try_into().unwrap());
    if flags != 0 {
        return Err(SlotReject::UnsupportedFlags(flags));
    }
    let reserved = u32::from_le_bytes(buf[144..148].try_into().unwrap());
    if reserved != 0 {
        return Err(SlotReject::NonZeroReserved);
    }

    let generation = u64::from_le_bytes(buf[64..72].try_into().unwrap());
    if (generation & 1) != slot_idx {
        return Err(SlotReject::MisplacedGeneration(generation));
    }
    let ring_capacity = u64::from_le_bytes(buf[72..80].try_into().unwrap());
    if !(MIN_JOURNAL_RING_CAPACITY..=MAX_JOURNAL_RING_CAPACITY).contains(&ring_capacity)
        || ring_capacity % JOURNAL_ALIGN as u64 != 0
    {
        return Err(SlotReject::InvalidRingCapacity(ring_capacity));
    }
    if JOURNAL_DATA_OFFSET.checked_add(ring_capacity) != Some(file_len) {
        return Err(SlotReject::FileLenMismatch(ring_capacity));
    }

    let base_block_number = u64::from_le_bytes(buf[80..88].try_into().unwrap());
    let mut base_hash_bytes = [0u8; 32];
    base_hash_bytes.copy_from_slice(&buf[88..120]);
    let base_block_hash = H256(base_hash_bytes);
    if base_block_number == 0 && base_block_hash != expected.genesis_hash {
        return Err(SlotReject::BaseZeroHashMismatch);
    }

    let head_offset = u64::from_le_bytes(buf[120..128].try_into().unwrap());
    let ring_end = JOURNAL_DATA_OFFSET + ring_capacity;
    if head_offset < JOURNAL_DATA_OFFSET
        || head_offset >= ring_end
        || head_offset % JOURNAL_ALIGN as u64 != 0
    {
        return Err(SlotReject::InvalidHeadOffset(head_offset));
    }

    let head_epoch = u64::from_le_bytes(buf[128..136].try_into().unwrap());
    let head_seq = u64::from_le_bytes(buf[136..144].try_into().unwrap());
    if head_epoch == 0 || head_seq == 0 {
        return Err(SlotReject::ZeroEpochOrSeq {
            epoch: head_epoch,
            seq: head_seq,
        });
    }

    Ok(Superblock {
        generation,
        ring_capacity,
        base_block_number,
        base_block_hash,
        head_offset,
        head_epoch,
        head_seq,
    })
}

/// Maximum contiguous aligned bytes available at `offset` while strictly preserving Invariant R2
/// (at least one 4 KiB guard page between the active tail and `head_offset`).
#[inline]
const fn ring_max_contiguous_r2(
    head_offset: u64,
    head_epoch: u64,
    ring_end: u64,
    offset: u64,
    exp_epoch: u64,
) -> u64 {
    if exp_epoch == head_epoch {
        if head_offset > JOURNAL_DATA_OFFSET {
            ring_end.saturating_sub(offset)
        } else {
            ring_end
                .saturating_sub(offset)
                .saturating_sub(JOURNAL_ALIGN as u64)
        }
    } else {
        head_offset
            .saturating_sub(offset)
            .saturating_sub(JOURNAL_ALIGN as u64)
    }
}

fn decode_superblock_slot(
    slot_idx: u64,
    buf: &[u8; SUPERBLOCK_LEN],
    file_len: u64,
    expected: JournalIdentity,
) -> SlotDecode {
    match parse_superblock_fields(slot_idx, buf, file_len, expected) {
        Ok(sb) => SlotDecode::Valid(sb),
        Err(SlotReject::InvalidMagic) => {
            SlotDecode::Corrupt(format!("slot {slot_idx}: invalid journal magic"))
        }
        Err(SlotReject::CrcMismatch { stored, computed }) => SlotDecode::Corrupt(format!(
            "slot {slot_idx}: superblock CRC32C mismatch: stored 0x{stored:08x}, computed 0x{computed:08x}"
        )),
        Err(SlotReject::IdentityMismatch) => SlotDecode::IdentityMismatch,
        Err(SlotReject::MacMismatch) => {
            SlotDecode::Corrupt(format!("slot {slot_idx}: superblock MAC mismatch"))
        }
        Err(SlotReject::NonZeroPadding) => {
            SlotDecode::Corrupt(format!("slot {slot_idx}: non-zero superblock padding bytes"))
        }
        Err(SlotReject::UnsupportedVersion(version)) => SlotDecode::Incompatible(format!(
            "slot {slot_idx}: unsupported journal version {version}"
        )),
        Err(SlotReject::UnsupportedFlags(flags)) => SlotDecode::Incompatible(format!(
            "slot {slot_idx}: unsupported journal flags 0x{flags:08x}"
        )),
        Err(SlotReject::NonZeroReserved) => SlotDecode::Incompatible(format!(
            "slot {slot_idx}: non-zero reserved superblock bytes"
        )),
        Err(SlotReject::MisplacedGeneration(generation)) => SlotDecode::Incompatible(format!(
            "slot {slot_idx}: misplaced superblock generation {generation}"
        )),
        Err(SlotReject::InvalidRingCapacity(ring_capacity)) => SlotDecode::Incompatible(format!(
            "slot {slot_idx}: invalid ring_capacity {ring_capacity}"
        )),
        Err(SlotReject::FileLenMismatch(ring_capacity)) => SlotDecode::Incompatible(format!(
            "slot {slot_idx}: file length {file_len} != header + ring_capacity ({})",
            JOURNAL_DATA_OFFSET + ring_capacity
        )),
        Err(SlotReject::BaseZeroHashMismatch) => SlotDecode::Incompatible(format!(
            "slot {slot_idx}: base block 0 hash does not match genesis_hash"
        )),
        Err(SlotReject::InvalidHeadOffset(head_offset)) => SlotDecode::Incompatible(format!(
            "slot {slot_idx}: invalid head_offset {head_offset} for ring [{JOURNAL_DATA_OFFSET}..{file_len})"
        )),
        Err(SlotReject::ZeroEpochOrSeq { epoch, seq }) => SlotDecode::Incompatible(format!(
            "slot {slot_idx}: head_epoch ({epoch}) and head_seq ({seq}) must be >= 1"
        )),
    }
}

/// Validate the two alternating 4 KiB superblocks. Propagates EVERY OS I/O error fail-closed.
/// Returns `(selected_superblock, alternate_slot_was_corrupt)`.
fn validate_superblocks<R: PositionedRead>(
    reader: &R,
    file_len: u64,
    expected: JournalIdentity,
    require_both: bool,
) -> Result<(Superblock, bool)> {
    if file_len < JOURNAL_HEADER_LEN as u64 {
        return Err(JournalError::CorruptHeader("truncated journal header".into()).into());
    }
    let mut s0_buf = [0u8; SUPERBLOCK_LEN];
    let mut s1_buf = [0u8; SUPERBLOCK_LEN];
    reader
        .read_exact_at_pos(&mut s0_buf, 0)
        .map_err(|e| DbError::Io(IoError::Os(e)))?;
    reader
        .read_exact_at_pos(&mut s1_buf, SUPERBLOCK_LEN as u64)
        .map_err(|e| DbError::Io(IoError::Os(e)))?;

    let d0 = decode_superblock_slot(0, &s0_buf, file_len, expected);
    let d1 = decode_superblock_slot(1, &s1_buf, file_len, expected);

    // Identity mismatch or authenticated structural incompatibility ALWAYS fails closed!
    if matches!(d0, SlotDecode::IdentityMismatch) || matches!(d1, SlotDecode::IdentityMismatch) {
        return Err(JournalError::IdentityMismatch.into());
    }
    if let SlotDecode::Incompatible(reason) = d0 {
        return Err(JournalError::CorruptHeader(reason).into());
    }
    if let SlotDecode::Incompatible(reason) = d1 {
        return Err(JournalError::CorruptHeader(reason).into());
    }

    match (d0, d1) {
        (SlotDecode::Valid(a), SlotDecode::Valid(b)) => {
            if b.generation > a.generation {
                Ok((b, false))
            } else {
                Ok((a, false))
            }
        }
        (SlotDecode::Valid(a), SlotDecode::Corrupt(reason))
        | (SlotDecode::Corrupt(reason), SlotDecode::Valid(a)) => {
            if require_both {
                Err(JournalError::CorruptHeader(reason).into())
            } else {
                Ok((a, true))
            }
        }
        (SlotDecode::Corrupt(r0), SlotDecode::Corrupt(r1)) => {
            Err(JournalError::CorruptHeader(format!("{r0}; {r1}")).into())
        }
        _ => unreachable!(),
    }
}

/// Compute hardware-accelerated domain-separated per-record CRC32C keyed by `identity.db_uuid`.
#[inline]
fn record_crc32c(identity: JournalIdentity, hdr_prefix_140: &[u8], payload: &[u8]) -> u32 {
    let crc = crc32c::crc32c(&identity.db_uuid);
    let crc = crc32c::crc32c_append(crc, hdr_prefix_140);
    crc32c::crc32c_append(crc, payload)
}

/// Compute a 64-bit keyed Keccak256 header MAC (~250 ns, stack-only) over
/// `(db_uuid, genesis_hash, hdr[..144])` (binding `epoch`, `seq`, `synced_seq`, `kind`, block
/// metadata, and `payload_crc32c`).
#[inline]
fn record_header_mac(identity: JournalIdentity, hdr_prefix_144: &[u8]) -> [u8; 8] {
    let mut preimage = [0u8; 16 + 32 + 144];
    preimage[0..16].copy_from_slice(&identity.db_uuid);
    preimage[16..48].copy_from_slice(identity.genesis_hash.as_bytes());
    preimage[48..192].copy_from_slice(hdr_prefix_144);
    let digest = keccak256(&preimage);
    let mut mac = [0u8; 8];
    mac.copy_from_slice(&digest.as_bytes()[..8]);
    mac
}

fn encode_block_header(
    identity: JournalIdentity,
    epoch: u64,
    seq: u64,
    synced_seq: u64,
    block: BlockId,
    parent_hash: H256,
    payload: &[u8],
) -> [u8; RECORD_HEADER_LEN] {
    let mut buf = [0u8; RECORD_HEADER_LEN];
    buf[0..4].copy_from_slice(RECORD_MAGIC);
    buf[4] = RECORD_KIND_BLOCK;
    // [5..8] reserved = 0
    buf[8..16].copy_from_slice(&epoch.to_le_bytes());
    buf[16..24].copy_from_slice(&seq.to_le_bytes());
    buf[24..32].copy_from_slice(&synced_seq.to_le_bytes());
    buf[32..40].copy_from_slice(&block.number.to_le_bytes());
    buf[40..72].copy_from_slice(block.hash.as_bytes());
    buf[72..104].copy_from_slice(parent_hash.as_bytes());
    buf[104..136].copy_from_slice(block.state_root.as_bytes());
    buf[136..140].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    let crc = record_crc32c(identity, &buf[..140], payload);
    buf[140..144].copy_from_slice(&crc.to_le_bytes());
    let mac = record_header_mac(identity, &buf[..144]);
    buf[144..152].copy_from_slice(&mac);
    buf
}

fn encode_rollback_record(
    identity: JournalIdentity,
    epoch: u64,
    seq: u64,
    synced_seq: u64,
    target_head: BlockId,
) -> [u8; RECORD_HEADER_LEN] {
    let mut buf = [0u8; RECORD_HEADER_LEN];
    buf[0..4].copy_from_slice(RECORD_MAGIC);
    buf[4] = RECORD_KIND_ROLLBACK;
    // [5..8] reserved = 0
    buf[8..16].copy_from_slice(&epoch.to_le_bytes());
    buf[16..24].copy_from_slice(&seq.to_le_bytes());
    buf[24..32].copy_from_slice(&synced_seq.to_le_bytes());
    buf[32..40].copy_from_slice(&target_head.number.to_le_bytes());
    buf[40..72].copy_from_slice(target_head.hash.as_bytes());
    // [72..104] parent_hash = 0
    buf[104..136].copy_from_slice(target_head.state_root.as_bytes());
    // [136..140] payload_len = 0
    let crc = record_crc32c(identity, &buf[..140], &[]);
    buf[140..144].copy_from_slice(&crc.to_le_bytes());
    let mac = record_header_mac(identity, &buf[..144]);
    buf[144..152].copy_from_slice(&mac);
    buf
}

fn encode_wrap_record(
    identity: JournalIdentity,
    epoch: u64,
    seq: u64,
    synced_seq: u64,
) -> [u8; RECORD_HEADER_LEN] {
    let mut buf = [0u8; RECORD_HEADER_LEN];
    buf[0..4].copy_from_slice(RECORD_MAGIC);
    buf[4] = RECORD_KIND_WRAP;
    // [5..8] reserved = 0
    buf[8..16].copy_from_slice(&epoch.to_le_bytes());
    buf[16..24].copy_from_slice(&seq.to_le_bytes());
    buf[24..32].copy_from_slice(&synced_seq.to_le_bytes());
    // block_number, hashes, payload_len = 0
    let crc = record_crc32c(identity, &buf[..140], &[]);
    buf[140..144].copy_from_slice(&crc.to_le_bytes());
    let mac = record_header_mac(identity, &buf[..144]);
    buf[144..152].copy_from_slice(&mac);
    buf
}

fn compute_rollback_len(
    entries: &[StoredEntry],
    base_block_number: u64,
    base_block_hash: H256,
    target_head: BlockId,
) -> Result<usize> {
    if target_head.number < base_block_number {
        return Err(JournalError::InvalidRollbackTarget {
            target_number: target_head.number,
            target_hash: target_head.hash,
        }
        .into());
    }
    if target_head.number == base_block_number {
        if target_head.hash == base_block_hash {
            return Ok(0);
        }
        return Err(JournalError::InvalidRollbackTarget {
            target_number: target_head.number,
            target_hash: target_head.hash,
        }
        .into());
    }
    let offset = target_head.number - base_block_number - 1;
    if let Ok(idx) = usize::try_from(offset)
        && let Some(stored) = entries.get(idx)
        && stored.entry.block.number == target_head.number
        && stored.entry.block.hash == target_head.hash
    {
        return Ok(idx + 1);
    }
    Err(JournalError::InvalidRollbackTarget {
        target_number: target_head.number,
        target_hash: target_head.hash,
    }
    .into())
}

struct RingLookahead {
    /// `true` iff another 4 KiB slot holds a MAC-authenticated newer record whose `synced_seq >= exp_seq`,
    /// proving that the missing/corrupt record at `exp_seq` was previously synced -> mid-ring bit-rot!
    has_synced_bitrot: bool,
    /// Offsets of MAC-authenticated newer records with `synced_seq < exp_seq` (legal out-of-order
    /// unsynced orphans left by a crash during `append_block_nosync`), scrubbed on writable reopen.
    unsynced_orphan_offsets: Vec<u64>,
}

/// 4 KiB-aligned circular lookahead: detects whether ANY other 4 KiB slot in the ring contains a
/// 64-bit keyed-MAC-authenticated `JREC` header with `(epoch, seq) > (exp_epoch, exp_seq)`.
///
/// - Distinguishes genuine mid-ring bit-rot (`rec.synced_seq >= exp_seq` -> fail closed!) from
///   legal out-of-order unsynced `append_block_nosync` crashes (`rec.synced_seq < exp_seq` ->
///   collect for scrubbing on writable reopen without locking out the synced prefix!).
/// - Ignores old recycled epochs (`epoch < exp_epoch`) and pruned earlier-seq records (`seq < exp_seq`).
/// - Propagates EVERY OS I/O error (`DbError::Io`) fail-closed.
fn inspect_subsequent_records_in_ring<R: PositionedRead>(
    reader: &R,
    identity: JournalIdentity,
    ring_capacity: u64,
    skip_offset: u64,
    exp_epoch: u64,
    exp_seq: u64,
) -> Result<RingLookahead> {
    let ring_end = JOURNAL_DATA_OFFSET + ring_capacity;
    let mut buf = vec![0u8; PREZERO_CHUNK_LEN];
    let mut chunk_off = JOURNAL_DATA_OFFSET;
    let mut unsynced_orphan_offsets = Vec::new();

    while chunk_off < ring_end {
        let to_read = ((ring_end - chunk_off) as usize).min(PREZERO_CHUNK_LEN);
        reader
            .read_exact_at_pos(&mut buf[..to_read], chunk_off)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;

        let mut rel = 0usize;
        while rel < to_read {
            let slot_off = chunk_off + rel as u64;
            if slot_off != skip_offset {
                let hdr = &buf[rel..rel + RECORD_HEADER_LEN];
                if &hdr[0..4] == RECORD_MAGIC {
                    let kind = hdr[4];
                    let reserved_ok = hdr[5..8] == [0, 0, 0];
                    let kind_ok = kind == RECORD_KIND_BLOCK
                        || kind == RECORD_KIND_ROLLBACK
                        || kind == RECORD_KIND_WRAP;
                    if reserved_ok && kind_ok {
                        let expected_mac = record_header_mac(identity, &hdr[..144]);
                        if expected_mac == hdr[144..152] {
                            let rec_epoch = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
                            let rec_seq = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
                            let rec_synced_seq =
                                u64::from_le_bytes(hdr[24..32].try_into().unwrap());
                            if rec_epoch > exp_epoch
                                || (rec_epoch == exp_epoch && rec_seq > exp_seq)
                            {
                                if rec_synced_seq >= exp_seq {
                                    return Ok(RingLookahead {
                                        has_synced_bitrot: true,
                                        unsynced_orphan_offsets,
                                    });
                                }
                                unsynced_orphan_offsets.push(slot_off);
                            }
                        }
                    }
                }
            }
            rel += JOURNAL_ALIGN;
        }
        chunk_off += to_read as u64;
    }
    Ok(RingLookahead {
        has_synced_bitrot: false,
        unsynced_orphan_offsets,
    })
}

struct RingScanResult {
    entries: Vec<StoredEntry>,
    write_offset: u64,
    cur_epoch: u64,
    next_seq: u64,
    records_seen: u64,
    bytes_verified: u64,
    truncated_tail_bytes: u64,
    unsynced_orphan_offsets: Vec<u64>,
}

fn scan_ring_records<R: PositionedRead>(
    reader: &R,
    identity: JournalIdentity,
    sb: Superblock,
    strict: bool,
    retain_payloads: bool,
    retain_payloads_after: Option<u64>,
    stop_at_seq: Option<u64>,
) -> Result<RingScanResult> {
    let ring_end = JOURNAL_DATA_OFFSET + sb.ring_capacity;
    let mut offset = sb.head_offset;
    let mut exp_epoch = sb.head_epoch;
    let mut exp_seq = sb.head_seq;
    let mut entries: Vec<StoredEntry> = Vec::new();
    let mut records_seen = 0u64;
    let mut bytes_verified = JOURNAL_HEADER_LEN as u64;
    let mut truncated_tail_bytes = 0u64;
    let mut unsynced_orphan_offsets: Vec<u64> = Vec::new();
    let mut first_page = [0u8; JOURNAL_ALIGN];
    let mut scratch_payload: Vec<u8> = Vec::new();
    let mut max_steps = (sb.ring_capacity / JOURNAL_ALIGN as u64) + 2;

    loop {
        if let Some(limit_seq) = stop_at_seq
            && exp_seq >= limit_seq
        {
            break;
        }
        if max_steps == 0 {
            return Err(JournalError::CorruptRecord {
                offset,
                reason: "circular ring scan exceeded ring capacity".into(),
            }
            .into());
        }
        max_steps -= 1;

        // If we already wrapped past `head_epoch` and reached `head_offset`, we cannot cross live
        // records at `head_offset` (Invariant R2 guarantees a guard page before `head_offset`).
        if exp_epoch > sb.head_epoch && offset >= sb.head_offset {
            let look = inspect_subsequent_records_in_ring(
                reader,
                identity,
                sb.ring_capacity,
                offset,
                exp_epoch,
                exp_seq,
            )?;
            if look.has_synced_bitrot || (strict && !look.unsynced_orphan_offsets.is_empty()) {
                return Err(JournalError::CorruptRecord {
                    offset,
                    reason: "unexpected future record past circular ring boundary".into(),
                }
                .into());
            }
            unsynced_orphan_offsets = look.unsynced_orphan_offsets;
            break;
        }

        // Read the full 4 KiB header page at `offset` (propagates every OS `EIO` fail-closed).
        reader
            .read_exact_at_pos(&mut first_page, offset)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;

        let hdr = &first_page[..RECORD_HEADER_LEN];

        // Case 1: Virgin / zeroed terminator sentinel 4 KiB slot -> clean stop (still verify no
        // subsequent synced record exists in the ring to catch full-sector-zeroing bit-rot!).
        if first_page.iter().all(|&b| b == 0) {
            let look = inspect_subsequent_records_in_ring(
                reader,
                identity,
                sb.ring_capacity,
                offset,
                exp_epoch,
                exp_seq,
            )?;
            if look.has_synced_bitrot || (strict && !look.unsynced_orphan_offsets.is_empty()) {
                return Err(JournalError::CorruptRecord {
                    offset,
                    reason: "zeroed record slot followed by newer authenticated record".into(),
                }
                .into());
            }
            unsynced_orphan_offsets = look.unsynced_orphan_offsets;
            if !unsynced_orphan_offsets.is_empty() {
                truncated_tail_bytes = JOURNAL_ALIGN as u64;
            }
            break;
        }

        // Case 2: Non-zero page with bad magic or bad 64-bit keyed MAC.
        let magic_ok = &hdr[0..4] == RECORD_MAGIC;
        let mac_ok = magic_ok && record_header_mac(identity, &hdr[..144]) == hdr[144..152];
        if !mac_ok {
            let reason = if !magic_ok {
                "invalid record magic"
            } else {
                "record header MAC mismatch"
            };
            if strict {
                return Err(JournalError::CorruptRecord {
                    offset,
                    reason: reason.to_string(),
                }
                .into());
            }
            let look = inspect_subsequent_records_in_ring(
                reader,
                identity,
                sb.ring_capacity,
                offset,
                exp_epoch,
                exp_seq,
            )?;
            if look.has_synced_bitrot {
                return Err(JournalError::CorruptRecord {
                    offset,
                    reason: reason.to_string(),
                }
                .into());
            }
            unsynced_orphan_offsets = look.unsynced_orphan_offsets;
            truncated_tail_bytes = JOURNAL_ALIGN as u64;
            break;
        }

        // Header MAC is 64-bit authenticated! Check `(rec_epoch, rec_seq)`.
        let rec_epoch = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let rec_seq = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        let rec_synced_seq = u64::from_le_bytes(hdr[24..32].try_into().unwrap());

        // Case 3: Intact old recycled record from a previous lap or pruned prefix -> clean stop!
        if rec_epoch < exp_epoch || (rec_epoch == exp_epoch && rec_seq < exp_seq) {
            let look = inspect_subsequent_records_in_ring(
                reader,
                identity,
                sb.ring_capacity,
                offset,
                exp_epoch,
                exp_seq,
            )?;
            if look.has_synced_bitrot || (strict && !look.unsynced_orphan_offsets.is_empty()) {
                return Err(JournalError::CorruptRecord {
                    offset,
                    reason: format!(
                        "stale record (epoch {rec_epoch}, seq {rec_seq}) followed by newer record (expected epoch {exp_epoch}, seq {exp_seq})"
                    ),
                }
                .into());
            }
            unsynced_orphan_offsets = look.unsynced_orphan_offsets;
            if !unsynced_orphan_offsets.is_empty() {
                truncated_tail_bytes = JOURNAL_ALIGN as u64;
            }
            break;
        }

        // Case 4: MAC-authenticated future `(epoch, seq)` jump -> fail closed if `rec_synced_seq >= exp_seq`
        // (or `strict`), otherwise treat as legal out-of-order `nosync` orphan!
        if rec_epoch != exp_epoch || rec_seq != exp_seq {
            if strict || rec_synced_seq >= exp_seq {
                return Err(JournalError::CorruptRecord {
                    offset,
                    reason: format!(
                        "sequence/epoch discontinuity: expected (epoch {exp_epoch}, seq {exp_seq}), got (epoch {rec_epoch}, seq {rec_seq})"
                    ),
                }
                .into());
            }
            let look = inspect_subsequent_records_in_ring(
                reader,
                identity,
                sb.ring_capacity,
                offset,
                exp_epoch,
                exp_seq,
            )?;
            if look.has_synced_bitrot {
                return Err(JournalError::CorruptRecord {
                    offset,
                    reason: "synced record found past unsynced sequence gap".into(),
                }
                .into());
            }
            unsynced_orphan_offsets = look.unsynced_orphan_offsets;
            unsynced_orphan_offsets.push(offset);
            truncated_tail_bytes = JOURNAL_ALIGN as u64;
            break;
        }

        // MAC-authenticated record matching exact `(exp_epoch, exp_seq)`: structural errors cannot
        // come from a torn write and MUST always fail closed!
        if hdr[5..8] != [0, 0, 0] {
            return Err(JournalError::CorruptRecord {
                offset,
                reason: "non-zero reserved record header bytes".to_string(),
            }
            .into());
        }
        let kind = hdr[4];
        let block_number = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
        let mut block_hash_bytes = [0u8; 32];
        block_hash_bytes.copy_from_slice(&hdr[40..72]);
        let mut parent_hash_bytes = [0u8; 32];
        parent_hash_bytes.copy_from_slice(&hdr[72..104]);
        let mut state_root_bytes = [0u8; 32];
        state_root_bytes.copy_from_slice(&hdr[104..136]);
        let payload_len_u32 = u32::from_le_bytes(hdr[136..140].try_into().unwrap());
        let stored_crc = u32::from_le_bytes(hdr[140..144].try_into().unwrap());

        if kind != RECORD_KIND_BLOCK && kind != RECORD_KIND_ROLLBACK && kind != RECORD_KIND_WRAP {
            return Err(JournalError::CorruptRecord {
                offset,
                reason: format!("unknown record kind {kind}"),
            }
            .into());
        }
        if (payload_len_u32 as u64) > MAX_JOURNAL_PAYLOAD_LEN as u64 {
            return Err(JournalError::CorruptRecord {
                offset,
                reason: format!("payload length {payload_len_u32} exceeds cap"),
            }
            .into());
        }
        if (kind == RECORD_KIND_ROLLBACK || kind == RECORD_KIND_WRAP) && payload_len_u32 != 0 {
            return Err(JournalError::CorruptRecord {
                offset,
                reason: "non-empty payload in control record".to_string(),
            }
            .into());
        }

        let payload_len = payload_len_u32 as usize;
        let rec_len = aligned_record_len(payload_len);
        // Enforce Invariant R2 (at least one 4 KiB guard page between the active tail and
        // `sb.head_offset`) so `scan.write_offset` can never equal `sb.head_offset` on a
        // non-empty ring and `open_writable_inner` can never zero `sb.head_offset`.
        let max_contiguous =
            ring_max_contiguous_r2(sb.head_offset, sb.head_epoch, ring_end, offset, exp_epoch);
        if rec_len > max_contiguous {
            return Err(JournalError::CorruptRecord {
                offset,
                reason: format!(
                    "record length {rec_len} overflows contiguous ring space {max_contiguous}"
                ),
            }
            .into());
        }

        let should_retain_payload = kind == RECORD_KIND_BLOCK
            && retain_payloads
            && retain_payloads_after.is_none_or(|floor| block_number > floor);
        let inline_cap = JOURNAL_ALIGN - RECORD_HEADER_LEN;
        let owned_payload = if should_retain_payload {
            let mut payload = vec![0u8; payload_len];
            let first_copy = payload_len.min(inline_cap);
            if first_copy > 0 {
                payload[..first_copy]
                    .copy_from_slice(&first_page[RECORD_HEADER_LEN..RECORD_HEADER_LEN + first_copy]);
            }
            if payload_len > inline_cap {
                reader
                    .read_exact_at_pos(
                        &mut payload[inline_cap..],
                        offset + JOURNAL_ALIGN as u64,
                    )
                    .map_err(|e| DbError::Io(IoError::Os(e)))?;
            }
            Some(payload)
        } else {
            scratch_payload.resize(payload_len, 0);
            let first_copy = payload_len.min(inline_cap);
            if first_copy > 0 {
                scratch_payload[..first_copy]
                    .copy_from_slice(&first_page[RECORD_HEADER_LEN..RECORD_HEADER_LEN + first_copy]);
            }
            if payload_len > inline_cap {
                reader
                    .read_exact_at_pos(
                        &mut scratch_payload[inline_cap..payload_len],
                        offset + JOURNAL_ALIGN as u64,
                    )
                    .map_err(|e| DbError::Io(IoError::Os(e)))?;
            }
            None
        };

        let payload_slice: &[u8] = match &owned_payload {
            Some(v) => v.as_slice(),
            None => &scratch_payload[..payload_len],
        };
        let computed_crc = record_crc32c(identity, &hdr[..140], payload_slice);
        if stored_crc != computed_crc {
            let reason = format!(
                "record CRC32C mismatch: stored 0x{stored_crc:08x}, computed 0x{computed_crc:08x}"
            );
            if strict {
                return Err(JournalError::CorruptRecord { offset, reason }.into());
            }
            let look = inspect_subsequent_records_in_ring(
                reader,
                identity,
                sb.ring_capacity,
                offset,
                exp_epoch,
                exp_seq,
            )?;
            if look.has_synced_bitrot {
                return Err(JournalError::CorruptRecord { offset, reason }.into());
            }
            unsynced_orphan_offsets = look.unsynced_orphan_offsets;
            truncated_tail_bytes = rec_len;
            break;
        }

        match kind {
            RECORD_KIND_BLOCK => {
                let block = BlockId {
                    number: block_number,
                    hash: H256(block_hash_bytes),
                    state_root: H256(state_root_bytes),
                };
                let parent_hash = H256(parent_hash_bytes);
                check_next_block_continuity(
                    &entries,
                    sb.base_block_number,
                    sb.base_block_hash,
                    block.number,
                    parent_hash,
                )?;
                entries.push(StoredEntry {
                    entry: JournalEntry {
                        block,
                        parent_hash,
                        payload: match owned_payload {
                            Some(v) => Bytes::from(v),
                            None => Bytes::new(),
                        },
                    },
                    offset,
                    aligned_len: rec_len,
                    epoch: rec_epoch,
                    seq: rec_seq,
                });
                let next_off = offset + rec_len;
                if next_off == ring_end {
                    offset = JOURNAL_DATA_OFFSET;
                    exp_epoch = exp_epoch.checked_add(1).ok_or_else(|| {
                        JournalError::CorruptRecord {
                            offset,
                            reason: "journal epoch overflow".into(),
                        }
                    })?;
                } else {
                    offset = next_off;
                }
            }
            RECORD_KIND_ROLLBACK => {
                let block = BlockId {
                    number: block_number,
                    hash: H256(block_hash_bytes),
                    state_root: H256(state_root_bytes),
                };
                let new_len = compute_rollback_len(
                    &entries,
                    sb.base_block_number,
                    sb.base_block_hash,
                    block,
                )?;
                entries.truncate(new_len);
                let next_off = offset + rec_len;
                if next_off == ring_end {
                    offset = JOURNAL_DATA_OFFSET;
                    exp_epoch = exp_epoch.checked_add(1).ok_or_else(|| {
                        JournalError::CorruptRecord {
                            offset,
                            reason: "journal epoch overflow".into(),
                        }
                    })?;
                } else {
                    offset = next_off;
                }
            }
            RECORD_KIND_WRAP => {
                if exp_epoch > sb.head_epoch {
                    return Err(JournalError::CorruptRecord {
                        offset,
                        reason: "duplicate WRAP record in already-wrapped epoch".into(),
                    }
                    .into());
                }
                offset = JOURNAL_DATA_OFFSET;
                exp_epoch = exp_epoch.checked_add(1).ok_or_else(|| {
                    JournalError::CorruptRecord {
                        offset,
                        reason: "journal epoch overflow".into(),
                    }
                })?;
            }
            _ => unreachable!("kind validated above"),
        }

        exp_seq = exp_seq.checked_add(1).ok_or_else(|| {
            JournalError::CorruptRecord {
                offset,
                reason: "journal sequence overflow".into(),
            }
        })?;
        records_seen += 1;
        bytes_verified += rec_len;
    }

    // Strict scrub M3 check: if caller expected committed records through `limit_seq` and the
    // scan terminated early (e.g. last record zeroed or reverted to old epoch), fail closed!
    if strict
        && let Some(limit_seq) = stop_at_seq
        && exp_seq < limit_seq
    {
        return Err(JournalError::CorruptRecord {
            offset,
            reason: format!("missing committed record seq {exp_seq} (expected through {limit_seq})"),
        }
        .into());
    }

    Ok(RingScanResult {
        entries,
        write_offset: offset,
        cur_epoch: exp_epoch,
        next_seq: exp_seq,
        records_seen,
        bytes_verified,
        truncated_tail_bytes,
        unsynced_orphan_offsets,
    })
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn superblock_mac_det_stub(_id: JournalIdentity, _prefix: &[u8]) -> [u8; 8] {
        [0x5A; 8]
    }

    fn superblock_mac_nondet_stub(_id: JournalIdentity, _prefix: &[u8]) -> [u8; 8] {
        kani::any()
    }

    /// Proves 4 KiB alignment and `aligned_record_len` never overflow, always return a 4 KiB
    /// multiple >= header + payload, and never waste >= 4 KiB of excess padding.
    #[kani::proof]
    fn kani_block_journal_aligned_record_len_and_4k_align_no_overflow() {
        let payload_len: usize = kani::any();
        kani::assume(payload_len <= MAX_JOURNAL_PAYLOAD_LEN);
        let rec_len = aligned_record_len(payload_len);
        let raw_len = (RECORD_HEADER_LEN as u64) + (payload_len as u64);
        assert!(rec_len % (JOURNAL_ALIGN as u64) == 0);
        assert!(rec_len >= raw_len);
        assert!(rec_len - raw_len < JOURNAL_ALIGN as u64);

        let x: u64 = kani::any();
        kani::assume(x <= u64::MAX - (JOURNAL_ALIGN as u64 - 1));
        let aligned = align_up_4k_u64(x);
        assert!(aligned % (JOURNAL_ALIGN as u64) == 0);
        assert!(aligned >= x);
        assert!(aligned - x < JOURNAL_ALIGN as u64);
    }

    /// Proves every valid `Superblock` round-trips bit-identically through `encode_superblock`
    /// -> `parse_superblock_fields` across all 64-bit generations, ring capacities, offsets,
    /// epochs, sequences, and block identities.
    #[kani::proof]
    #[kani::stub(crc32c::crc32c, crate::page::crc32c_det_stub)]
    #[kani::stub(superblock_mac, superblock_mac_det_stub)]
    fn kani_block_journal_superblock_roundtrip() {
        let id = JournalIdentity {
            db_uuid: kani::any(),
            genesis_hash: H256(kani::any()),
        };
        let generation: u64 = kani::any();
        let cap_pages: u64 = kani::any();
        kani::assume(
            cap_pages >= MIN_JOURNAL_RING_CAPACITY / (JOURNAL_ALIGN as u64)
                && cap_pages <= MAX_JOURNAL_RING_CAPACITY / (JOURNAL_ALIGN as u64),
        );
        let ring_capacity = cap_pages * (JOURNAL_ALIGN as u64);
        let head_slot: u64 = kani::any();
        kani::assume(head_slot < cap_pages);
        let head_offset = JOURNAL_DATA_OFFSET + head_slot * (JOURNAL_ALIGN as u64);
        let head_epoch: u64 = kani::any();
        let head_seq: u64 = kani::any();
        kani::assume(head_epoch >= 1 && head_seq >= 1);
        let base_block_number: u64 = kani::any();
        let base_block_hash = if base_block_number == 0 {
            id.genesis_hash
        } else {
            H256(kani::any())
        };
        let sb = Superblock {
            generation,
            ring_capacity,
            base_block_number,
            base_block_hash,
            head_offset,
            head_epoch,
            head_seq,
        };
        let encoded = encode_superblock(id, sb);
        let file_len = JOURNAL_DATA_OFFSET + ring_capacity;
        let decoded = parse_superblock_fields(generation & 1, &encoded, file_len, id)
            .expect("valid encoded superblock must decode cleanly");
        assert_eq!(decoded, sb);
    }

    /// Proves `parse_superblock_fields` never panics or integer-overflows on arbitrary symbolic
    /// headers and enforces every structural invariant on any accepted `Superblock`.
    #[kani::proof]
    #[kani::stub(crc32c::crc32c, crate::page::crc32c_nondet_stub)]
    #[kani::stub(superblock_mac, superblock_mac_nondet_stub)]
    fn kani_block_journal_superblock_malformed_never_panics() {
        let mut buf = [0u8; SUPERBLOCK_LEN];
        let hdr: [u8; SUPERBLOCK_USED_LEN] = kani::any();
        buf[..SUPERBLOCK_USED_LEN].copy_from_slice(&hdr);
        buf[SUPERBLOCK_USED_LEN] = kani::any();

        let slot_idx: u64 = kani::any();
        let file_len: u64 = kani::any();
        let expected = JournalIdentity {
            db_uuid: kani::any(),
            genesis_hash: H256(kani::any()),
        };

        if let Ok(sb) = parse_superblock_fields(slot_idx, &buf, file_len, expected) {
            assert_eq!(sb.generation & 1, slot_idx);
            assert!(
                (MIN_JOURNAL_RING_CAPACITY..=MAX_JOURNAL_RING_CAPACITY)
                    .contains(&sb.ring_capacity)
            );
            assert_eq!(sb.ring_capacity % (JOURNAL_ALIGN as u64), 0);
            assert_eq!(
                JOURNAL_DATA_OFFSET.checked_add(sb.ring_capacity),
                Some(file_len)
            );
            assert!(sb.head_offset >= JOURNAL_DATA_OFFSET && sb.head_offset < file_len);
            assert_eq!(sb.head_offset % (JOURNAL_ALIGN as u64), 0);
            assert!(sb.head_epoch >= 1 && sb.head_seq >= 1);
            assert!(sb.base_block_number != 0 || sb.base_block_hash == expected.genesis_hash);
        }
    }

    /// Proves Invariant R2 (4 KiB guard page) in `ring_max_contiguous_r2`: any record length
    /// accepted by the scanner leaves at least one 4 KiB guard page before `head_offset` so the
    /// resulting `write_offset` can NEVER collide with `head_offset` on a non-empty ring!
    #[kani::proof]
    fn kani_block_journal_ring_r2_guard_and_wrap_geometry() {
        let cap_pages: u64 = kani::any();
        kani::assume(cap_pages >= 2 && cap_pages <= 1024);
        let ring_capacity = cap_pages * (JOURNAL_ALIGN as u64);
        let ring_end = JOURNAL_DATA_OFFSET + ring_capacity;

        let head_slot: u64 = kani::any();
        kani::assume(head_slot < cap_pages);
        let head_offset = JOURNAL_DATA_OFFSET + head_slot * (JOURNAL_ALIGN as u64);

        let cur_slot: u64 = kani::any();
        kani::assume(cur_slot < cap_pages);
        let offset = JOURNAL_DATA_OFFSET + cur_slot * (JOURNAL_ALIGN as u64);

        let wrapped: bool = kani::any();
        let head_epoch: u64 = 1;
        let exp_epoch: u64 = if wrapped { 2 } else { 1 };
        if wrapped {
            kani::assume(offset < head_offset);
        } else {
            kani::assume(offset >= head_offset);
        }

        let rec_pages: u64 = kani::any();
        kani::assume(rec_pages >= 1 && rec_pages <= cap_pages);
        let rec_len = rec_pages * (JOURNAL_ALIGN as u64);

        let max_c = ring_max_contiguous_r2(head_offset, head_epoch, ring_end, offset, exp_epoch);
        if rec_len <= max_c {
            let next_raw = offset + rec_len;
            assert!(next_raw <= ring_end);
            let next_off = if next_raw == ring_end {
                JOURNAL_DATA_OFFSET
            } else {
                next_raw
            };
            // Invariant R2: after advancing by `rec_len`, `next_off` NEVER equals `head_offset`!
            assert_ne!(next_off, head_offset);
            if wrapped {
                assert!(next_off + (JOURNAL_ALIGN as u64) <= head_offset);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::ErrorKind;

    struct FaultyMemReader {
        data: Vec<u8>,
        fail_at_offset: u64,
    }

    impl PositionedRead for FaultyMemReader {
        fn read_exact_at_pos(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
            let end = offset.saturating_add(buf.len() as u64);
            if end > self.fail_at_offset {
                return Err(std::io::Error::other("injected EIO"));
            }
            let s = offset as usize;
            let e = end as usize;
            if e > self.data.len() {
                return Err(std::io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "unexpected eof",
                ));
            }
            buf.copy_from_slice(&self.data[s..e]);
            Ok(())
        }
    }

    fn build_ring_image(id: JournalIdentity, cap: u64, blocks: usize) -> (Vec<u8>, Superblock) {
        let mut raw = vec![0u8; (JOURNAL_DATA_OFFSET + cap) as usize];
        let sb0 = Superblock {
            generation: 0,
            ring_capacity: cap,
            base_block_number: 0,
            base_block_hash: id.genesis_hash,
            head_offset: JOURNAL_DATA_OFFSET,
            head_epoch: 1,
            head_seq: 1,
        };
        let sb1 = Superblock {
            generation: 1,
            ..sb0
        };
        raw[0..SUPERBLOCK_LEN].copy_from_slice(&encode_superblock(id, sb0));
        raw[SUPERBLOCK_LEN..JOURNAL_HEADER_LEN].copy_from_slice(&encode_superblock(id, sb1));
        let mut prev = id.genesis_hash;
        let mut off = JOURNAL_DATA_OFFSET as usize;
        for n in 1..=(blocks as u64) {
            let b = BlockId {
                number: n,
                hash: keccak256(&n.to_le_bytes()),
                state_root: H256::ZERO,
            };
            let payload = vec![n as u8; 64];
            let hdr = encode_block_header(id, 1, n, n - 1, b, prev, &payload);
            raw[off..off + RECORD_HEADER_LEN].copy_from_slice(&hdr);
            raw[off + RECORD_HEADER_LEN..off + RECORD_HEADER_LEN + payload.len()]
                .copy_from_slice(&payload);
            off += JOURNAL_ALIGN;
            prev = b.hash;
        }
        (raw, sb1)
    }

    #[test]
    fn scan_records_propagates_eio_instead_of_truncating() {
        let genesis = H256([0x11; 32]);
        let id = JournalIdentity {
            db_uuid: [0x22; 16],
            genesis_hash: genesis,
        };
        let (raw, sb) = build_ring_image(id, MIN_JOURNAL_RING_CAPACITY, 3);
        let file_len = raw.len() as u64;

        // 1. EIO reading record #2 (`offset = 8192 + 4096 = 12288`).
        let rec2_off = JOURNAL_DATA_OFFSET + JOURNAL_ALIGN as u64;
        let r_rec_eio = FaultyMemReader {
            data: raw.clone(),
            fail_at_offset: rec2_off + 10,
        };
        let err = scan_ring_records(&r_rec_eio, id, sb, false, true, None, None)
            .err()
            .expect("record EIO must fail closed, never truncate");
        assert!(matches!(err, DbError::Io(IoError::Os(_))));

        // 2. EIO during circular 4 KiB lookahead after corrupt record #1.
        let mut corrupt_rec1 = raw.clone();
        corrupt_rec1[JOURNAL_DATA_OFFSET as usize] ^= 0xFF;
        let r_scan_eio = FaultyMemReader {
            data: corrupt_rec1,
            fail_at_offset: rec2_off + 20,
        };
        let err = scan_ring_records(&r_scan_eio, id, sb, false, true, None, None)
            .err()
            .expect("lookahead EIO must fail closed, never truncate");
        assert!(matches!(err, DbError::Io(IoError::Os(_))));

        // 3. EIO during `validate_superblocks`.
        let r_sb_eio = FaultyMemReader {
            data: raw,
            fail_at_offset: 16,
        };
        let err = validate_superblocks(&r_sb_eio, file_len, id, false)
            .expect_err("validate_superblocks EIO must propagate DbError::Io");
        assert!(matches!(err, DbError::Io(IoError::Os(_))));
    }

    #[test]
    fn mac_authenticated_invalid_final_record_fails_closed() {
        let genesis = H256([0x33; 32]);
        let id = JournalIdentity {
            db_uuid: [0x44; 16],
            genesis_hash: genesis,
        };
        let (mut raw, sb) = build_ring_image(id, MIN_JOURNAL_RING_CAPACITY, 0);

        // Craft a MAC-authenticated record with exact `(epoch=1, seq=1)` and unknown kind = 99.
        let mut bad_hdr = [0u8; RECORD_HEADER_LEN];
        bad_hdr[0..4].copy_from_slice(RECORD_MAGIC);
        bad_hdr[4] = 99;
        bad_hdr[8..16].copy_from_slice(&1u64.to_le_bytes());
        bad_hdr[16..24].copy_from_slice(&1u64.to_le_bytes());
        let crc = record_crc32c(id, &bad_hdr[..140], &[]);
        bad_hdr[140..144].copy_from_slice(&crc.to_le_bytes());
        let mac = record_header_mac(id, &bad_hdr[..144]);
        bad_hdr[144..152].copy_from_slice(&mac);
        raw[JOURNAL_DATA_OFFSET as usize..JOURNAL_DATA_OFFSET as usize + RECORD_HEADER_LEN]
            .copy_from_slice(&bad_hdr);

        let reader = FaultyMemReader {
            data: raw,
            fail_at_offset: u64::MAX,
        };
        let err = scan_ring_records(&reader, id, sb, false, true, None, None)
            .err()
            .expect("MAC-authenticated unknown kind must fail closed");
        assert!(matches!(
            err,
            DbError::BlockJournal(JournalError::CorruptRecord { .. })
        ));
    }

    #[test]
    fn validate_superblocks_rejects_base_zero_with_wrong_hash() {
        let genesis = H256([0x55; 32]);
        let wrong_base = H256([0x66; 32]);
        let id = JournalIdentity {
            db_uuid: [0x77; 16],
            genesis_hash: genesis,
        };
        let cap = MIN_JOURNAL_RING_CAPACITY;
        let mut raw = vec![0u8; (JOURNAL_DATA_OFFSET + cap) as usize];
        let bad_sb0 = Superblock {
            generation: 0,
            ring_capacity: cap,
            base_block_number: 0,
            base_block_hash: wrong_base,
            head_offset: JOURNAL_DATA_OFFSET,
            head_epoch: 1,
            head_seq: 1,
        };
        let bad_sb1 = Superblock {
            generation: 1,
            ..bad_sb0
        };
        raw[0..SUPERBLOCK_LEN].copy_from_slice(&encode_superblock(id, bad_sb0));
        raw[SUPERBLOCK_LEN..JOURNAL_HEADER_LEN].copy_from_slice(&encode_superblock(id, bad_sb1));
        let len = raw.len() as u64;
        let reader = FaultyMemReader {
            data: raw,
            fail_at_offset: u64::MAX,
        };
        let err = validate_superblocks(&reader, len, id, false)
            .expect_err("superblock with base_block_number == 0 and wrong hash must fail closed");
        assert!(matches!(
            err,
            DbError::BlockJournal(JournalError::CorruptHeader(_))
        ));
    }

    #[test]
    fn taint_rechecked_after_acquiring_state_mutex() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let genesis = BlockId {
            number: 0,
            hash: H256([0xA1; 32]),
            state_root: H256::ZERO,
        };
        let id = JournalIdentity {
            db_uuid: [0xA2; 16],
            genesis_hash: genesis.hash,
        };
        let b1 = BlockId {
            number: 1,
            hash: H256([0xB1; 32]),
            state_root: H256::ZERO,
        };
        let b2 = BlockId {
            number: 2,
            hash: H256([0xB2; 32]),
            state_root: H256::ZERO,
        };

        for op in ["sync", "append", "rollback", "prune"] {
            let path = dir.path().join(format!("m2_{op}.journal"));
            let journal = Arc::new(
                BlockJournal::open_or_create_at_base_with_capacity(
                    &path,
                    id,
                    genesis,
                    MIN_JOURNAL_RING_CAPACITY,
                )
                .unwrap(),
            );
            journal.append_block(b1, genesis.hash, b"seed").unwrap();

            let guard = journal.state.lock().unwrap();
            let entered = Arc::new(AtomicBool::new(false));
            let j_worker = Arc::clone(&journal);
            let entered_w = Arc::clone(&entered);
            let handle = std::thread::spawn(move || {
                entered_w.store(true, Ordering::Release);
                match op {
                    "sync" => j_worker.sync(),
                    "append" => j_worker.append_block(b2, b1.hash, b"after-taint"),
                    "rollback" => j_worker.record_rollback(genesis),
                    "prune" => j_worker.prune_through(b1).map(|_| ()),
                    _ => unreachable!(),
                }
            });

            while !entered.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(25));
            journal.mark_tainted();
            drop(guard);

            let err = handle
                .join()
                .unwrap()
                .expect_err(&format!("{op} must fail closed after taint under state mutex"));
            assert!(
                matches!(err, DbError::BlockJournal(JournalError::Tainted)),
                "{op} returned unexpected error: {err:?}"
            );
        }
    }

    #[test]
    fn fault_injection_covers_write_cleanup_sync_rollback_superblock_and_growth() {
        fault_hooks::clear_fault();

        let dir = tempfile::tempdir().unwrap();
        let genesis = BlockId {
            number: 0,
            hash: H256([0x10; 32]),
            state_root: H256::ZERO,
        };
        let id = JournalIdentity {
            db_uuid: [0x20; 16],
            genesis_hash: genesis.hash,
        };
        let b1 = BlockId {
            number: 1,
            hash: H256([0x11; 32]),
            state_root: H256::ZERO,
        };
        let b2 = BlockId {
            number: 2,
            hash: H256([0x12; 32]),
            state_root: H256::ZERO,
        };

        // 1. Partial write fault with clean zero-page scrub rollback: MUST NOT taint!
        {
            let p = dir.path().join("fault_write_clean.journal");
            let j = BlockJournal::open_or_create_at_base_with_capacity(
                &p,
                id,
                genesis,
                MIN_JOURNAL_RING_CAPACITY,
            )
            .unwrap();
            j.append_block(b1, genesis.hash, b"ok1").unwrap();
            fault_hooks::arm_fault(fault_hooks::JournalFault::FailWritePartial);
            let err = j
                .append_block(b2, b1.hash, b"fail2")
                .expect_err("partial write must return Io error");
            assert!(matches!(err, DbError::Io(_)));
            assert!(!j.is_tainted(), "clean zero-page rollback must NOT taint writer");
            j.append_block(b2, b1.hash, b"retry2").unwrap();
            assert_eq!(j.scrub().unwrap().active_entries, 2);
        }

        // 2. Partial write fault + failed cleanup -> MUST taint fail-closed; reopen discards torn page!
        {
            let p = dir.path().join("fault_write_cleanup.journal");
            let j = BlockJournal::open_or_create_at_base_with_capacity(
                &p,
                id,
                genesis,
                MIN_JOURNAL_RING_CAPACITY,
            )
            .unwrap();
            j.append_block(b1, genesis.hash, b"ok1").unwrap();
            fault_hooks::arm_fault(fault_hooks::JournalFault::FailWriteAndCleanup);
            assert!(matches!(
                j.append_block(b2, b1.hash, b"fail2").unwrap_err(),
                DbError::Io(_)
            ));
            assert!(j.is_tainted(), "failed cleanup MUST taint writer");
            assert!(matches!(
                j.append_block(b2, b1.hash, b"blocked").unwrap_err(),
                DbError::BlockJournal(JournalError::Tainted)
            ));
            drop(j);
            let j2 = BlockJournal::open_existing(&p, id).unwrap();
            assert_eq!(j2.stats().truncated_tail_bytes, JOURNAL_ALIGN as u64);
            assert_eq!(j2.entries().len(), 1);
            assert_eq!(j2.entries()[0].block, b1);
            assert_eq!(j2.scrub().unwrap().active_entries, 1);
        }

        // 3. `sync_data()` fault on append -> MUST taint fail-closed; reopen recovers written entry.
        {
            let p = dir.path().join("fault_sync_append.journal");
            let j = BlockJournal::open_or_create_at_base_with_capacity(
                &p,
                id,
                genesis,
                MIN_JOURNAL_RING_CAPACITY,
            )
            .unwrap();
            j.append_block(b1, genesis.hash, b"ok1").unwrap();
            fault_hooks::arm_fault(fault_hooks::JournalFault::FailSyncAppend);
            assert!(matches!(
                j.append_block(b2, b1.hash, b"syncfail2").unwrap_err(),
                DbError::Io(_)
            ));
            assert!(j.is_tainted());
            assert!(matches!(
                j.sync().unwrap_err(),
                DbError::BlockJournal(JournalError::Tainted)
            ));
            drop(j);
            let j2 = BlockJournal::open_existing(&p, id).unwrap();
            assert_eq!(j2.entries().len(), 2);
            assert_eq!(j2.scrub().unwrap().active_entries, 2);
        }

        // 4. `sync_data()` fault on `record_rollback` -> MUST taint fail-closed!
        {
            let p = dir.path().join("fault_sync_rb.journal");
            let j = BlockJournal::open_or_create_at_base_with_capacity(
                &p,
                id,
                genesis,
                MIN_JOURNAL_RING_CAPACITY,
            )
            .unwrap();
            j.append_block(b1, genesis.hash, b"ok1").unwrap();
            fault_hooks::arm_fault(fault_hooks::JournalFault::FailSyncRollback);
            assert!(matches!(
                j.record_rollback(genesis).unwrap_err(),
                DbError::Io(_)
            ));
            assert!(j.is_tainted());
            drop(j);
            let j2 = BlockJournal::open_existing(&p, id).unwrap();
            assert!(j2.entries().is_empty());
        }

        // 5. `sync_data()` fault on O(1) `prune_through` superblock flip -> MUST taint fail-closed;
        //    reopen recovers cleanly (no data loss)!
        {
            let p = dir.path().join("fault_sync_sb.journal");
            let j = BlockJournal::open_or_create_at_base_with_capacity(
                &p,
                id,
                genesis,
                MIN_JOURNAL_RING_CAPACITY,
            )
            .unwrap();
            j.append_block(b1, genesis.hash, b"ok1").unwrap();
            j.append_block(b2, b1.hash, b"ok2").unwrap();
            fault_hooks::arm_fault(fault_hooks::JournalFault::FailSyncSuperblock);
            assert!(matches!(j.prune_through(b1).unwrap_err(), DbError::Io(_)));
            assert!(j.is_tainted());
            drop(j);
            let j2 = BlockJournal::open_existing(&p, id).unwrap();
            assert_eq!(j2.stats().base_block_number, 1);
            assert_eq!(j2.entries().len(), 1);
            assert_eq!(j2.entries()[0].block, b2);
        }

        // 6. `sync_parent_dir()` fault post-rename during atomic ring growth -> MUST taint
        //    fail-closed with grown handle aligned; reopen sees all entries!
        {
            let p = dir.path().join("fault_post_rename_grow.journal");
            let j = BlockJournal::open_or_create_at_base_with_capacity(
                &p,
                id,
                genesis,
                MIN_JOURNAL_RING_CAPACITY,
            )
            .unwrap();
            let big = vec![0xAB; 24 * 1024]; // 28 KiB aligned per block
            j.append_block(b1, genesis.hash, &big).unwrap();
            j.append_block(b2, b1.hash, &big).unwrap();
            // 2 * 28 KiB = 56 KiB used in 64 KiB ring; 3rd 28 KiB block triggers atomic ring growth!
            let b3 = BlockId {
                number: 3,
                hash: H256([0x13; 32]),
                state_root: H256::ZERO,
            };
            fault_hooks::arm_fault(fault_hooks::JournalFault::FailPostRenameDirSync);
            assert!(matches!(j.append_block(b3, b2.hash, &big).unwrap_err(), DbError::Io(_)));
            assert!(j.is_tainted());
            assert!(j.stats().ring_capacity > MIN_JOURNAL_RING_CAPACITY);
            assert_eq!(j.entries().len(), 2);
            drop(j);
            let j2 = BlockJournal::open_existing(&p, id).unwrap();
            assert_eq!(j2.entries().len(), 2);
            assert_eq!(j2.entries()[1].block, b2);
            assert_eq!(j2.scrub().unwrap().active_entries, 2);
        }

        fault_hooks::clear_fault();
    }

    #[test]
    fn circular_ring_multi_epoch_wrap_recycle_and_superblock_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("wrap_recycle.journal");
        let genesis = BlockId {
            number: 0,
            hash: H256([0x99; 32]),
            state_root: H256::ZERO,
        };
        let id = JournalIdentity {
            db_uuid: [0x88; 16],
            genesis_hash: genesis.hash,
        };

        // 64 KiB ring = 16 × 4 KiB slots. Append & prune 100 blocks (6+ full laps!) with ZERO growth!
        let j = BlockJournal::open_or_create_at_base_with_capacity(
            &p,
            id,
            genesis,
            MIN_JOURNAL_RING_CAPACITY,
        )
        .unwrap();
        let mut chain = vec![genesis];
        for n in 1..=100u64 {
            let parent = *chain.last().unwrap();
            let blk = BlockId {
                number: n,
                hash: keccak256(&[&b"wrap"[..], &n.to_le_bytes()].concat()),
                state_root: H256::ZERO,
            };
            // Alternate 1-page (500 B) and 2-page (5000 B) payloads so both `WRAP` barrier and
            // exact-end wrap paths are exercised across multiple epochs!
            let payload = if n % 3 == 0 {
                vec![(n & 0xFF) as u8; 5000]
            } else {
                vec![(n & 0xFF) as u8; 500]
            };
            j.append_block(blk, parent.hash, &payload).unwrap();
            chain.push(blk);
            if n >= 4 && n % 2 == 0 {
                j.prune_through(chain[(n - 3) as usize]).unwrap();
            }
        }
        let st = j.stats();
        assert_eq!(st.ring_capacity, MIN_JOURNAL_RING_CAPACITY);
        assert_eq!(st.growths, 0, "pruned circular ring must recycle without growing");
        assert!(st.wraps >= 6, "expected >= 6 ring wraps, got {}", st.wraps);
        assert!(st.cur_epoch >= 7, "expected >= 7 epochs, got {}", st.cur_epoch);
        assert_eq!(j.scrub().unwrap().active_entries, st.entries);
        drop(j);

        // Regression for Opus H2: read-only scrub AND clean writable reopen on a multi-epoch
        // recycled ring with mixed 1-page & 2-page payloads MUST pass with truncated_tail_bytes == 0!
        {
            let ro = BlockJournal::open_read_only(&p, id).unwrap();
            assert_eq!(ro.stats().truncated_tail_bytes, 0);
            assert_eq!(ro.scrub().unwrap().active_entries, st.entries);
        }
        {
            let clean = BlockJournal::open_existing(&p, id).unwrap();
            assert_eq!(
                clean.stats().truncated_tail_bytes,
                0,
                "healthy recycled ring must report 0 truncated_tail_bytes"
            );
            assert!(!clean.stats().superblock_fallback_repaired);
            assert_eq!(clean.scrub().unwrap().active_entries, st.entries);
        }

        // Corrupt the newer superblock slot (simulating mid-prune power loss) -> open falls back
        // to the intact alternate superblock slot cleanly AND reports `superblock_fallback_repaired`!
        {
            let f = OpenOptions::new().read(true).write(true).open(&p).unwrap();
            let mut s0 = [0u8; SUPERBLOCK_LEN];
            let mut s1 = [0u8; SUPERBLOCK_LEN];
            f.read_exact_at(&mut s0, 0).unwrap();
            f.read_exact_at(&mut s1, SUPERBLOCK_LEN as u64).unwrap();
            let g0 = u64::from_le_bytes(s0[64..72].try_into().unwrap());
            let g1 = u64::from_le_bytes(s1[64..72].try_into().unwrap());
            let newer_slot_off = if g1 > g0 { SUPERBLOCK_LEN as u64 } else { 0 };
            f.write_all_at(&[0xFF; 32], newer_slot_off).unwrap();
            f.sync_all().unwrap();
        }
        let j_rec = BlockJournal::open_existing(&p, id).unwrap();
        assert!(j_rec.stats().superblock_fallback_repaired);
        assert_eq!(j_rec.head(), Some(chain[100]));
        assert!(j_rec.stats().base_block_number <= 97);
        // Writable reopen repaired the torn superblock slot -> strict scrub passes!
        assert_eq!(j_rec.scrub().unwrap().active_entries, j_rec.entries().len());
    }

    #[test]
    fn nosync_out_of_order_crash_recovers_synced_prefix_and_scrubs_orphan() {
        // Regression for Opus H1 + M3:
        // 1. B1 is synced (`synced_seq = 1`), then B2 and B3 are appended via `append_block_nosync`
        //    (both carry `synced_seq = 1`).
        // 2. Simulate power loss where B3 landed on disk while B2 did NOT (zero B2's page).
        // 3. Reopen MUST recover B1 cleanly (B3 has `synced_seq = 1 < exp_seq = 2`, so it is a
        //    legal unsynced orphan, NOT mid-ring bit-rot!) and scrub B3's orphan header so
        //    subsequent appends & `scrub()` succeed cleanly!
        // 4. By contrast, zeroing B1 while B2 WAS synced (`synced_seq = 1 >= exp_seq = 1`) MUST
        //    still fail closed with `CorruptRecord`, and `scrub()` MUST fail closed if the last
        //    committed record is zeroed!
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("nosync_ooo.journal");
        let genesis = BlockId {
            number: 0,
            hash: H256([0x41; 32]),
            state_root: H256::ZERO,
        };
        let id = JournalIdentity {
            db_uuid: [0x42; 16],
            genesis_hash: genesis.hash,
        };
        let b1 = BlockId {
            number: 1,
            hash: H256([0x51; 32]),
            state_root: H256::ZERO,
        };
        let b2 = BlockId {
            number: 2,
            hash: H256([0x52; 32]),
            state_root: H256::ZERO,
        };
        let b3 = BlockId {
            number: 3,
            hash: H256([0x53; 32]),
            state_root: H256::ZERO,
        };

        {
            let j = BlockJournal::open_or_create_at_base_with_capacity(
                &p,
                id,
                genesis,
                MIN_JOURNAL_RING_CAPACITY,
            )
            .unwrap();
            j.append_block(b1, genesis.hash, b"synced1").unwrap();
            j.append_block_nosync(b2, b1.hash, b"nosync2").unwrap();
            j.append_block_nosync(b3, b2.hash, b"nosync3").unwrap();
        }
        // Erase B2's page (slot 1 at `JOURNAL_DATA_OFFSET + 4096`) while leaving B3 (slot 2) intact.
        {
            let f = OpenOptions::new().read(true).write(true).open(&p).unwrap();
            f.write_all_at(&ZERO_PAGE, JOURNAL_DATA_OFFSET + JOURNAL_ALIGN as u64)
                .unwrap();
            f.sync_all().unwrap();
        }
        let j_rec = BlockJournal::open_existing(&p, id)
            .expect("nosync out-of-order crash must recover synced prefix B1 cleanly");
        assert_eq!(j_rec.entries().len(), 1);
        assert_eq!(j_rec.entries()[0].block, b1);
        assert_eq!(j_rec.scrub().unwrap().active_entries, 1);

        // M3 check: zeroing committed record B1 while writer expects `next_seq = 2` -> `scrub()`
        // MUST fail closed!
        {
            let f = OpenOptions::new().read(true).write(true).open(&p).unwrap();
            f.write_all_at(&ZERO_PAGE, JOURNAL_DATA_OFFSET).unwrap();
            f.sync_all().unwrap();
        }
        let err = j_rec
            .scrub()
            .expect_err("scrub must fail closed when last committed record is zeroed");
        assert!(matches!(
            err,
            DbError::BlockJournal(JournalError::CorruptRecord { .. })
        ));
    }

    #[test]
    fn nosync_then_synced_append_and_prune_advance_synced_seq_watermark() {
        let dir = tempfile::tempdir().unwrap();
        let genesis = BlockId {
            number: 0,
            hash: H256([0x61; 32]),
            state_root: H256::ZERO,
        };
        let id = JournalIdentity {
            db_uuid: [0x62; 16],
            genesis_hash: genesis.hash,
        };
        let b1 = BlockId {
            number: 1,
            hash: H256([0x71; 32]),
            state_root: H256::ZERO,
        };
        let b2 = BlockId {
            number: 2,
            hash: H256([0x72; 32]),
            state_root: H256::ZERO,
        };
        let b3 = BlockId {
            number: 3,
            hash: H256([0x73; 32]),
            state_root: H256::ZERO,
        };

        // 1. `nosync` b1 + `nosync` b2 followed by synced `append_block(b3)`: b3's header MUST
        //    encode `synced_seq >= 2` so corrupting b2 fails closed instead of silently truncating!
        let p1 = dir.path().join("nosync_then_sync.journal");
        {
            let j = BlockJournal::open_or_create_at_base_with_capacity(
                &p1,
                id,
                genesis,
                MIN_JOURNAL_RING_CAPACITY,
            )
            .unwrap();
            j.append_block_nosync(b1, genesis.hash, b"b1").unwrap();
            j.append_block_nosync(b2, b1.hash, b"b2").unwrap();
            j.append_block(b3, b2.hash, b"b3").unwrap();
        }
        {
            let f = OpenOptions::new().read(true).write(true).open(&p1).unwrap();
            f.write_all_at(&ZERO_PAGE, JOURNAL_DATA_OFFSET + JOURNAL_ALIGN as u64)
                .unwrap();
            f.sync_all().unwrap();
        }
        let err = BlockJournal::open_existing(&p1, id)
            .err()
            .expect("bit-rot in synced batch predecessor b2 MUST fail closed");
        assert!(matches!(
            err,
            DbError::BlockJournal(JournalError::CorruptRecord { .. })
        ));

        // 2. `prune_through(b1)` calls `sync_data()` and MUST advance `synced_seq` through b2 so
        //    subsequent `append_block_nosync(b3)` encodes `synced_seq >= 2`.
        let p2 = dir.path().join("prune_synced_seq.journal");
        {
            let j = BlockJournal::open_or_create_at_base_with_capacity(
                &p2,
                id,
                genesis,
                MIN_JOURNAL_RING_CAPACITY,
            )
            .unwrap();
            j.append_block(b1, genesis.hash, b"b1").unwrap();
            j.append_block_nosync(b2, b1.hash, b"b2").unwrap();
            assert_eq!(j.prune_through(b1).unwrap(), 1);
            j.append_block_nosync(b3, b2.hash, b"b3").unwrap();
        }
        {
            let f = OpenOptions::new().read(true).write(true).open(&p2).unwrap();
            f.write_all_at(&ZERO_PAGE, JOURNAL_DATA_OFFSET + JOURNAL_ALIGN as u64)
                .unwrap();
            f.sync_all().unwrap();
        }
        let err2 = BlockJournal::open_existing(&p2, id)
            .err()
            .expect("bit-rot in b2 synced by prune_through MUST fail closed");
        assert!(matches!(
            err2,
            DbError::BlockJournal(JournalError::CorruptRecord { .. })
        ));
    }

    #[test]
    fn scan_ring_enforces_guard_page_and_checked_seq_overflow() {
        let genesis = H256([0x81; 32]);
        let id = JournalIdentity {
            db_uuid: [0x82; 16],
            genesis_hash: genesis,
        };
        let cap = MIN_JOURNAL_RING_CAPACITY;

        // 1. Sequence overflow (`head_seq = u64::MAX`) MUST return `CorruptRecord`, never panic.
        let mut raw = vec![0u8; (JOURNAL_DATA_OFFSET + cap) as usize];
        let sb_overflow = Superblock {
            generation: 1,
            ring_capacity: cap,
            base_block_number: 0,
            base_block_hash: genesis,
            head_offset: JOURNAL_DATA_OFFSET,
            head_epoch: 1,
            head_seq: u64::MAX,
        };
        let b1 = BlockId {
            number: 1,
            hash: H256([0x83; 32]),
            state_root: H256::ZERO,
        };
        let hdr = encode_block_header(id, 1, u64::MAX, u64::MAX - 1, b1, genesis, b"x");
        let off = JOURNAL_DATA_OFFSET as usize;
        raw[off..off + RECORD_HEADER_LEN].copy_from_slice(&hdr);
        raw[off + RECORD_HEADER_LEN] = b'x';
        let reader = FaultyMemReader {
            data: raw,
            fail_at_offset: u64::MAX,
        };
        let err = scan_ring_records(&reader, id, sb_overflow, false, true, None, None)
            .err()
            .expect("head_seq == u64::MAX must fail closed with CorruptRecord");
        assert!(matches!(
            err,
            DbError::BlockJournal(JournalError::CorruptRecord { .. })
        ));

        // 2. Wrapped ring without 4 KiB guard page (`offset + rec_len == sb.head_offset`) MUST
        //    fail closed with `CorruptRecord` so `write_offset` can never collide with `head_offset`.
        let mut raw2 = vec![0u8; (JOURNAL_DATA_OFFSET + cap) as usize];
        let sb_wrap = Superblock {
            generation: 2,
            ring_capacity: cap,
            base_block_number: 0,
            base_block_hash: genesis,
            head_offset: JOURNAL_DATA_OFFSET + JOURNAL_ALIGN as u64,
            head_epoch: 1,
            head_seq: 1,
        };
        // Put a WRAP record at `head_offset` (epoch 1, seq 1) -> jumps to `JOURNAL_DATA_OFFSET`
        // with `exp_epoch = 2`, then put a 4 KiB block record at `JOURNAL_DATA_OFFSET` whose end
        // equals `sb.head_offset` (zero guard page!).
        let wrap_hdr = encode_wrap_record(id, 1, 1, 0);
        let w_off = sb_wrap.head_offset as usize;
        raw2[w_off..w_off + RECORD_HEADER_LEN].copy_from_slice(&wrap_hdr);
        let b_hdr = encode_block_header(id, 2, 2, 1, b1, genesis, b"y");
        raw2[off..off + RECORD_HEADER_LEN].copy_from_slice(&b_hdr);
        raw2[off + RECORD_HEADER_LEN] = b'y';
        let reader2 = FaultyMemReader {
            data: raw2,
            fail_at_offset: u64::MAX,
        };
        let err2 = scan_ring_records(&reader2, id, sb_wrap, false, true, None, None)
            .err()
            .expect("wrapped record violating 4 KiB guard page must fail closed");
        assert!(matches!(
            err2,
            DbError::BlockJournal(JournalError::CorruptRecord { .. })
        ));
    }
}
