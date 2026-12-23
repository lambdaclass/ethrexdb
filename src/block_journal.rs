#![forbid(unsafe_code)]

//! Optional crash-safe, append-only **L2 Logical Block Journal** (`ethrexdb.journal`).
//!
//! Designed for L2 sequencers and fast-block nodes that issue low-latency soft confirmations /
//! preconfirmations while keeping `ethrexdb`'s CoW state tree on asynchronous background
//! checkpoints (`async_checkpoint = true`, `checkpoint_lag > 0`):
//!
//! - **Zero impact on L1 hot paths:** This module is 100% opt-in and lives strictly outside
//!   `ethrexdb`'s L1 read, Merkle, cache, and CoW checkpoint hot paths. When not attached, L1 reads
//!   and Merkle commits execute zero extra instructions, zero extra allocations, and zero extra
//!   syscalls (`EthrexStateStore::checkpoint_through`, `rollback*`, and `shutdown` perform only a
//!   single lock-free `ArcSwapOption` load).
//! - **Logical command WAL (~1× write amplification, sub-millisecond `fdatasync`):** Instead of
//!   duplicating megabytes of state diffs or paying CoW 4 KiB page write amplification on every
//!   L2 block, the journal persists the compact opaque block payload (e.g. RLP block or ordered
//!   sequencer transactions) bound to `(block_number, block_hash, parent_hash, state_root)` with a
//!   hardware-accelerated CRC32C payload checksum, a 64-bit keyed Keccak256 header MAC, single
//!   vectored `writev(2)` I/O (zero temporary `Vec` allocation), and `sync_data()`.
//! - **Identity- and base-bound fail-closed header (`EDBJRNL1`, 112 B):** Bound to
//!   `(db_uuid, genesis_hash, base_block_number, base_block_hash)` and created with `0o600`
//!   permissions and `O_NOFOLLOW` so a journal belonging to another database, chain, or fork can
//!   never attach.
//! - **Crash, writeback, & torn-tail recovery (strictly fail-closed on I/O errors & mid-file
//!   bit-rot, DoS-resistant):**
//!   - Every OS I/O error (`EIO`, etc.) during header validation, record scanning, or forward resync
//!     lookahead propagates as `DbError::Io` — never swallowed as EOF truncation.
//!   - Partial or corrupted *final* records left by mid-append power loss / `SIGKILL` (bounded by
//!     one maximum record `128 B + 64 MiB`) are cleanly discarded on writable reopen, while any
//!     tail larger than one maximum record, any mid-file corruption followed by a 64-bit keyed
//!     Keccak256 MAC-authenticated header, or any MAC-authenticated record with invalid
//!     kind/reserved/length **fails closed** with [`JournalError::CorruptRecord`].
//!   - Writable reopen unconditionally rewrites the recovered prefix atomically through
//!     `<path>.tmp` (`O_CREAT|O_EXCL|O_NOFOLLOW`, `0o600`) + exclusive `flock` + `sync_all` +
//!     `rename` + parent-directory `fsync`, eliminating Linux post-`fsync`-error clean-page-cache
//!     hazards and in-place truncation windows.
//! - **Fail-closed writer tainting:** Any ambiguous `sync_data()` / post-rename failure taints the
//!   writer ([`JournalError::Tainted`]) so subsequent appends cannot overwrite misaligned offsets.
//! - **Reorg-safe rollback markers:** Appending a synced `Rollback` record ensures rolled-back
//!   blocks can never resurrect after a crash.
//! - **Atomic lock-preserving pruning:** Once `Database::durable_head()` advances,
//!   [`BlockJournal::prune_through`] verifies strict lineage against `(base_number, base_hash)`
//!   and active entries, compacts the journal into symlink-safe `O_CREAT|O_EXCL|O_NOFOLLOW`
//!   `<path>.tmp` (`0o600`), acquires an exclusive `flock` on the new inode *before* `rename`,
//!   fsyncs file and parent directory, and swaps the handle with zero lock gap. Openers verify
//!   `fstat(fd) == lstat(path)` (`dev`, `ino`) after `flock` to close the POSIX `flock`+`rename`
//!   inode-swap race.

//! - **Storage hardware note:** Journal records are packed sequentially without 4 KiB sector
//!   padding to minimize write amplification (~1×). Production deployments requiring strict
//!   power-loss durability should run on storage with power-loss protection (PLP) or atomic sector
//!   writes so an interrupted append cannot corrupt bytes belonging to the previously synced
//!   record sharing the same physical sector.

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, ErrorKind, IoSlice, Read, Seek, SeekFrom, Write};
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

/// On-disk magic bytes for `ethrexdb.journal` v1 files.
pub const JOURNAL_MAGIC_V1: &[u8; 8] = b"EDBJRNL1";
/// On-disk format version for `ethrexdb.journal`.
pub const JOURNAL_VERSION_V1: u32 = 1;
/// Fixed header size in bytes (112 B):
/// `[0..8]` magic, `[8..12]` version, `[12..16]` flags, `[16..32]` db_uuid,
/// `[32..64]` genesis_hash, `[64..72]` base_block_number, `[72..104]` base_block_hash,
/// `[104..108]` reserved, `[108..112]` header CRC32C.
pub const JOURNAL_HEADER_LEN: usize = 112;
/// Per-record magic bytes.
const RECORD_MAGIC: &[u8; 4] = b"JREC";
/// Fixed per-record header size in bytes (128 B, cache-line / power-of-two aligned):
/// `[0..4]` magic, `[4]` kind, `[5..8]` reserved, `[8..16]` block_number,
/// `[16..48]` block_hash, `[48..80]` parent_hash, `[80..112]` state_root,
/// `[112..116]` payload_len, `[116..120]` payload_crc32c, `[120..128]` keyed header_mac.
const RECORD_HEADER_LEN: usize = 128;
/// Record kind for a sequenced/committed L2 block payload.
const RECORD_KIND_BLOCK: u8 = 1;
/// Record kind for a synced rollback / reorg truncation marker.
const RECORD_KIND_ROLLBACK: u8 = 2;

/// Maximum accepted payload size per journal block (`64 MiB`), protecting against OOM on
/// corrupted length headers while comfortably accommodating high-gas L2 blocks.
pub const MAX_JOURNAL_PAYLOAD_LEN: usize = 64 * 1024 * 1024;
/// Maximum size in bytes of a single valid record (`128 B + 64 MiB`). A torn tail from a single
/// synced append can never exceed this ceiling.
const MAX_RECORD_LEN: u64 = RECORD_HEADER_LEN as u64 + MAX_JOURNAL_PAYLOAD_LEN as u64;
/// Streaming chunk size for `has_subsequent_valid_record` (4 MiB, bounded O(1) RAM).
const RECOVERY_SCAN_CHUNK_BYTES: usize = 4 * 1024 * 1024;
/// Restrictive Unix permissions (`rw-------`) for newly created journal files containing `db_uuid`.
const JOURNAL_FILE_MODE: u32 = 0o600;
/// `O_NOFOLLOW` flag bit for symlink-safe file opens on Unix.
const O_NOFOLLOW_FLAGS: i32 = rustix::fs::OFlags::NOFOLLOW.bits() as i32;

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
    pub appends: u64,
    pub rollbacks: u64,
    pub prunes: u64,
    pub recovered_entries: usize,
    pub truncated_tail_bytes: u64,
}

/// Deep scrub verification report returned by [`BlockJournal::scrub`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JournalScrubReport {
    pub records_verified: u64,
    pub active_entries: usize,
    pub bytes_verified: u64,
    pub file_len: u64,
}

struct JournalState {
    file: File,
    write_offset: u64,
    cursor_at_write_offset: bool,
    base_block_number: u64,
    base_block_hash: H256,
    entries: Vec<JournalEntry>,
    payload_bytes: u64,
    /// Records appended (including rollbacks) since last prune; helps decide when pruning is useful.
    total_records_in_file: u64,
}

impl JournalState {
    #[inline]
    fn head_number(&self) -> u64 {
        self.entries
            .last()
            .map_or(self.base_block_number, |e| e.block.number)
    }
}

/// Crash-safe, identity-bound, append-only L2 Logical Block Journal (`ethrexdb.journal`).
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
    recovered_entries: usize,
    truncated_tail_bytes: u64,
}

impl BlockJournal {
    /// Open an existing `ethrexdb.journal` sidecar or create a new one bound to `identity` with
    /// initial base `(0, identity.genesis_hash)`.
    ///
    /// Acquires a non-blocking exclusive `flock(LOCK_EX | LOCK_NB)` with `O_NOFOLLOW`, verifies
    /// `fstat(fd) == lstat(path)` (`dev`, `ino`), cleans up any orphaned `.tmp` only *after*
    /// owning the lock, validates the 112-byte CRC32C header against `(db_uuid, genesis_hash)`,
    /// replays all valid records (failing closed on I/O errors and mid-file corruption), and
    /// atomically rewrites the verified prefix via `.tmp` + `sync_all` + `rename` +
    /// `sync_parent_dir` so recovered entries are guaranteed durable on disk.
    pub fn open_or_create(path: &Path, identity: JournalIdentity) -> Result<Self> {
        let genesis_base = BlockId {
            number: 0,
            hash: identity.genesis_hash,
            state_root: H256::ZERO,
        };
        Self::open_or_create_at_base(path, identity, genesis_base)
    }

    /// Open an existing `ethrexdb.journal` sidecar or create a new one whose initial header records
    /// `initial_base` (e.g. `db.durable_head().block` when enabling L2 mode on an already-synced
    /// database). Ignored when opening an existing non-empty journal.
    pub fn open_or_create_at_base(
        path: &Path,
        identity: JournalIdentity,
        initial_base: BlockId,
    ) -> Result<Self> {
        Self::open_writable_inner(path, identity, Some(initial_base), &[], None)
    }

    /// Crate-internal variant of [`Self::open_or_create_at_base`] that verifies `lineage`
    /// (typically `&[durable, head]`) *before* performing the atomic rewrite on disk, so a
    /// rejected attach never mutates a mismatched journal or overwrites a 0-byte file.
    ///
    /// When `prune_floor` is `Some(pf)`, payloads for blocks `<= pf.number` are CRC/MAC-verified
    /// in streaming O(1) RAM without being retained in memory and the rewrite compacts the header
    /// base directly to `pf` (preventing restart OOM loops if pruning was previously skipped).
    pub(crate) fn open_or_create_at_base_verified(
        path: &Path,
        identity: JournalIdentity,
        initial_base: BlockId,
        lineage: &[BlockId],
        prune_floor: Option<BlockId>,
    ) -> Result<Self> {
        Self::open_writable_inner(path, identity, Some(initial_base), lineage, prune_floor)
    }

    /// Open an **existing** non-empty `ethrexdb.journal` sidecar for writing. Fails closed if the
    /// file is missing or 0 bytes (recommended on sequencer restarts so a misconfigured path or
    /// unmounted volume can never silently start with an empty journal).
    pub fn open_existing(path: &Path, identity: JournalIdentity) -> Result<Self> {
        Self::open_writable_inner(path, identity, None, &[], None)
    }

    /// Crate-internal variant of [`Self::open_existing`] that verifies `lineage` *before*
    /// rewriting the journal on disk and optionally streams/compacts payloads `<= prune_floor`.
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
        create_base: Option<BlockId>,
        lineage: &[BlockId],
        prune_floor: Option<BlockId>,
    ) -> Result<Self> {
        if let Some(initial_base) = create_base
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
        if create_base.is_some() {
            opts.create(true);
        }
        let mut old_file = opts.open(path).map_err(|e| DbError::Io(IoError::Os(e)))?;

        // Acquire exclusive `flock` FIRST so a second process can NEVER delete an active writer's
        // in-flight `<path>.tmp` file during `prune_through` or recovery rewrite!
        lock_exclusive(&old_file).map_err(DbError::Io)?;
        // Close the POSIX `flock` + `rename` inode-swap race: verify `old_file` is still the live
        // non-symlink directory entry at `path` BEFORE touching `<path>.tmp` or mutating disk.
        verify_locked_inode_matches_path(&old_file, path)?;

        // Safe to clean up any stale `.tmp` left by an interrupted prune/open now that we own the lock.
        let tmp_path = temp_path_for(path);
        if tmp_path.symlink_metadata().is_ok() {
            let _ = std::fs::remove_file(&tmp_path);
        }

        let file_len = old_file
            .metadata()
            .map_err(|e| DbError::Io(IoError::Os(e)))?
            .len();

        let (mut base_number, mut base_hash, mut entries, truncated_tail_bytes) = if file_len == 0 {
            let Some(initial_base) = create_base else {
                return Err(JournalError::CorruptHeader("empty journal file".into()).into());
            };
            (initial_base.number, initial_base.hash, Vec::new(), 0u64)
        } else {
            let (base_num, base_h) = validate_header(&mut old_file, file_len, identity)?;
            let retain_after = prune_floor.map(|b| b.number);
            let scan = scan_records(
                &mut old_file,
                file_len,
                identity,
                base_num,
                base_h,
                false,
                true,
                retain_after,
            )?;
            let truncated = file_len.saturating_sub(scan.valid_end);
            (base_num, base_h, scan.entries, truncated)
        };

        // Verify caller-supplied database lineage BEFORE rewriting disk so a rejected attach
        // NEVER destroys torn-tail / rollback forensic evidence or writes a header over a 0-byte
        // file when `head != durable`.
        for &block in lineage {
            if let Err(err) = check_lineage(base_number, base_hash, &entries, block) {
                if file_len == 0 && !existed_before {
                    let _ = std::fs::remove_file(path);
                }
                let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
                return Err(err);
            }
        }
        if let Some(pf) = prune_floor
            && pf.number > base_number
        {
            if let Err(err) = check_lineage(base_number, base_hash, &entries, pf) {
                if file_len == 0 && !existed_before {
                    let _ = std::fs::remove_file(path);
                }
                let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
                return Err(err);
            }
            let drop_n = entries
                .iter()
                .take_while(|e| e.block.number <= pf.number)
                .count();
            entries.drain(..drop_n);
            base_number = pf.number;
            base_hash = pf.hash;
        }

        // Unconditionally rewrite via atomic `.tmp` (`O_CREAT|O_EXCL|O_NOFOLLOW`, `0o600`) +
        // `flock` + `sync_all` + `rename` + `sync_parent_dir`:
        // 1. On initial creation, avoids leaving a truncated partial header on crash.
        // 2. On reopen, guarantees every recovered entry (and any rollback compaction / tail
        //    truncation) is freshly written and fsynced to disk, defeating Linux clean-page-cache
        //    hazards after a prior failed writeback (`fsync` error) or `SIGKILL` before `fdatasync`.
        // 3. Original file remains untouched until the atomic rename succeeds.
        let (new_file, new_offset) = match write_compacted_journal(
            path,
            identity,
            base_number,
            base_hash,
            &entries,
        ) {
            Ok(ok) => ok,
            Err(CompactionError::PreRename(err)) => {
                if file_len == 0 && !existed_before {
                    let _ = std::fs::remove_file(path);
                }
                let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
                return Err(err);
            }
            Err(CompactionError::PostRename { file, err, .. }) => {
                let _ = rustix::fs::flock(&file, rustix::fs::FlockOperation::Unlock);
                let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
                return Err(err);
            }
        };

        // Unlock & drop old inode only AFTER replacement is locked, renamed, and dir-synced.
        let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
        drop(old_file);

        let payload_bytes: u64 = entries.iter().map(|e| e.payload.len() as u64).sum();
        let recovered_entries = entries.len();
        let total_records = entries.len() as u64;

        Ok(Self {
            path: path.to_path_buf(),
            identity,
            read_only: false,
            tainted: AtomicBool::new(false),
            max_payload_bytes: AtomicU64::new(0),
            state: Mutex::new(JournalState {
                file: new_file,
                write_offset: new_offset,
                cursor_at_write_offset: true,
                base_block_number: base_number,
                base_block_hash: base_hash,
                entries,
                payload_bytes,
                total_records_in_file: total_records,
            }),
            appends: AtomicU64::new(0),
            rollbacks: AtomicU64::new(0),
            prunes: AtomicU64::new(0),
            recovered_entries,
            truncated_tail_bytes,
        })
    }

    /// Open an existing `ethrexdb.journal` sidecar strictly read-only (`O_RDONLY | O_NOFOLLOW`)
    /// under a non-blocking shared `flock(LOCK_SH | LOCK_NB)`. Never creates, modifies, or
    /// truncates.
    ///
    /// Note: Because read-only open never syncs or rewrites disk, entries visible on the same boot
    /// after an unclean shutdown may still reside only in the OS page cache until a writable open
    /// runs.
    pub fn open_read_only(path: &Path, identity: JournalIdentity) -> Result<Self> {
        let mut file = OpenOptions::new()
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

        let (base_number, base_hash, entries, total_records, truncated_tail_bytes) =
            if file_len == 0 {
                return Err(JournalError::CorruptHeader("empty journal file".into()).into());
            } else {
                let (base_num, base_h) = validate_header(&mut file, file_len, identity)?;
                let scan = scan_records(
                    &mut file, file_len, identity, base_num, base_h, false, true, None,
                )?;
                let truncated = file_len.saturating_sub(scan.valid_end);
                (base_num, base_h, scan.entries, scan.records_seen, truncated)
            };

        let payload_bytes: u64 = entries.iter().map(|e| e.payload.len() as u64).sum();
        let recovered_entries = entries.len();

        Ok(Self {
            path: path.to_path_buf(),
            identity,
            read_only: true,
            tainted: AtomicBool::new(false),
            max_payload_bytes: AtomicU64::new(0),
            state: Mutex::new(JournalState {
                file,
                write_offset: file_len,
                cursor_at_write_offset: false,
                base_block_number: base_number,
                base_block_hash: base_hash,
                entries,
                payload_bytes,
                total_records_in_file: total_records,
            }),
            appends: AtomicU64::new(0),
            rollbacks: AtomicU64::new(0),
            prunes: AtomicU64::new(0),
            recovered_entries,
            truncated_tail_bytes,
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

    /// Return the current header `base_block_number`.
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
    /// header base `(base_block_number, base_block_hash)` or an active entry at `block.number`).
    ///
    /// Fails closed with:
    /// - [`JournalError::BaseAheadOfDurable`] if `block.number < base_block_number` (pruned blocks
    ///   missing from database, e.g. restored backup or `RootPage` fallback),
    /// - [`JournalError::JournalBehindDatabase`] if `block.number > journal_head` (missing
    ///   journal payload),
    /// - [`JournalError::ForkMismatch`] if the block number matches but the hash differs.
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
    ///
    /// Returns `Ok(true)` if at least one active journal entry will be truncated (requiring a
    /// synced `Rollback` record), `Ok(false)` if the target is already the active tip (no-op), or
    /// `Err` if invalid.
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

    /// Append a sequenced/committed L2 block payload to the journal and immediately call
    /// `fdatasync` (`sync_data`) so the entry survives `SIGKILL` and power loss before a soft
    /// confirmation is returned to callers.
    pub fn append_block(&self, block: BlockId, parent_hash: H256, payload: &[u8]) -> Result<()> {
        self.append_block_inner(block, parent_hash, payload, None, true)
    }

    /// Zero-copy variant of [`BlockJournal::append_block`] for callers already owning a [`Bytes`]
    /// buffer: computes header CRC32C + MAC before locking, writes via a single `writev(2)`
    /// syscall, and retains the `Bytes` handle without cloning the payload.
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
    /// acknowledging durability to external callers (useful for explicit group-commit batching).
    ///
    /// Note: Crashing with multiple un-synced records in flight may leave out-of-order page-cache
    /// flushes that fail closed on recovery with [`JournalError::CorruptRecord`].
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

        // Compute stack-allocated 128-byte header (CRC32C + 64-bit keyed Keccak256 MAC) AND
        // prepare owned `Bytes` BEFORE acquiring `self.state` so mutex hold time excludes CPU
        // checksumming and payload allocation/copying.
        let hdr = encode_block_header(self.identity, block, parent_hash, payload);
        let payload_bytes = owned_bytes.unwrap_or_else(|| Bytes::copy_from_slice(payload));
        let rec_len = RECORD_HEADER_LEN as u64 + payload_bytes.len() as u64;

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

        let start_off = st.write_offset;
        if !st.cursor_at_write_offset {
            st.file
                .seek(SeekFrom::Start(start_off))
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
            st.cursor_at_write_offset = true;
        }
        #[cfg(any(test, feature = "soundness-test-hooks"))]
        let mut fail_cleanup_injected = false;
        let write_res = {
            #[cfg(any(test, feature = "soundness-test-hooks"))]
            {
                if fault_hooks::take_if(fault_hooks::JournalFault::FailWritePartial) {
                    let _ = st.file.write_all(&hdr[..17]);
                    Err(std::io::Error::other("injected partial write fault"))
                } else if fault_hooks::take_if(fault_hooks::JournalFault::FailWriteAndCleanup) {
                    let _ = st.file.write_all(&hdr[..17]);
                    fail_cleanup_injected = true;
                    Err(std::io::Error::other("injected write+cleanup fault"))
                } else {
                    write_header_and_payload(&mut st.file, &hdr, &payload_bytes)
                }
            }
            #[cfg(not(any(test, feature = "soundness-test-hooks")))]
            {
                write_header_and_payload(&mut st.file, &hdr, &payload_bytes)
            }
        };
        if let Err(err) = write_res {
            st.cursor_at_write_offset = false;
            // Try to roll back partial write cleanly; if cleanup fails, taint fail-closed.
            #[cfg(any(test, feature = "soundness-test-hooks"))]
            let cleanup_failed = fail_cleanup_injected
                || st.file.set_len(start_off).is_err()
                || st.file.sync_all().is_err()
                || st.file.seek(SeekFrom::Start(start_off)).is_err();
            #[cfg(not(any(test, feature = "soundness-test-hooks")))]
            let cleanup_failed = st.file.set_len(start_off).is_err()
                || st.file.sync_all().is_err()
                || st.file.seek(SeekFrom::Start(start_off)).is_err();
            if cleanup_failed {
                self.tainted.store(true, Ordering::Release);
            } else {
                st.cursor_at_write_offset = true;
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
                // Record bytes are already written to the OS file; taint fail-closed so subsequent
                // appends cannot overwrite from a stale `write_offset`.
                st.cursor_at_write_offset = false;
                self.tainted.store(true, Ordering::Release);
                return Err(DbError::Io(IoError::Os(err)));
            }
        }

        st.write_offset = start_off + rec_len;
        st.total_records_in_file += 1;
        st.payload_bytes += payload_bytes.len() as u64;
        st.entries.push(JournalEntry {
            block,
            parent_hash,
            payload: payload_bytes,
        });
        drop(st);

        self.appends.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Flush and `sync_data()` all previously written un-synced journal records.
    pub fn sync(&self) -> Result<()> {
        self.check_writable()?;
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.check_writable()?;
        if let Err(err) = st.file.sync_data() {
            self.tainted.store(true, Ordering::Release);
            return Err(DbError::Io(IoError::Os(err)));
        }
        Ok(())
    }

    /// Persist a synced `Rollback` marker truncating active journal entries back to `target_head`
    /// so rolled-back blocks can never resurrect after a subsequent crash.
    pub fn record_rollback(&self, target_head: BlockId) -> Result<()> {
        self.check_writable()?;
        let rec = encode_rollback_record(self.identity, target_head);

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

        let start_off = st.write_offset;
        if !st.cursor_at_write_offset {
            st.file
                .seek(SeekFrom::Start(start_off))
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
            st.cursor_at_write_offset = true;
        }
        if let Err(err) = st.file.write_all(&rec) {
            st.cursor_at_write_offset = false;
            if st.file.set_len(start_off).is_err()
                || st.file.sync_all().is_err()
                || st.file.seek(SeekFrom::Start(start_off)).is_err()
            {
                self.tainted.store(true, Ordering::Release);
            } else {
                st.cursor_at_write_offset = true;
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
            st.cursor_at_write_offset = false;
            self.tainted.store(true, Ordering::Release);
            return Err(DbError::Io(IoError::Os(err)));
        }

        st.write_offset = start_off + rec.len() as u64;
        st.total_records_in_file += 1;
        let dropped_bytes: u64 = st
            .entries
            .drain(new_len..)
            .map(|e| e.payload.len() as u64)
            .sum();
        st.payload_bytes = st.payload_bytes.saturating_sub(dropped_bytes);
        drop(st);

        self.rollbacks.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Return the exact ordered suffix of journaled blocks that are newer than `durable` and must
    /// be replayed on startup after a crash to achieve zero data loss.
    ///
    /// Fails closed if:
    /// - `base_block_number > durable.number` ([`JournalError::BaseAheadOfDurable`]),
    /// - `journal_head < durable.number` ([`JournalError::JournalBehindDatabase`]),
    /// - The journal's hash at `durable.number` differs from `durable.hash` ([`JournalError::ForkMismatch`]),
    /// - There is any block-number gap or parent-hash break starting from `durable` ([`JournalError::ContinuityError`]).
    pub fn pending_replay_after(&self, durable: BlockId) -> Result<Vec<JournalEntry>> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        verify_lineage_inner(&st, durable)?;

        let mut out = Vec::new();
        let mut prev_num = durable.number;
        let mut prev_hash = durable.hash;

        for entry in &st.entries {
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

    /// Atomically compact the journal by discarding all entries `<= durable.number`, rewriting
    /// only the still-uncheckpointed suffix via symlink-safe `O_CREAT|O_EXCL|O_NOFOLLOW`
    /// `<path>.tmp` + exclusive `flock` + `sync_all` + atomic `rename` + parent-directory `fsync`.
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
            .take_while(|e| e.block.number <= durable.number)
            .count();
        let has_stale_rollback_records = st.total_records_in_file > st.entries.len() as u64;
        if prune_count == 0 && !has_stale_rollback_records && st.base_block_number == durable.number
        {
            return Ok(0);
        }

        let new_base_number = durable.number;
        let new_base_hash = durable.hash;
        let retained: Vec<JournalEntry> = st.entries[prune_count..].to_vec();
        let new_payload_bytes: u64 = retained.iter().map(|e| e.payload.len() as u64).sum();

        match write_compacted_journal(
            &self.path,
            self.identity,
            new_base_number,
            new_base_hash,
            &retained,
        ) {
            Ok((tmp_file, new_offset)) => {
                let old_file = std::mem::replace(&mut st.file, tmp_file);
                // Unlock & drop old inode only AFTER replacement is locked, renamed, and synced.
                let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
                drop(old_file);

                st.write_offset = new_offset;
                st.cursor_at_write_offset = true;
                st.base_block_number = new_base_number;
                st.base_block_hash = new_base_hash;
                st.total_records_in_file = retained.len() as u64;
                st.entries = retained;
                st.payload_bytes = new_payload_bytes;
                drop(st);

                self.prunes.fetch_add(1, Ordering::Relaxed);
                Ok(prune_count)
            }
            Err(CompactionError::PreRename(err)) => Err(err),
            Err(CompactionError::PostRename {
                file,
                new_offset,
                err,
            }) => {
                // Rename already happened; swap handle, keep in-memory state aligned with the
                // renamed inode, and taint fail-closed so operator reopens cleanly.
                let old_file = std::mem::replace(&mut st.file, file);
                let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
                drop(old_file);
                st.write_offset = new_offset;
                st.cursor_at_write_offset = false;
                st.base_block_number = new_base_number;
                st.base_block_hash = new_base_hash;
                st.total_records_in_file = retained.len() as u64;
                st.entries = retained;
                st.payload_bytes = new_payload_bytes;
                self.tainted.store(true, Ordering::Release);
                Err(err)
            }
        }
    }

    /// Return a cloned snapshot of all currently active journal entries in ascending block order.
    pub fn entries(&self) -> Vec<JournalEntry> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.entries.clone()
    }

    /// Return the latest active journaled [`BlockId`], if any.
    pub fn head(&self) -> Option<BlockId> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.entries.last().map(|e| e.block)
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
            file_bytes: st.write_offset,
            appends: self.appends.load(Ordering::Relaxed),
            rollbacks: self.rollbacks.load(Ordering::Relaxed),
            prunes: self.prunes.load(Ordering::Relaxed),
            recovered_entries: self.recovered_entries,
            truncated_tail_bytes: self.truncated_tail_bytes,
        }
    }

    /// Strictly verify the journal header and every record's keyed MAC + CRC32C directly from the
    /// locked file inode using positional `pread(2)` (`FileExt::read_at`) on a cloned fd, so
    /// scrubbing holds `self.state` only long enough to capture `(file_len, cloned_fd)` and never
    /// stalls concurrent L2 commits or disturbs the writer's seek cursor. Uses bounded streaming
    /// RAM and fails closed on any trailing garbage or corruption.
    pub fn scrub(&self) -> Result<JournalScrubReport> {
        let (cloned_file, file_len) = {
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
            (cloned, file_len)
        };
        let mut reader = PreadReader {
            file: cloned_file,
            pos: 0,
            len: file_len,
        };
        let (base_num, base_h) = validate_header(&mut reader, file_len, self.identity)?;
        let scan = scan_records(
            &mut reader,
            file_len,
            self.identity,
            base_num,
            base_h,
            true,
            false,
            None,
        )?;
        Ok(JournalScrubReport {
            records_verified: scan.records_seen,
            active_entries: scan.entries.len(),
            bytes_verified: scan.valid_end,
            file_len,
        })
    }
}

impl Drop for BlockJournal {
    fn drop(&mut self) {
        if let Ok(st) = self.state.get_mut() {
            let _ = rustix::fs::flock(&st.file, rustix::fs::FlockOperation::Unlock);
        }
    }
}

/// Positional `pread(2)` reader over a cloned `File` bounded to `[0..len)` so concurrent
/// `scrub()` never modifies the writer's shared kernel file offset.
struct PreadReader {
    file: File,
    pos: u64,
    len: u64,
}

impl Read for PreadReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.pos >= self.len {
            return Ok(0);
        }
        let max_len = ((self.len - self.pos) as usize).min(buf.len());
        let n = self.file.read_at(&mut buf[..max_len], self.pos)?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for PreadReader {
    fn seek(&mut self, style: SeekFrom) -> std::io::Result<u64> {
        let next: i128 = match style {
            SeekFrom::Start(off) => off as i128,
            SeekFrom::Current(delta) => self.pos as i128 + delta as i128,
            SeekFrom::End(delta) => self.len as i128 + delta as i128,
        };
        if next < 0 || next > u64::MAX as i128 {
            return Err(std::io::Error::new(
                ErrorKind::InvalidInput,
                "invalid seek offset in PreadReader",
            ));
        }
        self.pos = next as u64;
        Ok(self.pos)
    }
}

enum CompactionError {
    PreRename(DbError),
    PostRename {
        file: File,
        new_offset: u64,
        err: DbError,
    },
}

/// Atomically write a compacted journal (`header + entries`) into `<path>.tmp` using
/// `O_CREAT | O_EXCL | O_NOFOLLOW` (`0o600`), acquire exclusive `flock`, `sync_all`, atomic
/// `rename`, `sync_parent_dir`, and seek to `new_offset`.
///
/// Caller MUST already hold exclusive `flock` on the current live inode at `path`.
fn write_compacted_journal(
    path: &Path,
    identity: JournalIdentity,
    base_number: u64,
    base_hash: H256,
    entries: &[JournalEntry],
) -> std::result::Result<(File, u64), CompactionError> {
    let tmp_path = temp_path_for(path);
    let _ = std::fs::remove_file(&tmp_path);
    let mut tmp_file = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .mode(JOURNAL_FILE_MODE)
        .custom_flags(O_NOFOLLOW_FLAGS)
        .open(&tmp_path)
        .map_err(|e| CompactionError::PreRename(DbError::Io(IoError::Os(e))))?;

    // Lock the replacement inode BEFORE atomic rename so no second writer can slip in between
    // rename and swapping the file handle.
    if let Err(err) = lock_exclusive(&tmp_file) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(CompactionError::PreRename(DbError::Io(err)));
    }

    let mut new_offset: u64 = JOURNAL_HEADER_LEN as u64;
    let write_res: std::io::Result<()> = (|| {
        let mut bw = BufWriter::with_capacity(256 * 1024, &mut tmp_file);
        let hdr = encode_header(identity, base_number, base_hash);
        bw.write_all(&hdr)?;
        for entry in entries {
            let rec_hdr =
                encode_block_header(identity, entry.block, entry.parent_hash, &entry.payload);
            bw.write_all(&rec_hdr)?;
            bw.write_all(&entry.payload)?;
            new_offset += RECORD_HEADER_LEN as u64 + entry.payload.len() as u64;
        }
        bw.flush()?;
        Ok(())
    })();
    if let Err(err) = write_res.and_then(|()| tmp_file.sync_all()) {
        let _ = rustix::fs::flock(&tmp_file, rustix::fs::FlockOperation::Unlock);
        drop(tmp_file);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(CompactionError::PreRename(DbError::Io(IoError::Os(err))));
    }

    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = rustix::fs::flock(&tmp_file, rustix::fs::FlockOperation::Unlock);
        drop(tmp_file);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(CompactionError::PreRename(DbError::Io(IoError::Os(err))));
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
        return Err(CompactionError::PostRename {
            file: tmp_file,
            new_offset,
            err: DbError::Io(err),
        });
    }
    if let Err(err) = tmp_file.seek(SeekFrom::Start(new_offset)) {
        return Err(CompactionError::PostRename {
            file: tmp_file,
            new_offset,
            err: DbError::Io(IoError::Os(err)),
        });
    }

    Ok((tmp_file, new_offset))
}

fn temp_path_for(path: &Path) -> PathBuf {
    let mut os: OsString = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

/// Verify that the already-`flock`'d file descriptor still refers to the live non-symlink inode at
/// `path`, closing the classic POSIX `flock` + `rename` race where a concurrent `prune_through`
/// swaps `path` to a new inode and unlocks the old unlinked inode while an opener is acquiring
/// `flock`.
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

/// Write a 128-byte stack header and `&[u8]` payload in a single vectored `writev(2)` syscall
/// (falling back smoothly on short writes or `EINTR`) with zero temporary heap allocation.
fn write_header_and_payload(
    file: &mut File,
    hdr: &[u8; RECORD_HEADER_LEN],
    payload: &[u8],
) -> std::io::Result<()> {
    let mut hdr_rem: &[u8] = hdr;
    let mut pay_rem: &[u8] = payload;
    while !hdr_rem.is_empty() || !pay_rem.is_empty() {
        let written = if !hdr_rem.is_empty() && !pay_rem.is_empty() {
            file.write_vectored(&[IoSlice::new(hdr_rem), IoSlice::new(pay_rem)])
        } else if !hdr_rem.is_empty() {
            file.write(hdr_rem)
        } else {
            file.write(pay_rem)
        };
        match written {
            Ok(0) => {
                return Err(std::io::Error::new(
                    ErrorKind::WriteZero,
                    "failed to write whole journal record",
                ));
            }
            Ok(n) => {
                if n <= hdr_rem.len() {
                    hdr_rem = &hdr_rem[n..];
                } else {
                    let over = n - hdr_rem.len();
                    hdr_rem = &[];
                    pay_rem = &pay_rem[over..];
                }
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn check_lineage(
    base_block_number: u64,
    base_block_hash: H256,
    entries: &[JournalEntry],
    block: BlockId,
) -> Result<()> {
    let journal_head = entries
        .last()
        .map_or(base_block_number, |e| e.block.number);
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
    let Some(entry) = entries.get(idx) else {
        return Err(JournalError::JournalBehindDatabase {
            journal_head,
            db_block: block.number,
        }
        .into());
    };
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
    entries: &[JournalEntry],
    base_block_number: u64,
    base_block_hash: H256,
    block_number: u64,
    parent_hash: H256,
) -> Result<()> {
    let (expected_parent_num, expected_parent_hash) = match entries.last() {
        Some(tip) => (tip.block.number, tip.block.hash),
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

fn encode_header(
    identity: JournalIdentity,
    base_block_number: u64,
    base_block_hash: H256,
) -> [u8; JOURNAL_HEADER_LEN] {
    let mut buf = [0u8; JOURNAL_HEADER_LEN];
    buf[0..8].copy_from_slice(JOURNAL_MAGIC_V1);
    buf[8..12].copy_from_slice(&JOURNAL_VERSION_V1.to_le_bytes());
    // [12..16] flags = 0
    buf[16..32].copy_from_slice(&identity.db_uuid);
    buf[32..64].copy_from_slice(identity.genesis_hash.as_bytes());
    buf[64..72].copy_from_slice(&base_block_number.to_le_bytes());
    buf[72..104].copy_from_slice(base_block_hash.as_bytes());
    // [104..108] reserved = 0
    let crc = crc32c::crc32c(&buf[..108]);
    buf[108..112].copy_from_slice(&crc.to_le_bytes());
    buf
}

fn validate_header<R: Read + Seek>(
    file: &mut R,
    file_len: u64,
    expected: JournalIdentity,
) -> Result<(u64, H256)> {
    if file_len < JOURNAL_HEADER_LEN as u64 {
        return Err(JournalError::CorruptHeader("truncated journal header".into()).into());
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|e| DbError::Io(IoError::Os(e)))?;
    let mut buf = [0u8; JOURNAL_HEADER_LEN];
    if let Err(e) = file.read_exact(&mut buf) {
        if e.kind() == ErrorKind::UnexpectedEof {
            return Err(JournalError::CorruptHeader("truncated journal header".into()).into());
        }
        return Err(DbError::Io(IoError::Os(e)));
    }

    if &buf[0..8] != JOURNAL_MAGIC_V1 {
        return Err(JournalError::CorruptHeader("invalid journal magic".into()).into());
    }
    let stored_crc = u32::from_le_bytes(buf[108..112].try_into().unwrap());
    let computed_crc = crc32c::crc32c(&buf[..108]);
    if stored_crc != computed_crc {
        return Err(JournalError::CorruptHeader(format!(
            "header CRC32C mismatch: stored 0x{stored_crc:08x}, computed 0x{computed_crc:08x}"
        ))
        .into());
    }
    let version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
    if version != JOURNAL_VERSION_V1 {
        return Err(
            JournalError::CorruptHeader(format!("unsupported journal version {version}")).into(),
        );
    }
    let flags = u32::from_le_bytes(buf[12..16].try_into().unwrap());
    if flags != 0 {
        return Err(JournalError::CorruptHeader(format!(
            "unsupported journal flags 0x{flags:08x}"
        ))
        .into());
    }
    let reserved = u32::from_le_bytes(buf[104..108].try_into().unwrap());
    if reserved != 0 {
        return Err(JournalError::CorruptHeader("non-zero reserved header bytes".into()).into());
    }

    let mut db_uuid = [0u8; 16];
    db_uuid.copy_from_slice(&buf[16..32]);
    let mut genesis_bytes = [0u8; 32];
    genesis_bytes.copy_from_slice(&buf[32..64]);
    let genesis_hash = H256(genesis_bytes);
    if db_uuid != expected.db_uuid || genesis_hash != expected.genesis_hash {
        return Err(JournalError::IdentityMismatch.into());
    }

    let base_number = u64::from_le_bytes(buf[64..72].try_into().unwrap());
    let mut base_hash_bytes = [0u8; 32];
    base_hash_bytes.copy_from_slice(&buf[72..104]);
    let base_hash = H256(base_hash_bytes);
    if base_number == 0 && base_hash != expected.genesis_hash {
        return Err(JournalError::CorruptHeader(
            "base block 0 hash does not match genesis_hash".into(),
        )
        .into());
    }
    Ok((base_number, base_hash))
}

/// Compute hardware-accelerated domain-separated per-record CRC32C keyed by `identity.db_uuid`.
#[inline]
fn record_crc32c(identity: JournalIdentity, hdr_prefix_116: &[u8], payload: &[u8]) -> u32 {
    let crc = crc32c::crc32c(&identity.db_uuid);
    let crc = crc32c::crc32c_append(crc, hdr_prefix_116);
    crc32c::crc32c_append(crc, payload)
}

/// Compute a 64-bit keyed Keccak256 header MAC (~250 ns, stack-only) over
/// `(db_uuid, genesis_hash, hdr[..120])` (including `payload_crc32c`).
///
/// Checked *before* reading/hashing any payload bytes so:
/// 1. Untrusted L2 calldata embedding millions of fake `JREC` headers inside a torn payload
///    cannot trigger quadratic $O(L^2)$ CRC32C DoS during crash recovery, and
/// 2. False-positive forgery probability is $2^{-64}$ per header candidate (and $2^{-96}$ with
///    the payload CRC32C).
#[inline]
fn record_header_mac(identity: JournalIdentity, hdr_prefix_120: &[u8]) -> [u8; 8] {
    let mut preimage = [0u8; 16 + 32 + 120];
    preimage[0..16].copy_from_slice(&identity.db_uuid);
    preimage[16..48].copy_from_slice(identity.genesis_hash.as_bytes());
    preimage[48..168].copy_from_slice(hdr_prefix_120);
    let digest = keccak256(&preimage);
    let mut mac = [0u8; 8];
    mac.copy_from_slice(&digest.as_bytes()[..8]);
    mac
}

fn encode_block_header(
    identity: JournalIdentity,
    block: BlockId,
    parent_hash: H256,
    payload: &[u8],
) -> [u8; RECORD_HEADER_LEN] {
    let mut buf = [0u8; RECORD_HEADER_LEN];
    buf[0..4].copy_from_slice(RECORD_MAGIC);
    buf[4] = RECORD_KIND_BLOCK;
    // [5..8] reserved = 0
    buf[8..16].copy_from_slice(&block.number.to_le_bytes());
    buf[16..48].copy_from_slice(block.hash.as_bytes());
    buf[48..80].copy_from_slice(parent_hash.as_bytes());
    buf[80..112].copy_from_slice(block.state_root.as_bytes());
    buf[112..116].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    let crc = record_crc32c(identity, &buf[..116], payload);
    buf[116..120].copy_from_slice(&crc.to_le_bytes());
    let mac = record_header_mac(identity, &buf[..120]);
    buf[120..128].copy_from_slice(&mac);
    buf
}

fn encode_rollback_record(
    identity: JournalIdentity,
    target_head: BlockId,
) -> [u8; RECORD_HEADER_LEN] {
    let mut buf = [0u8; RECORD_HEADER_LEN];
    buf[0..4].copy_from_slice(RECORD_MAGIC);
    buf[4] = RECORD_KIND_ROLLBACK;
    // [5..8] reserved = 0
    buf[8..16].copy_from_slice(&target_head.number.to_le_bytes());
    buf[16..48].copy_from_slice(target_head.hash.as_bytes());
    // [48..80] parent_hash = 0
    buf[80..112].copy_from_slice(target_head.state_root.as_bytes());
    // [112..116] payload_len = 0
    let crc = record_crc32c(identity, &buf[..116], &[]);
    buf[116..120].copy_from_slice(&crc.to_le_bytes());
    let mac = record_header_mac(identity, &buf[..120]);
    buf[120..128].copy_from_slice(&mac);
    buf
}

fn compute_rollback_len(
    entries: &[JournalEntry],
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
        && let Some(entry) = entries.get(idx)
        && entry.block.number == target_head.number
        && entry.block.hash == target_head.hash
    {
        return Ok(idx + 1);
    }
    Err(JournalError::InvalidRollbackTarget {
        target_number: target_head.number,
        target_hash: target_head.hash,
    }
    .into())
}

/// Detect whether any 64-bit keyed-MAC-authenticated `JREC` header exists strictly after
/// `search_from` in `file`. Used during crash recovery to distinguish genuine EOF torn tails
/// (bounded by one maximum record) from mid-file disk bit-rot (which MUST fail closed instead of
/// silently deleting subsequent synced blocks).
///
/// Propagates every OS I/O error (`Err(DbError::Io)`), streams in bounded 4 MiB overlapping
/// chunks (O(1) RAM), and fails closed immediately upon any valid 64-bit keyed Keccak256 header
/// MAC without reading payload bytes (eliminating both quadratic DoS and fail-open CRC budgets).
fn has_subsequent_valid_record<R: Read + Seek>(
    file: &mut R,
    identity: JournalIdentity,
    search_from: u64,
    file_len: u64,
) -> Result<bool> {
    if search_from.saturating_add(RECORD_HEADER_LEN as u64) > file_len {
        return Ok(false);
    }
    let overlap = RECORD_HEADER_LEN - 1;
    let initial_cap = ((file_len - search_from) as usize).min(RECOVERY_SCAN_CHUNK_BYTES + overlap);
    let mut buf = Vec::with_capacity(initial_cap);
    let mut chunk_start = search_from;

    while chunk_start < file_len {
        let to_read = ((file_len - chunk_start) as usize).min(RECOVERY_SCAN_CHUNK_BYTES);
        let prev_overlap = buf.len();
        buf.resize(prev_overlap + to_read, 0);
        file.seek(SeekFrom::Start(chunk_start))
            .map_err(|e| DbError::Io(IoError::Os(e)))?;
        file.read_exact(&mut buf[prev_overlap..])
            .map_err(|e| DbError::Io(IoError::Os(e)))?;

        let mut pos = 0usize;
        while pos + RECORD_HEADER_LEN <= buf.len() {
            if &buf[pos..pos + 4] == RECORD_MAGIC {
                let kind = buf[pos + 4];
                let reserved_ok = buf[pos + 5..pos + 8] == [0, 0, 0];
                let kind_ok = kind == RECORD_KIND_BLOCK || kind == RECORD_KIND_ROLLBACK;
                if reserved_ok && kind_ok {
                    let expected_mac = record_header_mac(identity, &buf[pos..pos + 120]);
                    if expected_mac == buf[pos + 120..pos + 128] {
                        return Ok(true);
                    }
                }
            }
            pos += 1;
        }

        chunk_start += to_read as u64;
        if chunk_start >= file_len {
            break;
        }
        // Keep trailing `RECORD_HEADER_LEN - 1` bytes so a header straddling a chunk boundary is
        // still inspected on the next iteration.
        let keep = buf.len().min(overlap);
        let drain_end = buf.len() - keep;
        buf.drain(..drain_end);
    }
    Ok(false)
}

struct ScanResult {
    entries: Vec<JournalEntry>,
    valid_end: u64,
    records_seen: u64,
}

#[allow(clippy::too_many_arguments)]
fn scan_records<R: Read + Seek>(
    file: &mut R,
    file_len: u64,
    identity: JournalIdentity,
    base_block_number: u64,
    base_block_hash: H256,
    strict: bool,
    retain_payloads: bool,
    retain_payloads_after: Option<u64>,
) -> Result<ScanResult> {
    file.seek(SeekFrom::Start(JOURNAL_HEADER_LEN as u64))
        .map_err(|e| DbError::Io(IoError::Os(e)))?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut offset = JOURNAL_HEADER_LEN as u64;
    let mut entries: Vec<JournalEntry> = Vec::new();
    let mut records_seen = 0u64;
    let mut hdr = [0u8; RECORD_HEADER_LEN];
    let mut scratch_payload: Vec<u8> = Vec::new();

    while offset < file_len {
        let remaining = file_len - offset;
        if remaining < RECORD_HEADER_LEN as u64 {
            if strict {
                return Err(JournalError::CorruptRecord {
                    offset,
                    reason: format!("truncated record header ({remaining} bytes remaining)"),
                }
                .into());
            }
            break;
        }
        // Propagate EVERY OS I/O error (e.g. `EIO`) fail-closed; never swallow as EOF truncation!
        reader
            .read_exact(&mut hdr)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;

        if &hdr[0..4] != RECORD_MAGIC {
            let reason = "invalid record magic".to_string();
            if strict
                || remaining > MAX_RECORD_LEN
                || has_subsequent_valid_record(reader.get_mut(), identity, offset + 1, file_len)?
            {
                return Err(JournalError::CorruptRecord { offset, reason }.into());
            }
            break;
        }

        // Verify 64-bit keyed Keccak256 header MAC FIRST: once authenticated, structural header
        // errors (reserved bytes, unknown kind, oversized length, non-empty rollback) cannot come
        // from a torn write and MUST always fail closed!
        let expected_mac = record_header_mac(identity, &hdr[..120]);
        if expected_mac != hdr[120..128] {
            let reason = "record header MAC mismatch".to_string();
            if strict
                || remaining > MAX_RECORD_LEN
                || has_subsequent_valid_record(reader.get_mut(), identity, offset + 1, file_len)?
            {
                return Err(JournalError::CorruptRecord { offset, reason }.into());
            }
            break;
        }

        let kind = hdr[4];
        if hdr[5..8] != [0, 0, 0] {
            return Err(JournalError::CorruptRecord {
                offset,
                reason: "non-zero reserved record header bytes".to_string(),
            }
            .into());
        }

        let block_number = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let mut block_hash_bytes = [0u8; 32];
        block_hash_bytes.copy_from_slice(&hdr[16..48]);
        let mut parent_hash_bytes = [0u8; 32];
        parent_hash_bytes.copy_from_slice(&hdr[48..80]);
        let mut state_root_bytes = [0u8; 32];
        state_root_bytes.copy_from_slice(&hdr[80..112]);
        let payload_len_u32 = u32::from_le_bytes(hdr[112..116].try_into().unwrap());
        let stored_crc = u32::from_le_bytes(hdr[116..120].try_into().unwrap());

        if kind != RECORD_KIND_BLOCK && kind != RECORD_KIND_ROLLBACK {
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
        if kind == RECORD_KIND_ROLLBACK && payload_len_u32 != 0 {
            return Err(JournalError::CorruptRecord {
                offset,
                reason: "non-empty payload in rollback record".to_string(),
            }
            .into());
        }

        let payload_len = payload_len_u32 as usize;
        let total_rec_len = RECORD_HEADER_LEN as u64 + payload_len_u32 as u64;
        if remaining < total_rec_len {
            let reason =
                format!("truncated record payload (need {total_rec_len}, remaining {remaining})");
            if strict
                || remaining > MAX_RECORD_LEN
                || has_subsequent_valid_record(reader.get_mut(), identity, offset + 1, file_len)?
            {
                return Err(JournalError::CorruptRecord { offset, reason }.into());
            }
            break;
        }

        let should_retain_payload = retain_payloads
            && retain_payloads_after.is_none_or(|floor| block_number > floor);
        let owned_payload = if should_retain_payload {
            let mut payload = vec![0u8; payload_len];
            if payload_len > 0 {
                reader
                    .read_exact(&mut payload)
                    .map_err(|e| DbError::Io(IoError::Os(e)))?;
            }
            Some(payload)
        } else {
            scratch_payload.resize(payload_len, 0);
            if payload_len > 0 {
                reader
                    .read_exact(&mut scratch_payload[..payload_len])
                    .map_err(|e| DbError::Io(IoError::Os(e)))?;
            }
            None
        };

        let payload_slice: &[u8] = match &owned_payload {
            Some(v) => v.as_slice(),
            None => &scratch_payload[..payload_len],
        };
        let computed_crc = record_crc32c(identity, &hdr[..116], payload_slice);
        if stored_crc != computed_crc {
            let reason = format!(
                "record CRC32C mismatch: stored 0x{stored_crc:08x}, computed 0x{computed_crc:08x}"
            );
            // If bytes exist after this full-length record, this is mid-file corruption (NOT a
            // torn write of the final record at EOF) -> fail closed!
            if strict
                || offset + total_rec_len < file_len
                || remaining > MAX_RECORD_LEN
                || has_subsequent_valid_record(reader.get_mut(), identity, offset + 1, file_len)?
            {
                return Err(JournalError::CorruptRecord { offset, reason }.into());
            }
            break;
        }

        let block = BlockId {
            number: block_number,
            hash: H256(block_hash_bytes),
            state_root: H256(state_root_bytes),
        };
        let parent_hash = H256(parent_hash_bytes);

        match kind {
            RECORD_KIND_BLOCK => {
                check_next_block_continuity(
                    &entries,
                    base_block_number,
                    base_block_hash,
                    block.number,
                    parent_hash,
                )?;
                entries.push(JournalEntry {
                    block,
                    parent_hash,
                    payload: match owned_payload {
                        Some(v) => Bytes::from(v),
                        None => Bytes::new(),
                    },
                });
            }
            RECORD_KIND_ROLLBACK => {
                let new_len =
                    compute_rollback_len(&entries, base_block_number, base_block_hash, block)?;
                entries.truncate(new_len);
            }
            _ => unreachable!("kind validated above"),
        }

        offset += total_rec_len;
        records_seen += 1;
    }

    Ok(ScanResult {
        entries,
        valid_end: offset,
        records_seen,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct FaultyReader {
        inner: Cursor<Vec<u8>>,
        fail_at_offset: u64,
    }

    impl Read for FaultyReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let pos = self.inner.position();
            if pos >= self.fail_at_offset {
                return Err(std::io::Error::other("injected EIO"));
            }
            let max_ok = (self.fail_at_offset - pos) as usize;
            let step = buf.len().min(max_ok);
            self.inner.read(&mut buf[..step])
        }
    }

    impl Seek for FaultyReader {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    #[test]
    fn scan_records_propagates_eio_instead_of_truncating() {
        let genesis = H256([0x11; 32]);
        let id = JournalIdentity {
            db_uuid: [0x22; 16],
            genesis_hash: genesis,
        };
        let mut raw = Vec::new();
        raw.extend_from_slice(&encode_header(id, 0, genesis));
        let mut prev = genesis;
        for n in 1..=3u64 {
            let b = BlockId {
                number: n,
                hash: keccak256(&n.to_le_bytes()),
                state_root: H256::ZERO,
            };
            let payload = vec![n as u8; 64];
            raw.extend_from_slice(&encode_block_header(id, b, prev, &payload));
            raw.extend_from_slice(&payload);
            prev = b.hash;
        }
        let file_len = raw.len() as u64;

        // 1. EIO in header of record #2 (offset 112 + 192 = 304).
        let rec2_off = (JOURNAL_HEADER_LEN + RECORD_HEADER_LEN + 64) as u64;
        let mut r_hdr_eio = FaultyReader {
            inner: Cursor::new(raw.clone()),
            fail_at_offset: rec2_off + 10,
        };
        let err = scan_records(&mut r_hdr_eio, file_len, id, 0, genesis, false, true, None)
            .err()
            .expect("header EIO must fail closed, never truncate");
        assert!(matches!(err, DbError::Io(IoError::Os(_))));

        // 2. EIO in payload of record #2.
        let mut r_pay_eio = FaultyReader {
            inner: Cursor::new(raw.clone()),
            fail_at_offset: rec2_off + RECORD_HEADER_LEN as u64 + 10,
        };
        let err = scan_records(&mut r_pay_eio, file_len, id, 0, genesis, false, true, None)
            .err()
            .expect("payload EIO must fail closed, never truncate");
        assert!(matches!(err, DbError::Io(IoError::Os(_))));

        // 3. EIO during forward resync lookahead (`has_subsequent_valid_record`) after corrupt rec #1.
        let mut corrupt_rec1 = raw.clone();
        corrupt_rec1[JOURNAL_HEADER_LEN] ^= 0xFF;
        let mut r_scan_eio = FaultyReader {
            inner: Cursor::new(corrupt_rec1),
            fail_at_offset: rec2_off + 20,
        };
        let err = scan_records(&mut r_scan_eio, file_len, id, 0, genesis, false, true, None)
            .err()
            .expect("lookahead EIO must fail closed, never truncate");
        assert!(matches!(err, DbError::Io(IoError::Os(_))));

        // 4. EIO during `validate_header`.
        let mut r_vh_eio = FaultyReader {
            inner: Cursor::new(raw),
            fail_at_offset: 16,
        };
        let err = validate_header(&mut r_vh_eio, file_len, id)
            .err()
            .expect("validate_header EIO must propagate DbError::Io");
        assert!(matches!(err, DbError::Io(IoError::Os(_))));
    }

    #[test]
    fn mac_authenticated_invalid_final_record_fails_closed() {
        let genesis = H256([0x33; 32]);
        let id = JournalIdentity {
            db_uuid: [0x44; 16],
            genesis_hash: genesis,
        };
        let mut raw = Vec::new();
        raw.extend_from_slice(&encode_header(id, 0, genesis));

        // Craft a MAC-authenticated final record with unknown kind = 99.
        let mut bad_hdr = [0u8; RECORD_HEADER_LEN];
        bad_hdr[0..4].copy_from_slice(RECORD_MAGIC);
        bad_hdr[4] = 99;
        let crc = record_crc32c(id, &bad_hdr[..116], &[]);
        bad_hdr[116..120].copy_from_slice(&crc.to_le_bytes());
        let mac = record_header_mac(id, &bad_hdr[..120]);
        bad_hdr[120..128].copy_from_slice(&mac);
        raw.extend_from_slice(&bad_hdr);

        let len = raw.len() as u64;
        let mut cur = Cursor::new(raw);
        let err = scan_records(&mut cur, len, id, 0, genesis, false, true, None)
            .err()
            .expect("MAC-authenticated unknown kind at EOF must fail closed");
        assert!(matches!(
            err,
            DbError::BlockJournal(JournalError::CorruptRecord { .. })
        ));
    }

    #[test]
    fn validate_header_rejects_base_zero_with_wrong_hash() {
        let genesis = H256([0x55; 32]);
        let wrong_base = H256([0x66; 32]);
        let id = JournalIdentity {
            db_uuid: [0x77; 16],
            genesis_hash: genesis,
        };
        let raw = encode_header(id, 0, wrong_base);
        let mut cur = Cursor::new(raw.to_vec());
        let err = validate_header(&mut cur, JOURNAL_HEADER_LEN as u64, id)
            .err()
            .expect("CRC-valid header with base_block_number == 0 and wrong hash must fail closed");
        assert!(matches!(
            err,
            DbError::BlockJournal(JournalError::CorruptHeader(_))
        ));
    }

    #[test]
    fn taint_rechecked_after_acquiring_state_mutex() {
        // Regression for M2: if a thread passes the fast pre-lock `check_writable()` and blocks on
        // `self.state.lock()` while another path taints the journal, every mutating method MUST
        // re-check `self.check_writable()` under the mutex and return `JournalError::Tainted`.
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
            let journal = Arc::new(BlockJournal::open_or_create_at_base(&path, id, genesis).unwrap());
            journal.append_block(b1, genesis.hash, b"seed").unwrap();

            // Hold `self.state` so the spawned thread passes pre-lock `check_writable()` and parks
            // on `self.state.lock()`.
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
            // Give the worker a moment to execute the pre-lock `check_writable()` and block on lock.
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
    fn fault_injection_covers_write_cleanup_sync_rollback_and_post_rename() {
        // Regression for M2: exercises every real I/O failure path in `BlockJournal` via
        // thread-local deterministic one-shot fault hooks (zero cross-test interference).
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

        // 1. Partial write fault with clean `set_len + sync_all + seek` rollback: MUST NOT taint!
        {
            let p = dir.path().join("fault_write_clean.journal");
            let j = BlockJournal::open_or_create_at_base(&p, id, genesis).unwrap();
            j.append_block(b1, genesis.hash, b"ok1").unwrap();
            fault_hooks::arm_fault(fault_hooks::JournalFault::FailWritePartial);
            let err = j
                .append_block(b2, b1.hash, b"fail2")
                .expect_err("partial write must return Io error");
            assert!(matches!(err, DbError::Io(_)));
            assert!(!j.is_tainted(), "clean set_len rollback must NOT taint writer");
            // Subsequent retry of b2 succeeds and scrub passes with zero trailing garbage!
            j.append_block(b2, b1.hash, b"retry2").unwrap();
            assert_eq!(j.scrub().unwrap().active_entries, 2);
        }

        // 2. Partial write fault + failed cleanup -> MUST taint fail-closed!
        {
            let p = dir.path().join("fault_write_cleanup.journal");
            let j = BlockJournal::open_or_create_at_base(&p, id, genesis).unwrap();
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
            // Reopening truncates the 17-byte partial tail and recovers b1 cleanly!
            let j2 = BlockJournal::open_existing(&p, id).unwrap();
            assert_eq!(j2.stats().truncated_tail_bytes, 17);
            assert_eq!(j2.entries().len(), 1);
            assert_eq!(j2.entries()[0].block, b1);
        }

        // 3. `sync_data()` fault on append -> MUST taint fail-closed; reopen recovers written entry.
        {
            let p = dir.path().join("fault_sync_append.journal");
            let j = BlockJournal::open_or_create_at_base(&p, id, genesis).unwrap();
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
            let j = BlockJournal::open_or_create_at_base(&p, id, genesis).unwrap();
            j.append_block(b1, genesis.hash, b"ok1").unwrap();
            fault_hooks::arm_fault(fault_hooks::JournalFault::FailSyncRollback);
            assert!(matches!(
                j.record_rollback(genesis).unwrap_err(),
                DbError::Io(_)
            ));
            assert!(j.is_tainted());
            drop(j);
            // Rollback record was written before sync failed -> reopen observes rolled-back tip.
            let j2 = BlockJournal::open_existing(&p, id).unwrap();
            assert!(j2.entries().is_empty());
        }

        // 5. `sync_parent_dir()` fault post-rename in `prune_through` -> MUST taint fail-closed
        //    with renamed handle aligned; reopen cleanly sees pruned base!
        {
            let p = dir.path().join("fault_post_rename.journal");
            let j = BlockJournal::open_or_create_at_base(&p, id, genesis).unwrap();
            j.append_block(b1, genesis.hash, b"ok1").unwrap();
            j.append_block(b2, b1.hash, b"ok2").unwrap();
            fault_hooks::arm_fault(fault_hooks::JournalFault::FailPostRenameDirSync);
            assert!(matches!(j.prune_through(b1).unwrap_err(), DbError::Io(_)));
            assert!(j.is_tainted());
            assert_eq!(j.stats().base_block_number, 1);
            assert_eq!(j.entries().len(), 1);
            drop(j);
            let j2 = BlockJournal::open_existing(&p, id).unwrap();
            assert_eq!(j2.stats().base_block_number, 1);
            assert_eq!(j2.entries().len(), 1);
            assert_eq!(j2.entries()[0].block, b2);
        }

        fault_hooks::clear_fault();
    }
}
