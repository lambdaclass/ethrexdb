#![forbid(unsafe_code)]

//! Optional crash-safe, append-only **L2 Logical Block Journal** (`ethrexdb.journal`).
//!
//! Designed for L2 sequencers and fast-block nodes that issue low-latency soft confirmations /
//! preconfirmations while keeping `ethrexdb`'s CoW state tree on asynchronous background
//! checkpoints (`async_checkpoint = true`, `checkpoint_lag > 0`):
//!
//! - **Zero impact on L1 performance:** This module is 100% opt-in and lives strictly outside
//!   `ethrexdb`'s L1 read, Merkle, cache, and CoW checkpoint hot paths. When not attached, L1
//!   executes zero extra instructions, zero extra allocations, and zero extra syscalls.
//! - **Logical command WAL (~1× write amplification, sub-millisecond `fdatasync`):** Instead of
//!   duplicating megabytes of state diffs or paying CoW 4 KiB page write amplification on every
//!   L2 block, the journal persists the compact opaque block payload (e.g. RLP block or ordered
//!   sequencer transactions) bound to `(block_number, block_hash, parent_hash, state_root)` with a
//!   hardware-accelerated CRC32C checksum and `sync_data()`.
//! - **Identity-bound fail-closed header (`EDBJRNL1`, 80 B):** Bound to `(db_uuid, genesis_hash)`
//!   so a journal belonging to another database or chain can never attach.
//! - **Crash & torn-tail recovery (fail-closed on mid-file bit-rot):** Partial or corrupted
//!   *final* records left by mid-append power loss / `SIGKILL` are cleanly truncated on writable
//!   reopen (and safely ignored without writing in read-only mode), while mid-file corruption
//!   followed by valid CRC-checked records **fails closed** with [`JournalError::CorruptRecord`]
//!   instead of silently truncating synced blocks.
//! - **Fail-closed writer tainting:** Any ambiguous `sync_data()` / post-rename failure taints the
//!   writer ([`JournalError::Tainted`]) so subsequent appends cannot overwrite misaligned offsets.
//! - **Reorg-safe rollback markers:** Appending a synced `Rollback` record ensures rolled-back
//!   blocks can never resurrect after a crash.
//! - **Atomic lock-preserving pruning:** Once `Database::durable_head()` advances,
//!   [`BlockJournal::prune_through`] compacts the journal into `<path>.tmp`, acquires an exclusive
//!   `flock` on the new inode *before* `rename`, fsyncs file and parent directory, and swaps the
//!   handle with zero lock gap and zero data loss on power cut before or after rename.

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bytes::Bytes;
use thiserror::Error;

use crate::db::{DbError, Result};
use crate::io::IoError;
use crate::io::posix::{lock_exclusive, lock_shared, sync_parent_dir};
use crate::key::H256;
use crate::ring::BlockId;

/// On-disk magic bytes for `ethrexdb.journal` v1 files.
pub const JOURNAL_MAGIC_V1: &[u8; 8] = b"EDBJRNL1";
/// On-disk format version for `ethrexdb.journal`.
pub const JOURNAL_VERSION_V1: u32 = 1;
/// Fixed header size in bytes (80 B).
const JOURNAL_HEADER_LEN: usize = 80;
/// Per-record magic bytes.
const RECORD_MAGIC: &[u8; 4] = b"JREC";
/// Fixed per-record header size in bytes (120 B).
const RECORD_HEADER_LEN: usize = 120;
/// Record kind for a sequenced/committed L2 block payload.
const RECORD_KIND_BLOCK: u8 = 1;
/// Record kind for a synced rollback / reorg truncation marker.
const RECORD_KIND_ROLLBACK: u8 = 2;

/// Maximum accepted payload size per journal block (`64 MiB`), protecting against OOM on
/// corrupted length headers while comfortably accommodating high-gas L2 blocks.
pub const MAX_JOURNAL_PAYLOAD_LEN: usize = 64 * 1024 * 1024;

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
    base_block_number: u64,
    entries: Vec<JournalEntry>,
    payload_bytes: u64,
    /// Records appended (including rollbacks) since last prune; helps decide when pruning is useful.
    total_records_in_file: u64,
}

/// Crash-safe, identity-bound, append-only L2 Logical Block Journal (`ethrexdb.journal`).
pub struct BlockJournal {
    path: PathBuf,
    identity: JournalIdentity,
    read_only: bool,
    tainted: AtomicBool,
    state: Mutex<JournalState>,
    appends: AtomicU64,
    rollbacks: AtomicU64,
    prunes: AtomicU64,
    recovered_entries: usize,
    truncated_tail_bytes: u64,
}

impl BlockJournal {
    /// Open an existing `ethrexdb.journal` sidecar or create a new one bound to `identity` with
    /// initial `base_block_number = 0`.
    ///
    /// Acquires a non-blocking exclusive `flock(LOCK_EX | LOCK_NB)`, cleans up any orphaned `.tmp`
    /// only *after* acquiring the lock, validates the 80-byte CRC32C header against `(db_uuid,
    /// genesis_hash)`, replays all valid records (failing closed on mid-file corruption), and
    /// cleanly truncates any torn crash tail before syncing.
    pub fn open_or_create(path: &Path, identity: JournalIdentity) -> Result<Self> {
        Self::open_or_create_at_base(path, identity, 0)
    }

    /// Open an existing `ethrexdb.journal` sidecar or create a new one whose initial header records
    /// `initial_base_block_number` (e.g. `db.durable_head().block.number` when enabling L2 mode on
    /// an already-synced database). Ignored when opening an existing non-empty journal.
    pub fn open_or_create_at_base(
        path: &Path,
        identity: JournalIdentity,
        initial_base_block_number: u64,
    ) -> Result<Self> {
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;

        // Acquire exclusive `flock` FIRST so a second process can NEVER delete an active writer's
        // in-flight `<path>.tmp` file during `prune_through`!
        lock_exclusive(&file).map_err(DbError::Io)?;

        // Safe to clean up any stale `.tmp` left by an interrupted prune now that we own the lock.
        let tmp_path = temp_path_for(path);
        if tmp_path.exists() {
            let _ = std::fs::remove_file(&tmp_path);
        }

        let mut file_len = file
            .metadata()
            .map_err(|e| DbError::Io(IoError::Os(e)))?
            .len();

        let (base_block_number, entries, total_records, truncated_tail_bytes) = if file_len == 0 {
            let hdr = encode_header(identity, initial_base_block_number);
            file.write_all(&hdr)
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
            file.sync_all().map_err(|e| DbError::Io(IoError::Os(e)))?;
            sync_parent_dir(path).map_err(DbError::Io)?;
            file_len = JOURNAL_HEADER_LEN as u64;
            (initial_base_block_number, Vec::new(), 0u64, 0u64)
        } else {
            let base = validate_header(&mut file, identity)?;
            let scan = scan_records(&mut file, file_len, identity, base, false)?;
            let mut truncated = 0u64;
            if scan.valid_end < file_len {
                truncated = file_len - scan.valid_end;
                file.set_len(scan.valid_end)
                    .map_err(|e| DbError::Io(IoError::Os(e)))?;
                file.sync_all().map_err(|e| DbError::Io(IoError::Os(e)))?;
                file_len = scan.valid_end;
            }
            file.seek(SeekFrom::Start(file_len))
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
            (base, scan.entries, scan.records_seen, truncated)
        };

        let payload_bytes: u64 = entries.iter().map(|e| e.payload.len() as u64).sum();
        let recovered_entries = entries.len();

        Ok(Self {
            path: path.to_path_buf(),
            identity,
            read_only: false,
            tainted: AtomicBool::new(false),
            state: Mutex::new(JournalState {
                file,
                write_offset: file_len,
                base_block_number,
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

    /// Open an existing `ethrexdb.journal` sidecar strictly read-only (`O_RDONLY`) under a
    /// non-blocking shared `flock(LOCK_SH | LOCK_NB)`. Never creates, modifies, or truncates.
    pub fn open_read_only(path: &Path, identity: JournalIdentity) -> Result<Self> {
        let mut file = OpenOptions::new()
            .read(true)
            .open(path)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;

        lock_shared(&file).map_err(DbError::Io)?;

        let file_len = file
            .metadata()
            .map_err(|e| DbError::Io(IoError::Os(e)))?
            .len();

        let (base_block_number, entries, total_records, truncated_tail_bytes) = if file_len == 0 {
            return Err(JournalError::CorruptHeader("empty journal file".into()).into());
        } else {
            let base = validate_header(&mut file, identity)?;
            let scan = scan_records(&mut file, file_len, identity, base, false)?;
            let truncated = file_len.saturating_sub(scan.valid_end);
            (base, scan.entries, scan.records_seen, truncated)
        };

        let payload_bytes: u64 = entries.iter().map(|e| e.payload.len() as u64).sum();
        let recovered_entries = entries.len();

        Ok(Self {
            path: path.to_path_buf(),
            identity,
            read_only: true,
            tainted: AtomicBool::new(false),
            state: Mutex::new(JournalState {
                file,
                write_offset: file_len,
                base_block_number,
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

    fn check_writable(&self) -> Result<()> {
        if self.read_only {
            return Err(JournalError::ReadOnly.into());
        }
        if self.tainted.load(Ordering::Acquire) {
            return Err(JournalError::Tainted.into());
        }
        Ok(())
    }

    /// Pre-validate that appending `(block_number, parent_hash, payload_len)` will satisfy
    /// writability, taint, size, and strict chain-continuity invariants *before* mutating
    /// `Database`.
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
        check_next_block_continuity(&st.entries, st.base_block_number, block_number, parent_hash)
    }

    /// Pre-validate a rollback target against active journal entries *before* mutating `Database`.
    ///
    /// Returns `Ok(true)` if at least one active journal entry will be truncated (requiring a
    /// synced `Rollback` record), `Ok(false)` if the target is already the active tip or the
    /// journal is already empty at/above `target_head` (no-op), or `Err` if invalid.
    pub fn validate_rollback_target(&self, target_head: BlockId) -> Result<bool> {
        self.check_writable()?;
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let new_len = compute_rollback_len(&st.entries, st.base_block_number, target_head)?;
        Ok(new_len < st.entries.len())
    }

    /// Append a sequenced/committed L2 block payload to the journal and immediately call
    /// `fdatasync` (`sync_data`) so the entry survives `SIGKILL` and power loss before a soft
    /// confirmation is returned to callers.
    pub fn append_block(&self, block: BlockId, parent_hash: H256, payload: &[u8]) -> Result<()> {
        self.append_block_inner(block, parent_hash, payload, true)
    }

    /// Append a block payload without syncing immediately. Call [`BlockJournal::sync`] before
    /// acknowledging durability to external callers (useful for explicit group-commit batching).
    pub fn append_block_nosync(
        &self,
        block: BlockId,
        parent_hash: H256,
        payload: &[u8],
    ) -> Result<()> {
        self.append_block_inner(block, parent_hash, payload, false)
    }

    fn append_block_inner(
        &self,
        block: BlockId,
        parent_hash: H256,
        payload: &[u8],
        sync: bool,
    ) -> Result<()> {
        self.check_writable()?;
        if payload.len() > MAX_JOURNAL_PAYLOAD_LEN {
            return Err(JournalError::PayloadTooLarge { len: payload.len() }.into());
        }

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        check_next_block_continuity(&st.entries, st.base_block_number, block.number, parent_hash)?;

        let rec = encode_block_record(self.identity, block, parent_hash, payload);
        let start_off = st.write_offset;
        st.file
            .seek(SeekFrom::Start(start_off))
            .map_err(|e| DbError::Io(IoError::Os(e)))?;
        if let Err(err) = st.file.write_all(&rec) {
            // Try to roll back partial write cleanly; if cleanup fails, taint fail-closed.
            if st.file.set_len(start_off).is_err()
                || st.file.sync_all().is_err()
                || st.file.seek(SeekFrom::Start(start_off)).is_err()
            {
                self.tainted.store(true, Ordering::Release);
            }
            return Err(DbError::Io(IoError::Os(err)));
        }
        if sync && let Err(err) = st.file.sync_data() {
            // Record bytes are already written to the OS file; taint fail-closed so subsequent
            // appends cannot overwrite from a stale `write_offset`.
            self.tainted.store(true, Ordering::Release);
            return Err(DbError::Io(IoError::Os(err)));
        }

        st.write_offset = start_off + rec.len() as u64;
        st.total_records_in_file += 1;
        st.payload_bytes += payload.len() as u64;
        st.entries.push(JournalEntry {
            block,
            parent_hash,
            payload: Bytes::copy_from_slice(payload),
        });
        drop(st);

        self.appends.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Flush and `sync_data()` all previously written un-synced journal records.
    pub fn sync(&self) -> Result<()> {
        self.check_writable()?;
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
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
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let new_len = compute_rollback_len(&st.entries, st.base_block_number, target_head)?;
        if new_len == st.entries.len() {
            // Target is already the current tip (or journal is already empty at/below base):
            // idempotent no-op without writing a redundant marker.
            return Ok(());
        }

        let rec = encode_rollback_record(self.identity, target_head);
        let start_off = st.write_offset;
        st.file
            .seek(SeekFrom::Start(start_off))
            .map_err(|e| DbError::Io(IoError::Os(e)))?;
        if let Err(err) = st.file.write_all(&rec) {
            if st.file.set_len(start_off).is_err()
                || st.file.sync_all().is_err()
                || st.file.seek(SeekFrom::Start(start_off)).is_err()
            {
                self.tainted.store(true, Ordering::Release);
            }
            return Err(DbError::Io(IoError::Os(err)));
        }
        if let Err(err) = st.file.sync_data() {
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
    /// - The journal contains `durable.number` with a conflicting block hash ([`JournalError::ForkMismatch`]),
    /// - There is a block-number gap or parent-hash break starting from `durable` ([`JournalError::ContinuityError`]).
    pub fn pending_replay_after(&self, durable: BlockId) -> Result<Vec<JournalEntry>> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        let mut prev_num = durable.number;
        let mut prev_hash = durable.hash;

        for entry in &st.entries {
            if entry.block.number < durable.number {
                continue;
            }
            if entry.block.number == durable.number {
                if entry.block.hash != durable.hash {
                    return Err(JournalError::ForkMismatch {
                        block_number: durable.number,
                        durable_hash: durable.hash,
                        journal_hash: entry.block.hash,
                    }
                    .into());
                }
                continue;
            }
            let expected_num = prev_num.saturating_add(1);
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
    /// only the still-uncheckpointed suffix via `<path>.tmp` + exclusive `flock` + `sync_all` +
    /// atomic `rename` + parent-directory `fsync`.
    ///
    /// Returns the number of pruned active entries.
    pub fn prune_through(&self, durable: BlockId) -> Result<usize> {
        self.check_writable()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());

        // Validate hash consistency if `durable` itself is present in the journal.
        if let Some(found) = st.entries.iter().find(|e| e.block.number == durable.number)
            && found.block.hash != durable.hash
        {
            return Err(JournalError::ForkMismatch {
                block_number: durable.number,
                durable_hash: durable.hash,
                journal_hash: found.block.hash,
            }
            .into());
        }

        let prune_count = st
            .entries
            .iter()
            .take_while(|e| e.block.number <= durable.number)
            .count();
        let has_stale_rollback_records = st.total_records_in_file > st.entries.len() as u64;
        if prune_count == 0 && !has_stale_rollback_records && st.base_block_number >= durable.number
        {
            return Ok(0);
        }

        let new_base = st.base_block_number.max(durable.number);
        let retained: Vec<JournalEntry> = st.entries[prune_count..].to_vec();

        let tmp_path = temp_path_for(&self.path);
        let mut tmp_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;

        // Lock the replacement inode BEFORE atomic rename so no second writer can slip in
        // between rename and swapping the file handle.
        if let Err(err) = lock_exclusive(&tmp_file) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(DbError::Io(err));
        }

        let mut new_offset: u64 = JOURNAL_HEADER_LEN as u64;
        let write_res: std::io::Result<()> = (|| {
            let mut bw = BufWriter::with_capacity(256 * 1024, &mut tmp_file);
            let hdr = encode_header(self.identity, new_base);
            bw.write_all(&hdr)?;
            for entry in &retained {
                let rec = encode_block_record(
                    self.identity,
                    entry.block,
                    entry.parent_hash,
                    &entry.payload,
                );
                bw.write_all(&rec)?;
                new_offset += rec.len() as u64;
            }
            bw.flush()?;
            Ok(())
        })();
        if let Err(err) = write_res.and_then(|()| tmp_file.sync_all()) {
            let _ = rustix::fs::flock(&tmp_file, rustix::fs::FlockOperation::Unlock);
            drop(tmp_file);
            let _ = std::fs::remove_file(&tmp_path);
            return Err(DbError::Io(IoError::Os(err)));
        }

        if let Err(err) = std::fs::rename(&tmp_path, &self.path) {
            let _ = rustix::fs::flock(&tmp_file, rustix::fs::FlockOperation::Unlock);
            drop(tmp_file);
            let _ = std::fs::remove_file(&tmp_path);
            return Err(DbError::Io(IoError::Os(err)));
        }
        if let Err(err) = sync_parent_dir(&self.path) {
            // Rename already happened; swap handle and taint fail-closed so operator reopens cleanly.
            let old_file = std::mem::replace(&mut st.file, tmp_file);
            let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
            drop(old_file);
            self.tainted.store(true, Ordering::Release);
            return Err(DbError::Io(err));
        }
        if let Err(err) = tmp_file.seek(SeekFrom::Start(new_offset)) {
            let old_file = std::mem::replace(&mut st.file, tmp_file);
            let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
            drop(old_file);
            self.tainted.store(true, Ordering::Release);
            return Err(DbError::Io(IoError::Os(err)));
        }

        let new_payload_bytes: u64 = retained.iter().map(|e| e.payload.len() as u64).sum();
        let old_file = std::mem::replace(&mut st.file, tmp_file);
        // Unlock & drop old inode only AFTER replacement is locked, renamed, and synced.
        let _ = rustix::fs::flock(&old_file, rustix::fs::FlockOperation::Unlock);
        drop(old_file);

        st.write_offset = new_offset;
        st.base_block_number = new_base;
        st.total_records_in_file = retained.len() as u64;
        st.entries = retained;
        st.payload_bytes = new_payload_bytes;
        drop(st);

        self.prunes.fetch_add(1, Ordering::Relaxed);
        Ok(prune_count)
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

    /// Return live journal statistics.
    pub fn stats(&self) -> BlockJournalStats {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        BlockJournalStats {
            base_block_number: st.base_block_number,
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

    /// Strictly verify the journal header and every record's CRC32C directly from the locked file
    /// inode (`st.file`). Unlike `open_or_create`, fails closed on any trailing garbage or
    /// corruption.
    pub fn scrub(&self) -> Result<JournalScrubReport> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let saved_offset = st.write_offset;
        let file_len = st
            .file
            .metadata()
            .map_err(|e| DbError::Io(IoError::Os(e)))?
            .len();
        let res = (|| {
            let base = validate_header(&mut st.file, self.identity)?;
            let scan = scan_records(&mut st.file, file_len, self.identity, base, true)?;
            Ok(JournalScrubReport {
                records_verified: scan.records_seen,
                active_entries: scan.entries.len(),
                bytes_verified: scan.valid_end,
                file_len,
            })
        })();
        // Always restore write cursor on the locked handle before releasing the mutex.
        let _ = st.file.seek(SeekFrom::Start(saved_offset));
        res
    }
}

impl Drop for BlockJournal {
    fn drop(&mut self) {
        if let Ok(st) = self.state.get_mut() {
            let _ = rustix::fs::flock(&st.file, rustix::fs::FlockOperation::Unlock);
        }
    }
}

fn temp_path_for(path: &Path) -> PathBuf {
    let mut os: OsString = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

fn check_next_block_continuity(
    entries: &[JournalEntry],
    base_block_number: u64,
    block_number: u64,
    parent_hash: H256,
) -> Result<()> {
    if let Some(tip) = entries.last() {
        let expected_num = tip.block.number.saturating_add(1);
        if block_number != expected_num || parent_hash != tip.block.hash {
            return Err(JournalError::ContinuityError {
                expected_number: tip.block.number,
                expected_hash: tip.block.hash,
                got_number: block_number,
                got_parent: parent_hash,
            }
            .into());
        }
    } else if block_number == 0 || block_number <= base_block_number {
        return Err(JournalError::ContinuityError {
            expected_number: base_block_number,
            expected_hash: H256::ZERO,
            got_number: block_number,
            got_parent: parent_hash,
        }
        .into());
    }
    Ok(())
}

fn encode_header(identity: JournalIdentity, base_block_number: u64) -> [u8; JOURNAL_HEADER_LEN] {
    let mut buf = [0u8; JOURNAL_HEADER_LEN];
    buf[0..8].copy_from_slice(JOURNAL_MAGIC_V1);
    buf[8..12].copy_from_slice(&JOURNAL_VERSION_V1.to_le_bytes());
    // [12..16] flags = 0
    buf[16..32].copy_from_slice(&identity.db_uuid);
    buf[32..64].copy_from_slice(identity.genesis_hash.as_bytes());
    buf[64..72].copy_from_slice(&base_block_number.to_le_bytes());
    // [72..76] reserved = 0
    let crc = crc32c::crc32c(&buf[..76]);
    buf[76..80].copy_from_slice(&crc.to_le_bytes());
    buf
}

fn validate_header(file: &mut File, expected: JournalIdentity) -> Result<u64> {
    file.seek(SeekFrom::Start(0))
        .map_err(|e| DbError::Io(IoError::Os(e)))?;
    let mut buf = [0u8; JOURNAL_HEADER_LEN];
    file.read_exact(&mut buf).map_err(|_| {
        DbError::BlockJournal(JournalError::CorruptHeader(
            "truncated journal header".into(),
        ))
    })?;

    if &buf[0..8] != JOURNAL_MAGIC_V1 {
        return Err(JournalError::CorruptHeader("invalid journal magic".into()).into());
    }
    let stored_crc = u32::from_le_bytes(buf[76..80].try_into().unwrap());
    let computed_crc = crc32c::crc32c(&buf[..76]);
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
    let reserved = u32::from_le_bytes(buf[72..76].try_into().unwrap());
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

    Ok(u64::from_le_bytes(buf[64..72].try_into().unwrap()))
}

/// Compute domain-separated per-record CRC32C keyed by the private 16-byte `db_uuid` so:
/// 1. Records spliced from another database's journal fail closed, and
/// 2. Untrusted L2 transaction calldata inside a truncated EOF payload cannot forge a valid
///    subsequent `JREC` record to DoS torn-tail recovery.
#[inline]
fn record_crc32c(identity: JournalIdentity, hdr_prefix_116: &[u8], payload: &[u8]) -> u32 {
    let crc = crc32c::crc32c(&identity.db_uuid);
    let crc = crc32c::crc32c_append(crc, hdr_prefix_116);
    crc32c::crc32c_append(crc, payload)
}

fn encode_block_record(
    identity: JournalIdentity,
    block: BlockId,
    parent_hash: H256,
    payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(RECORD_HEADER_LEN + payload.len());
    out.extend_from_slice(RECORD_MAGIC);
    out.push(RECORD_KIND_BLOCK);
    out.extend_from_slice(&[0u8; 3]);
    out.extend_from_slice(&block.number.to_le_bytes());
    out.extend_from_slice(block.hash.as_bytes());
    out.extend_from_slice(parent_hash.as_bytes());
    out.extend_from_slice(block.state_root.as_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    let crc = record_crc32c(identity, &out[..116], payload);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(payload);
    out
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
    buf
}

fn compute_rollback_len(
    entries: &[JournalEntry],
    base_block_number: u64,
    target_head: BlockId,
) -> Result<usize> {
    if let Some(pos) = entries
        .iter()
        .rposition(|e| e.block.number == target_head.number && e.block.hash == target_head.hash)
    {
        return Ok(pos + 1);
    }
    if let Some(first) = entries.first() {
        if first.block.number == target_head.number.saturating_add(1) {
            if first.parent_hash == target_head.hash {
                return Ok(0);
            }
            return Err(JournalError::InvalidRollbackTarget {
                target_number: target_head.number,
                target_hash: target_head.hash,
            }
            .into());
        }
        if target_head.number <= base_block_number && target_head.number < first.block.number {
            return Ok(0);
        }
    } else if target_head.number <= base_block_number {
        return Ok(0);
    }
    Err(JournalError::InvalidRollbackTarget {
        target_number: target_head.number,
        target_hash: target_head.hash,
    }
    .into())
}

/// Detect whether any valid CRC32C-verified `JREC` record exists strictly after `search_from` in
/// `file`. Used during crash recovery to distinguish genuine EOF torn tails (recoverable by
/// truncation) from mid-file disk bit-rot (which MUST fail closed instead of silently deleting
/// subsequent synced blocks).
fn has_subsequent_valid_record(
    file: &mut File,
    identity: JournalIdentity,
    search_from: u64,
    file_len: u64,
) -> bool {
    if search_from.saturating_add(RECORD_HEADER_LEN as u64) > file_len {
        return false;
    }
    let remaining_len = (file_len - search_from) as usize;
    // Cap scan window to 128 MiB to stay bounded on corrupted multi-GiB files.
    let scan_len = remaining_len.min(128 * 1024 * 1024);
    if file.seek(SeekFrom::Start(search_from)).is_err() {
        return false;
    }
    let mut tail = vec![0u8; scan_len];
    if file.read_exact(&mut tail).is_err() {
        return false;
    }

    let mut pos = 0usize;
    while pos + RECORD_HEADER_LEN <= tail.len() {
        if &tail[pos..pos + 4] == RECORD_MAGIC {
            let kind = tail[pos + 4];
            let reserved_ok = tail[pos + 5..pos + 8] == [0, 0, 0];
            let kind_ok = kind == RECORD_KIND_BLOCK || kind == RECORD_KIND_ROLLBACK;
            let payload_len =
                u32::from_le_bytes(tail[pos + 112..pos + 116].try_into().unwrap()) as usize;
            let payload_ok = payload_len <= MAX_JOURNAL_PAYLOAD_LEN
                && (kind != RECORD_KIND_ROLLBACK || payload_len == 0)
                && pos + RECORD_HEADER_LEN + payload_len <= tail.len();
            if reserved_ok && kind_ok && payload_ok {
                let stored_crc = u32::from_le_bytes(tail[pos + 116..pos + 120].try_into().unwrap());
                let crc = record_crc32c(
                    identity,
                    &tail[pos..pos + 116],
                    &tail[pos + RECORD_HEADER_LEN..pos + RECORD_HEADER_LEN + payload_len],
                );
                if stored_crc == crc {
                    return true;
                }
            }
        }
        pos += 1;
    }
    false
}

struct ScanResult {
    entries: Vec<JournalEntry>,
    valid_end: u64,
    records_seen: u64,
}

fn scan_records(
    file: &mut File,
    file_len: u64,
    identity: JournalIdentity,
    base_block_number: u64,
    strict: bool,
) -> Result<ScanResult> {
    file.seek(SeekFrom::Start(JOURNAL_HEADER_LEN as u64))
        .map_err(|e| DbError::Io(IoError::Os(e)))?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut offset = JOURNAL_HEADER_LEN as u64;
    let mut entries: Vec<JournalEntry> = Vec::new();
    let mut records_seen = 0u64;
    let mut hdr = [0u8; RECORD_HEADER_LEN];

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
        if let Err(e) = reader.read_exact(&mut hdr) {
            if strict {
                return Err(DbError::Io(IoError::Os(e)));
            }
            break;
        }
        if &hdr[0..4] != RECORD_MAGIC {
            let reason = "invalid record magic".to_string();
            if strict
                || has_subsequent_valid_record(reader.get_mut(), identity, offset + 1, file_len)
            {
                return Err(JournalError::CorruptRecord { offset, reason }.into());
            }
            break;
        }
        let kind = hdr[4];
        if hdr[5..8] != [0, 0, 0] {
            let reason = "non-zero reserved record header bytes".to_string();
            if strict
                || has_subsequent_valid_record(reader.get_mut(), identity, offset + 4, file_len)
            {
                return Err(JournalError::CorruptRecord { offset, reason }.into());
            }
            break;
        }
        let block_number = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let mut block_hash_bytes = [0u8; 32];
        block_hash_bytes.copy_from_slice(&hdr[16..48]);
        let mut parent_hash_bytes = [0u8; 32];
        parent_hash_bytes.copy_from_slice(&hdr[48..80]);
        let mut state_root_bytes = [0u8; 32];
        state_root_bytes.copy_from_slice(&hdr[80..112]);
        let payload_len = u32::from_le_bytes(hdr[112..116].try_into().unwrap()) as usize;
        let stored_crc = u32::from_le_bytes(hdr[116..120].try_into().unwrap());

        if payload_len > MAX_JOURNAL_PAYLOAD_LEN {
            let reason = format!("payload length {payload_len} exceeds cap");
            if strict
                || has_subsequent_valid_record(reader.get_mut(), identity, offset + 4, file_len)
            {
                return Err(JournalError::CorruptRecord { offset, reason }.into());
            }
            break;
        }
        let total_rec_len = (RECORD_HEADER_LEN + payload_len) as u64;
        if remaining < total_rec_len {
            let reason =
                format!("truncated record payload (need {total_rec_len}, remaining {remaining})");
            if strict
                || has_subsequent_valid_record(reader.get_mut(), identity, offset + 4, file_len)
            {
                return Err(JournalError::CorruptRecord { offset, reason }.into());
            }
            break;
        }

        let mut payload = vec![0u8; payload_len];
        if payload_len > 0
            && let Err(e) = reader.read_exact(&mut payload)
        {
            if strict {
                return Err(DbError::Io(IoError::Os(e)));
            }
            break;
        }

        let computed_crc = record_crc32c(identity, &hdr[..116], &payload);
        if stored_crc != computed_crc {
            let reason = format!(
                "record CRC32C mismatch: stored 0x{stored_crc:08x}, computed 0x{computed_crc:08x}"
            );
            // If bytes exist after this full-length record, this is mid-file corruption (NOT a
            // torn write of the final record at EOF) -> fail closed!
            if strict
                || offset + total_rec_len < file_len
                || has_subsequent_valid_record(reader.get_mut(), identity, offset + 4, file_len)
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
                    block.number,
                    parent_hash,
                )?;
                entries.push(JournalEntry {
                    block,
                    parent_hash,
                    payload: Bytes::from(payload),
                });
            }
            RECORD_KIND_ROLLBACK => {
                if payload_len != 0 {
                    let reason = "non-empty payload in rollback record".to_string();
                    if strict || offset + total_rec_len < file_len {
                        return Err(JournalError::CorruptRecord { offset, reason }.into());
                    }
                    break;
                }
                let new_len = compute_rollback_len(&entries, base_block_number, block)?;
                entries.truncate(new_len);
            }
            other => {
                let reason = format!("unknown record kind {other}");
                if strict
                    || offset + total_rec_len < file_len
                    || has_subsequent_valid_record(reader.get_mut(), identity, offset + 4, file_len)
                {
                    return Err(JournalError::CorruptRecord { offset, reason }.into());
                }
                break;
            }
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
