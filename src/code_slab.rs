#![forbid(unsafe_code)]

//! Optional content-addressed, crash-safe append-only immutable bytecode sidecar (`ethrexdb.code`).
//!
//! Designed so `ethrex` can drop its remaining `~10.9 GiB` cold RocksDB `CODE` Column Family
//! without touching Format v1–v4 `ethrexdb.dat`:
//! - **Append-only CRC32C data slab (`ethrexdb.code`)**: 64-byte CRC32C header followed by
//!   self-describing `[code_hash: 32 B][len: u32][crc32c: u32][payload: len B]` records. The payload
//!   is the bytecode, or in files of version 2 a tag and usually its zstd frame.
//!   Torn tails from mid-append power loss are automatically detected and truncated cleanly on open.
//! - **Compact atomic sidecar index (`ethrexdb.code.cidx`)**: 44 bytes/entry bound to
//!   `(data_file_len, record_count, crc32c)` and atomically replaced via `.cidx.tmp` + `sync_all` +
//!   `rename`. Missing, stale, or corrupt `.cidx` files automatically trigger a sequential recovery
//!   scan of `ethrexdb.code`.
//! - **Fail-closed writeback failures (`ethrexdb.code.taint`)**: after a failed data sync the file
//!   stays closed, in this process and in later ones, until
//!   [`CodeSlab::acknowledge_writeback_recovery`] confirms that the page cache is gone.
//! - **16-shard concurrent SIEVE bytecode cache**: `RwLock`-backed shards with atomic `visited`
//!   bits so hot contract bytecodes (WETH/USDT/USDC/Uniswap) serve 100% concurrently with zero
//!   write-lock contention, zero memcpy (`Bytes`), and strict lazy-growing `cache_bytes` bounds.
//! - **Zero-lock concurrent `pread` reads**: misses read `[40 + len]` bytes in ONE `read_exact_at`
//!   syscall and verify CRC32C on every disk read to catch silent storage bit-rot.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

use bytes::Bytes;

use crate::cache::{FastBuildHasher, StripedCounter};
use crate::db::{DbError, Result};
use crate::io::IoError;
use crate::io::posix::{lock_exclusive, lock_shared, sync_parent_dir};
use crate::key::{EMPTY_KECCAK_HASH, H256, keccak256};

mod encoding;
mod taint;

pub use encoding::Encoding;

const DATA_MAGIC: &[u8; 8] = b"EDBCODE1";
const DATA_HEADER_LEN: usize = 64;
const RECORD_HEADER_LEN: usize = 40;

const IDX_MAGIC: &[u8; 8] = b"EDBCIDX1";
const IDX_HEADER_LEN: usize = 32;
/// `[code_hash][record offset: u64][payload length: u32]`, and from version 2 on
/// `[bytecode length: u32]`.
const IDX_ENTRY_LEN_V1: usize = 44;
const IDX_ENTRY_LEN_V2: usize = 48;

impl Encoding {
    const fn idx_entry_len(self) -> usize {
        match self {
            Self::Raw => IDX_ENTRY_LEN_V1,
            Self::Tagged => IDX_ENTRY_LEN_V2,
        }
    }

    /// Append the `.cidx` entry of a record to `out`.
    pub fn push_index_entry(
        self,
        out: &mut Vec<u8>,
        code_hash: H256,
        record_offset: u64,
        payload_len: u32,
        code_len: u32,
    ) {
        out.extend_from_slice(code_hash.as_bytes());
        out.extend_from_slice(&record_offset.to_le_bytes());
        out.extend_from_slice(&payload_len.to_le_bytes());
        if self == Self::Tagged {
            out.extend_from_slice(&code_len.to_le_bytes());
        }
    }
}

/// Maximum accepted single bytecode size (`16 MiB` — 680× above EIP-170's 24 KiB limit while
/// guarding against OOM on corrupted length headers).
const MAX_BYTECODE_LEN: usize = 16 * 1024 * 1024;
const CACHE_SHARDS: usize = 16;

type IndexShardMap = HashMap<H256, CodeLoc, FastBuildHasher>;
type ShardedIndex = [IndexShardMap; CACHE_SHARDS];

/// Live telemetry snapshot for [`CodeSlab`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodeSlabStats {
    pub num_codes: u64,
    pub data_bytes: u64,
    pub cache_bytes_used: usize,
    pub cache_budget_bytes: usize,
    pub cache_entries: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub disk_reads: u64,
    pub puts: u64,
    pub dedup_skips: u64,
    pub recovered_from_scan: bool,
    pub truncated_tail_bytes: u64,
}

/// Deep scrub verification report returned by [`CodeSlab::scrub_all`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodeScrubReport {
    /// Distinct indexed bytecodes verified. A valid second copy of one is checked and counted in
    /// `bytes_verified` only.
    pub records_verified: u64,
    pub bytes_verified: u64,
    pub data_file_len: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CodeLoc {
    offset: u64,
    /// Of the payload on disk.
    len: u32,
    code_len: u32,
}

struct SieveNode {
    key: H256,
    value: Bytes,
    visited: AtomicBool,
    prev: usize,
    next: usize,
}

const NONE_IDX: usize = usize::MAX;

/// Single SIEVE shard (NSDI '24): O(1) hit under shared `RwLock::read()`, O(1) amortized eviction
/// under `RwLock::write()`, lazy-growing up to `budget_bytes`.
struct SieveCodeShard {
    budget_bytes: usize,
    used_bytes: usize,
    map: HashMap<H256, usize, FastBuildHasher>,
    nodes: Vec<Option<SieveNode>>,
    free: Vec<usize>,
    head: usize,
    tail: usize,
    hand: usize,
}

impl SieveCodeShard {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            map: HashMap::with_hasher(FastBuildHasher),
            nodes: Vec::new(),
            free: Vec::new(),
            head: NONE_IDX,
            tail: NONE_IDX,
            hand: NONE_IDX,
        }
    }

    #[inline]
    fn get(&self, key: &H256) -> Option<Bytes> {
        let &idx = self.map.get(key)?;
        let node = self.nodes[idx].as_ref()?;
        if !node.visited.load(Ordering::Relaxed) {
            node.visited.store(true, Ordering::Relaxed);
        }
        Some(node.value.clone())
    }

    fn insert(&mut self, key: H256, value: Bytes) {
        if self.budget_bytes == 0 || value.len() > self.budget_bytes {
            return;
        }
        if let Some(&idx) = self.map.get(&key) {
            if let Some(node) = self.nodes[idx].as_ref() {
                node.visited.store(true, Ordering::Relaxed);
            }
            return;
        }
        let needed = value.len();
        while self.used_bytes + needed > self.budget_bytes && !self.map.is_empty() {
            self.evict_one();
        }
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = Some(SieveNode {
                key,
                value,
                visited: AtomicBool::new(false),
                prev: NONE_IDX,
                next: self.head,
            });
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(Some(SieveNode {
                key,
                value,
                visited: AtomicBool::new(false),
                prev: NONE_IDX,
                next: self.head,
            }));
            slot
        };
        if self.head != NONE_IDX {
            if let Some(h) = self.nodes[self.head].as_mut() {
                h.prev = idx;
            }
        } else {
            self.tail = idx;
        }
        self.head = idx;
        self.used_bytes += needed;
        self.map.insert(key, idx);
    }

    fn evict_one(&mut self) {
        let mut cursor = if self.hand != NONE_IDX {
            self.hand
        } else {
            self.tail
        };
        while cursor != NONE_IDX {
            let (visited, prev) = {
                let Some(node) = self.nodes[cursor].as_ref() else {
                    break;
                };
                (node.visited.load(Ordering::Relaxed), node.prev)
            };
            if visited {
                if let Some(node) = self.nodes[cursor].as_ref() {
                    node.visited.store(false, Ordering::Relaxed);
                }
                cursor = if prev != NONE_IDX { prev } else { self.tail };
            } else {
                self.hand = prev;
                self.remove_node(cursor);
                return;
            }
        }
    }

    fn remove_node(&mut self, idx: usize) {
        let Some(node) = self.nodes[idx].take() else {
            return;
        };
        self.map.remove(&node.key);
        self.used_bytes = self.used_bytes.saturating_sub(node.value.len());
        if node.prev != NONE_IDX {
            if let Some(p) = self.nodes[node.prev].as_mut() {
                p.next = node.next;
            }
        } else {
            self.head = node.next;
        }
        if node.next != NONE_IDX {
            if let Some(n) = self.nodes[node.next].as_mut() {
                n.prev = node.prev;
            }
        } else {
            self.tail = node.prev;
        }
        if self.hand == idx {
            self.hand = node.prev;
        }
        self.free.push(idx);
    }
}

fn os_error(e: std::io::Error) -> DbError {
    DbError::Io(IoError::Os(e))
}

/// A step of [`DataFile`] that a test makes fail.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DataFault {
    /// Accept this many more bytes, then fail the write.
    WriteAfter(usize),
    SetLen,
    Sync,
    Seek,
}

/// The writable handle on `ethrexdb.code`. Tests can make its next write, truncation, sync or
/// seek fail.
#[cfg(not(kani))]
struct DataFile {
    file: File,
    #[cfg(test)]
    faults: Vec<DataFault>,
}

#[cfg(not(kani))]
impl DataFile {
    fn new(file: File) -> Self {
        Self {
            file,
            #[cfg(test)]
            faults: Vec::new(),
        }
    }

    #[cfg(test)]
    fn inject(&mut self, fault: DataFault) -> std::io::Result<()> {
        match self.faults.iter().position(|f| *f == fault) {
            Some(i) => {
                self.faults.remove(i);
                Err(std::io::Error::other(format!("injected {fault:?} failure")))
            }
            None => Ok(()),
        }
    }

    fn len(&self) -> std::io::Result<u64> {
        Ok(self.file.metadata()?.len())
    }

    fn set_len(&mut self, len: u64) -> std::io::Result<()> {
        #[cfg(test)]
        self.inject(DataFault::SetLen)?;
        self.file.set_len(len)
    }

    fn sync_all(&mut self) -> std::io::Result<()> {
        #[cfg(test)]
        self.inject(DataFault::Sync)?;
        self.file.sync_all()
    }

    fn seek_to(&mut self, offset: u64) -> std::io::Result<()> {
        #[cfg(test)]
        self.inject(DataFault::Seek)?;
        self.file.seek(SeekFrom::Start(offset)).map(|_| ())
    }
}

#[cfg(not(kani))]
impl Write for DataFile {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        #[cfg(test)]
        if let Some(i) = self
            .faults
            .iter()
            .position(|f| matches!(f, DataFault::WriteAfter(_)))
            && let DataFault::WriteAfter(left) = self.faults[i]
        {
            if left == 0 {
                self.faults.remove(i);
                return Err(std::io::Error::other("injected write failure"));
            }
            let n = self.file.write(&buf[..buf.len().min(left)])?;
            self.faults[i] = DataFault::WriteAfter(left - n);
            return Ok(n);
        }
        self.file.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

/// Stand-in for the data file under Kani: tracks its length and what is synced, and every
/// operation can fail.
#[cfg(kani)]
struct DataFile {
    len: u64,
    synced_len: u64,
    pos: u64,
}

#[cfg(kani)]
impl DataFile {
    fn new(_file: File) -> Self {
        unreachable!("proofs build their file directly")
    }

    fn may_fail() -> std::io::Result<()> {
        if kani::any() {
            Err(std::io::ErrorKind::Other.into())
        } else {
            Ok(())
        }
    }

    fn len(&self) -> std::io::Result<u64> {
        Self::may_fail()?;
        Ok(self.len)
    }

    fn set_len(&mut self, len: u64) -> std::io::Result<()> {
        Self::may_fail()?;
        self.len = len;
        Ok(())
    }

    fn sync_all(&mut self) -> std::io::Result<()> {
        Self::may_fail()?;
        self.synced_len = self.len;
        Ok(())
    }

    fn seek_to(&mut self, offset: u64) -> std::io::Result<()> {
        Self::may_fail()?;
        self.pos = offset;
        Ok(())
    }

    /// Writes everything, or a prefix of any length and then fails.
    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        let failed = Self::may_fail();
        let written: usize = kani::any();
        kani::assume(written <= buf.len() && (failed.is_err() || written == buf.len()));
        self.pos += written as u64;
        self.len = self.len.max(self.pos);
        failed
    }
}

/// `bulk_load` buffers its writes, which no proof reaches.
#[cfg(kani)]
impl Write for DataFile {
    fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
        unreachable!("proofs append whole records")
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// `offset + len`, failing closed instead of wrapping.
fn checked_data_end(offset: u64, len: usize) -> Result<u64> {
    offset
        .checked_add(len as u64)
        .ok_or_else(|| offset_overflow(offset, len))
}

fn offset_overflow(offset: u64, len: usize) -> DbError {
    DbError::Io(IoError::Injected(format!(
        "code slab data offset overflow: {offset} + {len}"
    )))
}

fn data_file_too_short(len: u64, write_offset: u64) -> DbError {
    DbError::Io(IoError::Injected(format!(
        "code slab file is {len} bytes, shorter than its write offset {write_offset}"
    )))
}

/// Why the data file could not be brought to end at the last record.
enum TrimError {
    Data(std::io::Error),
    TooShort { len: u64, write_offset: u64 },
}

impl From<TrimError> for DbError {
    fn from(e: TrimError) -> Self {
        match e {
            TrimError::Data(e) => os_error(e),
            TrimError::TooShort { len, write_offset } => data_file_too_short(len, write_offset),
        }
    }
}

/// What tells a saved `.cidx` from another one with the same header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CidxIdentity {
    /// The file's trailer, a checksum over everything before it.
    crc32c: u32,
    file_len: u64,
    /// `(device, inode)`. A file renamed or copied into place has another inode.
    #[cfg(unix)]
    dev_ino: (u64, u64),
}

impl CidxIdentity {
    fn new(crc32c: u32, meta: &std::fs::Metadata) -> Self {
        Self {
            crc32c,
            file_len: meta.len(),
            #[cfg(unix)]
            dev_ino: {
                use std::os::unix::fs::MetadataExt;
                (meta.dev(), meta.ino())
            },
        }
    }
}

/// Append and sync state behind the writer lock.
///
/// Whenever the lock is free and `data_tainted` is false, the records below `write_offset` are
/// exactly the ones the in-memory index describes.
struct WriteState {
    file: DataFile,
    write_offset: u64,
    /// Set before any append or index save starts and cleared only after a full
    /// `sync_and_save_index`, so a failed append or save leaves the next sync to retry.
    dirty_since_index_save: bool,
    /// False after opening with a matching `.cidx` until the data file and the directory holding
    /// `.cidx` are synced: older builds could save the index without syncing the data first, and
    /// a process that stopped right after renaming `.cidx` into place never synced the directory.
    data_synced_since_open: bool,
    /// Set for the rest of this instance's life when the data file may not hold what the index
    /// describes: its sync failed, a failed append could not be undone, or it is shorter than
    /// `write_offset`. After a failed writeback Linux reports the error once and marks the pages
    /// clean, so a retried sync would succeed over lost bytes. Every later append and sync is
    /// refused, and [`CodeSlab::mark_tainted`] keeps the file from being opened again.
    data_tainted: bool,
    /// The `.cidx` this slab last loaded or saved. The clean path accepts no other.
    expected_cidx: Option<CidxIdentity>,
}

impl WriteState {
    /// Refuse to append to, or publish an index over, a data file in an unknown state.
    fn ensure_untainted(&self) -> Result<()> {
        if self.data_tainted {
            return Err(DbError::WriterTainted);
        }
        Ok(())
    }

    /// Sync the data file. A failure leaves it in doubt.
    fn sync_data(&mut self) -> std::io::Result<()> {
        let synced = self.file.sync_all();
        if synced.is_err() {
            self.data_tainted = true;
        }
        synced
    }

    /// Cut the data file back to `write_offset`, dropping whatever a failed append wrote past
    /// it. A file shorter than `write_offset` is an error: extending it would put zeros under
    /// indexed records.
    ///
    /// The cut is synced before returning. Otherwise a power cut could bring back the old tail
    /// under later, shorter appends, and recovery without a valid `.cidx` would find intact
    /// records of the discarded append beyond a torn one and refuse to open the file.
    fn trim_to_write_offset(&mut self) -> std::result::Result<(), TrimError> {
        let len = self.file.len().map_err(TrimError::Data)?;
        if len < self.write_offset {
            self.data_tainted = true;
            return Err(TrimError::TooShort {
                len,
                write_offset: self.write_offset,
            });
        }
        if len > self.write_offset {
            let mut cut = self.file.set_len(self.write_offset);
            if cut.is_ok() {
                cut = self.file.sync_all();
            }
            if let Err(e) = cut {
                self.data_tainted = true;
                return Err(TrimError::Data(e));
            }
        }
        Ok(())
    }

    /// Undo an append that did not finish: cut the file back to `write_offset` and seek there.
    /// The append already failed, so a failure here is not returned but taints the writer.
    fn roll_back_append(&mut self) {
        let trimmed = self.trim_to_write_offset();
        if trimmed.is_err() || self.file.seek_to(self.write_offset).is_err() {
            self.data_tainted = true;
        }
    }

    /// Write whole records at `write_offset` and advance it past them, or leave the file as it was.
    fn append(&mut self, records: &[u8]) -> Result<()> {
        let Some(end) = self.write_offset.checked_add(records.len() as u64) else {
            return Err(offset_overflow(self.write_offset, records.len()));
        };
        self.dirty_since_index_save = true;
        self.trim_to_write_offset()?;
        let mut written = self.file.seek_to(self.write_offset);
        if written.is_ok() {
            written = self.file.write_all(records);
        }
        if let Err(e) = written {
            self.roll_back_append();
            return Err(os_error(e));
        }
        self.write_offset = end;
        Ok(())
    }
}

/// Rolls an unfinished `bulk_load` back to `write_offset` when dropped, whether it returned an
/// error or its source panicked.
struct BulkLoadRollback<'a> {
    slab: &'a CodeSlab,
    ws: &'a mut WriteState,
    armed: bool,
}

impl Drop for BulkLoadRollback<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.slab.run_step(self.ws, WriteState::roll_back_append);
        }
    }
}

/// Bytecode as one [`CodeSlab`] will store it. See [`CodeSlab::encode_missing`].
#[derive(Debug)]
pub struct EncodedCode {
    code_hash: H256,
    encoding: Encoding,
    payload: Vec<u8>,
}

impl EncodedCode {
    /// Of the record's payload, as in its header.
    pub fn payload_len(&self) -> usize {
        self.payload.len()
    }
}

/// Crash-safe, content-addressed append-only immutable bytecode sidecar (`ethrexdb.code`).
pub struct CodeSlab {
    path: PathBuf,
    /// `path` with symlinks resolved, under which a writeback failure is recorded.
    data_path: PathBuf,
    index_path: PathBuf,
    read_file: File,
    encoding: Encoding,
    read_only: bool,
    writer: Mutex<WriteState>,
    /// [`WriteState::data_tainted`], readable without the writer lock.
    data_tainted: AtomicBool,
    index: [RwLock<HashMap<H256, CodeLoc, FastBuildHasher>>; CACHE_SHARDS],
    cache: [RwLock<SieveCodeShard>; CACHE_SHARDS],
    cache_budget_bytes: usize,
    recovered_from_scan: AtomicBool,
    truncated_tail_bytes: AtomicU64,
    cache_hits: StripedCounter,
    cache_misses: StripedCounter,
    disk_reads: StripedCounter,
    puts: AtomicU64,
    dedup_skips: AtomicU64,
    index_saves: AtomicU64,
}

impl CodeSlab {
    /// Deterministic compile-time fingerprint of `CodeSlab` & `.cidx` format constants.
    #[doc(hidden)]
    pub const fn soundness_layout_fingerprint() -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let vals = [
            Encoding::Raw.version() as u64,
            Encoding::Tagged.version() as u64,
            DATA_HEADER_LEN as u64,
            RECORD_HEADER_LEN as u64,
            IDX_HEADER_LEN as u64,
            IDX_ENTRY_LEN_V1 as u64,
            IDX_ENTRY_LEN_V2 as u64,
            MAX_BYTECODE_LEN as u64,
            CACHE_SHARDS as u64,
        ];
        let mut i = 0;
        while i < vals.len() {
            h ^= vals[i];
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            i += 1;
        }
        h
    }

    /// `.cidx` sidecar index of `data_path` (`ethrexdb.code` -> `ethrexdb.code.cidx`). A slab
    /// opened through a symlink keeps it next to the file the symlink leads to, like
    /// [`Self::taint_path_for`], so that every name of the file shares one watermark.
    pub fn index_path_for(data_path: &Path) -> PathBuf {
        let mut os = data_path.as_os_str().to_os_string();
        os.push(".cidx");
        PathBuf::from(os)
    }

    /// Open an existing `ethrexdb.code` sidecar or create a new one if it does not exist.
    ///
    /// Automatically loads `<path>.cidx` when valid and matching the data file length, or falls
    /// back to a sequential CRC32C + Keccak recovery scan (truncating any torn crash tail cleanly).
    ///
    /// A corrupt record below the length a valid `.cidx` covers is an error. Past that length the
    /// file is cut at the first corrupt record, whatever follows it. This takes the `.cidx` for the
    /// last one saved, so that no [`Self::sync_and_save_index`] succeeded for the records cut off,
    /// though their data may have been synced before an index save that failed. An older `.cidx`
    /// put back in its place, as from a backup, breaks that assumption. Without a valid `.cidx`
    /// the file is cut only if no intact record can follow.
    ///
    /// Fails with [`DbError::WriterTainted`] after a writeback failure on this file, whichever
    /// slab or process saw it: the page cache can still hold records the disk lost, and a scan
    /// would index them. See [`Self::acknowledge_writeback_recovery`].
    ///
    /// A new file stores bytecode as it is. See [`Self::open_or_create_compressed`].
    pub fn open_or_create(path: &Path, cache_bytes: usize) -> Result<Self> {
        Self::open_or_create_with(path, cache_bytes, Encoding::Raw)
    }

    /// [`Self::open_or_create`], except that a new file stores its bytecode compressed, in about a
    /// third of the space. An existing file keeps the encoding it was created with, and both
    /// functions open both kinds. Builds from before this encoding refuse a compressed file.
    pub fn open_or_create_compressed(path: &Path, cache_bytes: usize) -> Result<Self> {
        Self::open_or_create_with(path, cache_bytes, Encoding::Tagged)
    }

    /// How this file stores its bytecode.
    pub fn encoding(&self) -> Encoding {
        self.encoding
    }

    /// Whether this file stores its bytecode compressed.
    pub fn is_compressed(&self) -> bool {
        self.encoding == Encoding::Tagged
    }

    /// Every stored code hash, in the order of the records in the file.
    pub fn hashes_in_file_order(&self) -> Vec<H256> {
        let mut found: Vec<(u64, H256)> = Vec::new();
        for shard in self.index_read_guards() {
            found.extend(shard.iter().map(|(h, loc)| (loc.offset, *h)));
        }
        found.sort_unstable_by_key(|(offset, _)| *offset);
        found.into_iter().map(|(_, h)| h).collect()
    }

    fn open_or_create_with(path: &Path, cache_bytes: usize, new_file: Encoding) -> Result<Self> {
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;

        // Acquire non-blocking exclusive `flock` so two processes can NEVER interleave appends or
        // stomp `.cidx` on the same `ethrexdb.code` file!
        lock_exclusive(&file).map_err(DbError::Io)?;
        // Checked under the lock: a slab that fails records it before letting go of the file.
        let data_path = taint::resolve(path)?;
        taint::ensure_unmarked(&data_path)?;
        let index_path = Self::index_path_for(&data_path);

        let mut file_len = file
            .metadata()
            .map_err(|e| DbError::Io(IoError::Os(e)))?
            .len();

        let mut recovered_from_scan = false;
        let mut data_synced_since_open = true;
        let mut truncated_tail_bytes = 0u64;
        let mut index_saves = 0u64;
        let cidx;
        let encoding;
        let mut index_shards: [HashMap<H256, CodeLoc, FastBuildHasher>; CACHE_SHARDS] =
            std::array::from_fn(|_| HashMap::with_hasher(FastBuildHasher));

        if file_len == 0 {
            if let Some((_, committed)) = try_read_valid_cidx_data_len(&index_path)? {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab truncated to 0 bytes below committed index watermark {committed}"
                ))));
            }
            encoding = new_file;
            let hdr = encode_data_header(encoding);
            file.write_all(&hdr)
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
            sync_opened_data(&file, &data_path)?;
            sync_parent_dir(&data_path).map_err(DbError::Io)?;
            file_len = DATA_HEADER_LEN as u64;
            let shard_refs: Vec<&HashMap<H256, CodeLoc, FastBuildHasher>> =
                index_shards.iter().collect();
            cidx = save_index_file_sharded(&index_path, file_len, encoding, &shard_refs)?;
            index_saves += 1;
        } else {
            encoding = validate_data_header(&mut file)?;
            if let Some((loaded, identity)) =
                try_load_index_file_sharded(&index_path, file_len, encoding)?
            {
                index_shards = loaded;
                cidx = identity;
                data_synced_since_open = false;
            } else {
                recovered_from_scan = true;
                let min_committed_end = committed_watermark(&index_path, encoding)?;
                if let Some(committed) = min_committed_end
                    && committed > file_len
                {
                    return Err(DbError::Io(IoError::Injected(format!(
                        "code slab truncated below committed index watermark: file_len {file_len} < committed {committed}"
                    ))));
                }
                let (scanned, valid_end) =
                    scan_and_recover_data_file_sharded(&mut file, file_len, encoding, min_committed_end)?;
                if valid_end < file_len {
                    truncated_tail_bytes = file_len - valid_end;
                    file.set_len(valid_end)
                        .map_err(|e| DbError::Io(IoError::Os(e)))?;
                    file_len = valid_end;
                }
                // Synchronize recovered data bytes (and any truncation) BEFORE publishing the
                // rebuilt `.cidx` watermark so a subsequent power cut can never leave `.cidx`
                // ahead of durable `ethrexdb.code`.
                sync_opened_data(&file, &data_path)?;
                index_shards = scanned;
                let shard_refs: Vec<&HashMap<H256, CodeLoc, FastBuildHasher>> =
                    index_shards.iter().collect();
                cidx = save_index_file_sharded(&index_path, file_len, encoding, &shard_refs)?;
                index_saves += 1;
            }
        }

        let read_file = file.try_clone().map_err(|e| DbError::Io(IoError::Os(e)))?;
        let per_shard = cache_bytes / CACHE_SHARDS;
        let cache = std::array::from_fn(|_| RwLock::new(SieveCodeShard::new(per_shard)));
        let index = index_shards.map(RwLock::new);

        Ok(Self {
            path: path.to_path_buf(),
            data_path,
            index_path,
            read_file,
            encoding,
            read_only: false,
            writer: Mutex::new(WriteState {
                file: DataFile::new(file),
                write_offset: file_len,
                dirty_since_index_save: false,
                data_synced_since_open,
                data_tainted: false,
                expected_cidx: Some(cidx),
            }),
            data_tainted: AtomicBool::new(false),
            index,
            cache,
            cache_budget_bytes: per_shard * CACHE_SHARDS,
            recovered_from_scan: AtomicBool::new(recovered_from_scan),
            truncated_tail_bytes: AtomicU64::new(truncated_tail_bytes),
            cache_hits: StripedCounter::new(),
            cache_misses: StripedCounter::new(),
            disk_reads: StripedCounter::new(),
            puts: AtomicU64::new(0),
            dedup_skips: AtomicU64::new(0),
            index_saves: AtomicU64::new(index_saves),
        })
    }

    #[inline]
    /// Open an existing `ethrexdb.code` sidecar strictly read-only (`O_RDONLY`) under a
    /// non-blocking shared `flock(LOCK_SH | LOCK_NB)`. Never creates, truncates, or writes `.cidx`.
    /// Refuses a file with a recorded writeback failure, as [`Self::open_or_create`] does.
    pub fn open_read_only(path: &Path, cache_bytes: usize) -> Result<Self> {
        let mut file = OpenOptions::new()
            .read(true)
            .open(path)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;

        lock_shared(&file).map_err(DbError::Io)?;
        let data_path = taint::resolve(path)?;
        taint::ensure_unmarked(&data_path)?;
        let index_path = Self::index_path_for(&data_path);

        let file_len = file
            .metadata()
            .map_err(|e| DbError::Io(IoError::Os(e)))?
            .len();

        let mut recovered_from_scan = false;
        let mut truncated_tail_bytes = 0u64;
        let mut encoding = Encoding::Raw;
        let index_shards = if file_len == 0 {
            if let Some((_, committed)) = try_read_valid_cidx_data_len(&index_path)? {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab truncated to 0 bytes below committed index watermark {committed}"
                ))));
            }
            std::array::from_fn(|_| HashMap::with_hasher(FastBuildHasher))
        } else {
            encoding = validate_data_header(&mut file)?;
            if let Some((loaded, _)) =
                try_load_index_file_sharded(&index_path, file_len, encoding)?
            {
                loaded
            } else {
                recovered_from_scan = true;
                let min_committed_end = committed_watermark(&index_path, encoding)?;
                if let Some(committed) = min_committed_end
                    && committed > file_len
                {
                    return Err(DbError::Io(IoError::Injected(format!(
                        "code slab truncated below committed index watermark: file_len {file_len} < committed {committed}"
                    ))));
                }
                let (scanned, valid_end) =
                    scan_and_recover_data_file_sharded(&mut file, file_len, encoding, min_committed_end)?;
                truncated_tail_bytes = file_len.saturating_sub(valid_end);
                scanned
            }
        };

        let read_file = file.try_clone().map_err(|e| DbError::Io(IoError::Os(e)))?;
        let per_shard = cache_bytes / CACHE_SHARDS;
        let cache = std::array::from_fn(|_| RwLock::new(SieveCodeShard::new(per_shard)));
        let index = index_shards.map(RwLock::new);

        Ok(Self {
            path: path.to_path_buf(),
            data_path,
            index_path,
            read_file,
            encoding,
            read_only: true,
            writer: Mutex::new(WriteState {
                file: DataFile::new(file),
                write_offset: file_len,
                dirty_since_index_save: false,
                // A read-only slab never syncs: `sync_and_save_index` returns before reading this.
                data_synced_since_open: true,
                data_tainted: false,
                expected_cidx: None,
            }),
            data_tainted: AtomicBool::new(false),
            index,
            cache,
            cache_budget_bytes: per_shard * CACHE_SHARDS,
            recovered_from_scan: AtomicBool::new(recovered_from_scan),
            truncated_tail_bytes: AtomicU64::new(truncated_tail_bytes),
            cache_hits: StripedCounter::new(),
            cache_misses: StripedCounter::new(),
            disk_reads: StripedCounter::new(),
            puts: AtomicU64::new(0),
            dedup_skips: AtomicU64::new(0),
            index_saves: AtomicU64::new(0),
        })
    }

    /// Makes the `.cidx` of a data file that is complete, in one pass. The data file is only read.
    ///
    /// Unlike [`Self::open_or_create`], which recovers what a crash has left, this refuses a file that
    /// is not in order from its first byte to its last one: each record needs a right length, CRC32C and
    /// `keccak256(bytecode) == code_hash`, and the last one has to end where the file does. Nothing is
    /// cut off, and without a valid file there is no new `.cidx`. Of several copies of a bytecode the
    /// first one is indexed, as by the recovery scan.
    ///
    /// Nobody else may have the file open meanwhile. An existing `.cidx` is replaced, unless it covers
    /// more than the file has.
    pub fn build_index(path: &Path) -> Result<CodeScrubReport> {
        let file = File::open(path).map_err(os_error)?;
        lock_exclusive(&file).map_err(DbError::Io)?;
        let data_path = taint::resolve(path)?;
        taint::ensure_unmarked(&data_path)?;
        let index_path = Self::index_path_for(&data_path);
        let file_len = file.metadata().map_err(os_error)?.len();
        let mut reader = BufReader::with_capacity(1024 * 1024, FileAtReader { file: &file, pos: 0 });
        let encoding = validate_data_header(&mut reader)?;
        if let Some(committed) = committed_watermark(&index_path, encoding)?
            && committed > file_len
        {
            return Err(DbError::Io(IoError::Injected(format!(
                "code slab truncated below committed index watermark: file_len {file_len} < committed {committed}"
            ))));
        }
        let found = Mutex::new(Vec::new());
        check_records(&mut reader, file_len, encoding, |batch| {
            let mut entries = Vec::with_capacity(batch.records.len());
            for record in &batch.records {
                let code_len = batch
                    .check_contents(record, encoding)
                    .map_err(|err| (record.offset, err))?;
                let loc = CodeLoc {
                    offset: record.offset,
                    len: record.len,
                    code_len,
                };
                entries.push((record.code_hash, loc));
            }
            let count = entries.len() as u64;
            found
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(entries);
            Ok(count)
        })?;
        let mut shards: ShardedIndex =
            std::array::from_fn(|_| HashMap::with_hasher(FastBuildHasher));
        for (code_hash, loc) in found
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .into_iter()
            .flatten()
        {
            shards[Self::shard_idx(code_hash)]
                .entry(code_hash)
                .and_modify(|first| {
                    if loc.offset < first.offset {
                        *first = loc;
                    }
                })
                .or_insert(loc);
        }
        if file.metadata().map_err(os_error)?.len() != file_len {
            return Err(DbError::Io(IoError::Injected(
                "code slab changed while its index was made".into(),
            )));
        }
        // The `.cidx` may only speak of records that the disk has.
        sync_opened_data(&file, &data_path)?;
        let shard_refs: Vec<&IndexShardMap> = shards.iter().collect();
        save_index_file_sharded(&index_path, file_len, encoding, &shard_refs)?;
        Ok(CodeScrubReport {
            records_verified: shards.iter().map(|shard| shard.len() as u64).sum(),
            bytes_verified: file_len,
            data_file_len: file_len,
        })
    }

    /// Marker file recording a writeback failure on `data_path` (`ethrexdb.code.taint`). A slab
    /// opened through a symlink keeps it next to the file the symlink leads to.
    pub fn taint_path_for(data_path: &Path) -> PathBuf {
        taint::marker_path(data_path)
    }

    /// How often this process failed to write or sync a [`Self::taint_path_for`] marker. Each time
    /// is also reported on stderr. Other processes may then open a file this one refuses.
    pub fn taint_marker_write_errors() -> u64 {
        taint::marker_write_errors()
    }

    /// Let the data file at `path` be opened again after a writeback failure.
    ///
    /// A slab whose data sync fails, that cannot cut off a failed append, or that finds its data
    /// file shorter than its records, records it in this process and in
    /// [`Self::taint_path_for`]. From then on [`Self::open_or_create`] and
    /// [`Self::open_read_only`] fail with [`DbError::WriterTainted`], because the page cache can
    /// hold records the disk does not, and neither reading nor syncing them again shows it.
    ///
    /// Call this only once the cached pages are gone, after a reboot or after unmounting the file
    /// system, and the storage works again. The next open then recovers what the disk really
    /// holds: it cuts off a torn tail, and refuses a file that ends before the records its
    /// `.cidx` covers. Calling it earlier can turn lost records into indexed ones.
    ///
    /// Fails with [`IoError::FileLocked`] while a slab has the file open. Another process that
    /// saw the failure keeps its own record until it calls this too or exits. Without a recorded
    /// failure this does nothing.
    pub fn acknowledge_writeback_recovery(path: &Path) -> Result<()> {
        let data_path = taint::resolve(path)?;
        // The operator may have moved the damaged file away, so it need not exist.
        let file = match File::open(&data_path) {
            Ok(file) => Some(file),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(os_error(e)),
        };
        if let Some(file) = &file {
            lock_exclusive(file).map_err(DbError::Io)?;
        }
        let cleared = taint::clear(&data_path);
        if let Some(file) = &file {
            let _ = rustix::fs::flock(file, rustix::fs::FlockOperation::Unlock);
        }
        cleared
    }

    /// Refuse every later write through this slab, and every later open of its data file.
    fn mark_tainted(&self, ws: &mut WriteState) {
        ws.data_tainted = true;
        if !self.data_tainted.swap(true, Ordering::Release) {
            taint::mark(&self.data_path);
        }
    }

    /// Run `step` on the writer and mark the slab tainted if that left the data file in doubt.
    fn run_step<T>(&self, ws: &mut WriteState, step: impl FnOnce(&mut WriteState) -> T) -> T {
        let out = step(ws);
        if ws.data_tainted {
            self.mark_tainted(ws);
        }
        out
    }

    /// [`WriteState::ensure_untainted`] without the writer lock, which a bulk load can hold for
    /// long. Appends check again once they have it.
    fn refuse_if_tainted(&self) -> Result<()> {
        if self.data_tainted.load(Ordering::Acquire) {
            return Err(DbError::WriterTainted);
        }
        Ok(())
    }

    /// Write locks on the `touched` index shards, taken in ascending order so that two writers
    /// never wait for each other. Records inserted under all of them become visible together.
    fn index_write_guards(
        &self,
        touched: u16,
    ) -> [Option<RwLockWriteGuard<'_, IndexShardMap>>; CACHE_SHARDS] {
        std::array::from_fn(|s| {
            (touched & (1u16 << s) != 0)
                .then(|| self.index[s].write().unwrap_or_else(|e| e.into_inner()))
        })
    }

    #[inline]
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn index_path(&self) -> &Path {
        &self.index_path
    }

    #[inline]
    fn shard_idx(code_hash: H256) -> usize {
        (code_hash.as_bytes()[0] & 0x0F) as usize
    }

    #[inline]
    fn cache_shard(&self, code_hash: H256) -> usize {
        Self::shard_idx(code_hash)
    }

    /// O(1) existence check (short-circuits `EMPTY_KECCAK_HASH` as always present).
    #[inline]
    pub fn contains(&self, code_hash: H256) -> bool {
        if code_hash == EMPTY_KECCAK_HASH {
            return true;
        }
        let idx = self.index[Self::shard_idx(code_hash)]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        idx.contains_key(&code_hash)
    }

    /// O(1) pure-RAM bytecode length lookup from the in-memory `CodeSlab` index.
    /// Serves `EXTCODESIZE` / `ACCOUNT_CODE_METADATA` without reading, allocating, or
    /// CRC32C-verifying the full contract bytecode from disk.
    #[inline]
    pub fn get_len(&self, code_hash: H256) -> Option<u32> {
        if code_hash == EMPTY_KECCAK_HASH {
            return Some(0);
        }
        let idx = self.index[Self::shard_idx(code_hash)]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        idx.get(&code_hash).map(|loc| loc.code_len)
    }

    /// Concurrent, zero-copy bytecode lookup:
    /// 1. Short-circuits `EMPTY_KECCAK_HASH` (`Bytes::new()`).
    /// 2. Probes the 16-shard SIEVE cache under a shared read lock (zero memcpy!).
    /// 3. On miss, reads `[40 + len]` bytes via lock-free `pread`, verifies header + CRC32C,
    ///    admits into SIEVE cache, and returns `Bytes`.
    pub fn get(&self, code_hash: H256) -> Result<Option<Bytes>> {
        if code_hash == EMPTY_KECCAK_HASH {
            return Ok(Some(Bytes::new()));
        }
        let shard_idx = self.cache_shard(code_hash);
        if self.cache_budget_bytes > 0 {
            let shard = self.cache[shard_idx]
                .read()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = shard.get(&code_hash) {
                self.cache_hits.inc();
                return Ok(Some(hit));
            }
        }
        let loc = {
            let idx = self.index[shard_idx]
                .read()
                .unwrap_or_else(|e| e.into_inner());
            idx.get(&code_hash).copied()
        };
        let Some(loc) = loc else {
            return Ok(None);
        };
        self.cache_misses.inc();
        let bytes = self.read_record_verified(code_hash, loc)?;
        if self.cache_budget_bytes > 0 {
            let mut shard = self.cache[shard_idx]
                .write()
                .unwrap_or_else(|e| e.into_inner());
            shard.insert(code_hash, bytes.clone());
        }
        Ok(Some(bytes))
    }

    /// Batched bytecode lookup preserving input order, hitting SIEVE cache first, deduplicating
    /// repeated cold `code_hash`es, sorting unique disk misses by ascending file offset, and
    /// reading cold batches in parallel across scoped workers to saturate NVMe queue depth!
    pub fn get_batch(&self, hashes: &[H256]) -> Vec<Result<Option<Bytes>>> {
        let mut out: Vec<Result<Option<Bytes>>> = (0..hashes.len()).map(|_| Ok(None)).collect();
        if hashes.is_empty() {
            return out;
        }
        // Deduplicate cold misses so repeated calls to the same contract in one block issue ONE
        // disk read and scatter zero-copy `Bytes::clone` to every output slot.
        let mut unique_misses: Vec<(u64, H256, CodeLoc, Vec<usize>)> = Vec::new();
        let mut miss_index: HashMap<H256, Option<usize>, FastBuildHasher> =
            HashMap::with_hasher(FastBuildHasher);
        let mut hit_count = 0u64;
        for (pos, &h) in hashes.iter().enumerate() {
            if h == EMPTY_KECCAK_HASH {
                out[pos] = Ok(Some(Bytes::new()));
                continue;
            }
            let s_idx = self.cache_shard(h);
            if self.cache_budget_bytes > 0 {
                let shard = self.cache[s_idx].read().unwrap_or_else(|e| e.into_inner());
                if let Some(hit) = shard.get(&h) {
                    hit_count += 1;
                    out[pos] = Ok(Some(hit));
                    continue;
                }
            }
            if let Some(&opt_idx) = miss_index.get(&h) {
                if let Some(u_idx) = opt_idx {
                    unique_misses[u_idx].3.push(pos);
                }
            } else {
                let loc = {
                    let idx = self.index[s_idx].read().unwrap_or_else(|e| e.into_inner());
                    idx.get(&h).copied()
                };
                if let Some(loc) = loc {
                    let u_idx = unique_misses.len();
                    miss_index.insert(h, Some(u_idx));
                    unique_misses.push((loc.offset, h, loc, vec![pos]));
                } else {
                    // Memoize negative lookup within this batch so repeated hashes stay coherent.
                    miss_index.insert(h, None);
                }
            }
        }
        if hit_count > 0 {
            self.cache_hits.add(hit_count);
        }
        if unique_misses.is_empty() {
            return out;
        }
        unique_misses.sort_unstable_by_key(|(off, _, _, _)| *off);
        self.cache_misses.add(unique_misses.len() as u64);

        let fetched: Vec<Result<Bytes>> = if unique_misses.len() >= 4 {
            // Parallel sorted-offset `pread` across scoped workers (`2..=8` threads, each reading
            // a contiguous ascending-offset stripe) to saturate NVMe queue depth on cold SIGMA runs!
            let num_workers = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(4)
                .clamp(2, 8)
                .min(unique_misses.len().div_ceil(2));
            let chunk_size = unique_misses.len().div_ceil(num_workers);
            let mut results: Vec<Option<Result<Bytes>>> =
                (0..unique_misses.len()).map(|_| None).collect();
            let results_cell = Mutex::new(&mut results);
            let next_chunk = AtomicUsize::new(0);

            std::thread::scope(|s| {
                for _ in 0..num_workers {
                    s.spawn(|| {
                        loop {
                            let c_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                            let start = c_idx * chunk_size;
                            if start >= unique_misses.len() {
                                break;
                            }
                            let end = (start + chunk_size).min(unique_misses.len());
                            let mut local_res = Vec::with_capacity(end - start);
                            for &(_, h, loc, _) in &unique_misses[start..end] {
                                local_res.push(self.read_record_verified(h, loc));
                            }
                            let mut guard = results_cell.lock().unwrap();
                            for (off, res) in local_res.into_iter().enumerate() {
                                guard[start + off] = Some(res);
                            }
                        }
                    });
                }
            });

            results
                .into_iter()
                .map(|opt| opt.expect("every unique miss fetched"))
                .collect()
        } else {
            unique_misses
                .iter()
                .map(|&(_, h, loc, _)| self.read_record_verified(h, loc))
                .collect()
        };

        for ((_, h, _, positions), res) in unique_misses.into_iter().zip(fetched) {
            match res {
                Ok(bytes) => {
                    if self.cache_budget_bytes > 0 {
                        let mut shard = self.cache[self.cache_shard(h)]
                            .write()
                            .unwrap_or_else(|e| e.into_inner());
                        shard.insert(h, bytes.clone());
                    }
                    for &pos in &positions[..positions.len() - 1] {
                        out[pos] = Ok(Some(bytes.clone()));
                    }
                    out[*positions.last().unwrap()] = Ok(Some(bytes));
                }
                Err(e) => {
                    let msg = e.to_string();
                    for &pos in &positions[..positions.len() - 1] {
                        out[pos] = Err(DbError::Io(IoError::Injected(msg.clone())));
                    }
                    out[*positions.last().unwrap()] = Err(e);
                }
            }
        }
        out
    }

    /// Append a single immutable contract bytecode after verifying `keccak256(bytecode) == code_hash`.
    ///
    /// Returns `Ok(true)` if newly written, `Ok(false)` if already present (O(1) deduplication)
    /// or empty. Returns [`DbError::WriterTainted`] once the data file is in an unknown state
    /// (see [`Self::sync_and_save_index`]). Bytecode already present is answered without waiting
    /// for a running [`Self::bulk_load`].
    pub fn put(&self, code_hash: H256, bytecode: &[u8]) -> Result<bool> {
        if self.read_only {
            return Err(DbError::Io(IoError::Os(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "CodeSlab opened read-only",
            ))));
        }
        // An indexed record of a tainted slab may be lost, so it does not count as present.
        self.refuse_if_tainted()?;
        if bytecode.len() > MAX_BYTECODE_LEN {
            return Err(DbError::Io(IoError::Injected(format!(
                "bytecode len {} exceeds MAX_BYTECODE_LEN ({MAX_BYTECODE_LEN})",
                bytecode.len()
            ))));
        }
        let actual = keccak256(bytecode);
        if actual != code_hash {
            return Err(DbError::Io(IoError::Injected(format!(
                "bytecode hash mismatch: expected {code_hash:?}, got {actual:?}"
            ))));
        }
        if code_hash == EMPTY_KECCAK_HASH {
            self.dedup_skips.fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        let s_idx = Self::shard_idx(code_hash);
        {
            let idx = self.index[s_idx].read().unwrap_or_else(|e| e.into_inner());
            if idx.contains_key(&code_hash) {
                self.dedup_skips.fetch_add(1, Ordering::Relaxed);
                return Ok(false);
            }
        }

        let payload = self.encoding.encode(bytecode);
        let rec_bytes = encode_record(code_hash, &payload);

        {
            let mut ws = self.writer.lock().unwrap_or_else(|e| e.into_inner());
            ws.ensure_untainted()?;
            // Re-check under writer lock to prevent duplicate appends under concurrent writers.
            {
                let idx = self.index[s_idx].read().unwrap_or_else(|e| e.into_inner());
                if idx.contains_key(&code_hash) {
                    self.dedup_skips.fetch_add(1, Ordering::Relaxed);
                    return Ok(false);
                }
            }
            let offset = ws.write_offset;
            self.run_step(&mut ws, |ws| ws.append(&rec_bytes))?;
            let loc = CodeLoc {
                offset,
                len: payload.len() as u32,
                code_len: bytecode.len() as u32,
            };
            let mut idx = self.index[s_idx].write().unwrap_or_else(|e| e.into_inner());
            idx.insert(code_hash, loc);
        }

        self.puts.fetch_add(1, Ordering::Relaxed);
        if self.cache_budget_bytes > 0 {
            let mut shard = self.cache[self.cache_shard(code_hash)]
                .write()
                .unwrap_or_else(|e| e.into_inner());
            shard.insert(code_hash, Bytes::copy_from_slice(bytecode));
        }
        Ok(true)
    }

    /// Append a batch of `(code_hash, bytecode)` pairs in one buffered write, deduplicating
    /// already-stored hashes and verifying every `keccak256`. Returns count of newly written codes.
    pub fn put_batch(&self, items: &[(H256, &[u8])]) -> Result<usize> {
        self.put_batch_with(items, None)
    }

    /// The payloads [`Self::put_encoded`] would write for `items`, for callers that record what they
    /// are about to write. `None` for what it would skip: empty bytecode, bytecode that is already
    /// stored, and all but the first of equal ones. Fails if a hash or length is wrong.
    pub fn encode_missing(&self, items: &[(H256, &[u8])]) -> Result<Vec<Option<EncodedCode>>> {
        let mut seen: HashMap<H256, (), FastBuildHasher> = HashMap::with_hasher(FastBuildHasher);
        let to_encode: Vec<(H256, &[u8], bool)> = items
            .iter()
            .map(|&(h, code)| {
                let skip = h == EMPTY_KECCAK_HASH || self.contains(h);
                (h, code, !skip && seen.insert(h, ()).is_none())
            })
            .collect();
        map_in_parallel(&to_encode, |&(code_hash, code, is_new)| {
            check_bytecode(code_hash, code)?;
            Ok(is_new.then(|| EncodedCode {
                code_hash,
                encoding: self.encoding,
                payload: self.encoding.encode(code).into_owned(),
            }))
        })
    }

    /// [`Self::put_batch`] with the payloads from [`Self::encode_missing`] for the same `items`.
    /// What it writes for them is exactly those.
    pub fn put_encoded(
        &self,
        items: &[(H256, &[u8])],
        encoded: Vec<Option<EncodedCode>>,
    ) -> Result<usize> {
        let belongs = |(&(hash, _), code): (&(H256, &[u8]), &Option<EncodedCode>)| {
            code.as_ref()
                .is_none_or(|code| code.code_hash == hash && code.encoding == self.encoding)
        };
        if items.len() != encoded.len() || !items.iter().zip(&encoded).all(belongs) {
            return Err(DbError::Io(IoError::Injected(
                "encoded bytecode does not belong to the batch".into(),
            )));
        }
        self.put_batch_with(items, Some(encoded))
    }

    fn put_batch_with(
        &self,
        items: &[(H256, &[u8])],
        encoded: Option<Vec<Option<EncodedCode>>>,
    ) -> Result<usize> {
        if self.read_only {
            return Err(DbError::Io(IoError::Os(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "CodeSlab opened read-only",
            ))));
        }
        self.refuse_if_tainted()?;
        if items.is_empty() {
            return Ok(0);
        }
        // Validate hashes outside the writer lock!
        let mut encoded = match encoded {
            Some(encoded) => encoded,
            // Compressing is worth threads and an own buffer. Plain bytecode is copied once, below.
            None if self.is_compressed() => self.encode_missing(items)?,
            None => Vec::new(),
        }
        .into_iter();
        let mut validated = Vec::with_capacity(items.len());
        for &(h, code) in items {
            let encoded = encoded.next().flatten();
            check_bytecode(h, code)?;
            if h == EMPTY_KECCAK_HASH {
                self.dedup_skips.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            validated.push((h, code, encoded));
        }
        if validated.is_empty() {
            return Ok(0);
        }

        let mut newly_added: Vec<(H256, CodeLoc, Bytes)> = Vec::new();
        {
            let mut ws = self.writer.lock().unwrap_or_else(|e| e.into_inner());
            ws.ensure_untainted()?;
            let mut new_entries: Vec<(H256, CodeLoc)> = Vec::new();
            let mut staging: Vec<u8> = Vec::new();
            let mut cur_off = ws.write_offset;
            {
                let mut seen_in_batch: HashMap<H256, (), FastBuildHasher> =
                    HashMap::with_hasher(FastBuildHasher);
                for (h, code, encoded) in validated {
                    let already_indexed = self.index[Self::shard_idx(h)]
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .contains_key(&h);
                    if already_indexed || seen_in_batch.insert(h, ()).is_some() {
                        self.dedup_skips.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    // Bytecode is never removed, so it was missing above too.
                    let payload = match encoded {
                        Some(encoded) => Cow::Owned(encoded.payload),
                        None => self.encoding.encode(code),
                    };
                    let loc = CodeLoc {
                        offset: cur_off,
                        len: payload.len() as u32,
                        code_len: code.len() as u32,
                    };
                    append_encoded_record(&mut staging, h, &payload);
                    cur_off = checked_data_end(cur_off, RECORD_HEADER_LEN + payload.len())?;
                    new_entries.push((h, loc));
                    if self.cache_budget_bytes > 0 {
                        newly_added.push((h, loc, Bytes::copy_from_slice(code)));
                    }
                }
            }
            if new_entries.is_empty() {
                return Ok(0);
            }
            self.run_step(&mut ws, |ws| ws.append(&staging))?;
            debug_assert_eq!(ws.write_offset, cur_off);
            let mut touched_mask = 0u16;
            for &(h, _) in &new_entries {
                touched_mask |= 1u16 << Self::shard_idx(h);
            }
            let mut guards = self.index_write_guards(touched_mask);
            for &(h, loc) in &new_entries {
                guards[Self::shard_idx(h)].as_mut().unwrap().insert(h, loc);
            }
            drop(guards);
            self.puts
                .fetch_add(new_entries.len() as u64, Ordering::Relaxed);
            if self.cache_budget_bytes == 0 {
                return Ok(new_entries.len());
            }
        }
        let written = newly_added.len();
        for (h, _, bytes) in newly_added {
            let mut shard = self.cache[self.cache_shard(h)]
                .write()
                .unwrap_or_else(|e| e.into_inner());
            shard.insert(h, bytes);
        }
        Ok(written)
    }

    /// Streaming bulk loader for migrating an entire mainnet/testnet `CODE` table (`~10.9 GiB`)
    /// into `ethrexdb.code` with 1 MiB buffered sequential writes, `sync_all`, and atomic `.cidx`
    /// persistence.
    ///
    /// All or nothing: records become visible to readers together, and only after every one of
    /// them is written and synced. A reader that finds one finds every other it looks up after
    /// it, whatever shards they are in. An error or panic from `iter`, or a failed write, removes
    /// the whole load. If only the final `.cidx` save fails, the load is kept and durable, the
    /// error is returned, and the next [`Self::sync_and_save_index`] writes the index.
    ///
    /// Readers are not blocked while the load runs, and `iter` may itself call [`Self::get`],
    /// [`Self::get_batch`], [`Self::get_len`] and [`Self::contains`]. It must not append, sync,
    /// scrub or read [`Self::stats`]: those wait for the writer lock the load holds.
    pub fn bulk_load<I, B, E>(&self, iter: I) -> Result<CodeSlabStats>
    where
        I: IntoIterator<Item = std::result::Result<(H256, B), E>>,
        B: AsRef<[u8]>,
        DbError: From<E>,
    {
        if self.read_only {
            return Err(DbError::Io(IoError::Os(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "CodeSlab opened read-only",
            ))));
        }
        let mut ws = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        ws.ensure_untainted()?;
        // Stays set if the load fails, so the next sync re-checks the file length.
        ws.dirty_since_index_save = true;
        self.run_step(&mut ws, WriteState::trim_to_write_offset)?;
        let start_off = ws.write_offset;
        // New records are staged here and indexed only once their bytes are synced and
        // `write_offset` covers them, so an error or a panic part way through indexes nothing.
        let mut staged: ShardedIndex =
            std::array::from_fn(|_| HashMap::with_hasher(FastBuildHasher));
        let mut dedup_skips = 0u64;
        // Declared out here so it drops after the writer below, which flushes its buffer when
        // dropped, even while unwinding.
        let mut rollback = BulkLoadRollback {
            slab: self,
            ws: &mut ws,
            armed: true,
        };
        let appended = (|| -> Result<u64> {
            let file = &mut rollback.ws.file;
            file.seek_to(start_off).map_err(os_error)?;
            let mut cur_off = start_off;
            let mut bw = BufWriter::with_capacity(1024 * 1024, file);
            let mut rec_buf: Vec<u8> = Vec::with_capacity(32 * 1024);
            // It is asked again after a last, partial batch.
            let mut iter = iter.into_iter().fuse();
            let mut batch: Vec<(H256, Vec<u8>)> = Vec::new();
            // Only compression is worth threads. Plain records are written one by one.
            let batch_limit = if self.is_compressed() { BULK_BATCH_BYTES } else { 1 };
            loop {
                batch.clear();
                let mut batch_bytes = 0;
                while batch_bytes < batch_limit {
                    let Some(item) = iter.next() else { break };
                    let (h, code_ref) = item?;
                    let code = code_ref.as_ref();
                    if code.len() > MAX_BYTECODE_LEN {
                        return Err(DbError::Io(IoError::Injected(format!(
                            "bytecode len {} exceeds MAX_BYTECODE_LEN ({MAX_BYTECODE_LEN})",
                            code.len()
                        ))));
                    }
                    batch_bytes += RECORD_HEADER_LEN + code.len();
                    batch.push((h, code.to_vec()));
                }
                if batch.is_empty() {
                    break;
                }
                // `None` for bytecode that is empty or already stored.
                let payloads = map_in_parallel(&batch, |(h, code)| {
                    let actual = keccak256(code);
                    if actual != *h {
                        return Err(DbError::Io(IoError::Injected(format!(
                            "bytecode hash mismatch during bulk_load: expected {h:?}, got {actual:?}"
                        ))));
                    }
                    let skip = *h == EMPTY_KECCAK_HASH || self.contains(*h);
                    Ok((!skip).then(|| self.encoding.encode(code)))
                })?;
                for ((h, code), payload) in batch.iter().zip(payloads) {
                    let s_idx = Self::shard_idx(*h);
                    // Only holders of the writer lock insert, so a miss stays a miss.
                    let Some(payload) = payload.filter(|_| !staged[s_idx].contains_key(h)) else {
                        dedup_skips += 1;
                        continue;
                    };
                    rec_buf.clear();
                    append_encoded_record(&mut rec_buf, *h, &payload);
                    let next_off = checked_data_end(cur_off, rec_buf.len())?;
                    bw.write_all(&rec_buf).map_err(os_error)?;
                    let loc = CodeLoc {
                        offset: cur_off,
                        len: payload.len() as u32,
                        code_len: code.len() as u32,
                    };
                    cur_off = next_off;
                    staged[s_idx].insert(*h, loc);
                }
            }
            bw.flush().map_err(os_error)?;
            Ok(cur_off)
        })();
        let cur_off = appended?;
        self.run_step(rollback.ws, WriteState::sync_data)
            .map_err(os_error)?;
        rollback.ws.write_offset = cur_off;
        rollback.ws.data_synced_since_open = true;
        rollback.armed = false;
        drop(rollback);

        let mut touched_mask = 0u16;
        let mut added = 0u64;
        for (s, new) in staged.iter().enumerate() {
            touched_mask |= u16::from(!new.is_empty()) << s;
            added += new.len() as u64;
        }
        let mut guards = self.index_write_guards(touched_mask);
        for (guard, new) in guards.iter_mut().zip(staged) {
            if let Some(shard) = guard {
                shard.extend(new);
            }
        }
        self.puts.fetch_add(added, Ordering::Relaxed);
        self.dedup_skips.fetch_add(dedup_skips, Ordering::Relaxed);
        drop(guards);
        {
            let idx_guards = self.index_read_guards();
            let shard_refs: Vec<&IndexShardMap> = idx_guards.iter().map(|g| &**g).collect();
            let saved = save_index_file_sharded(
                &self.index_path,
                ws.write_offset,
                self.encoding,
                &shard_refs,
            )?;
            ws.expected_cidx = Some(saved);
        }
        self.index_saves.fetch_add(1, Ordering::Relaxed);
        ws.dirty_since_index_save = false;
        drop(ws);
        Ok(self.stats())
    }

    fn index_read_guards(&self) -> Vec<IndexReadGuard<'_>> {
        self.index
            .iter()
            .map(|sh| sh.read().unwrap_or_else(|e| e.into_inner()))
            .collect()
    }

    /// Fsync `ethrexdb.code` and atomically persist `<path>.cidx` so subsequent opens are instant.
    ///
    /// Skips the `.cidx` rewrite when nothing was appended since the last successful save, the
    /// data file ends where the last record does, and `.cidx` is still the file this slab loaded
    /// or saved: same inode, length, header and checksum trailer. Anything else rewrites it. The
    /// skip reads only the header and the trailer: an entry damaged in place under both is caught
    /// by its CRC32C at the next open, which then scans the data file. The data file and the
    /// directory holding `.cidx` are still synced once after opening with an existing `.cidx`.
    ///
    /// If the data sync fails, or the data file is shorter than its records, the slab can no
    /// longer tell which records survived. This call returns the error, every later append or
    /// sync on this instance returns [`DbError::WriterTainted`], and so does opening the file
    /// again until [`Self::acknowledge_writeback_recovery`]. A failure to write `.cidx` itself
    /// does not do this: the next call retries. A directory at the path of `.cidx` is refused,
    /// here as on open.
    pub fn sync_and_save_index(&self) -> Result<()> {
        if self.read_only {
            return Ok(());
        }
        let mut ws = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        ws.ensure_untainted()?;
        if !ws.dirty_since_index_save && self.index_is_current(&ws)? {
            if !ws.data_synced_since_open {
                self.run_step(&mut ws, WriteState::sync_data)
                    .map_err(os_error)?;
                sync_parent_dir(&self.index_path).map_err(DbError::Io)?;
                ws.data_synced_since_open = true;
            }
            return Ok(());
        }
        // A save that fails after its rename leaves `.cidx` present, so only the dirty flag
        // keeps the next call off the clean path above.
        ws.dirty_since_index_save = true;
        // The `.cidx` records `write_offset` as the data length, so the file must end there.
        self.run_step(&mut ws, WriteState::trim_to_write_offset)?;
        self.run_step(&mut ws, WriteState::sync_data)
            .map_err(os_error)?;
        ws.data_synced_since_open = true;
        let idx_guards = self.index_read_guards();
        let shard_refs: Vec<&IndexShardMap> = idx_guards.iter().map(|g| &**g).collect();
        let saved = save_index_file_sharded(
                &self.index_path,
                ws.write_offset,
                self.encoding,
                &shard_refs,
            )?;
        ws.expected_cidx = Some(saved);
        self.index_saves.fetch_add(1, Ordering::Relaxed);
        ws.dirty_since_index_save = false;
        Ok(())
    }

    /// Whether the data file ends at `write_offset` and `.cidx` is the file this slab last loaded
    /// or saved, bound to that length and to the number of indexed records.
    fn index_is_current(&self, ws: &WriteState) -> Result<bool> {
        let Some(expected) = &ws.expected_cidx else {
            return Ok(false);
        };
        if ws.file.len().map_err(os_error)? != ws.write_offset {
            return Ok(false);
        }
        let entries: u64 = self
            .index_read_guards()
            .iter()
            .map(|shard| shard.len() as u64)
            .sum();
        Ok(validate_cidx_binding(
            &self.index_path,
            ws.write_offset,
            entries,
            self.encoding,
            expected,
        ))
    }

    /// TigerBeetle-style deep scrubber: streams EVERY byte of `ethrexdb.code` directly from disk
    /// (bypassing the SIEVE RAM cache!) and verifies:
    /// 1. 64-byte file header magic, version, and CRC32C,
    /// 2. Every record's length, CRC32C checksum, AND cryptographic `keccak256(payload) == code_hash`,
    /// 3. Exact alignment with the in-memory index: no trailing bytes, no unindexed bytecode, and a
    ///    record at every indexed offset. A second valid copy of an indexed bytecode is accepted,
    ///    as it is by the recovery scan, which indexes the first copy.
    ///
    /// It reads the file this slab holds open and locked, also after another one took its path.
    ///
    /// A data file shorter than its records also stops every later write, as in
    /// [`Self::sync_and_save_index`]: an append would leave a hole over the missing ones.
    pub fn scrub_all(&self) -> Result<CodeScrubReport> {
        let mut ws = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        let expected_len = ws.write_offset;
        let actual_len = self
            .read_file
            .metadata()
            .map_err(|e| DbError::Io(IoError::Os(e)))?
            .len();
        if actual_len < expected_len && !self.read_only {
            self.mark_tainted(&mut ws);
        }
        if actual_len != expected_len {
            return Err(DbError::Io(IoError::Injected(format!(
                "code slab file length mismatch: disk {actual_len} != writer offset {expected_len}"
            ))));
        }
        let mut br = BufReader::with_capacity(
            1024 * 1024,
            FileAtReader {
                file: &self.read_file,
                pos: 0,
            },
        );
        let encoding = validate_data_header(&mut br)?;

        let idx_guards = self.index_read_guards();
        let total_indexed: u64 = idx_guards.iter().map(|g| g.len() as u64).sum();
        let index = idx_guards.as_slice();

        let records_verified = check_records(&mut br, expected_len, encoding, |batch| batch.check(encoding, index))?;
        if records_verified != total_indexed {
            return Err(DbError::Io(IoError::Injected(format!(
                "code slab scrub index mismatch: {total_indexed} indexed bytecodes, {records_verified} at their indexed offset"
            ))));
        }
        Ok(CodeScrubReport {
            records_verified,
            bytes_verified: expected_len,
            data_file_len: expected_len,
        })
    }

    /// Live counters and memory usage snapshot.
    pub fn stats(&self) -> CodeSlabStats {
        let data_bytes = self
            .writer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .write_offset;
        let num_codes: u64 = self
            .index
            .iter()
            .map(|sh| sh.read().unwrap_or_else(|e| e.into_inner()).len() as u64)
            .sum();
        let mut cache_bytes_used = 0usize;
        let mut cache_entries = 0usize;
        for shard in &self.cache {
            let s = shard.read().unwrap_or_else(|e| e.into_inner());
            cache_bytes_used += s.used_bytes;
            cache_entries += s.map.len();
        }
        CodeSlabStats {
            num_codes,
            data_bytes,
            cache_bytes_used,
            cache_budget_bytes: self.cache_budget_bytes,
            cache_entries,
            cache_hits: self.cache_hits.load(),
            cache_misses: self.cache_misses.load(),
            disk_reads: self.disk_reads.load(),
            puts: self.puts.load(Ordering::Relaxed),
            dedup_skips: self.dedup_skips.load(Ordering::Relaxed),
            recovered_from_scan: self.recovered_from_scan.load(Ordering::Relaxed),
            truncated_tail_bytes: self.truncated_tail_bytes.load(Ordering::Relaxed),
        }
    }

    /// `.cidx` rewrites since open, including the one [`Self::open_or_create`] may perform.
    pub fn index_saves(&self) -> u64 {
        self.index_saves.load(Ordering::Relaxed)
    }

    fn read_record_verified(&self, expected_hash: H256, loc: CodeLoc) -> Result<Bytes> {
        let total = RECORD_HEADER_LEN + loc.len as usize;
        let mut buf = vec![0u8; total];
        #[cfg(unix)]
        self.read_file
            .read_exact_at(&mut buf, loc.offset)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;
        #[cfg(not(unix))]
        {
            let mut ws = self.writer.lock().unwrap_or_else(|e| e.into_inner());
            ws.file.seek_to(loc.offset).map_err(os_error)?;
            ws.file.file.read_exact(&mut buf).map_err(os_error)?;
        }
        self.disk_reads.inc();

        let rec_hash = H256(buf[0..32].try_into().unwrap());
        let rec_len = u32::from_le_bytes(buf[32..36].try_into().unwrap());
        let stored_crc = u32::from_le_bytes(buf[36..40].try_into().unwrap());
        if rec_hash != expected_hash || rec_len != loc.len {
            return Err(DbError::Io(IoError::Injected(format!(
                "code slab record header mismatch at offset {}",
                loc.offset
            ))));
        }
        let payload = &buf[RECORD_HEADER_LEN..];
        let computed_crc = compute_record_crc(rec_hash, rec_len, payload);
        if computed_crc != stored_crc {
            return Err(DbError::Io(IoError::Injected(format!(
                "code slab CRC32C mismatch at offset {}: stored {stored_crc:#010x} != computed {computed_crc:#010x}",
                loc.offset
            ))));
        }
        if self.encoding.code_len(payload) != Some(loc.code_len) {
            return Err(undecodable(loc.offset));
        }
        // Bytecode stored as it is needs no copy.
        if let Some(at) = self.encoding.plain_offset(payload) {
            return Ok(Bytes::from(buf).slice(RECORD_HEADER_LEN + at..));
        }
        let code = self.encoding.decode(payload).ok_or_else(|| undecodable(loc.offset))?;
        Ok(Bytes::from(code.into_owned()))
    }
}

/// Threads that check bytecodes in [`CodeSlab::scrub_all`], beside the one that reads the file.
const MAX_SCRUB_WORKERS: usize = 8;
/// A batch of records is passed on once it takes this much memory, however small they are.
const SCRUB_BATCH_BYTES: usize = 4 * 1024 * 1024;

type IndexReadGuard<'a> = RwLockReadGuard<'a, IndexShardMap>;

/// What a scrub found wrong, and the offset of the record.
type ScrubFault = (u64, DbError);

struct ScrubRecord {
    offset: u64,
    code_hash: H256,
    len: u32,
    stored_crc: u32,
    /// Where the payload starts in [`ScrubBatch::payloads`].
    at: usize,
}

/// Consecutive records as they are in the file.
#[derive(Default)]
struct ScrubBatch {
    records: Vec<ScrubRecord>,
    payloads: Vec<u8>,
}

impl ScrubBatch {
    fn bytes(&self) -> usize {
        self.payloads.len() + self.records.len() * size_of::<ScrubRecord>()
    }

    /// Checks every record against its checksum, its hash and the index. Returns how many of them the
    /// index points to.
    fn check(
        &self,
        encoding: Encoding,
        index: &[IndexReadGuard<'_>],
    ) -> std::result::Result<u64, ScrubFault> {
        let mut verified = 0;
        for record in &self.records {
            verified += u64::from(
                self.check_record(record, encoding, index)
                    .map_err(|err| (record.offset, err))?,
            );
        }
        Ok(verified)
    }

    /// Checks a record against its own checksum and hash. Returns the length of its bytecode.
    fn check_contents(&self, record: &ScrubRecord, encoding: Encoding) -> Result<u32> {
        let &ScrubRecord {
            offset,
            code_hash,
            len,
            stored_crc,
            at,
        } = record;
        let payload = &self.payloads[at..at + len as usize];
        let computed_crc = compute_record_crc(code_hash, len, payload);
        if computed_crc != stored_crc {
            return Err(DbError::Io(IoError::Injected(format!(
                "code slab scrub CRC32C mismatch at offset {offset}: stored {stored_crc:#010x} != computed {computed_crc:#010x}"
            ))));
        }
        let Some(code) = encoding.decode(payload) else {
            return Err(DbError::Io(IoError::Injected(format!(
                "code slab scrub cannot decode the record at offset {offset}"
            ))));
        };
        let actual_hash = keccak256(&code);
        if actual_hash != code_hash {
            return Err(DbError::Io(IoError::Injected(format!(
                "code slab scrub keccak256 mismatch at offset {offset}: header {code_hash:?} != actual {actual_hash:?}"
            ))));
        }
        u32::try_from(code.len()).map_err(|_| undecodable(offset))
    }

    fn check_record(
        &self,
        record: &ScrubRecord,
        encoding: Encoding,
        index: &[IndexReadGuard<'_>],
    ) -> Result<bool> {
        let &ScrubRecord {
            offset, code_hash, len, ..
        } = record;
        let code_len = self.check_contents(record, encoding)?;
        let Some(&loc) = index[CodeSlab::shard_idx(code_hash)].get(&code_hash) else {
            return Err(DbError::Io(IoError::Injected(format!(
                "code slab scrub found unindexed record {code_hash:?} at offset {offset}"
            ))));
        };
        if loc.len != len || loc.code_len != code_len {
            return Err(DbError::Io(IoError::Injected(format!(
                "code slab scrub index mismatch for {code_hash:?}: index=({},{}) disk=({offset},{len})",
                loc.offset, loc.len
            ))));
        }
        // Each offset is visited once, so this counts every indexed bytecode at most once.
        Ok(loc.offset == offset)
    }
}

/// Runs `check` on all records of a data file, from behind its header up to `end`, in several threads.
/// Returns the sum of its results, or the first fault in the order of the file.
fn check_records<R: Read>(
    reader: &mut R,
    end: u64,
    encoding: Encoding,
    check: impl Fn(&ScrubBatch) -> std::result::Result<u64, ScrubFault> + Sync,
) -> Result<u64> {
    let check = &check;
    // This thread reads the file and splits it into records. Others check what is in them.
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(MAX_SCRUB_WORKERS);
    let (sender, batches) = std::sync::mpsc::sync_channel::<ScrubBatch>(workers);
    // Owned by the workers alone, so that sending fails instead of waiting once all of them are gone.
    let batches = Arc::new(Mutex::new(batches));
    let failed = AtomicBool::new(false);
    let failed_ref = &failed;
    let check_batches = move |batches: Arc<Mutex<std::sync::mpsc::Receiver<ScrubBatch>>>| {
        let mut verified = 0u64;
        loop {
            let next = batches.lock().unwrap_or_else(|e| e.into_inner()).recv();
            let Ok(batch) = next else {
                return Ok(verified);
            };
            verified += check(&batch).inspect_err(|_| {
                failed_ref.store(true, Ordering::Relaxed);
            })?;
        }
    };
    let (read, checked) = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for i in 0..workers {
            let batches = Arc::clone(&batches);
            let spawned = std::thread::Builder::new()
                .name(format!("code-scrub-{i}"))
                .spawn_scoped(scope, move || check_batches(batches));
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(_) => break,
            }
        }
        drop(batches);
        let read = if handles.is_empty() {
            read_scrub_batches(reader, end, encoding, |batch| {
                check(&batch).map(Some)
            })
        } else {
            read_scrub_batches(reader, end, encoding, |batch| {
                let go_on = !failed.load(Ordering::Relaxed) && sender.send(batch).is_ok();
                Ok(go_on.then_some(0))
            })
        };
        drop(sender);
        let checked: Vec<_> = handles
            .into_iter()
            .map(|handle| {
                handle.join().unwrap_or_else(|_| {
                    let panicked = "code slab check panicked".into();
                    // Where it was is not known, so any fault that has an offset comes first.
                    Err((u64::MAX, DbError::Io(IoError::Injected(panicked))))
                })
            })
            .collect();
        (read, checked)
    });
    // Report the first fault of the file, whichever thread came to it first. Batches are taken in the
    // order of the file, so all before a faulty one were checked as well.
    let mut records_verified = 0u64;
    let mut first_fault: Option<(u64, DbError)> = None;
    for result in checked.into_iter().chain([read]) {
        match result {
            Ok(verified) => records_verified += verified,
            Err(fault) => {
                if first_fault.as_ref().is_none_or(|first| fault.0 < first.0) {
                    first_fault = Some(fault);
                }
            }
        }
    }
    if let Some((_, err)) = first_fault {
        return Err(err);
    }
    Ok(records_verified)
}

/// Reads the records of a data file from behind its header up to `end`, and passes them on in batches.
/// Stops early if `pass_on` returns `None`. Returns the sum of what it returned.
fn read_scrub_batches<R: Read>(
    reader: &mut R,
    end: u64,
    encoding: Encoding,
    mut pass_on: impl FnMut(ScrubBatch) -> std::result::Result<Option<u64>, ScrubFault>,
) -> std::result::Result<u64, ScrubFault> {
    let mut offset = DATA_HEADER_LEN as u64;
    let mut rec_hdr = [0u8; RECORD_HEADER_LEN];
    let mut batch = ScrubBatch::default();
    let mut total = 0;
    let mut fault = None;
    while offset < end {
        match read_scrub_record(reader, offset, end, encoding, &mut rec_hdr, &mut batch) {
            Ok(len) => offset += len,
            Err(err) => {
                fault = Some((offset, err));
                break;
            }
        }
        if batch.bytes() >= SCRUB_BATCH_BYTES {
            match pass_on(std::mem::take(&mut batch))? {
                Some(verified) => total += verified,
                None => return Ok(total),
            }
        }
    }
    // Also when the rest is unreadable: an earlier fault comes first.
    total += pass_on(batch)?.unwrap_or(0);
    fault.map_or(Ok(total), Err)
}

/// Appends the record at `offset` to `batch` and returns its length in the file.
fn read_scrub_record<R: Read>(
    reader: &mut R,
    offset: u64,
    end: u64,
    encoding: Encoding,
    rec_hdr: &mut [u8; RECORD_HEADER_LEN],
    batch: &mut ScrubBatch,
) -> Result<u64> {
    let remaining = end - offset;
    if remaining < RECORD_HEADER_LEN as u64 {
        return Err(DbError::Io(IoError::Injected(format!(
            "code slab scrub found truncated record header at offset {offset}"
        ))));
    }
    reader
        .read_exact(rec_hdr)
        .map_err(|e| DbError::Io(IoError::Os(e)))?;
    let code_hash = H256(rec_hdr[0..32].try_into().unwrap());
    let len = u32::from_le_bytes(rec_hdr[32..36].try_into().unwrap());
    let stored_crc = u32::from_le_bytes(rec_hdr[36..40].try_into().unwrap());
    let rec_bytes = RECORD_HEADER_LEN as u64 + u64::from(len);
    if len as usize > encoding.max_payload_len() || rec_bytes > remaining {
        return Err(DbError::Io(IoError::Injected(format!(
            "code slab scrub found corrupt record length {len} at offset {offset}"
        ))));
    }
    let at = batch.payloads.len();
    batch.payloads.resize(at + len as usize, 0);
    reader
        .read_exact(&mut batch.payloads[at..])
        .map_err(|e| DbError::Io(IoError::Os(e)))?;
    batch.records.push(ScrubRecord {
        offset,
        code_hash,
        len,
        stored_crc,
        at,
    });
    Ok(rec_bytes)
}

fn undecodable(offset: u64) -> DbError {
    DbError::Io(IoError::Injected(format!(
        "code slab record at offset {offset} does not decode to its bytecode"
    )))
}

fn encode_data_header(encoding: Encoding) -> [u8; DATA_HEADER_LEN] {
    let mut hdr = [0u8; DATA_HEADER_LEN];
    hdr[0..8].copy_from_slice(DATA_MAGIC);
    hdr[8..12].copy_from_slice(&encoding.version().to_le_bytes());
    let crc = crc32c::crc32c(&hdr[0..60]);
    hdr[60..64].copy_from_slice(&crc.to_le_bytes());
    hdr
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DataHeaderError {
    MagicMismatch,
    UnsupportedVersion(u32),
    CrcMismatch { stored: u32, computed: u32 },
}

fn validate_data_header_bytes(
    hdr: &[u8; DATA_HEADER_LEN],
) -> std::result::Result<Encoding, DataHeaderError> {
    if &hdr[0..8] != DATA_MAGIC {
        return Err(DataHeaderError::MagicMismatch);
    }
    let ver = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    let encoding = Encoding::from_version(ver).ok_or(DataHeaderError::UnsupportedVersion(ver))?;
    let stored_crc = u32::from_le_bytes(hdr[60..64].try_into().unwrap());
    let computed_crc = crc32c::crc32c(&hdr[0..60]);
    if stored_crc != computed_crc {
        return Err(DataHeaderError::CrcMismatch {
            stored: stored_crc,
            computed: computed_crc,
        });
    }
    Ok(encoding)
}

/// Reads `file` from `pos` on, leaving alone the offset it shares with the writer's handle.
struct FileAtReader<'a> {
    file: &'a File,
    pos: u64,
}

impl Read for FileAtReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.file.read_at(buf, self.pos)?;
        self.pos += n as u64;
        Ok(n)
    }
}

/// Check the data header at the start of `reader`, leaving it at the first record.
fn validate_data_header<R: Read>(reader: &mut R) -> Result<Encoding> {
    let mut hdr = [0u8; DATA_HEADER_LEN];
    if let Err(err) = reader.read_exact(&mut hdr) {
        if err.kind() == std::io::ErrorKind::UnexpectedEof {
            return Err(DbError::Io(IoError::Injected(
                "code slab file shorter than 64-byte header".into(),
            )));
        }
        return Err(DbError::Io(IoError::Os(err)));
    }
    validate_data_header_bytes(&hdr).map_err(|e| match e {
        DataHeaderError::MagicMismatch => {
            DbError::Io(IoError::Injected("code slab magic mismatch".into()))
        }
        DataHeaderError::UnsupportedVersion(ver) => DbError::Io(IoError::Injected(format!(
            "unsupported code slab version {ver}"
        ))),
        DataHeaderError::CrcMismatch { stored, computed } => DbError::Io(IoError::Injected(
            format!("code slab header CRC32C mismatch: stored {stored:#010x} != computed {computed:#010x}"),
        )),
    })
}

#[inline]
fn parse_record_header_bytes(
    rec_hdr: &[u8; RECORD_HEADER_LEN],
    remaining: u64,
    encoding: Encoding,
) -> Option<(H256, u32, u32)> {
    let code_hash = H256(rec_hdr[0..32].try_into().unwrap());
    let len = u32::from_le_bytes(rec_hdr[32..36].try_into().unwrap());
    let stored_crc = u32::from_le_bytes(rec_hdr[36..40].try_into().unwrap());
    if (len as usize) > encoding.max_payload_len() || (RECORD_HEADER_LEN as u64 + len as u64) > remaining {
        return None;
    }
    Some((code_hash, len, stored_crc))
}

#[inline]
fn validate_index_header_bytes(
    hdr: &[u8; IDX_HEADER_LEN],
    idx_file_len: u64,
    expected_data_len: u64,
    encoding: Encoding,
) -> Option<usize> {
    if idx_file_len < (IDX_HEADER_LEN + 4) as u64 {
        return None;
    }
    if &hdr[0..8] != IDX_MAGIC {
        return None;
    }
    if u32::from_le_bytes(hdr[8..12].try_into().ok()?) != encoding.version() {
        return None;
    }
    let data_len = u64::from_le_bytes(hdr[16..24].try_into().ok()?);
    if data_len < DATA_HEADER_LEN as u64 || data_len != expected_data_len {
        return None;
    }
    let count_u64 = u64::from_le_bytes(hdr[24..32].try_into().ok()?);
    // Checked before anything is allocated for the entries.
    if count_u64 > (data_len - DATA_HEADER_LEN as u64) / RECORD_HEADER_LEN as u64 {
        return None;
    }
    let expected_idx_len = count_u64
        .checked_mul(encoding.idx_entry_len() as u64)?
        .checked_add((IDX_HEADER_LEN + 4) as u64)?;
    if idx_file_len != expected_idx_len {
        return None;
    }
    usize::try_from(count_u64).ok()
}

/// Whether `index_path` is still the regular file `expected` describes, with a header that binds
/// it to `data_len` and `entries`. Reads the 32-byte header and the 4-byte trailer only. Any I/O
/// error answers `false`: the caller then rewrites the file, which reports a lasting problem.
fn validate_cidx_binding(
    index_path: &Path,
    data_len: u64,
    entries: u64,
    encoding: Encoding,
    expected: &CidxIdentity,
) -> bool {
    if !std::fs::symlink_metadata(index_path).is_ok_and(|m| m.is_file()) {
        return false;
    }
    let Ok(mut file) = File::open(index_path) else {
        return false;
    };
    let Ok(meta) = file.metadata() else {
        return false;
    };
    let mut hdr = [0u8; IDX_HEADER_LEN];
    let mut trailer = [0u8; 4];
    let read = file
        .read_exact(&mut hdr)
        .and_then(|()| file.seek(SeekFrom::End(-(trailer.len() as i64))))
        .and_then(|_| file.read_exact(&mut trailer));
    read.is_ok()
        && CidxIdentity::new(u32::from_le_bytes(trailer), &meta) == *expected
        && validate_index_header_bytes(&hdr, meta.len(), data_len, encoding)
            .is_some_and(|count| count as u64 == entries)
}

/// `entry` holds [`Encoding::idx_entry_len`] bytes of the file.
#[inline]
fn parse_index_entry_bytes(
    entry: &[u8; IDX_ENTRY_LEN_V2],
    expected_data_len: u64,
    encoding: Encoding,
) -> Option<(H256, CodeLoc)> {
    let h = H256(entry[0..32].try_into().unwrap());
    let offset = u64::from_le_bytes(entry[32..40].try_into().ok()?);
    let len = u32::from_le_bytes(entry[40..44].try_into().ok()?);
    let code_len = match encoding {
        Encoding::Raw => len,
        Encoding::Tagged => u32::from_le_bytes(entry[44..48].try_into().ok()?),
    };
    if (code_len as usize) > MAX_BYTECODE_LEN
        || (len as usize) > encoding.max_payload_len()
        || offset < DATA_HEADER_LEN as u64 {
        return None;
    }
    let rec_end = offset
        .checked_add(RECORD_HEADER_LEN as u64)?
        .checked_add(len as u64)?;
    if rec_end > expected_data_len {
        return None;
    }
    Some((h, CodeLoc { offset, len, code_len }))
}

/// Whether `payload` stores the bytecode with this hash.
fn holds_code(encoding: Encoding, payload: &[u8], code_hash: H256) -> bool {
    encoding.decode(payload).is_some_and(|code| keccak256(&code) == code_hash)
}

#[inline]
fn compute_record_crc(code_hash: H256, len: u32, payload: &[u8]) -> u32 {
    let c1 = crc32c::crc32c(code_hash.as_bytes());
    let c2 = crc32c::crc32c_append(c1, &len.to_le_bytes());
    crc32c::crc32c_append(c2, payload)
}

/// Bytecode [`CodeSlab::bulk_load`] hashes and compresses at a time.
const BULK_BATCH_BYTES: usize = 8 * 1024 * 1024;

/// `f` of every item in order, or the first error, on up to eight threads if there are many items.
fn map_in_parallel<'a, T: Sync, R: Send>(
    items: &'a [T],
    f: impl Fn(&'a T) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let workers = std::thread::available_parallelism().map_or(1, usize::from).min(8);
    let chunks = items.chunks(items.len().div_ceil(workers).max(16));
    if chunks.len() <= 1 {
        return items.iter().map(f).collect();
    }
    let f = &f;
    let parts: Vec<Vec<R>> = std::thread::scope(|scope| {
        let running: Vec<_> = chunks
            .map(|chunk| scope.spawn(move || chunk.iter().map(f).collect::<Result<_>>()))
            .collect();
        running
            .into_iter()
            .map(|worker| worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
            .collect::<Result<_>>()
    })?;
    Ok(parts.into_iter().flatten().collect())
}

/// Whether `code` can be stored under `code_hash`.
fn check_bytecode(code_hash: H256, code: &[u8]) -> Result<()> {
    if code.len() > MAX_BYTECODE_LEN {
        return Err(DbError::Io(IoError::Injected(format!(
            "bytecode len {} exceeds MAX_BYTECODE_LEN ({MAX_BYTECODE_LEN})",
            code.len()
        ))));
    }
    let actual = keccak256(code);
    if actual != code_hash {
        return Err(DbError::Io(IoError::Injected(format!(
            "bytecode hash mismatch: expected {code_hash:?}, got {actual:?}"
        ))));
    }
    Ok(())
}

fn encode_record(code_hash: H256, payload: &[u8]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(RECORD_HEADER_LEN + payload.len());
    append_encoded_record(&mut buf, code_hash, payload);
    buf
}

fn append_encoded_record(buf: &mut Vec<u8>, code_hash: H256, payload: &[u8]) {
    let len = payload.len() as u32;
    let crc = compute_record_crc(code_hash, len, payload);
    buf.extend_from_slice(code_hash.as_bytes());
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(&crc.to_le_bytes());
    buf.extend_from_slice(payload);
}

/// Maximum bounded tail size exhaustively scanned byte-by-byte after a corrupt record to prove
/// no intact subsequent record exists before permitting torn-tail truncation (`2 MiB` — 85× above
/// EIP-170's 24 KiB contract limit). Tails larger than this fail closed (`Inconclusive`) instead
/// of risking silent truncation of intact subsequent records.
const INTERIOR_RESYNC_SCAN_WINDOW: usize = 2 * 1024 * 1024;
/// Upper bound on total payload bytes hashed during byte-by-byte resync scan to eliminate any
/// quadratic CPU worst case on crafted/corrupt inputs (exceeding this returns `Inconclusive`,
/// failing closed instead of truncating).
const MAX_RESYNC_CRC_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResyncOutcome {
    /// Exhaustively scanned the entire remaining tail and confirmed zero intact subsequent records.
    NoSubsequentRecord,
    /// Found a CRC32C- and Keccak256-verified intact record after `corrupt_offset`.
    FoundIntactRecord,
    /// Remaining tail exceeded scan window or CRC budget; cannot prove safe torn-tail truncation.
    Inconclusive,
}

/// Verify whether a complete, CRC32C- and Keccak256-valid record starts at exact byte `pos`.
fn verify_record_at(file: &mut File, pos: u64, file_len: u64, encoding: Encoding) -> Result<bool> {
    let avail = file_len.saturating_sub(pos);
    if avail < RECORD_HEADER_LEN as u64 {
        return Ok(false);
    }
    file.seek(SeekFrom::Start(pos))
        .map_err(|e| DbError::Io(IoError::Os(e)))?;
    let mut hdr = [0u8; RECORD_HEADER_LEN];
    if let Err(err) = file.read_exact(&mut hdr) {
        if err.kind() == std::io::ErrorKind::UnexpectedEof {
            return Ok(false);
        }
        return Err(DbError::Io(IoError::Os(err)));
    }
    let code_hash = H256(hdr[0..32].try_into().unwrap());
    if code_hash == H256::ZERO {
        return Ok(false);
    }
    let len = u32::from_le_bytes(hdr[32..36].try_into().unwrap());
    let stored_crc = u32::from_le_bytes(hdr[36..40].try_into().unwrap());
    let len_usize = len as usize;
    if len_usize > encoding.max_payload_len() || (RECORD_HEADER_LEN as u64 + len as u64) > avail {
        return Ok(false);
    }
    let mut payload = vec![0u8; len_usize];
    if let Err(err) = file.read_exact(&mut payload) {
        if err.kind() == std::io::ErrorKind::UnexpectedEof {
            return Ok(false);
        }
        return Err(DbError::Io(IoError::Os(err)));
    }
    Ok(compute_record_crc(code_hash, len, &payload) == stored_crc
        && holds_code(encoding, &payload, code_hash))
}

/// Determine whether an intact, CRC32C- and Keccak256-verified record exists after `corrupt_offset`.
///
/// 1. First probes the direct `corrupt_offset + RECORD_HEADER_LEN + corrupt_rec_len` offset in
///    O(1) (catches payload/hash/CRC bit-rot even on maximum-size 16 MiB bytecodes).
/// 2. Then exhaustively scans `[corrupt_offset + RECORD_HEADER_LEN .. file_len]` when within
///    `INTERIOR_RESYNC_SCAN_WINDOW` and `MAX_RESYNC_CRC_BYTES`. If the remaining tail exceeds
///    either bound without confirming a subsequent record, returns [`ResyncOutcome::Inconclusive`]
///    so callers fail closed instead of destructively truncating potentially intact records.
///
/// Propagates real OS I/O errors instead of masking them.
fn check_subsequent_records(
    file: &mut File,
    corrupt_offset: u64,
    corrupt_rec_len: Option<u32>,
    file_len: u64,
    encoding: Encoding,
) -> Result<ResyncOutcome> {
    if let Some(rlen) = corrupt_rec_len
        && (rlen as usize) <= encoding.max_payload_len()
        && let Some(direct_next) = corrupt_offset
            .checked_add(RECORD_HEADER_LEN as u64)
            .and_then(|o| o.checked_add(rlen as u64))
        && direct_next < file_len
        && verify_record_at(file, direct_next, file_len, encoding)?
    {
        return Ok(ResyncOutcome::FoundIntactRecord);
    }

    let scan_start = corrupt_offset.saturating_add(RECORD_HEADER_LEN as u64);
    let avail = file_len.saturating_sub(scan_start);
    if avail < RECORD_HEADER_LEN as u64 {
        return Ok(ResyncOutcome::NoSubsequentRecord);
    }
    if avail > INTERIOR_RESYNC_SCAN_WINDOW as u64 {
        return Ok(ResyncOutcome::Inconclusive);
    }
    let window_len = avail as usize;
    file.seek(SeekFrom::Start(scan_start))
        .map_err(|e| DbError::Io(IoError::Os(e)))?;
    let mut buf = vec![0u8; window_len];
    if let Err(err) = file.read_exact(&mut buf) {
        if err.kind() == std::io::ErrorKind::UnexpectedEof {
            return Ok(ResyncOutcome::Inconclusive);
        }
        return Err(DbError::Io(IoError::Os(err)));
    }

    let max_start = buf.len().saturating_sub(RECORD_HEADER_LEN);
    let mut crc_bytes_budget = MAX_RESYNC_CRC_BYTES;
    for pos in 0..=max_start {
        let len = u32::from_le_bytes(buf[pos + 32..pos + 36].try_into().unwrap());
        let len_usize = len as usize;
        if len_usize > encoding.max_payload_len() {
            continue;
        }
        let rec_end = pos + RECORD_HEADER_LEN + len_usize;
        if rec_end > buf.len() {
            continue;
        }
        let code_hash = H256(buf[pos..pos + 32].try_into().unwrap());
        if code_hash == H256::ZERO {
            continue;
        }
        let cost = RECORD_HEADER_LEN + len_usize;
        if cost > crc_bytes_budget {
            return Ok(ResyncOutcome::Inconclusive);
        }
        crc_bytes_budget -= cost;
        let stored_crc = u32::from_le_bytes(buf[pos + 36..pos + 40].try_into().unwrap());
        let payload = &buf[pos + RECORD_HEADER_LEN..rec_end];
        // Fast CRC32C pre-filter before cryptographic Keccak256 confirmation.
        if compute_record_crc(code_hash, len, payload) == stored_crc
            && holds_code(encoding, payload, code_hash)
        {
            return Ok(ResyncOutcome::FoundIntactRecord);
        }
    }
    Ok(ResyncOutcome::NoSubsequentRecord)
}

fn scan_and_recover_data_file_sharded(
    file: &mut File,
    file_len: u64,
    encoding: Encoding,
    min_committed_end: Option<u64>,
) -> Result<(ShardedIndex, u64)> {
    // Ask for the scan to read the disk, which finds bit-rot that cached pages hide. This is a
    // hint: the kernel may keep pages, and some file systems reject it. A file whose writeback is
    // known to have failed is refused before getting here instead.
    #[cfg(target_os = "linux")]
    let _ = rustix::fs::fadvise(&*file, 0, None, rustix::fs::Advice::DontNeed);
    file.seek(SeekFrom::Start(DATA_HEADER_LEN as u64))
        .map_err(|e| DbError::Io(IoError::Os(e)))?;
    let (shards, offset, corrupt_stop) = scan_records(
        BufReader::with_capacity(1024 * 1024, &mut *file),
        file_len,
        encoding,
        min_committed_end,
    )?;
    // `scan_records` verified every record below a `.cidx` watermark. If that `.cidx` is the last
    // one saved, no sync was acknowledged past it, and corruption there is what a crash left of an
    // append. Its bytes prove nothing: the payload is contract code, whose author can embed an
    // intact record in it. Only without a watermark does the tail itself have to show that no
    // acknowledged record follows.
    let past_watermark = min_committed_end.is_some_and(|committed| offset >= committed);
    if let Some(corrupt_rec_len) = corrupt_stop
        && !past_watermark
    {
        match check_subsequent_records(file, offset, corrupt_rec_len, file_len, encoding)? {
            ResyncOutcome::NoSubsequentRecord => {}
            ResyncOutcome::FoundIntactRecord => {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab interior record corruption at offset {offset} followed by intact committed records"
                ))));
            }
            ResyncOutcome::Inconclusive => {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab corruption at offset {offset}: remaining tail too large to prove safe tail truncation"
                ))));
            }
        }
    }
    Ok((shards, offset))
}

/// Read exactly `buf.len()` bytes. `Ok(false)` means the data ran out first: a torn tail.
/// Any other read error is returned, since it says nothing about what is on disk and
/// treating it as a tail would truncate durable records.
fn read_record_part<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<bool> {
    match reader.read_exact(buf) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(DbError::Io(IoError::Os(e))),
    }
}

/// Index the records that follow the data header, returning the end of the valid prefix and,
/// when the scan stopped at a corrupt record rather than at the end of the data, that record's
/// length if its header could be parsed.
fn scan_records<R: Read>(
    mut br: R,
    file_len: u64,
    encoding: Encoding,
    min_committed_end: Option<u64>,
) -> Result<(ShardedIndex, u64, Option<Option<u32>>)> {
    let mut shards: [HashMap<H256, CodeLoc, FastBuildHasher>; CACHE_SHARDS] =
        std::array::from_fn(|_| HashMap::with_hasher(FastBuildHasher));
    let mut offset = DATA_HEADER_LEN as u64;
    let mut rec_hdr = [0u8; RECORD_HEADER_LEN];
    let mut payload = Vec::new();
    let mut corrupt_stop: Option<Option<u32>> = None;

    while offset < file_len {
        let remaining = file_len - offset;
        if remaining < RECORD_HEADER_LEN as u64 {
            if let Some(committed) = min_committed_end
                && offset < committed
            {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab interior truncation at offset {offset} before committed index watermark {committed}"
                ))));
            }
            break;
        }
        if !read_record_part(&mut br, &mut rec_hdr)? {
            if let Some(committed) = min_committed_end
                && offset < committed
            {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab interior EOF at offset {offset} before committed index watermark {committed}"
                ))));
            }
            break;
        }
        let Some((code_hash, len, stored_crc)) = parse_record_header_bytes(&rec_hdr, remaining, encoding)
        else {
            if let Some(committed) = min_committed_end
                && offset < committed
            {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab interior header corruption at offset {offset} before committed index watermark {committed}"
                ))));
            }
            corrupt_stop = Some(None);
            break;
        };
        let len_usize = len as usize;
        payload.resize(len_usize, 0);
        if !read_record_part(&mut br, &mut payload)? {
            if let Some(committed) = min_committed_end
                && offset < committed
            {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab interior payload EOF at offset {offset} before committed index watermark {committed}"
                ))));
            }
            break;
        }
        let code_len = encoding.code_len(&payload).filter(|_| {
            compute_record_crc(code_hash, len, &payload) == stored_crc
                && holds_code(encoding, &payload, code_hash)
        });
        let Some(code_len) = code_len else {
            if let Some(committed) = min_committed_end
                && offset < committed
            {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab interior corruption at offset {offset} before committed index watermark {committed}"
                ))));
            }
            corrupt_stop = Some(Some(len));
            break;
        };
        shards[CodeSlab::shard_idx(code_hash)]
            .entry(code_hash)
            .or_insert(CodeLoc { offset, len, code_len });
        offset += RECORD_HEADER_LEN as u64 + len as u64;
    }
    Ok((shards, offset, corrupt_stop))
}

fn index_path_is_directory() -> DbError {
    os_error(std::io::Error::new(
        std::io::ErrorKind::IsADirectory,
        "code slab index path is a directory",
    ))
}

/// Sync the data file while opening it. A failure is recorded: the pages it lost can stay
/// readable, and the next open would index them.
fn sync_opened_data(file: &File, data_path: &Path) -> Result<()> {
    #[cfg(test)]
    let synced = if tests::FAIL_OPEN_SYNC.take() {
        Err(std::io::Error::other("injected sync failure while opening"))
    } else {
        file.sync_all()
    };
    #[cfg(not(test))]
    let synced = file.sync_all();
    synced.map_err(|e| {
        taint::mark(data_path);
        os_error(e)
    })
}

/// Atomically replace `index_path` and return what identifies the new file.
fn save_index_file_sharded(
    index_path: &Path,
    data_file_len: u64,
    encoding: Encoding,
    shards: &[&HashMap<H256, CodeLoc, FastBuildHasher>],
) -> Result<CidxIdentity> {
    // No slab puts a directory here, so it is left alone and reported, as on open.
    if std::fs::metadata(index_path).is_ok_and(|m| m.is_dir()) {
        return Err(index_path_is_directory());
    }
    let mut tmp_os = index_path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = PathBuf::from(tmp_os);

    let tmp_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)
        .map_err(|e| DbError::Io(IoError::Os(e)))?;

    let total_entries: u64 = shards.iter().map(|s| s.len() as u64).sum();
    let mut hdr = [0u8; IDX_HEADER_LEN];
    hdr[0..8].copy_from_slice(IDX_MAGIC);
    hdr[8..12].copy_from_slice(&encoding.version().to_le_bytes());
    hdr[16..24].copy_from_slice(&data_file_len.to_le_bytes());
    hdr[24..32].copy_from_slice(&total_entries.to_le_bytes());

    let mut crc = crc32c::crc32c(&hdr);
    {
        let mut bw = BufWriter::with_capacity(512 * 1024, &tmp_file);
        bw.write_all(&hdr)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;
        let mut entry = Vec::with_capacity(IDX_ENTRY_LEN_V2);
        for shard in shards {
            for (h, loc) in *shard {
                entry.clear();
                encoding.push_index_entry(&mut entry, *h, loc.offset, loc.len, loc.code_len);
                crc = crc32c::crc32c_append(crc, &entry);
                bw.write_all(&entry)
                    .map_err(|e| DbError::Io(IoError::Os(e)))?;
            }
        }
        bw.write_all(&crc.to_le_bytes())
            .map_err(|e| DbError::Io(IoError::Os(e)))?;
        bw.flush().map_err(|e| DbError::Io(IoError::Os(e)))?;
    }
    tmp_file
        .sync_all()
        .map_err(|e| DbError::Io(IoError::Os(e)))?;
    // The inode stays the same through the rename.
    let saved = CidxIdentity::new(crc, &tmp_file.metadata().map_err(os_error)?);
    std::fs::rename(&tmp_path, index_path).map_err(|e| DbError::Io(IoError::Os(e)))?;
    sync_parent_dir(index_path).map_err(DbError::Io)?;
    Ok(saved)
}

impl Drop for CodeSlab {
    fn drop(&mut self) {
        let _ = rustix::fs::flock(&self.read_file, rustix::fs::FlockOperation::Unlock);
    }
}

fn read_exact_or_eof(br: &mut BufReader<File>, buf: &mut [u8]) -> Result<bool> {
    match br.read_exact(buf) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
        Err(err) => Err(DbError::Io(IoError::Os(err))),
    }
}

/// If a CRC32C-valid `.cidx` file exists at `index_path` (even if stale because new records were
/// appended to `ethrexdb.code` after `.cidx` was last saved), return its recorded `data_file_len`
/// watermark so recovery scan can reject interior corruption or truncation before that watermark
/// fail-closed instead of silently losing committed records.
///
/// Missing, truncated, or structurally/CRC-invalid `.cidx` files return `Ok(None)`; real OS I/O
/// errors (e.g., `EIO`, `EACCES`) are propagated as `Err` so media failures can never silently
/// disable watermark protection.
fn try_read_valid_cidx_data_len(index_path: &Path) -> Result<Option<(Encoding, u64)>> {
    let file = match File::open(index_path) {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(DbError::Io(IoError::Os(err))),
    };
    let meta = file.metadata().map_err(|e| DbError::Io(IoError::Os(e)))?;
    if meta.is_dir() {
        return Err(index_path_is_directory());
    }
    let idx_file_len = meta.len();
    if idx_file_len < (IDX_HEADER_LEN + 4) as u64 {
        return Ok(None);
    }
    let mut br = BufReader::with_capacity(512 * 1024, file);
    let mut hdr = [0u8; IDX_HEADER_LEN];
    if !read_exact_or_eof(&mut br, &mut hdr)? {
        return Ok(None);
    }
    if &hdr[0..8] != IDX_MAGIC {
        return Ok(None);
    }
    let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    let Some(encoding) = Encoding::from_version(version) else {
        return Ok(None);
    };
    let entry_len = encoding.idx_entry_len();
    let data_len = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    if data_len < DATA_HEADER_LEN as u64 {
        return Ok(None);
    }
    let count_u64 = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
    let Some(expected_idx_len) = count_u64
        .checked_mul(entry_len as u64)
        .and_then(|n| n.checked_add((IDX_HEADER_LEN + 4) as u64))
    else {
        return Ok(None);
    };
    if idx_file_len != expected_idx_len {
        return Ok(None);
    }
    let Ok(count) = usize::try_from(count_u64) else {
        return Ok(None);
    };

    let mut crc = crc32c::crc32c(&hdr);
    let mut entry = [0u8; IDX_ENTRY_LEN_V2];
    for _ in 0..count {
        if !read_exact_or_eof(&mut br, &mut entry[..entry_len])? {
            return Ok(None);
        }
        crc = crc32c::crc32c_append(crc, &entry[..entry_len]);
    }
    let mut footer = [0u8; 4];
    if !read_exact_or_eof(&mut br, &mut footer)? {
        return Ok(None);
    }
    if u32::from_le_bytes(footer) != crc {
        return Ok(None);
    }
    Ok(Some((encoding, data_len)))
}

/// The length a valid `.cidx` of a data file with this `encoding` covers. Recovery cuts off damage
/// past it, so one that cannot belong to the file is an error and not a watermark.
fn committed_watermark(index_path: &Path, encoding: Encoding) -> Result<Option<u64>> {
    match try_read_valid_cidx_data_len(index_path)? {
        Some((found, _)) if found != encoding => Err(DbError::Io(IoError::Injected(format!(
            "code slab index {} has version {}, its data file has version {}",
            index_path.display(),
            found.version(),
            encoding.version()
        )))),
        found => Ok(found.map(|(_, committed)| committed)),
    }
}

fn try_load_index_file_sharded(
    index_path: &Path,
    expected_data_len: u64,
    encoding: Encoding,
) -> Result<Option<(ShardedIndex, CidxIdentity)>> {
    let file = match File::open(index_path) {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(DbError::Io(IoError::Os(err))),
    };
    let meta = file.metadata().map_err(|e| DbError::Io(IoError::Os(e)))?;
    if meta.is_dir() {
        return Err(index_path_is_directory());
    }
    let idx_file_len = meta.len();
    if idx_file_len < (IDX_HEADER_LEN + 4) as u64 {
        return Ok(None);
    }
    let mut br = BufReader::with_capacity(512 * 1024, file);
    let mut hdr = [0u8; IDX_HEADER_LEN];
    if !read_exact_or_eof(&mut br, &mut hdr)? {
        return Ok(None);
    }
    let Some(count) = validate_index_header_bytes(&hdr, idx_file_len, expected_data_len, encoding)
    else {
        return Ok(None);
    };

    let mut crc = crc32c::crc32c(&hdr);
    let entry_len = encoding.idx_entry_len();
    let per_shard_cap = count.div_ceil(CACHE_SHARDS);
    let mut shards: [HashMap<H256, CodeLoc, FastBuildHasher>; CACHE_SHARDS] =
        std::array::from_fn(|_| HashMap::with_capacity_and_hasher(per_shard_cap, FastBuildHasher));
    let mut entry = [0u8; IDX_ENTRY_LEN_V2];
    for _ in 0..count {
        if !read_exact_or_eof(&mut br, &mut entry[..entry_len])? {
            return Ok(None);
        }
        crc = crc32c::crc32c_append(crc, &entry[..entry_len]);
        let Some((h, loc)) = parse_index_entry_bytes(&entry, expected_data_len, encoding)
        else {
            return Ok(None);
        };
        shards[CodeSlab::shard_idx(h)].insert(h, loc);
    }
    let mut footer = [0u8; 4];
    if !read_exact_or_eof(&mut br, &mut footer)? {
        return Ok(None);
    }
    let stored_crc = u32::from_le_bytes(footer);
    if stored_crc != crc {
        return Ok(None);
    }
    Ok(Some((shards, CidxIdentity::new(crc, &meta))))
}

#[cfg(test)]
mod code_slab_len_tests {
    use super::*;

    #[test]
    fn get_len_serves_from_index_without_disk_reads() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("ethrexdb.code");
        let code_a = vec![0x60u8; 1_234];
        let hash_a = keccak256(&code_a);
        let absent = keccak256(b"not-stored");

        {
            let slab = CodeSlab::open_or_create(&path, 0).expect("open");
            assert!(slab.put(hash_a, &code_a).expect("put"));
            slab.sync_and_save_index().expect("sync");
        }

        // Reopen with 0-byte SIEVE bytecode cache so `get()` MUST hit disk while `get_len()`
        // answers purely from the in-memory index with ZERO disk reads!
        let slab = CodeSlab::open_or_create(&path, 0).expect("reopen");
        assert_eq!(slab.get_len(EMPTY_KECCAK_HASH), Some(0));
        assert_eq!(slab.get_len(hash_a), Some(1_234));
        assert_eq!(slab.get_len(absent), None);
        assert_eq!(
            slab.stats().disk_reads,
            0,
            "get_len must serve purely from RAM index without disk reads"
        );
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn any_encoding() -> Encoding {
        if kani::any() { Encoding::Raw } else { Encoding::Tagged }
    }

    // Building and dropping error values is slow to encode and not under proof.
    fn plain_os_error(e: std::io::Error) -> DbError {
        std::mem::forget(e);
        DbError::Shutdown
    }

    fn plain_offset_overflow(_: u64, _: usize) -> DbError {
        DbError::Shutdown
    }

    fn plain_too_short(_: u64, _: u64) -> DbError {
        DbError::Shutdown
    }

    /// What holds between any two calls: an untainted file ends at `write_offset`, and a writer
    /// that is not dirty has every record synced and covered by the last saved index.
    fn writer_is_consistent(ws: &WriteState, saved_offset: u64) -> bool {
        ws.data_tainted
            || (ws.file.len == ws.write_offset
                && (ws.dirty_since_index_save
                    || (ws.write_offset == saved_offset && ws.file.synced_len == ws.write_offset)))
    }

    /// Any untainted writer allowed by [`writer_is_consistent`], and the offset of its last save.
    fn any_consistent_writer() -> (WriteState, u64) {
        let write_offset: u64 = kani::any();
        let dirty: bool = kani::any();
        let when_clean = |other: u64| if dirty { other } else { write_offset };
        let ws = WriteState {
            file: DataFile {
                len: write_offset,
                synced_len: when_clean(kani::any()),
                pos: kani::any(),
            },
            write_offset,
            dirty_since_index_save: dirty,
            data_synced_since_open: kani::any(),
            data_tainted: false,
            expected_cidx: None,
        };
        let saved_offset = when_clean(kani::any());
        assert!(writer_is_consistent(&ws, saved_offset));
        (ws, saved_offset)
    }

    /// Proves one append, any of whose file operations may fail, keeps the writer consistent
    /// from every consistent state, running the production `append`, `trim_to_write_offset` and
    /// `roll_back_append`. With the proof of a save below, no sequence of appends and saves makes
    /// a clean skip possible on a dirty or tainted writer.
    #[kani::proof]
    #[kani::stub(os_error, plain_os_error)]
    #[kani::stub(offset_overflow, plain_offset_overflow)]
    #[kani::stub(data_file_too_short, plain_too_short)]
    fn kani_code_slab_append_keeps_the_writer_consistent() {
        let (mut ws, saved_offset) = any_consistent_writer();
        let before = ws.write_offset;
        let records = [0u8; 3];
        let appended = ws.append(&records);
        if appended.is_ok() {
            assert!(ws.write_offset == before + records.len() as u64);
            assert!(ws.dirty_since_index_save && !ws.data_tainted);
        } else {
            assert!(ws.write_offset == before);
        }
        std::mem::forget(appended);
        assert!(writer_is_consistent(&ws, saved_offset));
        kani::cover!(ws.write_offset > before, "an append succeeds");
        kani::cover!(
            ws.write_offset == before && ws.dirty_since_index_save && !ws.data_tainted,
            "an append is rolled back"
        );
        kani::cover!(ws.data_tainted, "a rollback fails");
    }

    /// Proves the steps `sync_and_save_index` and `bulk_load` take around their data sync leave
    /// the writer consistent, whatever length the file has when they start: a short file, a
    /// failed trim or a failed sync taints it, a failed index save leaves it dirty, and only a
    /// full save lets it count as clean.
    #[kani::proof]
    #[kani::stub(os_error, plain_os_error)]
    fn kani_code_slab_save_keeps_the_writer_consistent() {
        let (mut ws, mut saved_offset) = any_consistent_writer();
        ws.file.len = kani::any();
        let short = ws.file.len < ws.write_offset;

        ws.dirty_since_index_save = true;
        let trimmed = ws.trim_to_write_offset().is_ok();
        assert!(!trimmed || (!short && ws.file.len == ws.write_offset));
        if trimmed {
            if ws.sync_data().is_ok() && kani::any() {
                saved_offset = ws.write_offset;
                ws.dirty_since_index_save = false;
            }
            assert!(writer_is_consistent(&ws, saved_offset));
        } else {
            // Tainted, or the length could not be read and the next call checks it again.
            assert!(ws.dirty_since_index_save);
        }
        kani::cover!(!ws.dirty_since_index_save, "a save completes");
        kani::cover!(ws.data_tainted && short, "a short file taints");
        kani::cover!(ws.data_tainted && !short, "a failed trim or sync taints");
    }

    /// Proves a tainted writer is always refused and an untainted one never is.
    #[kani::proof]
    fn kani_code_slab_taint_refuses_every_write() {
        let ws = WriteState {
            file: DataFile {
                len: kani::any(),
                synced_len: kani::any(),
                pos: kani::any(),
            },
            write_offset: kani::any(),
            dirty_since_index_save: kani::any(),
            data_synced_since_open: kani::any(),
            data_tainted: kani::any(),
            expected_cidx: None,
        };
        assert_eq!(ws.ensure_untainted().is_err(), ws.data_tainted);
    }

    /// Proves `.code` 64-byte header encoding round-trips through `validate_data_header_bytes`
    /// and catches EVERY single-bit flip across all 512 bits using exact Castagnoli CRC32C.
    #[kani::proof]
    #[kani::stub(crc32c::crc32c, crate::page::crc32c_sw)]
    #[kani::stub(crc32c::crc32c_append, crate::page::crc32c_append_sw)]
    fn kani_code_slab_data_header_roundtrip_and_bitflip() {
        let encoding = any_encoding();
        let valid = encode_data_header(encoding);
        assert!(validate_data_header_bytes(&valid).is_ok_and(|got| got == encoding));

        // Single-bit corruption anywhere in the 64-byte header must be rejected fail-closed.
        let byte_idx: usize = kani::any();
        let bit_idx: u8 = kani::any();
        kani::assume(byte_idx < DATA_HEADER_LEN && bit_idx < 8);
        let mut corrupted = valid;
        corrupted[byte_idx] ^= 1u8 << bit_idx;
        assert!(validate_data_header_bytes(&corrupted).is_err());
    }

    /// Proves `validate_data_header_bytes` never panics on arbitrary symbolic 64-byte headers.
    #[kani::proof]
    #[kani::stub(crc32c::crc32c, crate::page::crc32c_nondet_stub)]
    #[kani::stub(crc32c::crc32c_append, crate::page::crc32c_append_nondet_stub)]
    fn kani_code_slab_data_header_malformed_never_panics() {
        let arbitrary: [u8; DATA_HEADER_LEN] = kani::any();
        let _ = validate_data_header_bytes(&arbitrary);
    }

    /// Proves `.code` 40-byte record header parsing never overflows length/remaining arithmetic
    /// and rejects oversized or truncated records fail-closed for all symbolic inputs.
    /// The length bound is that of the encoding: raw records get no room for a tag.
    #[kani::proof]
    fn kani_code_slab_record_header_bounds() {
        let rec_hdr: [u8; RECORD_HEADER_LEN] = kani::any();
        let remaining: u64 = kani::any();
        let encoding = any_encoding();

        if let Some((_hash, len, _crc)) = parse_record_header_bytes(&rec_hdr, remaining, encoding) {
            assert!((len as usize) <= encoding.max_payload_len());
            if encoding == Encoding::Raw {
                assert!((len as usize) <= MAX_BYTECODE_LEN);
            }
            assert!(
                (RECORD_HEADER_LEN as u128) + (len as u128) <= (remaining as u128),
                "accepted record must fit within remaining file bytes without overflow"
            );
        }
    }

    /// Proves `.cidx` index header & 44-byte entry parsing never integer-overflows entry count,
    /// file size, or record-end bounds for all symbolic 64-bit offsets and lengths.
    #[kani::proof]
    fn kani_code_slab_index_header_and_entry_bounds() {
        let hdr: [u8; IDX_HEADER_LEN] = kani::any();
        let idx_file_len: u64 = kani::any();
        let expected_data_len: u64 = kani::any();
        let encoding = any_encoding();

        if let Some(count) =
            validate_index_header_bytes(&hdr, idx_file_len, expected_data_len, encoding)
        {
            assert!(expected_data_len >= DATA_HEADER_LEN as u64);
            let exact_len = (count as u128) * (encoding.idx_entry_len() as u128)
                + ((IDX_HEADER_LEN + 4) as u128);
            assert_eq!(exact_len, idx_file_len as u128);
        }

        let entry: [u8; IDX_ENTRY_LEN_V2] = kani::any();
        if let Some((_hash, loc)) = parse_index_entry_bytes(&entry, expected_data_len, encoding) {
            assert!(loc.offset >= DATA_HEADER_LEN as u64);
            assert!((loc.len as usize) <= encoding.max_payload_len());
            if encoding == Encoding::Raw {
                assert!((loc.len as usize) <= MAX_BYTECODE_LEN);
            }
            assert!((loc.code_len as usize) <= MAX_BYTECODE_LEN);
            let rec_end =
                (loc.offset as u128) + (RECORD_HEADER_LEN as u128) + (loc.len as u128);
            assert!(rec_end <= expected_data_len as u128);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use tempfile::tempdir;

    thread_local! {
        /// Makes the next data sync of an opening slab fail on this thread.
        pub(super) static FAIL_OPEN_SYNC: Cell<bool> = const { Cell::new(false) };
    }

    fn code(i: u32) -> (H256, Vec<u8>) {
        let mut bytes = vec![0x60u8; 300 + i as usize];
        bytes[..4].copy_from_slice(&i.to_le_bytes());
        (keccak256(&bytes), bytes)
    }

    fn record(i: u32) -> Vec<u8> {
        let (h, bytes) = code(i);
        encode_record(h, &bytes)
    }

    struct FailingDevice;

    impl Read for FailingDevice {
        fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("device read failed"))
        }
    }

    #[test]
    fn scan_truncates_at_end_of_data_but_fails_on_read_errors() {
        let whole: Vec<u8> = [record(1), record(2)].concat();
        let valid_end = DATA_HEADER_LEN as u64 + whole.len() as u64;
        let third = record(3);
        // The file length claims a third record the reader never finishes.
        let file_len = valid_end + third.len() as u64;

        // Cut inside the header and inside the payload of the third record.
        for cut in [0, 20, RECORD_HEADER_LEN + 10] {
            let torn = whole.as_slice().chain(&third[..cut]);
            let (shards, end, corrupt_stop) = scan_records(torn, file_len, Encoding::Raw, None).unwrap();
            assert_eq!(end, valid_end, "cut {cut}");
            assert_eq!(corrupt_stop, None, "cut {cut}");
            assert_eq!(shards.iter().map(HashMap::len).sum::<usize>(), 2);

            let failing = whole.as_slice().chain(&third[..cut]).chain(FailingDevice);
            match scan_records(failing, file_len, Encoding::Raw, None) {
                Err(DbError::Io(IoError::Os(e))) => {
                    assert_eq!(e.kind(), std::io::ErrorKind::Other, "cut {cut}")
                }
                other => panic!("cut {cut}: expected the read error, got {other:?}"),
            }
        }
    }

    /// Every reader of record lengths refuses one byte more than the encoding can store.
    #[test]
    fn record_lengths_are_bounded_by_the_encoding() {
        for (encoding, max) in [(Encoding::Raw, 16 << 20), (Encoding::Tagged, (16 << 20) + 4)] {
            for (len, fits) in [(max, true), (max + 1, false)] {
                let case = format!("{encoding:?} {len}");
                let mut hdr = [0u8; RECORD_HEADER_LEN];
                hdr[32..36].copy_from_slice(&u32::to_le_bytes(len));
                let parsed = parse_record_header_bytes(&hdr, u64::MAX, encoding);
                assert_eq!(parsed.is_some(), fits, "{case}");

                let mut entry = [0u8; IDX_ENTRY_LEN_V2];
                entry[32..40].copy_from_slice(&(DATA_HEADER_LEN as u64).to_le_bytes());
                entry[40..44].copy_from_slice(&u32::to_le_bytes(len));
                entry[44..48].copy_from_slice(&1u32.to_le_bytes());
                let parsed = parse_index_entry_bytes(&entry, u64::MAX, encoding);
                assert_eq!(parsed.is_some(), fits, "{case}");

                let file = hdr.as_slice().chain(std::io::repeat(0));
                let mut batch = ScrubBatch::default();
                let mut rec_hdr = [0u8; RECORD_HEADER_LEN];
                let read = read_scrub_record(&mut { file }, 0, u64::MAX, encoding, &mut rec_hdr, &mut batch);
                assert_eq!(read.is_ok(), fits, "{case}");
            }
        }
    }

    fn slab_in(dir: &tempfile::TempDir) -> (PathBuf, CodeSlab) {
        let path = dir.path().join("ethrexdb.code");
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        (path, slab)
    }

    fn inject(slab: &CodeSlab, faults: &[DataFault]) {
        slab.writer.lock().unwrap().file.faults = faults.to_vec();
    }

    fn tainted(slab: &CodeSlab) -> bool {
        let locked = slab.writer.lock().unwrap().data_tainted;
        assert_eq!(slab.data_tainted.load(Ordering::Acquire), locked);
        locked
    }

    /// Opening is refused, also through a symlink, and changes no file. Only acknowledging the
    /// failure lets the slab open again.
    fn reopen_after_acknowledging(path: &Path, context: &str) -> CodeSlab {
        let files = || {
            let mut files: Vec<(PathBuf, Vec<u8>)> = std::fs::read_dir(path.parent().unwrap())
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .map(|p| (p.clone(), std::fs::read(p).unwrap()))
                .collect();
            files.sort();
            files
        };
        assert!(CodeSlab::taint_path_for(path).exists(), "{context}");
        let before = files();
        let refused = |path: &Path| {
            for opened in [
                CodeSlab::open_or_create(path, 0),
                CodeSlab::open_read_only(path, 0),
            ] {
                assert!(matches!(opened, Err(DbError::WriterTainted)), "{context}");
            }
        };
        refused(path);
        #[cfg(unix)]
        {
            let elsewhere = tempdir().unwrap();
            let alias = elsewhere.path().join("alias.code");
            std::os::unix::fs::symlink(path, &alias).unwrap();
            refused(&alias);
        }
        assert_eq!(files(), before, "{context}");

        CodeSlab::acknowledge_writeback_recovery(path).unwrap();
        assert!(!CodeSlab::taint_path_for(path).exists(), "{context}");
        CodeSlab::open_or_create(path, 0).unwrap_or_else(|e| panic!("{context}: {e}"))
    }

    /// Every way to append or sync is refused, for new and for already stored bytecode.
    fn assert_refuses_writes(slab: &CodeSlab, stored: u32, context: &str) {
        assert!(tainted(slab), "{context}");
        let index_before = std::fs::read(slab.index_path()).ok();
        let data_before = std::fs::read(slab.path()).unwrap();
        for i in [stored, 900] {
            let (h, bytes) = code(i);
            let results = [
                slab.put(h, &bytes).map(|_| ()),
                slab.put_batch(&[(h, bytes.as_slice())]).map(|_| ()),
                slab.bulk_load([Ok::<_, DbError>((h, bytes.clone()))])
                    .map(|_| ()),
                slab.sync_and_save_index(),
                slab.put(EMPTY_KECCAK_HASH, &[]).map(|_| ()),
                slab.put_batch(&[]).map(|_| ()),
            ];
            for (call, result) in results.into_iter().enumerate() {
                assert!(
                    matches!(result, Err(DbError::WriterTainted)),
                    "{context}: code {i}, call {call}: {result:?}"
                );
            }
        }
        assert_eq!(std::fs::read(slab.path()).unwrap(), data_before);
        assert_eq!(std::fs::read(slab.index_path()).ok(), index_before);
    }

    #[test]
    fn a_failed_data_sync_refuses_every_later_write() {
        let dir = tempdir().unwrap();
        let (path, slab) = slab_in(&dir);
        let (h1, b1) = code(1);
        slab.put(h1, &b1).unwrap();
        let index_before = std::fs::read(slab.index_path()).unwrap();
        inject(&slab, &[DataFault::Sync]);
        assert!(matches!(
            slab.sync_and_save_index(),
            Err(DbError::Io(IoError::Os(_)))
        ));
        // The next fsync would succeed, which says nothing about the pages the failed one lost.
        assert_refuses_writes(&slab, 1, "dirty sync");
        assert_eq!(std::fs::read(slab.index_path()).unwrap(), index_before);
        assert_eq!(slab.index_saves(), 1);
        assert_eq!(slab.get(h1).unwrap().unwrap().as_ref(), b1.as_slice());
        drop(slab);

        // Once acknowledged, opening rescans the file, syncs it and saves the index.
        let slab = reopen_after_acknowledging(&path, "dirty sync");
        assert!(slab.stats().recovered_from_scan);
        assert!(slab.contains(h1) && !tainted(&slab));
        slab.scrub_all().unwrap();
        drop(slab);

        // The one-time sync after loading an index is held to the same rule.
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        assert!(!slab.stats().recovered_from_scan);
        inject(&slab, &[DataFault::Sync]);
        assert!(slab.sync_and_save_index().is_err());
        assert!(!slab.writer.lock().unwrap().data_synced_since_open);
        assert_refuses_writes(&slab, 1, "first clean sync");
        drop(slab);
        let slab = reopen_after_acknowledging(&path, "first clean sync");
        assert!(slab.contains(h1));
    }

    #[test]
    fn a_writeback_failure_is_remembered_in_memory_and_on_disk() {
        // Either record alone keeps the slab closed.
        for lost in ["the marker", "the memory of this process"] {
            let dir = tempdir().unwrap();
            let (path, slab) = slab_in(&dir);
            let (h1, b1) = code(1);
            slab.put(h1, &b1).unwrap();
            inject(&slab, &[DataFault::Sync]);
            assert!(slab.sync_and_save_index().is_err());
            // The failure cannot be acknowledged under the slab that saw it.
            assert!(matches!(
                CodeSlab::acknowledge_writeback_recovery(&path),
                Err(DbError::Io(IoError::FileLocked))
            ));
            drop(slab);
            let marker = CodeSlab::taint_path_for(&path);
            let text = std::fs::read_to_string(&marker).unwrap();
            assert!(text.contains("acknowledge_writeback_recovery"));

            let resolved = taint::resolve(&path).unwrap();
            if lost == "the marker" {
                std::fs::remove_file(&marker).unwrap();
            } else {
                assert!(taint::forget_in_process(&resolved));
            }
            for opened in [
                CodeSlab::open_or_create(&path, 0),
                CodeSlab::open_read_only(&path, 0),
            ] {
                assert!(
                    matches!(opened, Err(DbError::WriterTainted)),
                    "without {lost}"
                );
            }
            CodeSlab::acknowledge_writeback_recovery(&path).unwrap();
            assert!(!marker.exists());
            assert!(CodeSlab::open_or_create(&path, 0).unwrap().contains(h1));
        }
    }

    #[test]
    fn acknowledging_needs_a_removable_marker_and_no_data_file() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("ethrexdb.code");
        // Nothing recorded, and no file either.
        CodeSlab::acknowledge_writeback_recovery(&path).unwrap();
        assert!(!path.exists());

        let (h1, b1) = code(1);
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        slab.put(h1, &b1).unwrap();
        slab.sync_and_save_index().unwrap();
        drop(slab);
        // Whatever sits at the marker's path closes the slab, and stays if it cannot be removed.
        let marker = CodeSlab::taint_path_for(&path);
        std::fs::create_dir(&marker).unwrap();
        assert!(matches!(
            CodeSlab::open_or_create(&path, 0),
            Err(DbError::WriterTainted)
        ));
        // Recording a failure leaves what is there alone.
        let resolved = taint::resolve(&path).unwrap();
        taint::mark(&resolved);
        assert!(taint::forget_in_process(&resolved) && marker.is_dir());
        assert!(CodeSlab::acknowledge_writeback_recovery(&path).is_err());
        assert!(marker.is_dir());
        std::fs::remove_dir(&marker).unwrap();
        assert!(CodeSlab::open_or_create(&path, 0).unwrap().contains(h1));

        // The operator can move the damaged file away before acknowledging.
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        inject(&slab, &[DataFault::Sync]);
        assert!(slab.sync_and_save_index().is_err());
        drop(slab);
        let backup = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        CodeSlab::acknowledge_writeback_recovery(&path).unwrap();
        assert!(!path.exists() && !marker.exists());
        std::fs::write(&path, backup).unwrap();
        assert!(CodeSlab::open_or_create(&path, 0).unwrap().contains(h1));
    }

    /// One test, because the count is shared by the whole process.
    #[test]
    fn a_marker_that_cannot_be_persisted_is_counted() {
        let dir = tempdir().unwrap();
        let dir_path = dir.path().canonicalize().unwrap();
        let errors = CodeSlab::taint_marker_write_errors;
        let before = errors();
        let marked = |path: &Path| {
            let refused = matches!(taint::ensure_unmarked(path), Err(DbError::WriterTainted));
            refused && taint::forget_in_process(path)
        };

        // Writing the marker works, and finding it already there is as good.
        let path = dir_path.join("ethrexdb.code");
        for _ in 0..2 {
            taint::mark(&path);
            assert!(marked(&path) && CodeSlab::taint_path_for(&path).is_file());
        }
        assert_eq!(errors(), before);

        // Without a directory to hold it, neither the marker nor the directory can be synced.
        let path = dir_path.join("missing").join("ethrexdb.code");
        taint::mark(&path);
        assert_eq!(errors(), before + 2);
        assert!(!CodeSlab::taint_path_for(&path).exists());
        assert!(marked(&path), "this process still refuses the file");

        // The marker is there, but its directory cannot be opened for the sync.
        #[cfg(unix)]
        {
            let path = dir_path.join("unsynced.code");
            let _mode = DirMode::set(&dir_path, 0o300);
            if File::open(&dir_path).is_ok() {
                eprintln!("skipped: a privileged user can open the directory regardless");
                return;
            }
            taint::mark(&path);
            assert_eq!(errors(), before + 3);
            assert!(marked(&path) && CodeSlab::taint_path_for(&path).is_file());
        }
    }

    #[test]
    fn a_data_sync_that_fails_while_opening_keeps_the_slab_closed() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("ethrexdb.code");
        // Creating the file syncs its header.
        FAIL_OPEN_SYNC.set(true);
        assert!(matches!(
            CodeSlab::open_or_create(&path, 0),
            Err(DbError::Io(IoError::Os(_)))
        ));
        let slab = reopen_after_acknowledging(&path, "creation");
        let (h1, b1) = code(1);
        slab.put(h1, &b1).unwrap();
        drop(slab);

        // The record was never synced, and the recovery scan's own sync loses it.
        let index_before = std::fs::read(CodeSlab::index_path_for(&path)).unwrap();
        FAIL_OPEN_SYNC.set(true);
        assert!(CodeSlab::open_or_create(&path, 0).is_err());
        assert!(!FAIL_OPEN_SYNC.get(), "the scan reached its sync");
        assert_eq!(
            std::fs::read(CodeSlab::index_path_for(&path)).unwrap(),
            index_before
        );
        let slab = reopen_after_acknowledging(&path, "recovery");
        assert!(slab.contains(h1));
    }

    #[test]
    fn a_bulk_load_whose_sync_fails_publishes_nothing() {
        let dir = tempdir().unwrap();
        let (path, slab) = slab_in(&dir);
        let (h1, b1) = code(1);
        slab.put(h1, &b1).unwrap();
        let before = slab.stats();
        inject(&slab, &[DataFault::Sync]);
        let items = [code(1), code(2), code(3)];
        assert!(
            slab.bulk_load(items.into_iter().map(Ok::<_, DbError>))
                .is_err()
        );
        assert_eq!(slab.stats(), before, "no record, put or dedup is counted");
        assert!(!slab.contains(code(2).0));
        assert_refuses_writes(&slab, 1, "bulk load sync");
        drop(slab);
        let slab = reopen_after_acknowledging(&path, "bulk load sync");
        assert_eq!(slab.stats().num_codes, 1);
        slab.scrub_all().unwrap();
    }

    #[test]
    fn a_torn_append_is_cut_off_and_the_slab_stays_usable() {
        let (h2, b2) = code(2);
        let (h3, b3) = code(3);
        type Append<'a> = &'a dyn Fn(&CodeSlab) -> Result<()>;
        let put: Append = &|slab| slab.put(h2, &b2).map(|_| ());
        let batch: Append = &|slab| {
            slab.put_batch(&[(h2, b2.as_slice()), (h3, b3.as_slice())])
                .map(|_| ())
        };
        let load: Append = &|slab| {
            slab.bulk_load([code(2), code(3)].map(Ok::<_, DbError>))
                .map(|_| ())
        };
        // Tear inside the header, inside the payload and, for two records, inside the second.
        for (name, append, cuts) in [
            ("put", put, &[0, 20, 100][..]),
            ("put_batch", batch, &[0, 20, 100, 400]),
            ("bulk_load", load, &[0, 20, 100, 400]),
        ] {
            for &cut in cuts {
                let context = format!("{name} torn after {cut} bytes");
                let dir = tempdir().unwrap();
                let (path, slab) = slab_in(&dir);
                let (h1, b1) = code(1);
                slab.put(h1, &b1).unwrap();
                let len_before = std::fs::metadata(&path).unwrap().len();
                inject(&slab, &[DataFault::WriteAfter(cut)]);
                assert!(append(&slab).is_err(), "{context}");
                assert!(!tainted(&slab), "{context}");
                assert_eq!(
                    std::fs::metadata(&path).unwrap().len(),
                    len_before,
                    "{context}"
                );
                assert!(!slab.contains(h2) && !slab.contains(h3), "{context}");
                slab.scrub_all().unwrap();
                append(&slab).unwrap_or_else(|e| panic!("{context}: {e}"));
                slab.sync_and_save_index().unwrap();
                slab.scrub_all().unwrap();
                drop(slab);
                let slab = CodeSlab::open_or_create(&path, 0).unwrap();
                assert!(!slab.stats().recovered_from_scan, "{context}");
                assert_eq!(slab.get(h2).unwrap().unwrap().as_ref(), b2.as_slice());
            }
        }
    }

    #[test]
    fn an_append_that_cannot_be_undone_refuses_every_later_write() {
        // The sync case also shows that cutting off a torn append is itself synced.
        for (step, faults) in [
            (
                "truncate",
                vec![DataFault::WriteAfter(50), DataFault::SetLen],
            ),
            (
                "sync of the truncation",
                vec![DataFault::WriteAfter(50), DataFault::Sync],
            ),
            // The append's own seek takes the first failure.
            ("seek back", vec![DataFault::Seek, DataFault::Seek]),
        ] {
            let dir = tempdir().unwrap();
            let (path, slab) = slab_in(&dir);
            let (h1, b1) = code(1);
            slab.put(h1, &b1).unwrap();
            let (h2, b2) = code(2);

            inject(&slab, &faults);
            assert!(slab.put(h2, &b2).is_err(), "{step}");
            assert_refuses_writes(&slab, 1, step);
            drop(slab);

            let slab = reopen_after_acknowledging(&path, step);
            assert!(slab.contains(h1) && !slab.contains(h2), "{step}");
            slab.scrub_all().unwrap();

            // A bulk load whose source fails is undone the same way.
            let big = vec![0x5Bu8; 1 << 20];
            inject(&slab, &faults);
            let items = vec![
                Ok((keccak256(&big), big)),
                Err(DbError::Io(IoError::Injected("source failed".into()))),
            ];
            assert!(slab.bulk_load(items).is_err(), "{step}");
            assert_refuses_writes(&slab, 1, step);
            drop(slab);
            reopen_after_acknowledging(&path, step).scrub_all().unwrap();
        }
    }

    #[test]
    fn an_offset_that_would_overflow_is_refused_before_writing() {
        assert_eq!(checked_data_end(64, 40).unwrap(), 104);
        assert_eq!(checked_data_end(u64::MAX - 1, 1).unwrap(), u64::MAX);
        assert!(checked_data_end(u64::MAX, 1).is_err());

        let dir = tempdir().unwrap();
        let (path, slab) = slab_in(&dir);
        slab.writer.lock().unwrap().write_offset = u64::MAX - 100;
        let (h, bytes) = code(1);
        assert!(slab.put(h, &bytes).is_err());
        assert!(slab.put_batch(&[(h, bytes.as_slice())]).is_err());
        assert!(!slab.contains(h));
        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            DATA_HEADER_LEN as u64
        );
    }

    #[test]
    fn failed_index_save_is_retried_even_when_the_index_exists() {
        let dir = tempdir().unwrap();
        let (_, slab) = slab_in(&dir);
        let index_bytes = std::fs::read(slab.index_path()).unwrap();
        std::fs::remove_file(slab.index_path()).unwrap();

        // A directory where the temporary index goes makes the save of a clean slab fail.
        let mut tmp = slab.index_path().as_os_str().to_os_string();
        tmp.push(".tmp");
        std::fs::create_dir(&tmp).unwrap();
        assert!(slab.sync_and_save_index().is_err());
        assert!(slab.writer.lock().unwrap().dirty_since_index_save);
        assert!(!tainted(&slab), "the data file is not in doubt");

        // A save can also fail after its rename made `.cidx` visible, before the directory
        // sync. The retry must still save instead of taking the clean path.
        std::fs::write(slab.index_path(), &index_bytes).unwrap();
        std::fs::remove_dir(&tmp).unwrap();
        slab.sync_and_save_index().unwrap();
        assert_eq!(slab.index_saves(), 2);
        assert!(!slab.writer.lock().unwrap().dirty_since_index_save);
    }

    #[test]
    fn a_bulk_load_whose_index_save_fails_keeps_its_records() {
        let dir = tempdir().unwrap();
        let (path, slab) = slab_in(&dir);
        let mut tmp = slab.index_path().as_os_str().to_os_string();
        tmp.push(".tmp");
        std::fs::create_dir(&tmp).unwrap();
        let items = [code(1), code(2), code(1)];
        assert!(slab.bulk_load(items.map(Ok::<_, DbError>)).is_err());
        let stats = slab.stats();
        assert_eq!((stats.num_codes, stats.puts, stats.dedup_skips), (2, 2, 1));
        assert!(!tainted(&slab));
        slab.scrub_all().unwrap();

        std::fs::remove_dir(&tmp).unwrap();
        slab.sync_and_save_index().unwrap();
        drop(slab);
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        assert!(!slab.stats().recovered_from_scan);
        assert_eq!(slab.stats().num_codes, 2);
    }

    #[test]
    fn index_loaded_at_open_gets_one_data_sync() {
        let dir = tempdir().unwrap();
        let (h, bytes) = code(1);
        let path = {
            let (path, slab) = slab_in(&dir);
            assert!(slab.writer.lock().unwrap().data_synced_since_open);
            slab.put(h, &bytes).unwrap();
            slab.sync_and_save_index().unwrap();
            path
        };

        // An older build could have saved this `.cidx` without syncing the data it covers.
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        assert!(!slab.stats().recovered_from_scan);
        assert!(!slab.writer.lock().unwrap().data_synced_since_open);
        slab.sync_and_save_index().unwrap();
        assert!(slab.writer.lock().unwrap().data_synced_since_open);
        assert_eq!(slab.index_saves(), 0, "a clean slab keeps its index");
        drop(slab);

        // The recovery scan syncs the data itself.
        std::fs::remove_file(CodeSlab::index_path_for(&path)).unwrap();
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        assert!(slab.stats().recovered_from_scan);
        assert!(slab.writer.lock().unwrap().data_synced_since_open);
    }

    /// Gives a directory another mode and restores the old one on drop, also when an assertion
    /// fails, so the temporary directory can be removed.
    #[cfg(unix)]
    struct DirMode<'a> {
        dir: &'a Path,
        original: std::fs::Permissions,
    }

    #[cfg(unix)]
    impl<'a> DirMode<'a> {
        fn set(dir: &'a Path, mode: u32) -> Self {
            use std::os::unix::fs::PermissionsExt;
            let original = std::fs::metadata(dir).unwrap().permissions();
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(mode)).unwrap();
            Self { dir, original }
        }
    }

    #[cfg(unix)]
    impl Drop for DirMode<'_> {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(self.dir, self.original.clone());
        }
    }

    #[cfg(unix)]
    #[test]
    fn the_first_sync_after_open_is_pending_until_the_directory_syncs() {
        let dir = tempdir().unwrap();
        let (path, slab) = slab_in(&dir);
        drop(slab);
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        {
            // Without read permission the directory cannot be opened for its sync, yet `.cidx`
            // stays visible.
            let _mode = DirMode::set(dir.path(), 0o300);
            if File::open(dir.path()).is_ok() {
                eprintln!("skipped: a privileged user can open the directory regardless");
                return;
            }
            assert!(slab.sync_and_save_index().is_err());
            let ws = slab.writer.lock().unwrap();
            assert!(!ws.data_synced_since_open);
            assert!(!ws.data_tainted, "the data file is not in doubt");
        }
        slab.sync_and_save_index().unwrap();
        assert!(slab.writer.lock().unwrap().data_synced_since_open);
        assert_eq!(slab.index_saves(), 0);
    }
}

#[cfg(test)]
mod scrub_batch_tests {
    use super::*;

    fn record(code: &[u8]) -> Vec<u8> {
        let hash = keccak256(code);
        let len = code.len() as u32;
        let crc = compute_record_crc(hash, len, code);
        [&hash.0[..], &len.to_le_bytes(), &crc.to_le_bytes(), code].concat()
    }

    /// A damaged file can claim any number of empty records. They SHALL NOT pile up in memory.
    #[test]
    fn empty_records_do_not_pile_up() {
        const RECORDS: u64 = 1_000_000;
        let end = DATA_HEADER_LEN as u64 + RECORDS * RECORD_HEADER_LEN as u64;
        let mut seen = 0;
        read_scrub_batches(&mut std::io::repeat(0), end, Encoding::Raw, |batch| {
            assert!(batch.bytes() < SCRUB_BATCH_BYTES + 1024, "{}", batch.bytes());
            seen += batch.records.len() as u64;
            Ok(Some(0))
        })
        .unwrap();
        assert_eq!(seen, RECORDS);

        // And the first of them fails the check, without the rest being read.
        let mut batches = 0;
        let fault = read_scrub_batches(&mut std::io::repeat(0), end, Encoding::Raw, |batch| {
            batches += 1;
            batch.check(Encoding::from_version(1).unwrap(), &[]).map(Some)
        });
        assert_eq!((fault.unwrap_err().0, batches), (DATA_HEADER_LEN as u64, 1));
    }

    /// A record that cannot be read SHALL NOT hide a fault before it, and is reported if there is none.
    #[test]
    fn an_unreadable_record_comes_after_the_faults_before_it() {
        let good = record(&[0x60, 0x80]);
        let mut bad = record(&[0x60, 0x40]);
        *bad.last_mut().unwrap() ^= 1;
        let start = DATA_HEADER_LEN as u64;
        let second = start + good.len() as u64;
        for (file, end_of_file, first) in [
            ([&good[..], &bad, &good].concat(), 7, second),
            ([&good[..], &good, &good].concat(), 7, start + 2 * good.len() as u64),
        ] {
            let end = start + file.len() as u64;
            let cut = &file[..file.len() - end_of_file];
            // The file is shorter than its records say, so the last one cannot be read.
            let mut seen = Vec::new();
            let fault = read_scrub_batches(&mut &cut[..], end, Encoding::Raw, |batch| {
                for record in &batch.records {
                    let payload = &batch.payloads[record.at..][..record.len as usize];
                    seen.push(record.offset);
                    if compute_record_crc(record.code_hash, record.len, payload) != record.stored_crc {
                        return Err((record.offset, undecodable(record.offset)));
                    }
                }
                Ok(Some(0))
            })
            .unwrap_err();
            assert_eq!(fault.0, first);
            assert_eq!(seen, [start, second]);
        }
    }
}
