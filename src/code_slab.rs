#![forbid(unsafe_code)]

//! Optional content-addressed, crash-safe append-only immutable bytecode sidecar (`ethrexdb.code`).
//!
//! Designed so `ethrex` can drop its remaining `~10.9 GiB` cold RocksDB `CODE` Column Family
//! without touching Format v1–v4 `ethrexdb.dat`:
//! - **Append-only CRC32C data slab (`ethrexdb.code`)**: 64-byte CRC32C header followed by
//!   self-describing `[code_hash: 32 B][len: u32][crc32c: u32][bytecode: len B]` records.
//!   Torn tails from mid-append power loss are automatically detected and truncated cleanly on open.
//! - **Compact atomic sidecar index (`ethrexdb.code.cidx`)**: 44 bytes/entry bound to
//!   `(data_file_len, record_count, crc32c)` and atomically replaced via `.cidx.tmp` + `sync_all` +
//!   `rename`. Missing, stale, or corrupt `.cidx` files automatically trigger a sequential recovery
//!   scan of `ethrexdb.code`.
//! - **16-shard concurrent SIEVE bytecode cache**: `RwLock`-backed shards with atomic `visited`
//!   bits so hot contract bytecodes (WETH/USDT/USDC/Uniswap) serve 100% concurrently with zero
//!   write-lock contention, zero memcpy (`Bytes`), and strict lazy-growing `cache_bytes` bounds.
//! - **Zero-lock concurrent `pread` reads**: misses read `[40 + len]` bytes in ONE `read_exact_at`
//!   syscall and verify CRC32C on every disk read to catch silent storage bit-rot.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};

use bytes::Bytes;

use crate::cache::{FastBuildHasher, StripedCounter};
use crate::db::{DbError, Result};
use crate::io::IoError;
use crate::io::posix::{lock_exclusive, lock_shared, sync_parent_dir};
use crate::key::{EMPTY_KECCAK_HASH, H256, keccak256};

const DATA_MAGIC: &[u8; 8] = b"EDBCODE1";
const DATA_VERSION: u32 = 1;
const DATA_HEADER_LEN: usize = 64;
const RECORD_HEADER_LEN: usize = 40;

const IDX_MAGIC: &[u8; 8] = b"EDBCIDX1";
const IDX_VERSION: u32 = 1;
const IDX_HEADER_LEN: usize = 32;
const IDX_ENTRY_LEN: usize = 44;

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
    /// `.cidx` rewrites since open, including the one `open_or_create` may perform.
    pub index_saves: u64,
}

/// Deep scrub verification report returned by [`CodeSlab::scrub_all`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodeScrubReport {
    pub records_verified: u64,
    pub bytes_verified: u64,
    pub data_file_len: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CodeLoc {
    offset: u64,
    len: u32,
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

struct WriteState {
    file: File,
    write_offset: u64,
    /// Set before any append or index save starts and cleared only after a full
    /// `sync_and_save_index`, so a failed append or save leaves the next sync to retry.
    dirty_since_index_save: bool,
    /// False after opening with a matching `.cidx` until the data file and the directory holding
    /// `.cidx` are synced: older builds could save the index without syncing the data first, and
    /// a process that stopped right after renaming `.cidx` into place never synced the directory.
    data_synced_since_open: bool,
}

impl WriteState {
    /// Cut the data file back to `write_offset`, dropping whatever a failed append wrote past
    /// it. A file shorter than `write_offset` is an error: extending it would put zeros under
    /// indexed records.
    fn trim_to_write_offset(&mut self) -> Result<()> {
        let len = self
            .file
            .metadata()
            .map_err(|e| DbError::Io(IoError::Os(e)))?
            .len();
        if len < self.write_offset {
            return Err(DbError::Io(IoError::Injected(format!(
                "code slab file is {len} bytes, shorter than its write offset {}",
                self.write_offset
            ))));
        }
        if len > self.write_offset {
            self.file
                .set_len(self.write_offset)
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
        }
        Ok(())
    }
}

/// Rolls an unfinished `bulk_load` back to `write_offset` when dropped, whether it returned an
/// error or its source panicked: trims what the load wrote past it and seeks back there.
struct BulkLoadRollback<'a> {
    ws: &'a mut WriteState,
    armed: bool,
}

impl Drop for BulkLoadRollback<'_> {
    fn drop(&mut self) {
        if self.armed {
            // Best effort: if this fails as well, the next sync trims the file.
            let _ = self.ws.trim_to_write_offset();
            let _ = self.ws.file.seek(SeekFrom::Start(self.ws.write_offset));
        }
    }
}

/// Crash-safe, content-addressed append-only immutable bytecode sidecar (`ethrexdb.code`).
pub struct CodeSlab {
    path: PathBuf,
    index_path: PathBuf,
    read_file: File,
    read_only: bool,
    writer: Mutex<WriteState>,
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
            DATA_VERSION as u64,
            DATA_HEADER_LEN as u64,
            RECORD_HEADER_LEN as u64,
            IDX_VERSION as u64,
            IDX_HEADER_LEN as u64,
            IDX_ENTRY_LEN as u64,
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

    /// Default `.cidx` sidecar index path for `data_path` (e.g. `ethrexdb.code` -> `ethrexdb.code.cidx`).
    pub fn index_path_for(data_path: &Path) -> PathBuf {
        let mut os = data_path.as_os_str().to_os_string();
        os.push(".cidx");
        PathBuf::from(os)
    }

    /// Open an existing `ethrexdb.code` sidecar or create a new one if it does not exist.
    ///
    /// Automatically loads `<path>.cidx` when valid and matching the data file length, or falls
    /// back to a sequential CRC32C + Keccak recovery scan (truncating any torn crash tail cleanly).
    pub fn open_or_create(path: &Path, cache_bytes: usize) -> Result<Self> {
        let index_path = Self::index_path_for(path);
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

        let mut file_len = file
            .metadata()
            .map_err(|e| DbError::Io(IoError::Os(e)))?
            .len();

        let mut recovered_from_scan = false;
        let mut data_synced_since_open = true;
        let mut truncated_tail_bytes = 0u64;
        let mut index_saves = 0u64;
        let mut index_shards: [HashMap<H256, CodeLoc, FastBuildHasher>; CACHE_SHARDS] =
            std::array::from_fn(|_| HashMap::with_hasher(FastBuildHasher));

        if file_len == 0 {
            if let Some(committed) = try_read_valid_cidx_data_len(&index_path)? {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab truncated to 0 bytes below committed index watermark {committed}"
                ))));
            }
            let hdr = encode_data_header();
            file.write_all(&hdr)
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
            file.sync_all().map_err(|e| DbError::Io(IoError::Os(e)))?;
            sync_parent_dir(path).map_err(DbError::Io)?;
            file_len = DATA_HEADER_LEN as u64;
            let shard_refs: Vec<&HashMap<H256, CodeLoc, FastBuildHasher>> =
                index_shards.iter().collect();
            save_index_file_sharded(&index_path, file_len, &shard_refs)?;
            index_saves += 1;
        } else {
            validate_data_header(&mut file)?;
            if let Some(loaded) = try_load_index_file_sharded(&index_path, file_len)? {
                index_shards = loaded;
                data_synced_since_open = false;
            } else {
                recovered_from_scan = true;
                let min_committed_end = try_read_valid_cidx_data_len(&index_path)?;
                if let Some(committed) = min_committed_end
                    && committed > file_len
                {
                    return Err(DbError::Io(IoError::Injected(format!(
                        "code slab truncated below committed index watermark: file_len {file_len} < committed {committed}"
                    ))));
                }
                let (scanned, valid_end) =
                    scan_and_recover_data_file_sharded(&mut file, file_len, min_committed_end)?;
                if valid_end < file_len {
                    truncated_tail_bytes = file_len - valid_end;
                    file.set_len(valid_end)
                        .map_err(|e| DbError::Io(IoError::Os(e)))?;
                    file_len = valid_end;
                }
                // Synchronize recovered data bytes (and any truncation) BEFORE publishing the
                // rebuilt `.cidx` watermark so a subsequent power cut can never leave `.cidx`
                // ahead of durable `ethrexdb.code`.
                file.sync_all().map_err(|e| DbError::Io(IoError::Os(e)))?;
                index_shards = scanned;
                let shard_refs: Vec<&HashMap<H256, CodeLoc, FastBuildHasher>> =
                    index_shards.iter().collect();
                save_index_file_sharded(&index_path, file_len, &shard_refs)?;
                index_saves += 1;
            }
        }

        let read_file = file.try_clone().map_err(|e| DbError::Io(IoError::Os(e)))?;
        let per_shard = cache_bytes / CACHE_SHARDS;
        let cache = std::array::from_fn(|_| RwLock::new(SieveCodeShard::new(per_shard)));
        let index = index_shards.map(RwLock::new);

        Ok(Self {
            path: path.to_path_buf(),
            index_path,
            read_file,
            read_only: false,
            writer: Mutex::new(WriteState {
                file,
                write_offset: file_len,
                dirty_since_index_save: false,
                data_synced_since_open,
            }),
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
    pub fn open_read_only(path: &Path, cache_bytes: usize) -> Result<Self> {
        let index_path = Self::index_path_for(path);
        let mut file = OpenOptions::new()
            .read(true)
            .open(path)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;

        lock_shared(&file).map_err(DbError::Io)?;

        let file_len = file
            .metadata()
            .map_err(|e| DbError::Io(IoError::Os(e)))?
            .len();

        let mut recovered_from_scan = false;
        let mut truncated_tail_bytes = 0u64;
        let index_shards = if file_len == 0 {
            if let Some(committed) = try_read_valid_cidx_data_len(&index_path)? {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab truncated to 0 bytes below committed index watermark {committed}"
                ))));
            }
            std::array::from_fn(|_| HashMap::with_hasher(FastBuildHasher))
        } else {
            validate_data_header(&mut file)?;
            if let Some(loaded) = try_load_index_file_sharded(&index_path, file_len)? {
                loaded
            } else {
                recovered_from_scan = true;
                let min_committed_end = try_read_valid_cidx_data_len(&index_path)?;
                if let Some(committed) = min_committed_end
                    && committed > file_len
                {
                    return Err(DbError::Io(IoError::Injected(format!(
                        "code slab truncated below committed index watermark: file_len {file_len} < committed {committed}"
                    ))));
                }
                let (scanned, valid_end) =
                    scan_and_recover_data_file_sharded(&mut file, file_len, min_committed_end)?;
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
            index_path,
            read_file,
            read_only: true,
            writer: Mutex::new(WriteState {
                file,
                write_offset: file_len,
                dirty_since_index_save: false,
                // A read-only slab never syncs: `sync_and_save_index` returns before reading this.
                data_synced_since_open: true,
            }),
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
        idx.get(&code_hash).map(|loc| loc.len)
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
    /// or empty.
    pub fn put(&self, code_hash: H256, bytecode: &[u8]) -> Result<bool> {
        if self.read_only {
            return Err(DbError::Io(IoError::Os(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "CodeSlab opened read-only",
            ))));
        }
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

        let len_u32 = bytecode.len() as u32;
        let rec_bytes = encode_record(code_hash, bytecode);

        let loc = {
            let mut ws = self.writer.lock().unwrap_or_else(|e| e.into_inner());
            // Re-check under writer lock to prevent duplicate appends under concurrent writers.
            {
                let idx = self.index[s_idx].read().unwrap_or_else(|e| e.into_inner());
                if idx.contains_key(&code_hash) {
                    self.dedup_skips.fetch_add(1, Ordering::Relaxed);
                    return Ok(false);
                }
            }
            let offset = ws.write_offset;
            ws.dirty_since_index_save = true;
            let appended = ws
                .file
                .seek(SeekFrom::Start(offset))
                .and_then(|_| ws.file.write_all(&rec_bytes));
            if let Err(e) = appended {
                // Best effort: if this fails as well, the next sync trims the file.
                let _ = ws.trim_to_write_offset();
                return Err(DbError::Io(IoError::Os(e)));
            }
            ws.write_offset = offset + rec_bytes.len() as u64;
            let loc = CodeLoc {
                offset,
                len: len_u32,
            };
            let mut idx = self.index[s_idx].write().unwrap_or_else(|e| e.into_inner());
            idx.insert(code_hash, loc);
            loc
        };

        let _ = loc;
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
        if self.read_only {
            return Err(DbError::Io(IoError::Os(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "CodeSlab opened read-only",
            ))));
        }
        if items.is_empty() {
            return Ok(0);
        }
        // Validate hashes outside the writer lock!
        let mut validated: Vec<(H256, &[u8])> = Vec::with_capacity(items.len());
        for &(h, code) in items {
            if code.len() > MAX_BYTECODE_LEN {
                return Err(DbError::Io(IoError::Injected(format!(
                    "bytecode len {} exceeds MAX_BYTECODE_LEN ({MAX_BYTECODE_LEN})",
                    code.len()
                ))));
            }
            let actual = keccak256(code);
            if actual != h {
                return Err(DbError::Io(IoError::Injected(format!(
                    "bytecode hash mismatch: expected {h:?}, got {actual:?}"
                ))));
            }
            if h == EMPTY_KECCAK_HASH {
                self.dedup_skips.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            validated.push((h, code));
        }
        if validated.is_empty() {
            return Ok(0);
        }

        let mut newly_added: Vec<(H256, CodeLoc, Bytes)> = Vec::new();
        {
            let mut ws = self.writer.lock().unwrap_or_else(|e| e.into_inner());
            let mut new_entries: Vec<(H256, CodeLoc)> = Vec::new();
            let mut staging: Vec<u8> = Vec::new();
            let mut cur_off = ws.write_offset;
            {
                let mut seen_in_batch: HashMap<H256, (), FastBuildHasher> =
                    HashMap::with_hasher(FastBuildHasher);
                for (h, code) in validated {
                    let already_indexed = self.index[Self::shard_idx(h)]
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .contains_key(&h);
                    if already_indexed || seen_in_batch.insert(h, ()).is_some() {
                        self.dedup_skips.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let loc = CodeLoc {
                        offset: cur_off,
                        len: code.len() as u32,
                    };
                    append_encoded_record(&mut staging, h, code);
                    cur_off += (RECORD_HEADER_LEN + code.len()) as u64;
                    new_entries.push((h, loc));
                    if self.cache_budget_bytes > 0 {
                        newly_added.push((h, loc, Bytes::copy_from_slice(code)));
                    }
                }
            }
            if new_entries.is_empty() {
                return Ok(0);
            }
            let start_off = ws.write_offset;
            ws.dirty_since_index_save = true;
            let appended = ws
                .file
                .seek(SeekFrom::Start(start_off))
                .and_then(|_| ws.file.write_all(&staging));
            if let Err(e) = appended {
                // Best effort: if this fails as well, the next sync trims the file.
                let _ = ws.trim_to_write_offset();
                return Err(DbError::Io(IoError::Os(e)));
            }
            ws.write_offset = cur_off;
            // Acquire touched shard write locks in strict ascending `0..CACHE_SHARDS` order so
            // all entries in `put_batch` become visible coherently with zero lock-order cycle!
            let mut touched_mask = 0u16;
            for &(h, _) in &new_entries {
                touched_mask |= 1u16 << Self::shard_idx(h);
            }
            let mut guards: [Option<std::sync::RwLockWriteGuard<'_, IndexShardMap>>; CACHE_SHARDS] =
                std::array::from_fn(|_| None);
            for (s, guard_slot) in guards.iter_mut().enumerate() {
                if (touched_mask & (1u16 << s)) != 0 {
                    *guard_slot = Some(self.index[s].write().unwrap_or_else(|e| e.into_inner()));
                }
            }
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
        // Stays set if the load fails, so the next sync re-checks the file length.
        ws.dirty_since_index_save = true;
        let mut idx_guards: Vec<_> = self
            .index
            .iter()
            .map(|sh| sh.write().unwrap_or_else(|e| e.into_inner()))
            .collect();
        let start_off = ws.write_offset;
        // New records are staged here and indexed only once their bytes are flushed and
        // `write_offset` covers them, so an error or a panic part way through indexes nothing.
        let mut staged: IndexShardMap = HashMap::with_hasher(FastBuildHasher);
        // Declared out here so it drops after the writer below, which flushes its buffer when
        // dropped, even while unwinding.
        let mut rollback = BulkLoadRollback {
            ws: &mut ws,
            armed: true,
        };
        let appended = (|| -> Result<u64> {
            let file = &mut rollback.ws.file;
            file.seek(SeekFrom::Start(start_off))
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
            let mut cur_off = start_off;
            let mut bw = BufWriter::with_capacity(1024 * 1024, file);
            let mut rec_buf: Vec<u8> = Vec::with_capacity(32 * 1024);
            for item in iter {
                let (h, code_ref) = item?;
                let code = code_ref.as_ref();
                if code.len() > MAX_BYTECODE_LEN {
                    return Err(DbError::Io(IoError::Injected(format!(
                        "bytecode len {} exceeds MAX_BYTECODE_LEN ({MAX_BYTECODE_LEN})",
                        code.len()
                    ))));
                }
                let actual = keccak256(code);
                if actual != h {
                    return Err(DbError::Io(IoError::Injected(format!(
                        "bytecode hash mismatch during bulk_load: expected {h:?}, got {actual:?}"
                    ))));
                }
                let s_idx = Self::shard_idx(h);
                if h == EMPTY_KECCAK_HASH
                    || idx_guards[s_idx].contains_key(&h)
                    || staged.contains_key(&h)
                {
                    self.dedup_skips.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                rec_buf.clear();
                append_encoded_record(&mut rec_buf, h, code);
                bw.write_all(&rec_buf)
                    .map_err(|e| DbError::Io(IoError::Os(e)))?;
                let loc = CodeLoc {
                    offset: cur_off,
                    len: code.len() as u32,
                };
                cur_off += rec_buf.len() as u64;
                staged.insert(h, loc);
            }
            bw.flush().map_err(|e| DbError::Io(IoError::Os(e)))?;
            Ok(cur_off)
        })();
        let cur_off = appended?;
        rollback.ws.write_offset = cur_off;
        rollback.armed = false;
        drop(rollback);
        let added = staged.len() as u64;
        for (h, loc) in staged {
            idx_guards[Self::shard_idx(h)].insert(h, loc);
        }
        // A failed append before this load may have left bytes past the records just written.
        ws.trim_to_write_offset()?;
        ws.file
            .sync_all()
            .map_err(|e| DbError::Io(IoError::Os(e)))?;
        ws.data_synced_since_open = true;
        let shard_refs: Vec<&HashMap<H256, CodeLoc, FastBuildHasher>> =
            idx_guards.iter().map(|g| &**g).collect();
        save_index_file_sharded(&self.index_path, ws.write_offset, &shard_refs)?;
        self.index_saves.fetch_add(1, Ordering::Relaxed);
        ws.dirty_since_index_save = false;
        self.puts.fetch_add(added, Ordering::Relaxed);
        drop(idx_guards);
        drop(ws);
        Ok(self.stats())
    }

    /// Fsync `ethrexdb.code` and atomically persist `<path>.cidx` so subsequent opens are instant.
    ///
    /// Skips the `.cidx` rewrite when nothing was appended since the last successful save and
    /// the `.cidx` file is still present: data and index are already in agreement. The data
    /// file and the directory holding `.cidx` are still synced once after opening with an
    /// existing `.cidx`.
    pub fn sync_and_save_index(&self) -> Result<()> {
        if self.read_only {
            return Ok(());
        }
        let mut ws = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        if !ws.dirty_since_index_save && self.index_path.exists() {
            if !ws.data_synced_since_open {
                ws.file
                    .sync_all()
                    .map_err(|e| DbError::Io(IoError::Os(e)))?;
                sync_parent_dir(&self.index_path).map_err(DbError::Io)?;
                ws.data_synced_since_open = true;
            }
            return Ok(());
        }
        // A save that fails after its rename leaves `.cidx` present, so only the dirty flag
        // keeps the next call off the clean path above.
        ws.dirty_since_index_save = true;
        // The `.cidx` records `write_offset` as the data length, so the file must end there.
        ws.trim_to_write_offset()?;
        ws.file
            .sync_all()
            .map_err(|e| DbError::Io(IoError::Os(e)))?;
        ws.data_synced_since_open = true;
        let idx_guards: Vec<_> = self
            .index
            .iter()
            .map(|sh| sh.read().unwrap_or_else(|e| e.into_inner()))
            .collect();
        let shard_refs: Vec<&HashMap<H256, CodeLoc, FastBuildHasher>> =
            idx_guards.iter().map(|g| &**g).collect();
        save_index_file_sharded(&self.index_path, ws.write_offset, &shard_refs)?;
        self.index_saves.fetch_add(1, Ordering::Relaxed);
        ws.dirty_since_index_save = false;
        Ok(())
    }

    /// TigerBeetle-style deep scrubber: streams EVERY byte of `ethrexdb.code` directly from disk
    /// (bypassing the SIEVE RAM cache!) and verifies:
    /// 1. 64-byte file header magic, version, and CRC32C,
    /// 2. Every record's length, CRC32C checksum, AND cryptographic `keccak256(payload) == code_hash`,
    /// 3. Exact 1-to-1 alignment with the in-memory index (zero trailing corruption, zero missing/extra records).
    pub fn scrub_all(&self) -> Result<CodeScrubReport> {
        let ws = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        let expected_len = ws.write_offset;
        let mut scan_file = File::open(&self.path).map_err(|e| DbError::Io(IoError::Os(e)))?;
        let actual_len = scan_file
            .metadata()
            .map_err(|e| DbError::Io(IoError::Os(e)))?
            .len();
        if actual_len != expected_len {
            return Err(DbError::Io(IoError::Injected(format!(
                "code slab file length mismatch: disk {actual_len} != writer offset {expected_len}"
            ))));
        }
        validate_data_header(&mut scan_file)?;

        let idx_guards: Vec<_> = self
            .index
            .iter()
            .map(|sh| sh.read().unwrap_or_else(|e| e.into_inner()))
            .collect();
        let total_indexed: u64 = idx_guards.iter().map(|g| g.len() as u64).sum();
        let mut br = BufReader::with_capacity(1024 * 1024, scan_file);
        let mut offset = DATA_HEADER_LEN as u64;
        let mut rec_hdr = [0u8; RECORD_HEADER_LEN];
        let mut payload = Vec::new();
        let mut records_verified = 0u64;
        let mut bytes_verified = DATA_HEADER_LEN as u64;

        while offset < expected_len {
            let remaining = expected_len - offset;
            if remaining < RECORD_HEADER_LEN as u64 {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab scrub found truncated record header at offset {offset}"
                ))));
            }
            br.read_exact(&mut rec_hdr)
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
            let code_hash = H256(rec_hdr[0..32].try_into().unwrap());
            let len = u32::from_le_bytes(rec_hdr[32..36].try_into().unwrap());
            let stored_crc = u32::from_le_bytes(rec_hdr[36..40].try_into().unwrap());
            let len_usize = len as usize;
            if len_usize > MAX_BYTECODE_LEN || (RECORD_HEADER_LEN as u64 + len as u64) > remaining {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab scrub found corrupt record length {len} at offset {offset}"
                ))));
            }
            payload.resize(len_usize, 0);
            br.read_exact(&mut payload)
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
            let computed_crc = compute_record_crc(code_hash, len, &payload);
            if computed_crc != stored_crc {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab scrub CRC32C mismatch at offset {offset}: stored {stored_crc:#010x} != computed {computed_crc:#010x}"
                ))));
            }
            let actual_hash = keccak256(&payload);
            if actual_hash != code_hash {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab scrub keccak256 mismatch at offset {offset}: header {code_hash:?} != actual {actual_hash:?}"
                ))));
            }
            let Some(&loc) = idx_guards[Self::shard_idx(code_hash)].get(&code_hash) else {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab scrub found unindexed record {code_hash:?} at offset {offset}"
                ))));
            };
            if loc.offset != offset || loc.len != len {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab scrub index mismatch for {code_hash:?}: index=({},{}) disk=({offset},{len})",
                    loc.offset, loc.len
                ))));
            }
            let rec_bytes = RECORD_HEADER_LEN as u64 + len as u64;
            offset += rec_bytes;
            bytes_verified += rec_bytes;
            records_verified += 1;
        }
        if records_verified != total_indexed {
            return Err(DbError::Io(IoError::Injected(format!(
                "code slab scrub record count mismatch: disk {records_verified} != index {total_indexed}"
            ))));
        }
        Ok(CodeScrubReport {
            records_verified,
            bytes_verified,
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
            index_saves: self.index_saves.load(Ordering::Relaxed),
        }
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
            ws.file
                .seek(SeekFrom::Start(loc.offset))
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
            ws.file
                .read_exact(&mut buf)
                .map_err(|e| DbError::Io(IoError::Os(e)))?;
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
        // Zero-copy slice directly out of `buf` (eliminates 2nd allocation & full 24 KiB memcpy!).
        Ok(Bytes::from(buf).slice(RECORD_HEADER_LEN..))
    }
}

fn encode_data_header() -> [u8; DATA_HEADER_LEN] {
    let mut hdr = [0u8; DATA_HEADER_LEN];
    hdr[0..8].copy_from_slice(DATA_MAGIC);
    hdr[8..12].copy_from_slice(&DATA_VERSION.to_le_bytes());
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
) -> std::result::Result<(), DataHeaderError> {
    if &hdr[0..8] != DATA_MAGIC {
        return Err(DataHeaderError::MagicMismatch);
    }
    let ver = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    if ver != DATA_VERSION {
        return Err(DataHeaderError::UnsupportedVersion(ver));
    }
    let stored_crc = u32::from_le_bytes(hdr[60..64].try_into().unwrap());
    let computed_crc = crc32c::crc32c(&hdr[0..60]);
    if stored_crc != computed_crc {
        return Err(DataHeaderError::CrcMismatch {
            stored: stored_crc,
            computed: computed_crc,
        });
    }
    Ok(())
}

fn validate_data_header(file: &mut File) -> Result<()> {
    file.seek(SeekFrom::Start(0))
        .map_err(|e| DbError::Io(IoError::Os(e)))?;
    let mut hdr = [0u8; DATA_HEADER_LEN];
    if let Err(err) = file.read_exact(&mut hdr) {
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
) -> Option<(H256, u32, u32)> {
    let code_hash = H256(rec_hdr[0..32].try_into().unwrap());
    let len = u32::from_le_bytes(rec_hdr[32..36].try_into().unwrap());
    let stored_crc = u32::from_le_bytes(rec_hdr[36..40].try_into().unwrap());
    if (len as usize) > MAX_BYTECODE_LEN || (RECORD_HEADER_LEN as u64 + len as u64) > remaining {
        return None;
    }
    Some((code_hash, len, stored_crc))
}

#[inline]
fn validate_index_header_bytes(
    hdr: &[u8; IDX_HEADER_LEN],
    idx_file_len: u64,
    expected_data_len: u64,
) -> Option<usize> {
    if idx_file_len < (IDX_HEADER_LEN + 4) as u64 {
        return None;
    }
    if &hdr[0..8] != IDX_MAGIC {
        return None;
    }
    if u32::from_le_bytes(hdr[8..12].try_into().ok()?) != IDX_VERSION {
        return None;
    }
    let data_len = u64::from_le_bytes(hdr[16..24].try_into().ok()?);
    if data_len < DATA_HEADER_LEN as u64 || data_len != expected_data_len {
        return None;
    }
    let count_u64 = u64::from_le_bytes(hdr[24..32].try_into().ok()?);
    let expected_idx_len = count_u64
        .checked_mul(IDX_ENTRY_LEN as u64)?
        .checked_add((IDX_HEADER_LEN + 4) as u64)?;
    if idx_file_len != expected_idx_len {
        return None;
    }
    usize::try_from(count_u64).ok()
}

#[inline]
fn parse_index_entry_bytes(
    entry: &[u8; IDX_ENTRY_LEN],
    expected_data_len: u64,
) -> Option<(H256, CodeLoc)> {
    let h = H256(entry[0..32].try_into().unwrap());
    let offset = u64::from_le_bytes(entry[32..40].try_into().ok()?);
    let len = u32::from_le_bytes(entry[40..44].try_into().ok()?);
    if (len as usize) > MAX_BYTECODE_LEN || offset < DATA_HEADER_LEN as u64 {
        return None;
    }
    let rec_end = offset
        .checked_add(RECORD_HEADER_LEN as u64)?
        .checked_add(len as u64)?;
    if rec_end > expected_data_len {
        return None;
    }
    Some((h, CodeLoc { offset, len }))
}

#[inline]
fn compute_record_crc(code_hash: H256, len: u32, payload: &[u8]) -> u32 {
    let c1 = crc32c::crc32c(code_hash.as_bytes());
    let c2 = crc32c::crc32c_append(c1, &len.to_le_bytes());
    crc32c::crc32c_append(c2, payload)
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
fn verify_record_at(file: &mut File, pos: u64, file_len: u64) -> Result<bool> {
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
    if len_usize > MAX_BYTECODE_LEN || (RECORD_HEADER_LEN as u64 + len as u64) > avail {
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
        && keccak256(&payload) == code_hash)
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
) -> Result<ResyncOutcome> {
    if let Some(rlen) = corrupt_rec_len
        && (rlen as usize) <= MAX_BYTECODE_LEN
        && let Some(direct_next) = corrupt_offset
            .checked_add(RECORD_HEADER_LEN as u64)
            .and_then(|o| o.checked_add(rlen as u64))
        && direct_next < file_len
        && verify_record_at(file, direct_next, file_len)?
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
        if len_usize > MAX_BYTECODE_LEN {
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
            && keccak256(payload) == code_hash
        {
            return Ok(ResyncOutcome::FoundIntactRecord);
        }
    }
    Ok(ResyncOutcome::NoSubsequentRecord)
}

fn scan_and_recover_data_file_sharded(
    file: &mut File,
    file_len: u64,
    min_committed_end: Option<u64>,
) -> Result<(ShardedIndex, u64)> {
    file.seek(SeekFrom::Start(DATA_HEADER_LEN as u64))
        .map_err(|e| DbError::Io(IoError::Os(e)))?;
    let (shards, offset, corrupt_stop) = scan_records(
        BufReader::with_capacity(1024 * 1024, &mut *file),
        file_len,
        min_committed_end,
    )?;
    if let Some(corrupt_rec_len) = corrupt_stop {
        match check_subsequent_records(file, offset, corrupt_rec_len, file_len)? {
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
        let Some((code_hash, len, stored_crc)) = parse_record_header_bytes(&rec_hdr, remaining)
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
        let computed_crc = compute_record_crc(code_hash, len, &payload);
        if computed_crc != stored_crc || keccak256(&payload) != code_hash {
            if let Some(committed) = min_committed_end
                && offset < committed
            {
                return Err(DbError::Io(IoError::Injected(format!(
                    "code slab interior corruption at offset {offset} before committed index watermark {committed}"
                ))));
            }
            corrupt_stop = Some(Some(len));
            break;
        }
        shards[CodeSlab::shard_idx(code_hash)]
            .entry(code_hash)
            .or_insert(CodeLoc { offset, len });
        offset += RECORD_HEADER_LEN as u64 + len as u64;
    }
    Ok((shards, offset, corrupt_stop))
}

fn save_index_file_sharded(
    index_path: &Path,
    data_file_len: u64,
    shards: &[&HashMap<H256, CodeLoc, FastBuildHasher>],
) -> Result<()> {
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
    hdr[8..12].copy_from_slice(&IDX_VERSION.to_le_bytes());
    hdr[16..24].copy_from_slice(&data_file_len.to_le_bytes());
    hdr[24..32].copy_from_slice(&total_entries.to_le_bytes());

    let mut crc = crc32c::crc32c(&hdr);
    {
        let mut bw = BufWriter::with_capacity(512 * 1024, &tmp_file);
        bw.write_all(&hdr)
            .map_err(|e| DbError::Io(IoError::Os(e)))?;
        let mut entry = [0u8; IDX_ENTRY_LEN];
        for shard in shards {
            for (h, loc) in *shard {
                entry[0..32].copy_from_slice(h.as_bytes());
                entry[32..40].copy_from_slice(&loc.offset.to_le_bytes());
                entry[40..44].copy_from_slice(&loc.len.to_le_bytes());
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
    std::fs::rename(&tmp_path, index_path).map_err(|e| DbError::Io(IoError::Os(e)))?;
    sync_parent_dir(index_path).map_err(DbError::Io)?;
    Ok(())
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
fn try_read_valid_cidx_data_len(index_path: &Path) -> Result<Option<u64>> {
    let file = match File::open(index_path) {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(DbError::Io(IoError::Os(err))),
    };
    let meta = file.metadata().map_err(|e| DbError::Io(IoError::Os(e)))?;
    if meta.is_dir() {
        return Err(DbError::Io(IoError::Os(std::io::Error::new(
            std::io::ErrorKind::IsADirectory,
            "code slab index path is a directory",
        ))));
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
    if u32::from_le_bytes(hdr[8..12].try_into().unwrap()) != IDX_VERSION {
        return Ok(None);
    }
    let data_len = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    if data_len < DATA_HEADER_LEN as u64 {
        return Ok(None);
    }
    let count_u64 = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
    let Some(expected_idx_len) = count_u64
        .checked_mul(IDX_ENTRY_LEN as u64)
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
    let mut entry = [0u8; IDX_ENTRY_LEN];
    for _ in 0..count {
        if !read_exact_or_eof(&mut br, &mut entry)? {
            return Ok(None);
        }
        crc = crc32c::crc32c_append(crc, &entry);
    }
    let mut footer = [0u8; 4];
    if !read_exact_or_eof(&mut br, &mut footer)? {
        return Ok(None);
    }
    if u32::from_le_bytes(footer) != crc {
        return Ok(None);
    }
    Ok(Some(data_len))
}

fn try_load_index_file_sharded(
    index_path: &Path,
    expected_data_len: u64,
) -> Result<Option<ShardedIndex>> {
    let file = match File::open(index_path) {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(DbError::Io(IoError::Os(err))),
    };
    let meta = file.metadata().map_err(|e| DbError::Io(IoError::Os(e)))?;
    if meta.is_dir() {
        return Err(DbError::Io(IoError::Os(std::io::Error::new(
            std::io::ErrorKind::IsADirectory,
            "code slab index path is a directory",
        ))));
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
    let Some(count) = validate_index_header_bytes(&hdr, idx_file_len, expected_data_len) else {
        return Ok(None);
    };

    let mut crc = crc32c::crc32c(&hdr);
    let per_shard_cap = count.div_ceil(CACHE_SHARDS);
    let mut shards: [HashMap<H256, CodeLoc, FastBuildHasher>; CACHE_SHARDS] =
        std::array::from_fn(|_| HashMap::with_capacity_and_hasher(per_shard_cap, FastBuildHasher));
    let mut entry = [0u8; IDX_ENTRY_LEN];
    for _ in 0..count {
        if !read_exact_or_eof(&mut br, &mut entry)? {
            return Ok(None);
        }
        crc = crc32c::crc32c_append(crc, &entry);
        let Some((h, loc)) = parse_index_entry_bytes(&entry, expected_data_len) else {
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
    Ok(Some(shards))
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

    /// Proves `.code` 64-byte header encoding round-trips through `validate_data_header_bytes`
    /// and catches EVERY single-bit flip across all 512 bits using exact Castagnoli CRC32C.
    #[kani::proof]
    #[kani::stub(crc32c::crc32c, crate::page::crc32c_sw)]
    #[kani::stub(crc32c::crc32c_append, crate::page::crc32c_append_sw)]
    fn kani_code_slab_data_header_roundtrip_and_bitflip() {
        let valid = encode_data_header();
        assert!(validate_data_header_bytes(&valid).is_ok());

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
    #[kani::proof]
    fn kani_code_slab_record_header_bounds() {
        let rec_hdr: [u8; RECORD_HEADER_LEN] = kani::any();
        let remaining: u64 = kani::any();

        if let Some((_hash, len, _crc)) = parse_record_header_bytes(&rec_hdr, remaining) {
            assert!((len as usize) <= MAX_BYTECODE_LEN);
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

        if let Some(count) = validate_index_header_bytes(&hdr, idx_file_len, expected_data_len) {
            assert!(expected_data_len >= DATA_HEADER_LEN as u64);
            let exact_len = (count as u128) * (IDX_ENTRY_LEN as u128)
                + ((IDX_HEADER_LEN + 4) as u128);
            assert_eq!(exact_len, idx_file_len as u128);
        }

        let entry: [u8; IDX_ENTRY_LEN] = kani::any();
        if let Some((_hash, loc)) = parse_index_entry_bytes(&entry, expected_data_len) {
            assert!(loc.offset >= DATA_HEADER_LEN as u64);
            assert!((loc.len as usize) <= MAX_BYTECODE_LEN);
            let rec_end =
                (loc.offset as u128) + (RECORD_HEADER_LEN as u128) + (loc.len as u128);
            assert!(rec_end <= expected_data_len as u128);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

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
            let (shards, end, corrupt_stop) = scan_records(torn, file_len, None).unwrap();
            assert_eq!(end, valid_end, "cut {cut}");
            assert_eq!(corrupt_stop, None, "cut {cut}");
            assert_eq!(shards.iter().map(HashMap::len).sum::<usize>(), 2);

            let failing = whole.as_slice().chain(&third[..cut]).chain(FailingDevice);
            match scan_records(failing, file_len, None) {
                Err(DbError::Io(IoError::Os(e))) => {
                    assert_eq!(e.kind(), std::io::ErrorKind::Other, "cut {cut}")
                }
                other => panic!("cut {cut}: expected the read error, got {other:?}"),
            }
        }
    }

    #[test]
    fn failed_index_save_is_retried_even_when_the_index_exists() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("ethrexdb.code");
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        let index_bytes = std::fs::read(slab.index_path()).unwrap();
        std::fs::remove_file(slab.index_path()).unwrap();

        // A directory where the temporary index goes makes the save of a clean slab fail.
        let mut tmp = slab.index_path().as_os_str().to_os_string();
        tmp.push(".tmp");
        std::fs::create_dir(&tmp).unwrap();
        assert!(slab.sync_and_save_index().is_err());
        assert!(slab.writer.lock().unwrap().dirty_since_index_save);

        // A save can also fail after its rename made `.cidx` visible, before the directory
        // sync. The retry must still save instead of taking the clean path.
        std::fs::write(slab.index_path(), &index_bytes).unwrap();
        std::fs::remove_dir(&tmp).unwrap();
        slab.sync_and_save_index().unwrap();
        assert_eq!(slab.stats().index_saves, 2);
        assert!(!slab.writer.lock().unwrap().dirty_since_index_save);
    }

    #[test]
    fn index_loaded_at_open_gets_one_data_sync() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("ethrexdb.code");
        let (h, bytes) = code(1);
        {
            let slab = CodeSlab::open_or_create(&path, 0).unwrap();
            assert!(slab.writer.lock().unwrap().data_synced_since_open);
            slab.put(h, &bytes).unwrap();
            slab.sync_and_save_index().unwrap();
        }

        // An older build could have saved this `.cidx` without syncing the data it covers.
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        assert!(!slab.stats().recovered_from_scan);
        assert!(!slab.writer.lock().unwrap().data_synced_since_open);

        // Nor is it marked done until the directory holding `.cidx` is synced. Without read
        // permission the directory cannot be opened for its sync, yet `.cidx` stays visible.
        use std::os::unix::fs::PermissionsExt;
        let set_mode = |mode| {
            std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(mode)).unwrap()
        };
        set_mode(0o300);
        // A privileged user opens the directory anyway, and then the failure cannot be injected.
        let injected = File::open(dir.path()).is_err();
        let failed_sync = slab.sync_and_save_index();
        let synced_after_failure = slab.writer.lock().unwrap().data_synced_since_open;
        set_mode(0o700);
        if injected {
            assert!(failed_sync.is_err());
            assert!(!synced_after_failure);
        }
        slab.sync_and_save_index().unwrap();
        assert!(slab.writer.lock().unwrap().data_synced_since_open);
        assert_eq!(slab.stats().index_saves, 0, "a clean slab keeps its index");
        drop(slab);

        // The recovery scan syncs the data itself.
        std::fs::remove_file(CodeSlab::index_path_for(&path)).unwrap();
        let slab = CodeSlab::open_or_create(&path, 0).unwrap();
        assert!(slab.stats().recovered_from_scan);
        assert!(slab.writer.lock().unwrap().data_synced_since_open);
    }
}
