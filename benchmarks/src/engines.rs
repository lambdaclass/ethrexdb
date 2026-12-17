use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::hint::black_box;
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BulkConfig, BulkError, Config, Database,
    FlatBlockUpdate, H256, IoUringDirectStore, PageStore, PosixFileStore, SHARD_RANGES_256,
    SlotHash, U256,
};
use redb::{
    CompactionMode, Database as RedbDatabase, ReadableDatabase, ReadableTable, TableDefinition,
};
use rocksdb::{
    BlockBasedOptions, Cache, ColumnFamilyDescriptor, DB, DBCompressionType, Options, WriteBatch,
    WriteOptions,
};
use serde::{Deserialize, Serialize};
use signet_libmdbx::{DatabaseFlags, Environment, Geometry, MdbxError, WriteFlags};

use crate::sys::{
    DiskUsage, ProcIoSnapshot, ProcMemSnapshot, dir_disk_usage, evict_tree_page_cache,
    file_disk_usage,
};
use crate::workload::{
    ACCOUNT_VAL_LEN, BatchLatencyStats, BlockMutation, ContractLayout, FixtureShardReader,
    OpLatencyStats, ParityHasher, QuerySuite, decode_account_kv, encode_account_kv,
    make_storage_kv_key, read_fixture_index, summarize_batch_latencies_ns, summarize_latencies_ns,
};

pub const WARM_CACHE_BYTES: usize = 256 * 1024 * 1024;
pub const COLD_CACHE_BYTES: usize = 16 * 1024 * 1024;
pub const SFLT_BUDGET_BYTES: usize = 32 * 1024 * 1024;
pub const GENESIS_BLOCK_HASH: H256 = H256([0x11; 32]);

const REDB_ACCOUNTS: TableDefinition<&[u8], &[u8]> = TableDefinition::new("accounts");
const REDB_STORAGE: TableDefinition<&[u8], &[u8]> = TableDefinition::new("storage");

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EngineId {
    EthrexdbV6Direct,
    EthrexdbV6Buffered,
    Rocksdb,
    Mdbx,
    Redb,
}

impl EngineId {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EthrexdbV6Direct => "ethrexdb-v6-direct",
            Self::EthrexdbV6Buffered => "ethrexdb-v6-buffered",
            Self::Rocksdb => "rocksdb",
            Self::Mdbx => "mdbx",
            Self::Redb => "redb",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "ethrexdb-v6-direct" => Some(Self::EthrexdbV6Direct),
            "ethrexdb-v6-buffered" => Some(Self::EthrexdbV6Buffered),
            "rocksdb" => Some(Self::Rocksdb),
            "mdbx" => Some(Self::Mdbx),
            "redb" => Some(Self::Redb),
            _ => None,
        }
    }

    pub fn all() -> &'static [Self] {
        &[
            Self::EthrexdbV6Direct,
            Self::EthrexdbV6Buffered,
            Self::Rocksdb,
            Self::Mdbx,
            Self::Redb,
        ]
    }

    pub fn metadata(self) -> EngineMetadata {
        match self {
            Self::EthrexdbV6Direct => EngineMetadata {
                id: self.as_str().to_string(),
                display_name: "EthrexDB v6 (io_uring O_DIRECT)".to_string(),
                semantic_tier: "authenticated_mpt".to_string(),
                computes_state_root: true,
                language: "Rust".to_string(),
                storage_model: "CoW 4 KiB pages + inline Ethereum MPT + .lidx + .sflt Ribbon"
                    .to_string(),
                tuning_notes: "256 MiB warm budget (192 MiB S3-FIFO + 64 MiB HotRowCache), 16 MiB cold data cache + pin_upper_branches + resident .lidx/.sflt sidecars + IoUringDirectStore (O_DIRECT, QD=256, 4 workers) + multi_get_storage_direct"
                    .to_string(),
            },
            Self::EthrexdbV6Buffered => EngineMetadata {
                id: self.as_str().to_string(),
                display_name: "EthrexDB v6 (POSIX buffered)".to_string(),
                semantic_tier: "authenticated_mpt".to_string(),
                computes_state_root: true,
                language: "Rust".to_string(),
                storage_model: "CoW 4 KiB pages + inline Ethereum MPT + .lidx + .sflt Ribbon"
                    .to_string(),
                tuning_notes: "256 MiB warm budget (192 MiB S3-FIFO + 64 MiB HotRowCache), 16 MiB cold data cache + pin_upper_branches + resident .lidx/.sflt sidecars + PosixFileStore buffered I/O"
                    .to_string(),
            },
            Self::Rocksdb => EngineMetadata {
                id: self.as_str().to_string(),
                display_name: "RocksDB 0.24 (LZ4 + 10-bit Bloom)".to_string(),
                semantic_tier: "raw_kv".to_string(),
                computes_state_root: false,
                language: "C++".to_string(),
                storage_model: "LSM-tree (unauthenticated flat KV; no MPT)".to_string(),
                tuning_notes: "Separate accounts/storage CFs, LZ4 compression, 10-bit/key Bloom filter & SST index kept resident outside the 256 MiB warm / 16 MiB cold LRU data block cache (matching EthrexDB resident sidecars), get_pinned_cf + sorted batched_multi_get_cf, durable WAL sync per block"
                    .to_string(),
            },
            Self::Mdbx => EngineMetadata {
                id: self.as_str().to_string(),
                display_name: "MDBX (signet-libmdbx 0.8.3)".to_string(),
                semantic_tier: "raw_kv".to_string(),
                computes_state_root: false,
                language: "C".to_string(),
                storage_model: "Memory-mapped B+ tree (unauthenticated flat KV; no MPT)"
                    .to_string(),
                tuning_notes: "signet-libmdbx (fork of reth-libmdbx), separate accounts/storage DBIs, sorted WriteFlags::APPEND bulk load, Cow<[u8]> account reads and [u8; 32] storage value reads, default durable sync (no NO_SYNC); relies on OS page cache via mmap"
                    .to_string(),
            },
            Self::Redb => EngineMetadata {
                id: self.as_str().to_string(),
                display_name: "redb 5.0.1".to_string(),
                semantic_tier: "raw_kv".to_string(),
                computes_state_root: false,
                language: "Rust".to_string(),
                storage_model: "Pure-Rust CoW B-tree (unauthenticated flat KV; no MPT)".to_string(),
                tuning_notes: "Separate accounts/storage tables, sorted single-txn bulk load + CompactionMode::Balanced, 256 MiB warm / 16 MiB cold cache, AccessGuard reads, Durability::Immediate per block"
                    .to_string(),
            },
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EngineMetadata {
    pub id: String,
    pub display_name: String,
    pub semantic_tier: String,
    pub computes_state_root: bool,
    pub language: String,
    pub storage_model: String,
    pub tuning_notes: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoadResult {
    pub bulk_load_ms: f64,
    pub sidecars_ms: f64,
    pub total_load_ms: f64,
    pub keys_per_sec: f64,
    pub disk_bytes: u64,
    pub disk_allocated_bytes: u64,
    pub data_file_bytes: u64,
    pub sidecar_bytes: u64,
    pub bytes_per_key: f64,
    pub allocated_bytes_per_key: f64,
    pub peak_rss_mib: f64,
    pub os_write_bytes: u64,
    pub write_amplification: f64,
    pub state_root: Option<String>,
    pub self_verified_inline_merkle: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReadPhaseResult {
    pub warm_zipf_storage: OpLatencyStats,
    pub warm_zipf_accounts: OpLatencyStats,
    pub os_uniform_storage: OpLatencyStats,
    pub cold_uniform_storage: OpLatencyStats,
    pub cold_batch_storage: BatchLatencyStats,
    pub warm_missing_storage: OpLatencyStats,
    pub cold_missing_storage: OpLatencyStats,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WritePhaseResult {
    pub blocks: usize,
    pub account_updates: usize,
    pub slot_puts: usize,
    pub slot_deletes: usize,
    pub total_mutations: usize,
    pub logical_bytes: u64,
    pub total_ms: f64,
    pub blocks_per_sec: f64,
    pub mutations_per_sec: f64,
    pub mean_block_ms: f64,
    pub p50_block_ms: f64,
    pub p95_block_ms: f64,
    pub p99_block_ms: f64,
    pub os_write_bytes: u64,
    pub write_amplification: f64,
    pub disk_bytes_after: u64,
    pub disk_allocated_bytes_after: u64,
    pub peak_rss_mib: f64,
    pub post_write_reopen_verified: bool,
    pub final_state_root: Option<String>,
}

fn ethrexdb_paths(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    (
        dir.join("ethrexdb.dat"),
        dir.join("ethrexdb.dat.lidx"),
        dir.join("ethrexdb.dat.sflt"),
    )
}

fn ethrexdb_config(cache_bytes: usize, row_cache_bytes: usize, async_checkpoint: bool) -> Config {
    Config {
        cache_bytes,
        row_cache_bytes,
        pin_upper_branches: true,
        auto_checkpoint: false,
        async_checkpoint,
        ..Default::default()
    }
}

fn open_ethrexdb_store(path: &Path, direct_uring: bool) -> Arc<dyn PageStore> {
    if direct_uring {
        Arc::new(
            IoUringDirectStore::open(path, 256, 4)
                .expect("IoUringDirectStore::open failed on Linux"),
        )
    } else {
        Arc::new(PosixFileStore::open(path).expect("PosixFileStore::open failed"))
    }
}

fn create_ethrexdb_store(path: &Path, direct_uring: bool) -> Arc<dyn PageStore> {
    if direct_uring {
        Arc::new(
            IoUringDirectStore::create_new(path, 256, 4)
                .expect("IoUringDirectStore::create_new failed on Linux"),
        )
    } else {
        Arc::new(PosixFileStore::create_new(path).expect("PosixFileStore::create_new failed"))
    }
}

/// Pre-read a file completely into Linux OS page cache, propagating all I/O errors fail-closed.
fn warm_file_in_os_cache(path: &Path) -> io::Result<()> {
    let mut f = fs::File::open(path)?;
    let expected_len = f.metadata()?.len();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let mut read_total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        black_box(&buf[..n]);
        read_total = read_total.saturating_add(n as u64);
    }
    if read_total < expected_len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "short pre-read on {}: {read_total} < {expected_len}",
                path.display()
            ),
        ));
    }
    Ok(())
}

/// Pre-read every file in `dir` into Linux OS page cache, failing closed on any I/O error.
fn warm_os_page_cache(dir: &Path) -> io::Result<()> {
    fn walk(p: &Path, buf: &mut [u8]) -> io::Result<()> {
        let meta = fs::metadata(p)?;
        if meta.is_file() {
            let mut f = fs::File::open(p)?;
            loop {
                let n = f.read(buf)?;
                if n == 0 {
                    break;
                }
                black_box(&buf[..n]);
            }
        } else if meta.is_dir() {
            for entry in fs::read_dir(p)? {
                let entry = entry?;
                walk(&entry.path(), buf)?;
            }
        }
        Ok(())
    }
    let mut buf = vec![0u8; 1024 * 1024];
    walk(dir, &mut buf)
}

/// Compute full-byte Keccak-256 parity digest over captured storage results AFTER the timed loop.
fn hash_storage_results(results: &[Option<[u8; 32]>]) -> (String, usize, usize) {
    let mut hasher = ParityHasher::new();
    let mut hits = 0usize;
    let mut misses = 0usize;
    for r in results {
        match r {
            Some(bytes) => {
                hits += 1;
                hasher.update(Some(bytes));
            }
            None => {
                misses += 1;
                hasher.update(None);
            }
        }
    }
    (hasher.finish_hex(), hits, misses)
}

/// Pack comparable account fields (`nonce[8] || balance[32] || code_hash[32]` = 72 bytes).
#[inline]
fn pack_account_parity(nonce: u64, balance: &[u8; 32], code_hash: &[u8; 32]) -> [u8; 72] {
    let mut buf = [0u8; 72];
    buf[0..8].copy_from_slice(&nonce.to_be_bytes());
    buf[8..40].copy_from_slice(balance);
    buf[40..72].copy_from_slice(code_hash);
    buf
}

#[inline]
fn pack_account_kv_parity(bytes: &[u8]) -> [u8; 72] {
    assert_eq!(bytes.len(), ACCOUNT_VAL_LEN);
    let nonce = u64::from_be_bytes(bytes[0..8].try_into().unwrap());
    let balance: &[u8; 32] = bytes[8..40].try_into().unwrap();
    let code_hash: &[u8; 32] = bytes[72..104].try_into().unwrap();
    pack_account_parity(nonce, balance, code_hash)
}

fn hash_account_results(results: &[Option<[u8; 72]>]) -> (String, usize, usize) {
    let mut hasher = ParityHasher::new();
    let mut hits = 0usize;
    let mut misses = 0usize;
    for r in results {
        match r {
            Some(bytes) => {
                hits += 1;
                hasher.update(Some(bytes));
            }
            None => {
                misses += 1;
                hasher.update(None);
            }
        }
    }
    (hasher.finish_hex(), hits, misses)
}

pub fn run_load_phase(
    engine: EngineId,
    dir: &Path,
    fixture_path: &Path,
    layout: &ContractLayout,
) -> LoadResult {
    fs::create_dir_all(dir).expect("create engine dir");
    warm_file_in_os_cache(fixture_path).expect("warm sorted fixture into OS cache");

    let spec = layout.dataset_spec();
    let total_keys = (layout.num_accounts + layout.total_slots()) as f64;
    let shard_index = Arc::new(read_fixture_index(fixture_path).expect("read fixture index"));
    let fixture_arc = Arc::new(fixture_path.to_path_buf());
    let io_before = ProcIoSnapshot::read();

    match engine {
        EngineId::EthrexdbV6Direct | EngineId::EthrexdbV6Buffered => {
            let direct_uring = engine == EngineId::EthrexdbV6Direct;
            let (dat_path, lidx_path, sflt_path) = ethrexdb_paths(dir);

            let t0 = Instant::now();
            let store = create_ethrexdb_store(&dat_path, direct_uring);
            let bulk_cfg = BulkConfig {
                workers: std::thread::available_parallelism()
                    .map(|n| n.get().clamp(1, 16))
                    .unwrap_or(8),
                ..Default::default()
            };

            let (db, _stats, state_root) = Database::bulk_load_v6_sharded_parallel(
                store,
                ethrexdb_config(COLD_CACHE_BYTES, 0, false),
                1,
                GENESIS_BLOCK_HASH,
                None,
                bulk_cfg,
                &SHARD_RANGES_256,
                |shard_idx, _lo, _hi| {
                    let (offset, acct_count) = shard_index[shard_idx];
                    let mut reader =
                        FixtureShardReader::open_shard(&fixture_arc, offset, acct_count)
                            .map_err(|e| BulkError::Io(ethrexdb::IoError::Os(e)))?;
                    let mut accounts = Vec::with_capacity(acct_count as usize);
                    let mut slots_by_acct =
                        std::collections::HashMap::with_capacity(acct_count as usize);
                    let mut scratch = Vec::new();
                    while let Some((ah, kv_bytes)) = reader
                        .next_account(&mut scratch)
                        .map_err(|e| BulkError::Io(ethrexdb::IoError::Os(e)))?
                    {
                        accounts.push((ah, decode_account_kv(&kv_bytes)));
                        if !scratch.is_empty() {
                            slots_by_acct.insert(ah, std::mem::take(&mut scratch));
                        }
                    }
                    let acct_iter = accounts.into_iter().map(Ok::<_, BulkError>);
                    let open_slots = move |ah: AccountHash| {
                        let slots = slots_by_acct.get(&ah).cloned().unwrap_or_default();
                        Ok::<_, BulkError>(slots.into_iter().map(Ok::<_, BulkError>))
                    };
                    Ok::<_, BulkError>((acct_iter, open_slots))
                },
            )
            .expect("bulk_load_v6_sharded_parallel");
            let bulk_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let ts = Instant::now();
            db.build_leaf_directory().expect("build_leaf_directory");
            assert!(db.save_leaf_directory(&lidx_path).expect("save lidx"));
            db.build_storage_filter_ribbon(SFLT_BUDGET_BYTES, 8)
                .expect("build_storage_filter_ribbon");
            assert!(db.save_storage_filter(&sflt_path).expect("save sflt"));
            drop(db);
            let sidecars_ms = ts.elapsed().as_secs_f64() * 1000.0;
            let total_ms = bulk_ms + sidecars_ms;

            let io_after = ProcIoSnapshot::read();
            let mem = ProcMemSnapshot::read();

            // Post-load self-check: reopen on-disk image and verify inline Merkle root matches.
            let verify_db = Database::open(
                open_ethrexdb_store(&dat_path, direct_uring),
                ethrexdb_config(COLD_CACHE_BYTES, 0, false),
            )
            .expect("reopen ethrexdb for self-verification");
            let verified_root = verify_db
                .verify_inline_merkle_v2()
                .expect("verify_inline_merkle_v2");
            assert_eq!(
                verified_root, state_root,
                "reopened inline merkle root mismatch"
            );
            drop(verify_db);

            let dat_u = file_disk_usage(&dat_path).expect("stat ethrexdb.dat");
            let lidx_u = file_disk_usage(&lidx_path).expect("stat ethrexdb.dat.lidx");
            let sflt_u = file_disk_usage(&sflt_path).expect("stat ethrexdb.dat.sflt");
            let disk_bytes = dat_u.apparent_bytes + lidx_u.apparent_bytes + sflt_u.apparent_bytes;
            let disk_allocated_bytes =
                dat_u.allocated_bytes + lidx_u.allocated_bytes + sflt_u.allocated_bytes;
            let sidecar_bytes = lidx_u.apparent_bytes + sflt_u.apparent_bytes;
            let os_write_bytes = io_before.delta_write_bytes(io_after);

            LoadResult {
                bulk_load_ms: r2(bulk_ms),
                sidecars_ms: r2(sidecars_ms),
                total_load_ms: r2(total_ms),
                keys_per_sec: r1(total_keys / (total_ms / 1000.0)),
                disk_bytes,
                disk_allocated_bytes,
                data_file_bytes: dat_u.apparent_bytes,
                sidecar_bytes,
                bytes_per_key: r2(disk_bytes as f64 / total_keys),
                allocated_bytes_per_key: r2(disk_allocated_bytes as f64 / total_keys),
                peak_rss_mib: r2(mem.peak_rss_mib()),
                os_write_bytes,
                write_amplification: r2(os_write_bytes as f64 / spec.logical_total_bytes as f64),
                state_root: Some(h256_hex(state_root)),
                self_verified_inline_merkle: true,
            }
        }
        EngineId::Rocksdb => {
            let t0 = Instant::now();
            let db = open_rocksdb(dir, WARM_CACHE_BYTES, true);
            let cf_acct = db.cf_handle("accounts").unwrap();
            let cf_stor = db.cf_handle("storage").unwrap();
            let mut wopt = WriteOptions::default();
            wopt.disable_wal(true);

            let mut batch = WriteBatch::default();
            let mut pending = 0usize;
            let mut slots_buf = Vec::new();
            for &(offset, acct_count) in shard_index.iter() {
                let mut reader = FixtureShardReader::open_shard(fixture_path, offset, acct_count)
                    .expect("open fixture shard");
                while let Some((ah, kv_bytes)) = reader.next_account(&mut slots_buf).unwrap() {
                    batch.put_cf(&cf_acct, ah.0.0, kv_bytes);
                    pending += 1;
                    for &(sh, val) in &slots_buf {
                        let k = make_storage_kv_key(ah, sh);
                        batch.put_cf(&cf_stor, k, val.0);
                        pending += 1;
                    }
                    if pending >= 50_000 {
                        db.write_opt(batch, &wopt).expect("rocksdb batch");
                        batch = WriteBatch::default();
                        pending = 0;
                    }
                }
            }
            if pending > 0 {
                db.write_opt(batch, &wopt).expect("rocksdb tail");
            }

            db.flush_cf(&cf_acct).expect("flush acct");
            db.flush_cf(&cf_stor).expect("flush stor");
            db.compact_range_cf(&cf_acct, None::<&[u8]>, None::<&[u8]>);
            db.compact_range_cf(&cf_stor, None::<&[u8]>, None::<&[u8]>);
            db.flush_wal(true).expect("flush wal");
            drop(db);

            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let io_after = ProcIoSnapshot::read();
            let mem = ProcMemSnapshot::read();
            let usage: DiskUsage = dir_disk_usage(dir).expect("rocksdb dir_disk_usage");
            let os_write_bytes = io_before.delta_write_bytes(io_after);

            LoadResult {
                bulk_load_ms: r2(total_ms),
                sidecars_ms: 0.0,
                total_load_ms: r2(total_ms),
                keys_per_sec: r1(total_keys / (total_ms / 1000.0)),
                disk_bytes: usage.apparent_bytes,
                disk_allocated_bytes: usage.allocated_bytes,
                data_file_bytes: usage.apparent_bytes,
                sidecar_bytes: 0,
                bytes_per_key: r2(usage.apparent_bytes as f64 / total_keys),
                allocated_bytes_per_key: r2(usage.allocated_bytes as f64 / total_keys),
                peak_rss_mib: r2(mem.peak_rss_mib()),
                os_write_bytes,
                write_amplification: r2(os_write_bytes as f64 / spec.logical_total_bytes as f64),
                state_root: None,
                self_verified_inline_merkle: false,
            }
        }
        EngineId::Mdbx => {
            let t0 = Instant::now();
            let env = open_mdbx(dir);
            let txn = env.begin_rw_sync().expect("mdbx begin_rw");
            let acct_db = txn
                .create_db(Some("accounts"), DatabaseFlags::empty())
                .expect("mdbx accounts db");
            let stor_db = txn
                .create_db(Some("storage"), DatabaseFlags::empty())
                .expect("mdbx storage db");

            let mut slots_buf = Vec::new();
            for &(offset, acct_count) in shard_index.iter() {
                let mut reader = FixtureShardReader::open_shard(fixture_path, offset, acct_count)
                    .expect("open fixture shard");
                while let Some((ah, kv_bytes)) = reader.next_account(&mut slots_buf).unwrap() {
                    txn.put(acct_db, ah.0.0, kv_bytes, WriteFlags::APPEND)
                        .expect("mdbx put acct");
                    for &(sh, val) in &slots_buf {
                        let k = make_storage_kv_key(ah, sh);
                        txn.put(stor_db, k, val.0, WriteFlags::APPEND)
                            .expect("mdbx put stor");
                    }
                }
            }
            txn.commit().expect("mdbx commit");
            drop(env);

            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let io_after = ProcIoSnapshot::read();
            let mem = ProcMemSnapshot::read();
            let usage = dir_disk_usage(dir).expect("mdbx dir_disk_usage");
            let os_write_bytes = io_before.delta_write_bytes(io_after);

            LoadResult {
                bulk_load_ms: r2(total_ms),
                sidecars_ms: 0.0,
                total_load_ms: r2(total_ms),
                keys_per_sec: r1(total_keys / (total_ms / 1000.0)),
                disk_bytes: usage.apparent_bytes,
                disk_allocated_bytes: usage.allocated_bytes,
                data_file_bytes: usage.apparent_bytes,
                sidecar_bytes: 0,
                bytes_per_key: r2(usage.apparent_bytes as f64 / total_keys),
                allocated_bytes_per_key: r2(usage.allocated_bytes as f64 / total_keys),
                peak_rss_mib: r2(mem.peak_rss_mib()),
                os_write_bytes,
                write_amplification: r2(os_write_bytes as f64 / spec.logical_total_bytes as f64),
                state_root: None,
                self_verified_inline_merkle: false,
            }
        }
        EngineId::Redb => {
            let db_path = dir.join("state.redb");
            let t0 = Instant::now();
            let mut db = RedbDatabase::builder()
                .set_cache_size(WARM_CACHE_BYTES)
                .create(&db_path)
                .expect("redb create");
            {
                let write_txn = db.begin_write().expect("redb begin_write");
                {
                    let mut acct_tbl = write_txn.open_table(REDB_ACCOUNTS).expect("redb acct tbl");
                    let mut stor_tbl = write_txn.open_table(REDB_STORAGE).expect("redb stor tbl");
                    let mut slots_buf = Vec::new();
                    for &(offset, acct_count) in shard_index.iter() {
                        let mut reader =
                            FixtureShardReader::open_shard(fixture_path, offset, acct_count)
                                .expect("open fixture shard");
                        while let Some((ah, kv_bytes)) =
                            reader.next_account(&mut slots_buf).unwrap()
                        {
                            acct_tbl
                                .insert(ah.0.0.as_slice(), kv_bytes.as_slice())
                                .expect("redb insert acct");
                            for &(sh, val) in &slots_buf {
                                let k = make_storage_kv_key(ah, sh);
                                stor_tbl
                                    .insert(k.as_slice(), val.0.as_slice())
                                    .expect("redb insert stor");
                            }
                        }
                    }
                }
                write_txn.commit().expect("redb commit");
            }
            db.compact(CompactionMode::Balanced)
                .expect("redb compact failed");
            drop(db);

            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let io_after = ProcIoSnapshot::read();
            let mem = ProcMemSnapshot::read();
            let usage = dir_disk_usage(dir).expect("redb dir_disk_usage");
            let os_write_bytes = io_before.delta_write_bytes(io_after);

            LoadResult {
                bulk_load_ms: r2(total_ms),
                sidecars_ms: 0.0,
                total_load_ms: r2(total_ms),
                keys_per_sec: r1(total_keys / (total_ms / 1000.0)),
                disk_bytes: usage.apparent_bytes,
                disk_allocated_bytes: usage.allocated_bytes,
                data_file_bytes: usage.apparent_bytes,
                sidecar_bytes: 0,
                bytes_per_key: r2(usage.apparent_bytes as f64 / total_keys),
                allocated_bytes_per_key: r2(usage.allocated_bytes as f64 / total_keys),
                peak_rss_mib: r2(mem.peak_rss_mib()),
                os_write_bytes,
                write_amplification: r2(os_write_bytes as f64 / spec.logical_total_bytes as f64),
                state_root: None,
                self_verified_inline_merkle: false,
            }
        }
    }
}

pub fn run_read_subphase(
    engine: EngineId,
    dir: &Path,
    subphase: &str,
    queries: &QuerySuite,
) -> OpLatencyStats {
    match subphase {
        "warm_zipf_storage" => run_warm_zipf_storage(engine, dir, queries),
        "warm_zipf_accounts" => run_warm_zipf_accounts(engine, dir, queries),
        "os_uniform_storage" => run_os_uniform_storage(engine, dir, queries),
        "cold_uniform_storage" => run_cold_uniform_storage(engine, dir, queries),
        "warm_missing_storage" => run_warm_missing_storage(engine, dir, queries),
        "cold_missing_storage" => run_cold_missing_storage(engine, dir, queries),
        other => panic!("unknown single-op read subphase: {other}"),
    }
}

pub fn run_cold_batch_storage(
    engine: EngineId,
    dir: &Path,
    queries: &QuerySuite,
) -> BatchLatencyStats {
    let evict = evict_tree_page_cache(dir).expect("fail-closed OS page cache eviction");
    let res_pct = Some(evict.resident_pct_after());
    let batch_size = queries.cold_batches.first().map_or(0, Vec::len);
    let total_keys: usize = queries.cold_batches.iter().map(Vec::len).sum();
    let mut batch_samples_ns = Vec::with_capacity(queries.cold_batches.len());
    let mut captured: Vec<Option<[u8; 32]>> = Vec::with_capacity(total_keys);

    let total_ns = match engine {
        EngineId::EthrexdbV6Direct | EngineId::EthrexdbV6Buffered => {
            let db = open_ethrexdb_loaded(
                dir,
                engine == EngineId::EthrexdbV6Direct,
                COLD_CACHE_BYTES,
                0,
            );
            let snap = db.begin_read(At::Head).unwrap();
            let t_all = Instant::now();
            for batch in &queries.cold_batches {
                let t0 = Instant::now();
                let res = snap.multi_get_storage_direct(batch);
                batch_samples_ns.push(t0.elapsed().as_nanos() as u64);
                for item in res {
                    captured.push(item.unwrap());
                }
            }
            t_all.elapsed().as_nanos()
        }
        EngineId::Rocksdb => {
            let db = open_rocksdb(dir, COLD_CACHE_BYTES, false);
            let cf = db.cf_handle("storage").unwrap();
            let t_all = Instant::now();
            for batch in &queries.cold_batches {
                let mut order: Vec<(usize, [u8; 64])> = batch
                    .iter()
                    .enumerate()
                    .map(|(i, &(ah, sh))| (i, make_storage_kv_key(ah, sh)))
                    .collect();
                let t0 = Instant::now();
                order.sort_unstable_by_key(|a| a.1);
                let sorted_keys: Vec<&[u8]> = order.iter().map(|(_, k)| k.as_slice()).collect();
                let res = db.batched_multi_get_cf(&cf, sorted_keys.iter().copied(), true);
                let mut restored: Vec<Option<[u8; 32]>> = vec![None; batch.len()];
                for ((orig_idx, _), item) in order.iter().zip(res) {
                    if let Some(pin) = item.unwrap() {
                        restored[*orig_idx] = Some(pin.as_ref().try_into().unwrap());
                    }
                }
                batch_samples_ns.push(t0.elapsed().as_nanos() as u64);
                captured.extend(restored);
            }
            t_all.elapsed().as_nanos()
        }
        EngineId::Mdbx => {
            let env = open_mdbx(dir);
            let txn = env.begin_ro_sync().unwrap();
            let dbi = txn.open_db(Some("storage")).unwrap().dbi();
            let t_all = Instant::now();
            for batch in &queries.cold_batches {
                let mut results: Vec<Option<[u8; 32]>> = vec![None; batch.len()];
                let mut order: Vec<(usize, [u8; 64])> = batch
                    .iter()
                    .enumerate()
                    .map(|(i, &(ah, sh))| (i, make_storage_kv_key(ah, sh)))
                    .collect();
                let t0 = Instant::now();
                order.sort_unstable_by_key(|a| a.1);
                for (orig_idx, k) in &order {
                    results[*orig_idx] = txn.get::<[u8; 32]>(dbi, k).unwrap();
                }
                batch_samples_ns.push(t0.elapsed().as_nanos() as u64);
                captured.extend(results);
            }
            t_all.elapsed().as_nanos()
        }
        EngineId::Redb => {
            let db = RedbDatabase::builder()
                .set_cache_size(COLD_CACHE_BYTES)
                .open(dir.join("state.redb"))
                .unwrap();
            let txn = db.begin_read().unwrap();
            let tbl = txn.open_table(REDB_STORAGE).unwrap();
            let t_all = Instant::now();
            for batch in &queries.cold_batches {
                let mut results: Vec<Option<[u8; 32]>> = vec![None; batch.len()];
                let mut order: Vec<(usize, [u8; 64])> = batch
                    .iter()
                    .enumerate()
                    .map(|(i, &(ah, sh))| (i, make_storage_kv_key(ah, sh)))
                    .collect();
                let t0 = Instant::now();
                order.sort_unstable_by_key(|a| a.1);
                for (orig_idx, k) in &order {
                    results[*orig_idx] = tbl
                        .get(k.as_slice())
                        .unwrap()
                        .map(|g| g.value().try_into().unwrap());
                }
                batch_samples_ns.push(t0.elapsed().as_nanos() as u64);
                captured.extend(results);
            }
            t_all.elapsed().as_nanos()
        }
    };

    let rss = ProcMemSnapshot::read().peak_rss_mib();
    // Parity Keccak-256 hashing happens strictly AFTER the timed interval!
    let (checksum, hits, misses) = hash_storage_results(&captured);
    summarize_batch_latencies_ns(
        batch_samples_ns,
        batch_size,
        total_ns,
        total_keys,
        checksum,
        hits,
        misses,
        rss,
        res_pct,
    )
}

fn open_ethrexdb_loaded(
    dir: &Path,
    direct_uring: bool,
    cache_bytes: usize,
    row_cache_bytes: usize,
) -> Database {
    let (dat_path, lidx_path, sflt_path) = ethrexdb_paths(dir);
    let store = open_ethrexdb_store(&dat_path, direct_uring);
    let db = Database::open(store, ethrexdb_config(cache_bytes, row_cache_bytes, false))
        .expect("ethrexdb open");
    assert!(
        db.load_leaf_directory(&lidx_path)
            .expect("load lidx")
            .is_some(),
        "lidx sidecar must load"
    );
    assert!(
        db.load_storage_filter(&sflt_path)
            .expect("load sflt")
            .is_some(),
        "sflt sidecar must load"
    );
    db
}

fn run_warm_zipf_storage(engine: EngineId, dir: &Path, queries: &QuerySuite) -> OpLatencyStats {
    let ops = queries.warm_zipf_storage.len();
    let mut samples = Vec::with_capacity(ops);
    let mut captured: Vec<Option<[u8; 32]>> = Vec::with_capacity(ops);

    let total_ns = match engine {
        EngineId::EthrexdbV6Direct | EngineId::EthrexdbV6Buffered => {
            let db = open_ethrexdb_loaded(
                dir,
                engine == EngineId::EthrexdbV6Direct,
                192 * 1024 * 1024,
                64 * 1024 * 1024,
            );
            let snap = db.begin_read(At::Head).unwrap();
            for &(ah, sh) in &queries.warm_zipf_storage_warmup {
                black_box(snap.get_storage_direct(ah, sh).unwrap());
            }
            let t_all = Instant::now();
            for &(ah, sh) in &queries.warm_zipf_storage {
                let t0 = Instant::now();
                let v = snap.get_storage_direct(ah, sh).unwrap();
                samples.push(t0.elapsed().as_nanos() as u64);
                captured.push(v);
            }
            t_all.elapsed().as_nanos()
        }
        EngineId::Rocksdb => {
            let db = open_rocksdb(dir, WARM_CACHE_BYTES, false);
            let cf = db.cf_handle("storage").unwrap();
            for &(ah, sh) in &queries.warm_zipf_storage_warmup {
                let k = make_storage_kv_key(ah, sh);
                black_box(db.get_pinned_cf(&cf, k).unwrap());
            }
            let t_all = Instant::now();
            for &(ah, sh) in &queries.warm_zipf_storage {
                let k = make_storage_kv_key(ah, sh);
                let t0 = Instant::now();
                let v = db.get_pinned_cf(&cf, k).unwrap();
                samples.push(t0.elapsed().as_nanos() as u64);
                captured.push(v.map(|p| p.as_ref().try_into().unwrap()));
            }
            t_all.elapsed().as_nanos()
        }
        EngineId::Mdbx => {
            let env = open_mdbx(dir);
            let txn = env.begin_ro_sync().unwrap();
            let dbi = txn.open_db(Some("storage")).unwrap().dbi();
            for &(ah, sh) in &queries.warm_zipf_storage_warmup {
                let k = make_storage_kv_key(ah, sh);
                black_box(txn.get::<[u8; 32]>(dbi, &k).unwrap());
            }
            let t_all = Instant::now();
            for &(ah, sh) in &queries.warm_zipf_storage {
                let k = make_storage_kv_key(ah, sh);
                let t0 = Instant::now();
                let v: Option<[u8; 32]> = txn.get(dbi, &k).unwrap();
                samples.push(t0.elapsed().as_nanos() as u64);
                captured.push(v);
            }
            t_all.elapsed().as_nanos()
        }
        EngineId::Redb => {
            let db = RedbDatabase::builder()
                .set_cache_size(WARM_CACHE_BYTES)
                .open(dir.join("state.redb"))
                .unwrap();
            let txn = db.begin_read().unwrap();
            let tbl = txn.open_table(REDB_STORAGE).unwrap();
            for &(ah, sh) in &queries.warm_zipf_storage_warmup {
                let k = make_storage_kv_key(ah, sh);
                black_box(tbl.get(k.as_slice()).unwrap());
            }
            let t_all = Instant::now();
            for &(ah, sh) in &queries.warm_zipf_storage {
                let k = make_storage_kv_key(ah, sh);
                let t0 = Instant::now();
                let v = tbl.get(k.as_slice()).unwrap();
                samples.push(t0.elapsed().as_nanos() as u64);
                captured.push(v.map(|g| g.value().try_into().unwrap()));
            }
            t_all.elapsed().as_nanos()
        }
    };

    let rss = ProcMemSnapshot::read().peak_rss_mib();
    let (checksum, hits, misses) = hash_storage_results(&captured);
    summarize_latencies_ns(samples, total_ns, ops, checksum, hits, misses, rss, None)
}

fn run_warm_zipf_accounts(engine: EngineId, dir: &Path, queries: &QuerySuite) -> OpLatencyStats {
    let ops = queries.warm_zipf_accounts.len();
    let mut samples = Vec::with_capacity(ops);
    let mut captured: Vec<Option<[u8; 72]>> = Vec::with_capacity(ops);

    let total_ns = match engine {
        EngineId::EthrexdbV6Direct | EngineId::EthrexdbV6Buffered => {
            let db = open_ethrexdb_loaded(
                dir,
                engine == EngineId::EthrexdbV6Direct,
                192 * 1024 * 1024,
                64 * 1024 * 1024,
            );
            let snap = db.begin_read(At::Head).unwrap();
            for &ah in &queries.warm_zipf_accounts_warmup {
                black_box(snap.get_account_direct(ah).unwrap());
            }
            let t_all = Instant::now();
            for &ah in &queries.warm_zipf_accounts {
                let t0 = Instant::now();
                let v = snap.get_account_direct(ah).unwrap();
                samples.push(t0.elapsed().as_nanos() as u64);
                captured.push(
                    v.map(|st| pack_account_parity(st.nonce, &st.balance.0, &st.code_hash.0)),
                );
            }
            t_all.elapsed().as_nanos()
        }
        EngineId::Rocksdb => {
            let db = open_rocksdb(dir, WARM_CACHE_BYTES, false);
            let cf = db.cf_handle("accounts").unwrap();
            for &ah in &queries.warm_zipf_accounts_warmup {
                black_box(db.get_pinned_cf(&cf, ah.0.0).unwrap());
            }
            let t_all = Instant::now();
            for &ah in &queries.warm_zipf_accounts {
                let t0 = Instant::now();
                let v = db.get_pinned_cf(&cf, ah.0.0).unwrap();
                samples.push(t0.elapsed().as_nanos() as u64);
                captured.push(v.map(|p| pack_account_kv_parity(p.as_ref())));
            }
            t_all.elapsed().as_nanos()
        }
        EngineId::Mdbx => {
            let env = open_mdbx(dir);
            let txn = env.begin_ro_sync().unwrap();
            let dbi = txn.open_db(Some("accounts")).unwrap().dbi();
            for &ah in &queries.warm_zipf_accounts_warmup {
                black_box(txn.get::<Cow<'_, [u8]>>(dbi, &ah.0.0).unwrap());
            }
            let t_all = Instant::now();
            for &ah in &queries.warm_zipf_accounts {
                let t0 = Instant::now();
                let v: Option<Cow<'_, [u8]>> = txn.get(dbi, &ah.0.0).unwrap();
                samples.push(t0.elapsed().as_nanos() as u64);
                captured.push(v.map(|b| pack_account_kv_parity(b.as_ref())));
            }
            t_all.elapsed().as_nanos()
        }
        EngineId::Redb => {
            let db = RedbDatabase::builder()
                .set_cache_size(WARM_CACHE_BYTES)
                .open(dir.join("state.redb"))
                .unwrap();
            let txn = db.begin_read().unwrap();
            let tbl = txn.open_table(REDB_ACCOUNTS).unwrap();
            for &ah in &queries.warm_zipf_accounts_warmup {
                black_box(tbl.get(ah.0.0.as_slice()).unwrap());
            }
            let t_all = Instant::now();
            for &ah in &queries.warm_zipf_accounts {
                let t0 = Instant::now();
                let v = tbl.get(ah.0.0.as_slice()).unwrap();
                samples.push(t0.elapsed().as_nanos() as u64);
                captured.push(v.map(|g| pack_account_kv_parity(g.value())));
            }
            t_all.elapsed().as_nanos()
        }
    };

    let rss = ProcMemSnapshot::read().peak_rss_mib();
    let (checksum, hits, misses) = hash_account_results(&captured);
    summarize_latencies_ns(samples, total_ns, ops, checksum, hits, misses, rss, None)
}

fn run_storage_scan_impl(
    engine: EngineId,
    dir: &Path,
    keys: &[(AccountHash, SlotHash)],
    cache_bytes: usize,
    res_pct: Option<f64>,
) -> OpLatencyStats {
    let ops = keys.len();
    let mut samples = Vec::with_capacity(ops);
    let mut captured: Vec<Option<[u8; 32]>> = Vec::with_capacity(ops);

    let total_ns = match engine {
        EngineId::EthrexdbV6Direct | EngineId::EthrexdbV6Buffered => {
            let db =
                open_ethrexdb_loaded(dir, engine == EngineId::EthrexdbV6Direct, cache_bytes, 0);
            let snap = db.begin_read(At::Head).unwrap();
            let t_all = Instant::now();
            for &(ah, sh) in keys {
                let t0 = Instant::now();
                let v = snap.get_storage_direct(ah, sh).unwrap();
                samples.push(t0.elapsed().as_nanos() as u64);
                captured.push(v);
            }
            t_all.elapsed().as_nanos()
        }
        EngineId::Rocksdb => {
            let db = open_rocksdb(dir, cache_bytes, false);
            let cf = db.cf_handle("storage").unwrap();
            let t_all = Instant::now();
            for &(ah, sh) in keys {
                let k = make_storage_kv_key(ah, sh);
                let t0 = Instant::now();
                let v = db.get_pinned_cf(&cf, k).unwrap();
                samples.push(t0.elapsed().as_nanos() as u64);
                captured.push(v.map(|p| p.as_ref().try_into().unwrap()));
            }
            t_all.elapsed().as_nanos()
        }
        EngineId::Mdbx => {
            let env = open_mdbx(dir);
            let txn = env.begin_ro_sync().unwrap();
            let dbi = txn.open_db(Some("storage")).unwrap().dbi();
            let t_all = Instant::now();
            for &(ah, sh) in keys {
                let k = make_storage_kv_key(ah, sh);
                let t0 = Instant::now();
                let v: Option<[u8; 32]> = txn.get(dbi, &k).unwrap();
                samples.push(t0.elapsed().as_nanos() as u64);
                captured.push(v);
            }
            t_all.elapsed().as_nanos()
        }
        EngineId::Redb => {
            let db = RedbDatabase::builder()
                .set_cache_size(cache_bytes)
                .open(dir.join("state.redb"))
                .unwrap();
            let txn = db.begin_read().unwrap();
            let tbl = txn.open_table(REDB_STORAGE).unwrap();
            let t_all = Instant::now();
            for &(ah, sh) in keys {
                let k = make_storage_kv_key(ah, sh);
                let t0 = Instant::now();
                let v = tbl.get(k.as_slice()).unwrap();
                samples.push(t0.elapsed().as_nanos() as u64);
                captured.push(v.map(|g| g.value().try_into().unwrap()));
            }
            t_all.elapsed().as_nanos()
        }
    };

    let rss = ProcMemSnapshot::read().peak_rss_mib();
    let (checksum, hits, misses) = hash_storage_results(&captured);
    summarize_latencies_ns(samples, total_ns, ops, checksum, hits, misses, rss, res_pct)
}

fn run_os_uniform_storage(engine: EngineId, dir: &Path, queries: &QuerySuite) -> OpLatencyStats {
    warm_os_page_cache(dir).expect("warm OS page cache");
    run_storage_scan_impl(
        engine,
        dir,
        &queries.os_uniform_storage,
        COLD_CACHE_BYTES,
        None,
    )
}

fn run_cold_uniform_storage(engine: EngineId, dir: &Path, queries: &QuerySuite) -> OpLatencyStats {
    let evict = evict_tree_page_cache(dir).expect("fail-closed OS page cache eviction");
    run_storage_scan_impl(
        engine,
        dir,
        &queries.cold_uniform_storage,
        COLD_CACHE_BYTES,
        Some(evict.resident_pct_after()),
    )
}

fn run_warm_missing_storage(engine: EngineId, dir: &Path, queries: &QuerySuite) -> OpLatencyStats {
    warm_os_page_cache(dir).expect("warm OS page cache");
    run_storage_scan_impl(
        engine,
        dir,
        &queries.warm_missing_storage,
        WARM_CACHE_BYTES,
        None,
    )
}

fn run_cold_missing_storage(engine: EngineId, dir: &Path, queries: &QuerySuite) -> OpLatencyStats {
    let evict = evict_tree_page_cache(dir).expect("fail-closed OS page cache eviction");
    run_storage_scan_impl(
        engine,
        dir,
        &queries.cold_missing_storage,
        COLD_CACHE_BYTES,
        Some(evict.resident_pct_after()),
    )
}

pub fn run_write_phase(engine: EngineId, dir: &Path, blocks: &[BlockMutation]) -> WritePhaseResult {
    let account_updates: usize = blocks.iter().map(|b| b.account_updates.len()).sum();
    let slot_puts: usize = blocks.iter().map(|b| b.slot_puts).sum();
    let slot_deletes: usize = blocks.iter().map(|b| b.slot_deletes).sum();
    let total_mutations = account_updates + slot_puts + slot_deletes;
    let logical_bytes: u64 = blocks.iter().map(|b| b.logical_bytes).sum();
    let mut block_ms_samples = Vec::with_capacity(blocks.len());
    let io_before = ProcIoSnapshot::read();

    let (total_ms, final_state_root) = match engine {
        EngineId::EthrexdbV6Direct | EngineId::EthrexdbV6Buffered => {
            let db = open_ethrexdb_loaded(
                dir,
                engine == EngineId::EthrexdbV6Direct,
                192 * 1024 * 1024,
                64 * 1024 * 1024,
            );
            let mut parent = BlockId {
                number: 1,
                hash: GENESIS_BLOCK_HASH,
                state_root: db.state_root(),
            };
            let t_all = Instant::now();
            for blk in blocks {
                let t0 = Instant::now();
                let accounts = blk
                    .account_updates
                    .iter()
                    .map(|&(ah, st)| (ah, Some(st)))
                    .collect();
                let storage = blk.storage_updates.clone();
                let receipt = db
                    .commit_flat_v2(FlatBlockUpdate {
                        parent,
                        block_number: blk.block_number,
                        block_hash: blk.block_hash,
                        accounts,
                        storage,
                        wiped_storages: Vec::new(),
                    })
                    .expect("ethrexdb commit_flat_v2");
                db.checkpoint_through(blk.block_hash)
                    .expect("ethrexdb checkpoint_through");
                block_ms_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
                parent = BlockId {
                    number: blk.block_number,
                    hash: blk.block_hash,
                    state_root: receipt.state_root,
                };
            }
            let ms = t_all.elapsed().as_secs_f64() * 1000.0;
            let root = h256_hex(parent.state_root);
            drop(db);
            (ms, Some(root))
        }
        EngineId::Rocksdb => {
            let db = open_rocksdb(dir, WARM_CACHE_BYTES, false);
            let cf_acct = db.cf_handle("accounts").unwrap();
            let cf_stor = db.cf_handle("storage").unwrap();
            let mut wopt = WriteOptions::default();
            wopt.set_sync(true);

            let t_all = Instant::now();
            for blk in blocks {
                let t0 = Instant::now();
                let mut batch = WriteBatch::default();
                for &(ah, st) in &blk.account_updates {
                    batch.put_cf(&cf_acct, ah.0.0, encode_account_kv(&st));
                }
                for (ah, slots) in &blk.storage_updates {
                    for &(sh, val_opt) in slots {
                        let k = make_storage_kv_key(*ah, sh);
                        match val_opt {
                            Some(v) => batch.put_cf(&cf_stor, k, v.0),
                            None => batch.delete_cf(&cf_stor, k),
                        }
                    }
                }
                db.write_opt(batch, &wopt).expect("rocksdb sync commit");
                block_ms_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let ms = t_all.elapsed().as_secs_f64() * 1000.0;
            db.flush_cf(&cf_acct)
                .expect("rocksdb post-write flush_cf accounts");
            db.flush_cf(&cf_stor)
                .expect("rocksdb post-write flush_cf storage");
            drop(db);
            (ms, None)
        }
        EngineId::Mdbx => {
            let env = open_mdbx(dir);
            let t_all = Instant::now();
            for blk in blocks {
                let t0 = Instant::now();
                let txn = env.begin_rw_sync().expect("mdbx begin_rw");
                let acct_db = txn.open_db(Some("accounts")).unwrap();
                let stor_db = txn.open_db(Some("storage")).unwrap();
                for &(ah, st) in &blk.account_updates {
                    txn.put(acct_db, ah.0.0, encode_account_kv(&st), WriteFlags::empty())
                        .expect("mdbx put acct");
                }
                for (ah, slots) in &blk.storage_updates {
                    for &(sh, val_opt) in slots {
                        let k = make_storage_kv_key(*ah, sh);
                        match val_opt {
                            Some(v) => txn
                                .put(stor_db, k, v.0, WriteFlags::empty())
                                .expect("mdbx put stor"),
                            None => match txn.del(stor_db, k, None) {
                                Ok(_) | Err(MdbxError::NotFound) => {}
                                Err(e) => panic!("mdbx del failed unexpectedly: {e}"),
                            },
                        }
                    }
                }
                txn.commit().expect("mdbx durable commit");
                block_ms_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let ms = t_all.elapsed().as_secs_f64() * 1000.0;
            drop(env);
            (ms, None)
        }
        EngineId::Redb => {
            let db = RedbDatabase::builder()
                .set_cache_size(WARM_CACHE_BYTES)
                .open(dir.join("state.redb"))
                .unwrap();
            let t_all = Instant::now();
            for blk in blocks {
                let t0 = Instant::now();
                let write_txn = db.begin_write().expect("redb begin_write");
                {
                    let mut acct_tbl = write_txn.open_table(REDB_ACCOUNTS).unwrap();
                    for &(ah, st) in &blk.account_updates {
                        let val = encode_account_kv(&st);
                        acct_tbl.insert(ah.0.0.as_slice(), val.as_slice()).unwrap();
                    }
                }
                {
                    let mut stor_tbl = write_txn.open_table(REDB_STORAGE).unwrap();
                    for (ah, slots) in &blk.storage_updates {
                        for &(sh, val_opt) in slots {
                            let k = make_storage_kv_key(*ah, sh);
                            match val_opt {
                                Some(v) => {
                                    stor_tbl.insert(k.as_slice(), v.0.as_slice()).unwrap();
                                }
                                None => {
                                    let _ = stor_tbl.remove(k.as_slice()).expect("redb remove");
                                }
                            }
                        }
                    }
                }
                write_txn.commit().expect("redb durable commit");
                block_ms_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let ms = t_all.elapsed().as_secs_f64() * 1000.0;
            drop(db);
            (ms, None)
        }
    };

    let io_after = ProcIoSnapshot::read();
    let mem = ProcMemSnapshot::read();
    let os_write_bytes = io_before.delta_write_bytes(io_after);
    let usage = dir_disk_usage(dir).expect("post-write dir_disk_usage");

    // Reopen EVERY engine cleanly and verify final durable values of all touched accounts & slots!
    verify_post_write_touched_keys(engine, dir, blocks, final_state_root.as_deref());

    block_ms_samples.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| -> f64 {
        if block_ms_samples.is_empty() {
            return 0.0;
        }
        let idx = ((p / 100.0) * ((block_ms_samples.len() - 1) as f64)).round() as usize;
        block_ms_samples[idx.min(block_ms_samples.len() - 1)]
    };
    let mean_block_ms = if block_ms_samples.is_empty() {
        0.0
    } else {
        block_ms_samples.iter().sum::<f64>() / block_ms_samples.len() as f64
    };
    let secs = total_ms / 1000.0;

    WritePhaseResult {
        blocks: blocks.len(),
        account_updates,
        slot_puts,
        slot_deletes,
        total_mutations,
        logical_bytes,
        total_ms: r2(total_ms),
        blocks_per_sec: r2(blocks.len() as f64 / secs.max(1e-9)),
        mutations_per_sec: r1(total_mutations as f64 / secs.max(1e-9)),
        mean_block_ms: r3(mean_block_ms),
        p50_block_ms: r3(pct(50.0)),
        p95_block_ms: r3(pct(95.0)),
        p99_block_ms: r3(pct(99.0)),
        os_write_bytes,
        write_amplification: r2(os_write_bytes as f64 / logical_bytes.max(1) as f64),
        disk_bytes_after: usage.apparent_bytes,
        disk_allocated_bytes_after: usage.allocated_bytes,
        peak_rss_mib: r2(mem.peak_rss_mib()),
        post_write_reopen_verified: true,
        final_state_root,
    }
}

/// Reopen the closed database and verify final durable values of every touched account and slot
/// across all `blocks` (plus `verify_inline_merkle_v2` on EthrexDB).
fn verify_post_write_touched_keys(
    engine: EngineId,
    dir: &Path,
    blocks: &[BlockMutation],
    expected_root_hex: Option<&str>,
) {
    let mut final_accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut final_slots: BTreeMap<(AccountHash, SlotHash), Option<U256>> = BTreeMap::new();
    for blk in blocks {
        for &(ah, st) in &blk.account_updates {
            final_accts.insert(ah, st);
        }
        for (ah, slots) in &blk.storage_updates {
            for &(sh, val_opt) in slots {
                final_slots.insert((*ah, sh), val_opt);
            }
        }
    }

    match engine {
        EngineId::EthrexdbV6Direct | EngineId::EthrexdbV6Buffered => {
            let (dat_path, _, _) = ethrexdb_paths(dir);
            let db = Database::open(
                open_ethrexdb_store(&dat_path, engine == EngineId::EthrexdbV6Direct),
                ethrexdb_config(COLD_CACHE_BYTES, 0, false),
            )
            .expect("reopen ethrexdb post-write");
            let verified_root = db
                .verify_inline_merkle_v2()
                .expect("post-write verify_inline_merkle_v2");
            if let Some(exp) = expected_root_hex {
                assert_eq!(
                    h256_hex(verified_root),
                    exp,
                    "post-write state_root mismatch"
                );
            }
            let snap = db.begin_read(At::Head).unwrap();
            for (&ah, exp) in &final_accts {
                let got = snap
                    .get_account_direct(ah)
                    .unwrap()
                    .expect("missing mutated account");
                assert_eq!(got.nonce, exp.nonce);
                assert_eq!(got.balance, exp.balance);
                assert_eq!(got.code_hash, exp.code_hash);
            }
            for (&(ah, sh), exp_opt) in &final_slots {
                let got = snap.get_storage_direct(ah, sh).unwrap();
                assert_eq!(got, exp_opt.map(|v| v.0));
            }
        }
        EngineId::Rocksdb => {
            let db = open_rocksdb(dir, COLD_CACHE_BYTES, false);
            let cf_acct = db.cf_handle("accounts").unwrap();
            let cf_stor = db.cf_handle("storage").unwrap();
            for (&ah, exp) in &final_accts {
                let got = db
                    .get_pinned_cf(&cf_acct, ah.0.0)
                    .unwrap()
                    .expect("rocksdb missing acct");
                assert_eq!(got.as_ref(), encode_account_kv(exp).as_slice());
            }
            for (&(ah, sh), exp_opt) in &final_slots {
                let k = make_storage_kv_key(ah, sh);
                let got = db.get_pinned_cf(&cf_stor, k).unwrap();
                assert_eq!(got.as_deref(), exp_opt.as_ref().map(|v| v.0.as_slice()));
            }
        }
        EngineId::Mdbx => {
            let env = open_mdbx(dir);
            let txn = env.begin_ro_sync().unwrap();
            let acct_dbi = txn.open_db(Some("accounts")).unwrap().dbi();
            let stor_dbi = txn.open_db(Some("storage")).unwrap().dbi();
            for (&ah, exp) in &final_accts {
                let got: Cow<'_, [u8]> = txn
                    .get(acct_dbi, &ah.0.0)
                    .unwrap()
                    .expect("mdbx missing acct");
                assert_eq!(got.as_ref(), encode_account_kv(exp).as_slice());
            }
            for (&(ah, sh), exp_opt) in &final_slots {
                let k = make_storage_kv_key(ah, sh);
                let got: Option<[u8; 32]> = txn.get(stor_dbi, &k).unwrap();
                assert_eq!(got, exp_opt.map(|v| v.0));
            }
        }
        EngineId::Redb => {
            let db = RedbDatabase::builder()
                .set_cache_size(COLD_CACHE_BYTES)
                .open(dir.join("state.redb"))
                .unwrap();
            let txn = db.begin_read().unwrap();
            let acct_tbl = txn.open_table(REDB_ACCOUNTS).unwrap();
            let stor_tbl = txn.open_table(REDB_STORAGE).unwrap();
            for (&ah, exp) in &final_accts {
                let got = acct_tbl
                    .get(ah.0.0.as_slice())
                    .unwrap()
                    .expect("redb missing acct");
                assert_eq!(got.value(), encode_account_kv(exp).as_slice());
            }
            for (&(ah, sh), exp_opt) in &final_slots {
                let k = make_storage_kv_key(ah, sh);
                let got = stor_tbl.get(k.as_slice()).unwrap();
                assert_eq!(
                    got.as_ref().map(|g| g.value()),
                    exp_opt.as_ref().map(|v| v.0.as_slice())
                );
            }
        }
    }
}

fn open_rocksdb(dir: &Path, block_cache_bytes: usize, create: bool) -> DB {
    let mut db_opts = Options::default();
    db_opts.create_if_missing(create);
    db_opts.create_missing_column_families(create);
    db_opts.set_compression_type(DBCompressionType::Lz4);
    db_opts.set_max_background_jobs(8);
    db_opts.set_write_buffer_size(64 * 1024 * 1024);

    let cache = Cache::new_lru_cache(block_cache_bytes);
    let make_cf_opts = || {
        let mut cf_opts = Options::default();
        cf_opts.set_compression_type(DBCompressionType::Lz4);
        let mut bbt = BlockBasedOptions::default();
        bbt.set_block_cache(&cache);
        bbt.set_bloom_filter(10.0, false);
        bbt.set_cache_index_and_filter_blocks(false);
        cf_opts.set_block_based_table_factory(&bbt);
        cf_opts
    };

    let cfs = vec![
        ColumnFamilyDescriptor::new("default", make_cf_opts()),
        ColumnFamilyDescriptor::new("accounts", make_cf_opts()),
        ColumnFamilyDescriptor::new("storage", make_cf_opts()),
    ];
    DB::open_cf_descriptors(&db_opts, dir, cfs).expect("rocksdb open_cf_descriptors")
}

fn open_mdbx(dir: &Path) -> Environment {
    Environment::builder()
        .set_max_dbs(4)
        .set_geometry(Geometry {
            size: Some(0..(8 * 1024 * 1024 * 1024)),
            growth_step: Some(64 * 1024 * 1024),
            ..Default::default()
        })
        .open(dir)
        .expect("mdbx open")
}

fn h256_hex(h: H256) -> String {
    let mut s = String::with_capacity(66);
    s.push_str("0x");
    for b in h.0 {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn r1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}
fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
fn r3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}
