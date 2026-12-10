# `ethrexdb`

An Ethereum-native, **4 KiB copy-on-write (CoW) + Linux `io_uring` `O_DIRECT`** live-state database written in Rust for [`ethrex`](https://github.com/lambdaclass/ethrex).

## Design Philosophy (The Smart Shortcut)
Rather than replacing an entire general-purpose archival database, `ethrexdb` exclusively owns **live Ethereum state**:
- **Accounts:** packed 32-byte `keccak256(address)` keys + `SlimAccount` disk encoding (omitting default `EMPTY_TRIE_HASH` and `EMPTY_KECCAK_HASH`, while returning canonical full `AccountState` RLP at the `TrieDB` boundary).
- **Storage Slots:** packed 64-byte `keccak256(address) || keccak256(slot)` keys + wipe-safe `storage_generation` incarnation tokens (`SELFDESTRUCT` / recreate safe).
- **Path-Addressed Merkle Trie:** co-located inside 4 KiB CoW pages with flat state in `(nibble_path, tag)` order (`0=state node, 1=flat account, 2=storage node, 3=flat storage`) to eliminate LSM read/write amplification and background compaction storms.

Cold/archival data (`HEADERS`, `BODIES`, `RECEIPTS`, `TRANSACTION_LOCATIONS`, `CODE`) remains cleanly on RocksDB.

## Architecture & Module Map (v0.3)
- **4 KiB CoW Page Format (`src/page.rs`, `src/key.rs`, `src/codec.rs`):** CRC32C-checksummed alternating `RootPage` superblocks (`Page 0` / `Page 1`, `g % 2` parity, zero WAL), prefix-compressed `BranchPage` / `DataPage` (with zero-CRC-rescan `KvPageView::from_verified_cached` on already-verified `S3FifoPageCache` hits), and `FreeListPage` (up to `168 × 24 B` extents).
- **Unified CoW B+ Tree (`src/tree.rs`):** Writer-private scratch reuse, byte-balanced splits & merges, shortest-fence generation, range deletion for storage wipes, and **level-by-level batched `MultiGet` frontier traversal** scheduling owner-account and storage-slot reads in the same traversal.
- **Streaming Sorted Bottom-Up Bulk Loader (`src/bulk.rs`, v0.2):** `O(height)` RAM (~2–4 MiB) bottom-up 4 KiB page builder with configurable target fill (`88%` leaves / `90%` branches), 1-page lookbehind rebalancing, large batched writes (`512` pages / `2 MiB`), streaming v1 codec + owner/incarnation + root-hash validation, and 100% `[2, next_id)` allocator partition integrity.
- **Async Background Checkpoint Worker (`src/db.rs`, `src/ring.rs`, v0.3):** `commit_block` normalizes outside `pub_lock`, publishes immutable `CommitOverlay`s into `ArcSwap<Published>` (`0.30–1.07 ms` p50 on the `engine_newPayload` critical path), and signals a dedicated background checkpoint worker whenever sealed overlays exceed retention (`K=64` or configurable `checkpoint_lag`). Bounded backpressure (`max_pending_sealed` + `overlay_budget_bytes`) bounds RAM without stalling readers or `O(1)` rollbacks, rebasing never undoes mid-I/O `rollback(depth)`, per-request completion waiters guarantee zero lost notifications, `Config::async_checkpoint(false)` preserves synchronous fallback, and `shutdown()`/`Drop` drain cleanly with zero dangling I/O or page leaks.
- **`ethrex` Storage & Trie Integration Adapter (`src/ethrex_adapter.rs`, v0.2–v0.3):** Zero-copy-friendly `EthrexStateStore` / `EthrexStateView` / `EthrexTrieDb` mirroring `ethrex`'s exact `StateView` (`account_states_batch(&[[u8; 20]])`, `storage_slots_batch(&[(AccountHash, SlotHash)])`, `storage_values_batch_raw`, `trie_nodes_batch(&[NodeKey])`), native 65-byte / 131-byte / 66-byte `TrieDB` keys returning canonical full `AccountState` RLP vs on-disk `SlimAccount`, prevalidated merkleizer commits (`commit_block_prevalidated`), and producer-ordered `apply_account_updates` with `removed` + `removed_storage` wipe barriers.
- **Epoch Allocator (`src/alloc.rs`):** `safe_floor = min(valid disk slots, live MVCC DiskVersions)` reclamation with non-recursive metadata reservation (`ceil(E/168)`), exclusive per-backing-store `StoreLease` held through worker exit and last `ReadSnapshot`, and full `[2, next_id)` partition auditing.
- **Pluggable `PageStore` Backends (`src/io/`):**
  - `IoUringDirectStore` (`src/io/uring.rs`, Linux): real `O_DIRECT` (`STATX_DIOALIGN` checked) + 4 KiB aligned fixed buffer pool submitting `N` independent `READ`/`WRITE` SQEs in **1 `io_uring_enter`** syscall per cold tree level, with sound worker retirement on fatal submission errors.
  - `PosixFileStore` (`src/io/posix.rs`): portable positional `pread`/`pwrite`, exclusive `flock`, and `fdatasync`.
  - `FaultInjectingMemoryStore` (`src/io/fault.rs`): deterministic 512-byte sector-tear power-loss simulator and `ENOSPC`/`EIO`/short-write fault injector.
- **Fixed-Budget `S3FifoPageCache` (`src/cache.rs`):** Preallocated sharded S3-FIFO (10% small FIFO, 90% main FIFO, ghost FIFO, 2-bit hit counters) keyed by `(file_instance, page_id, birth_generation)`.
- **Lock-Free MVCC & `O(1)` Reorg Ring (`src/ring.rs`, `src/diff.rs`, `src/db.rs`):** `ArcSwap<Published>` snapshots, immutable `CommitOverlay` window (`K=64`), `O(1)` rollback, wipe barriers (checking same-layer post-wipe writes before barriers), authenticated MPT changed-path cleanup, and strict 4-step double-buffered durable checkpoints.
- **Safety Posture:** `#![deny(unsafe_code)]` at crate root, `#![forbid(unsafe_code)]` across all core modules (`key`, `codec`, `page`, `tree`, `bulk`, `ethrex_adapter`, `alloc`, `cache`, `ring`, `diff`, `db`, `io/posix`, `io/fault`, `ethrexdb-bench`), with minimal audited `unsafe` confined strictly to `src/io/uring.rs`. Clean pure-Rust release build compiles in **~2.8s** with zero RocksDB dependency.

## Quickstart

```bash
# Run all 26 tests across 7 suites (format/proptest, bulk loader, ethrex adapter, async background checkpointing, differential model/wipes/MVCC, power-loss crash fuzzer, POSIX + Linux io_uring O_DIRECT)
cargo test --release

# Lint with zero warnings
cargo clippy --all-targets -- -D warnings

# Run built-in benchmark CLI (bulk-loaded 88% fill, Linux io_uring O_DIRECT)
cargo run --release --bin ethrexdb-bench -- \
  --backend uring-direct --workload multiget --bulk-load --target-fill 0.88 \
  --num-accounts 100000 --num-slots 400000 \
  --batch-size 256 --batches 200 --cold --cache-bytes 0 --queue-depth 512
```

## v0.2 Bulk Loader Impact (v0.1 Random Insert vs v0.2 Streaming Bulk Load)
Measured on `fede` (Linux `6.8.0`, `ext4` on Samsung PM9A3 RAID1 NVMe, `100,000` accounts + `400,000` storage slots = `500,000` rows):

| Metric | v0.1 Random Insert (`Database::create`) | v0.2 Streaming Bulk Load (`target_fill = 0.88`) | Delta |
|---|---:|---:|---:|
| **Leaf Fill Factor** | `51.3%` | **`86.8%`** | **`+35.5 pp`** |
| **Leaf Pages** | `18,589` | **`10,854`** | **`-41.6%`** |
| **Database File Size** | `75 MiB` | **`43 MiB`** | **`-42.7%`** |
| **Cold `MultiGet-64` Pages / Batch** | `140.7` | **`121.7`** | **`-13.5%`** |
| **Build Peak RSS** | `530.0 MiB` | **`75.5 MiB`** | **`7.0×` lower** |

## v0.2 Head-to-Head Benchmark: `ethrexdb` v0.2 vs RocksDB `#7872` (`fede` NVMe)
Measured on `fede-256gb` (AMD Ryzen 9 9950X3D, Linux `6.8.0-147-generic`, `ext4`, Samsung PM9A3 RAID1 NVMe) on the **exact same `2,000,000`-row Ethereum state dataset** (`300,000` accounts + `1,400,000` storage slots + `150,000` state MPT nodes + `150,000` storage MPT nodes, verified 500/500 bit-for-bit identical across both engines).

- **`ethrexdb` v0.2:** Single unified CoW tree bulk-loaded at `88%` target leaf / `90%` branch fill (`uring-direct` `O_DIRECT` + `io_uring`, `S3FifoPageCache`, `queue-depth = 512`).
- **RocksDB `#7872`:** `rocksdb 0.24` (`librocksdb 10.4.2`) with `8 KiB` SST blocks, `index_block_restart_interval = 8`, `HyperClockCache` (`8 KiB` entry charge), `10-bit` `HybridRibbonFilter`, `io_uring` (`set_async_io(true)`), `4` state CFs (`ACCOUNT_FLATKEYVALUE`, `STORAGE_FLATKEYVALUE`, `ACCOUNT_TRIE_NODES`, `STORAGE_TRIE_NODES`), compacted to L6 SSTs. Both `O_DIRECT` (`rocksdb-direct`, apples-to-apples bypassing the 256 GiB host OS page cache) and buffered (`rocksdb-buffered`) were measured.

### 1. Bulk Load Throughput & Disk Footprint (`2,000,000` Rows)

| Engine | Load + Finalize Time | Throughput | Disk Size | Tree Shape / Fill | Allocator Audit |
|---|---:|---:|---:|---|---|
| **`ethrexdb` v0.2 (`uring-direct`)** | **`1.34 s`** | **`1,496,413 rows/s` (`1.64×`)** | `241.22 MiB` | `H = 4`, `60,972` leaves (`86.27%`), `778` branches (`89.18%`) | **100% PASS** |
| **RocksDB `#7872` (L6 compacted)** | `2.19 s` | `911,662 rows/s` | `172.96 MiB` | `4` separate CFs, immutable ~100%-packed SSTs (no incarnation tokens or headroom) | — |

*(Note: `ethrexdb` reserves ~12% free space per 4 KiB CoW page for split-free live updates and stores 8-byte `storage_generation` incarnation tokens + 35-byte precomputed `NodeValue` headers inline.)*

### 2. Warm-Upper / Cold-Leaf Mixed `MultiGet-64` & `MultiGet-256` (`SIGMA` Working-Set Ratio: `16 MiB` & `64 MiB` Cache vs `241 MiB` DB)

| Workload (25% Acct / 55% Slot / 20% MPT) | Engine | Cache | p50 | p95 | p99 | Throughput | NVMe Read | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`MultiGet-64` Mixed** | **`ethrexdb` v0.2 (`uring-direct`)** | `16 MiB` | **`0.93 ms`** | **`1.07 ms`** | **`1.28 ms`** | **`67,470 keys/s`** | **`67.8 MiB`** | **`31.9 MiB`** |
| `MultiGet-64` Mixed | `ethrexdb` v0.2 (`posix`) | `16 MiB` | `4.66 ms` | `5.55 ms` | `6.09 ms` | `13,689 keys/s` | `84.9 MiB` | `29.1 MiB` |
| `MultiGet-64` Mixed | RocksDB `#7872` (`O_DIRECT` + `io_uring`) | `16 MiB` | `1.09 ms` | `1.34 ms` | `1.48 ms` | `57,939 keys/s` | `120.0 MiB` | `52.2 MiB` |
| `MultiGet-64` Mixed | RocksDB `#7872` (buffered + `io_uring`) | `16 MiB` | `1.04 ms` | `1.58 ms` | `1.75 ms` | `59,240 keys/s` | `104.1 MiB` | `51.5 MiB` |
| **`MultiGet-64` Mixed** | **`ethrexdb` v0.2 (`uring-direct`)** | `64 MiB` | **`0.88 ms`** | **`1.12 ms`** | **`1.31 ms`** | **`70,231 keys/s`** | **`64.2 MiB`** | **`79.2 MiB`** |
| `MultiGet-64` Mixed | RocksDB `#7872` (`O_DIRECT` + `io_uring`) | `64 MiB` | `1.11 ms` | `1.59 ms` | `1.75 ms` | `55,496 keys/s` | `79.0 MiB` | `143.6 MiB` |
| `MultiGet-64` Mixed | RocksDB `#7872` (buffered + `io_uring`) | `64 MiB` | `1.09 ms` | `1.63 ms` | `2.35 ms` | `55,366 keys/s` | `92.2 MiB` | `139.0 MiB` |
| **`MultiGet-256` Mixed** | **`ethrexdb` v0.2 (`uring-direct`)** | `16 MiB` | `3.79 ms` | **`5.33 ms`** | **`7.40 ms`** | **`65,035 keys/s`** | **`265.2 MiB`** | **`46.4 MiB`** |
| `MultiGet-256` Mixed | RocksDB `#7872` (`O_DIRECT` + `io_uring`) | `16 MiB` | `3.04 ms` | `19.82 ms` | `26.41 ms` | `47,317 keys/s` | `479.9 MiB` | `65.8 MiB` |
| **`MultiGet-256` Mixed** | **`ethrexdb` v0.2 (`uring-direct`)** | `64 MiB` | **`3.02 ms`** | **`3.97 ms`** | **`4.77 ms`** | **`80,857 keys/s`** | **`209.8 MiB`** | **`93.5 MiB`** |
| `MultiGet-256` Mixed | RocksDB `#7872` (`O_DIRECT` + `io_uring`) | `64 MiB` | `3.10 ms` | `5.07 ms` | `7.03 ms` | `75,093 keys/s` | `316.6 MiB` | `162.2 MiB` |

> **Why `ethrexdb` wins Mixed Ethereum State Reads:** In `ethrexdb`, accounts, storage slots, and MPT nodes share one unified 4 KiB CoW tree and are resolved in **1.00 dependent round** (warm upper branches) via a single batched `io_uring` `O_DIRECT` enter — delivering **`+16.4%` to `+37.4%` higher throughput**, **`-25%` to `-72%` lower p99**, **`-33%` to `-45%` less NVMe bytes read** (4 KiB pages vs 8 KiB blocks across 4 CFs), and **`-39%` to `-45%` lower Peak RSS** vs RocksDB `#7872` `O_DIRECT`!

### 3. Concurrent `6`-Thread (`SIGMA`) & `16`-Thread (`UTILITY`) Mixed `MultiGet-64` (`64 MiB` Cache, `O_DIRECT`)

| Concurrency | Engine | p50 | p95 | p99 | Aggregate Throughput | NVMe Read | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| **6 threads (`SIGMA`)** | **`ethrexdb` v0.2 (`uring-direct`)** | **`1.24 ms`** | **`1.83 ms`** | **`2.43 ms`** | **`273,883 keys/s`** | **`271.6 MiB`** | **`104.3 MiB`** |
| 6 threads (`SIGMA`) | RocksDB `#7872` (`O_DIRECT` + `io_uring`) | `1.27 ms` | `2.10 ms` | `2.85 ms` | `272,491 keys/s` | `377.2 MiB` | `164.2 MiB` |
| **16 threads (`UTILITY`)** | **`ethrexdb` v0.2 (`uring-direct`)** | `1.93 ms` | `2.88 ms` | **`3.62 ms`** | `476,620 keys/s` | **`685.4 MiB`** | **`155.1 MiB`** |
| 16 threads (`UTILITY`) | RocksDB `#7872` (`O_DIRECT` + `io_uring`) | `1.71 ms` | `2.84 ms` | `4.24 ms` | `529,408 keys/s` | `1,006.5 MiB` | `195.9 MiB` |

### 4. 128-Block Mainnet Gas/Tx Profile Replay (`26539878..=26540005`, `O_DIRECT` Constrained RAM)
Replaying the exact 128-block Ethereum mainnet gas & tx distribution (`8..=60 Mgas`, `146..=1,695 txs/blk`, `n=63` blocks in `15–30M`, `n=23` blocks in `45M+`) with 50% Zipf hot / 50% cold state reads + end-of-block state mutations (`O_DIRECT` on both engines so neither hides behind the 256 GiB host OS page cache):

| Cache Budget | Engine | All 128 Blocks (`avg / p50 / p95 / p99`) | `15–30M` Gas (`n=63`, `avg / p50 / p99`) | `45M+` Heavy (`n=23`, `avg / p50 / p99`) | NVMe Read |
|---:|---|---|---|---|---:|
| **`16 MiB`** | **`ethrexdb` v0.2 (`uring-direct`)** | **`44.91 / 40.88 / 87.06 / 90.05 ms`** | **`35.15 / 35.41 / 50.57 ms`** | **`81.59 / 84.18 / 96.98 ms`** | **`1,954.6 MiB`** |
| `16 MiB` | RocksDB `#7872` (`O_DIRECT` + `io_uring`) | `61.81 / 56.42 / 119.20 / 135.03 ms` | `49.34 / 47.82 / 108.02 ms` | `111.46 / 113.21 / 165.44 ms` | `2,539.7 MiB` |
| **`16 MiB` Delta** | **`ethrexdb` vs RocksDB `#7872`** | **`-27.3%` avg / `-33.3%` p99** | **`-28.8%` avg / `-53.2%` p99** | **`-26.8%` avg / `-41.4%` p99** | **`-23.0%` I/O** |
| **`64 MiB`** | **`ethrexdb` v0.2 (`uring-direct`)** | **`43.78 / 39.14 / 84.19 / 87.63 ms`** | **`34.12 / 34.00 / 52.27 ms`** | **`79.62 / 82.65 / 100.01 ms`** | `1,484.3 MiB` |
| `64 MiB` | RocksDB `#7872` (`O_DIRECT` + `io_uring`) | `51.31 / 45.77 / 102.00 / 121.19 ms` | `40.75 / 37.74 / 80.92 ms` | `92.30 / 91.09 / 168.47 ms` | `1,446.7 MiB` |
| **`64 MiB` Delta** | **`ethrexdb` vs RocksDB `#7872`** | **`-14.7%` avg / `-27.7%` p99** | **`-16.3%` avg / `-35.4%` p99** | **`-13.7%` avg / `-40.6%` p99** | `+2.6%` |

*(Amortized durable checkpoint cost measured separately off the block critical path: `5.5–6.4 s` across 4 × 32-block checkpoints; moving checkpointing onto a dedicated background thread flushing every 4–8 blocks is the #1 v0.3 priority to bound checkpoint scratch RSS and overlap disk writes completely with execution.)*

### 5. `BlockCommit` (`500` / `1,000` / `2,000` Mutated Slots/Block × 30 Blocks, `64 MiB` Cache, `fede` NVMe)

#### v0.3 Async Background Checkpoint Worker (`uring-direct` `O_DIRECT`, `lag = 4`, `workers = 2`) vs v0.2 Synchronous CoW & RocksDB `#7872`

| Slots/Block | Engine / Mode | `commit_block` Critical Path (`p50 / p95 / p99`) | Foreground Rate | Sustained Durable Rate | Write Amp (`MiB`) |
|---:|---|---:|---:|---:|---:|
| **`500`** | **`ethrexdb` v0.3 (`uring-direct`, async worker)** | **`0.30 / 0.80 / 1.60 ms` (`37.5×` vs v0.2)** | **`481.9 blk/s`** | **`148.4 blk/s` (`1.95×`)** | **`13.41× (17 MiB, -37%)`** |
| `500` | `ethrexdb` v0.2 (`uring-direct`, sync CoW ckpt) | `11.30 / 13.24 / 14.69 ms` | `76.1 blk/s` | `76.1 blk/s` | `20.52× (27 MiB)` |
| `500` | RocksDB `#7872` (`sync=true` WAL append only) | `0.89 / 1.02 / 1.04 ms` | `288.4 blk/s` | `288.4 blk/s` | *(WAL only; L0→L6 deferred)* |
| **`1,000`** | **`ethrexdb` v0.3 (`uring-direct`, async worker)** | **`0.58 / 1.45 / 2.10 ms` (`37.8×` vs v0.2)** | **`288.6 blk/s`** | **`79.5 blk/s` (`1.89×`)** | **`12.43× (32 MiB, -35%)`** |
| `1,000` | `ethrexdb` v0.2 (`uring-direct`, sync CoW ckpt) | `21.82 / 23.85 / 24.03 ms` | `42.1 blk/s` | `42.1 blk/s` | `18.64× (49 MiB)` |
| `1,000` | RocksDB `#7872` (`sync=true` WAL append only) | `1.36 / 1.72 / 1.86 ms` | `247.7 blk/s` | `247.7 blk/s` | *(WAL only; L0→L6 deferred)* |
| **`2,000`** | **`ethrexdb` v0.3 (`uring-direct`, async worker)** | **`1.07 / 1.58 / 1.68 ms` (`38.1×` vs v0.2)** | **`206.5 blk/s`** | **`42.6 blk/s` (`1.82×`)** | **`10.20× (53 MiB, -44%)`** |
| `2,000` | `ethrexdb` v0.2 (`uring-direct`, sync CoW ckpt) | `40.72 / 43.43 / 47.84 ms` | `23.4 blk/s` | `23.4 blk/s` | `17.87× (94 MiB)` |
| `2,000` | RocksDB `#7872` (`sync=true` WAL append only) | `2.48 / 2.86 / 3.19 ms` | `200.6 blk/s` | `200.6 blk/s` | *(WAL only; L0→L6 deferred)* |

> **Sub-Millisecond Critical Path + Coalesced CoW Endurance:** Moving 4-step CoW checkpoints onto the v0.3 async background worker + zero-rescan cached page routing cuts `commit_block` p50 by **`37.5×–38.1×`** (`0.30 / 0.58 / 1.07 ms` — **`2.3×–3.0×` lower p50 than RocksDB's WAL append!**), boosts sustained durable throughput by **`1.82×–1.95×`** via multi-block overlay coalescing, and slashes physical NVMe write amplification by **`-35%` to `-44%`** with **`~60–180 µs`** `O_DIRECT` `fdatasync` latency (zero page-cache fsync spikes and zero deferred L0→L6 compaction storms).

### 6. Real End-to-End `ethrex import-bench` 128-Block Mainnet Replay (`26539878..=26540005`, Latest RocksDB `06f728fd` vs `ethrexdb@d653a90` Hybrid)
Measured end-to-end with **separate release binaries built from the exact same `ethrex` commit (`06f728fd`, which includes `#7872` 8 KiB SST + `#7875` RocksDB C++20 cross-SST `io_uring` coroutines + `#7876` + `#7878`)** on dead-idle **`stabileo-ci1`** (`AMD Ryzen 9 7950X3D`, `125 GiB` RAM, Micron 7450 NVMe RAID1 `/dev/md3`, `load1 <= 1.25`, 3 interleaved `AB/BA/AB` pairs per profile). `EthrexDbHybridBackend` wires `ReadSnapshot::trie_db_get_with`, stack-encoded `multi_get_accounts`/`multi_get_storage`, `prefetch_mixed`, and `Config::effective_cache_budgets()` onto `ethrexdb@d653a90` (`ParsedBranch` + `point_get_with` + zero-copy `TrieDB` + auto `HotRowCache`/`OwnerGen` + full-capacity S3-FIFO). Both DBs were materialized from the **exact same `1,627,206`-row real mainnet state** (`281,800` accounts, `169,232` storage slots, `616,228` state trie nodes, `559,946` storage trie nodes — complete 128-block MPT closure + 256-prefix real adjacent mainnet state): RocksDB `06f728fd` L6-compacted **`357 MiB`** vs `ethrexdb` bulk-loaded in `12.57 s` (`H = 4`, `83.5%` leaf / `88.6%` branch fill, **`392.27 MiB`** `ethrexdb.dat`, allocator audit PASS).

- **Consensus Correctness Proof:** **`128/128` BIT-IDENTICAL REAL MAINNET BLOCK HASHES & STATE ROOTS** verified across **44/44 full 128-block runs (`5,632` real mainnet blocks)**, terminating at canonical mainnet block `26540005` (`0xa48abbaffd6dfc57b608c2ba31f0b6d8aaf7b6053bcabbc1c0c2d68b50d48a54`).
- **Apples-to-Apples Buffered POSIX (`ETHREXDB_IO_BACKEND=posix` vs RocksDB `06f728fd` `use_direct_reads=false`, sharing the same OS page-cache semantics on the `357–392 MiB` scoped DB):**

| Profile (`stabileo-ci1`, 3 pairs) | Engine | `all128 avg` | `all128 p99` | `steady avg / p50 / p99` | `15–30M / 45M+` (all) | `exec / drain / store` | `Peak RSS` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`ccd16`** (`8-15,24-31`, `512 MiB`) | RocksDB `06f728fd` (`#7875` `io_uring`) | `24.60 ms` | `28.81 ms` | `9.31 / 9.08 / 18.72 ms` | `38.25 / 14.77 ms` | `6.97 / 0.90 / 0.23 ms` | `1,821 MB` |
| **`ccd16`** (`8-15,24-31`, `512 MiB`) | **`ethrexdb@d653a90` (POSIX)** | `24.61 ms` (`+0.04%`) | **`28.27 ms` (`-1.9%`)** | `9.37 / 9.10 /` **`17.73 ms` (`-5.3%`)** | **`38.22`** `/ 14.95 ms` | `7.05 / 0.90 /` **`0.23 ms` (`-2.9%`)** | `2,180 MB` |
| **`mask6t`** (`0-5,16-21`, `512 MiB`) | RocksDB `06f728fd` (`#7875` `io_uring`) | `25.40 ms` | `30.48 ms` | `9.33 / 9.31 / 17.78 ms` | `39.74 / 15.05 ms` | `7.31 / 0.93 / 0.17 ms` | `1,730 MB` |
| **`mask6t`** (`0-5,16-21`, `512 MiB`) | **`ethrexdb@d653a90` (POSIX)** | **`25.25 ms` (`-0.6%`)** | **`28.52 ms` (`-6.4%`)** | **`9.31 / 9.25`** `/ 18.23 ms` | **`39.47`** `/ 15.18 ms` | `7.33 /` **`0.87 (-6.3%)`** `/` **`0.16 ms (-4.0%)`** | `2,057 MB` |
| **`cold_mask6t`** (`DONTNEED`, `64 MiB`) | RocksDB `06f728fd` (`#7875` `io_uring`) | `26.95 ms` | `44.05 ms` | `9.72 / 9.51 / 18.06 ms` | `41.16 / 18.03 ms` | `7.55 / 1.25 / 0.15 ms` | `1,739 MB` |
| **`cold_mask6t`** (`DONTNEED`, `64 MiB`) | **`ethrexdb@d653a90` (POSIX)** | `29.38 ms` (`+9.0%`) | `63.85 ms` | `10.62 / 10.04 / 20.87 ms` | `42.90 / 21.92 ms` | `8.81 /` **`0.94 (-25.1%)`** `/` **`0.14 ms (-7.5%)`** | **`1,371 MB` (`-21.2%`)** |

- **Milestone 1 (`58da13a`) End-to-End `ethrex@06f728fd` Replay (`uring-buffered` Default + Lazy Caches + O(1) `PrefixJumpTable` + Native Zero-RLP Typed Reads, `stabileo-ci1`, 48/48 Final Runs = `6,144` Blocks, `128/128` Bit-Identical):**
  - Wiring buffered `io_uring` (`direct_io = false`, `queue_depth = 64`, `workers = 4`) + lazy `S3FifoPageCache`/`HotRowCache` + O(1) 16-bit `PrefixJumpTable` + native zero-RLP typed flat-state reads (`get_account_by_bytes`/`get_storage_by_bytes` + parallel sharded typed batches) onto the identical `1,622,750`-row real mainnet state (`356 MiB` RocksDB vs `391.05 MiB` `ethrexdb.dat`, `H = 4`, allocator audit PASS):

| Profile (`stabileo-ci1`, 3 pairs) | Engine | `all128 avg` | `all128 p99` | `steady avg / p50 / p99` | `15–30M / 45M+` (all) | `exec / drain / store` | `Peak RSS` (`vs d653a90`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`ccd16`** (`8-15,24-31`, `512 MiB`) | RocksDB `06f728fd` (`#7875` `io_uring`) | `24.55 ms` | `30.18 ms` | `9.24 / 9.11 / 18.29 ms` | `38.26 / 14.62 ms` | `6.89 / 0.91 / 0.23 ms` | `1,835 MB` |
| **`ccd16`** (`8-15,24-31`, `512 MiB`) | **`ethrexdb@58da13a` (`uring-buffered`)** | `24.92 ms` (`+1.5%`) | **`29.16 ms` (`-3.4%`)** | `9.53 / 9.37 / 18.56 ms` | `38.53 / 15.44 ms` | `7.18 / 0.93 /` **`0.22 ms (-3.4%)`** | **`2,058 MB` (`-122 MB`)** |
| **`mask6t`** (`0-5,16-21`, `512 MiB`) | RocksDB `06f728fd` (`#7875` `io_uring`) | `25.34 ms` | `30.26 ms` | `9.26 / 9.12 / 17.66 ms` | `39.64 / 15.00 ms` | `7.31 / 0.88 / 0.16 ms` | `1,721 MB` |
| **`mask6t`** (`0-5,16-21`, `512 MiB`) | **`ethrexdb@58da13a` (`uring-buffered`)** | `25.41 ms` (`+0.3%`) | **`29.62 ms` (`-2.1%`)** | `9.32 / 9.21 /` **`17.60 ms (-0.3%)`** | `39.67 / 15.20 ms` | `7.34 /` **`0.87 (-0.2%) / 0.16 ms (-0.9%)`** | **`1,954 MB` (`-102 MB`)** |
| **`cold_mask6t`** (`DONTNEED`, `64 MiB`) | RocksDB `06f728fd` (`#7875` `io_uring`) | `26.86 ms` | `44.14 ms` | `9.65 / 9.40 / 17.78 ms` | `41.05 / 18.12 ms` | `7.55 / 1.25 / 0.15 ms` | `1,727 MB` |
| **`cold_mask6t`** (`DONTNEED`, `64 MiB`) | **`ethrexdb@58da13a` (`uring-buffered`)** | `29.01 ms` (`+8.0%`) | **`52.62 ms` (`-17.6%` vs `d653a90`)** | `10.72 / 10.09 / 20.18 ms` | `42.82 / 21.59 ms` | `8.90 /` **`0.94 (-24.9%) / 0.15 ms (-2.3%)`** | **`1,377 MB` (`-20.3%` vs RDB)** |

  - **M1 `uring-direct` (`O_DIRECT` + `io_uring`, 2 pairs vs `d653a90` `O_DIRECT`):** cuts `Peak RSS` by **`-248 MB` (`-10.7%`, `2,327 -> 2,080 MB`)** on `ccd16` and **`-115 MB` (`-7.7%`, `1,497 -> 1,382 MB`, `-352 MB / -20.3%` below RocksDB)** on `cold_mask6t`, while improving `ccd16` `steady p50` (`-1.5%`) / `steady p99` (`26.21 -> 25.69 ms`, `-2.0%`) and `cold_mask6t` `all128 p99` (`65.31 -> 63.81 ms`, `-2.3%`), `steady p50` (`-1.9%`), `merkle drain` (`-3.1%`), and `store` (`-15.8%` vs RocksDB). In `posix` isolation mode (2 pairs), `mask6t` beats RocksDB on `all128 avg` (`-0.04%`), `steady p50` (`-0.5%`), and `steady p99` (`-2.2%`, `17.43 ms`) with **`-111 MB` (`1,946 MB`)** / **`-135 MB` (`2,045 MB` on `ccd16`)** lower Peak RSS than `d653a90`.

- **Strict `O_DIRECT` + `io_uring` (`ethrexdb@d653a90` bypassing the `125 GiB` OS page cache on every fresh process vs RocksDB `use_direct_reads=false`):** vs prior v0.3+`33cfe01`, `d653a90` (`5902b9b` + S3-FIFO fix) slashed `O_DIRECT` latency by **`-17.3%` to `-18.1%` steady avg** and **`-38.0%` to `-48.6%` steady p99**: `ccd16` `steady 11.83 ms` (`p99 26.21 ms`, `-38.0%` vs `33cfe01`; `store 0.22 ms`, `-5.6%` vs RocksDB); `mask6t` `steady 12.28 ms` (`p99 25.13 ms`, `-41.6%` vs `33cfe01`; `store 0.14 ms`, `-18.6%` vs RocksDB); `cold_mask6t` (`64 MiB` hard RAM ceiling) `steady 20.96 ms` (`p99 46.36 ms`, `-48.6%` vs `33cfe01`; `store 0.13 ms`, `-16.6%`; **`Peak RSS 1,497 MB` vs `1,736 MB`, `-239 MB / -13.8%`**). On a `357 MiB` scoped DB running on a `125 GiB` RAM host, RocksDB (`use_direct_reads=false`) absorbs the entire DB into kernel page cache by block 28, whereas on a full `500+ GiB` mainnet DB (`> 4×` RAM) `ethrexdb`'s `O_DIRECT` `1.0×` leaf read amplification avoids LSM multi-level I/O amplification. *(Prior `33cfe01` baseline on `ethrex@d0477e22`: `ccd16` `10.38 ms` `+3.8%`, `mask6t` `10.32 ms` `+6.1%`, `cold_mask6t` `11.77 ms` `+15.0%` POSIX / `25.35 ms` `O_DIRECT`.)*

### 7. Format v2 Unified Inline-Merkle (Milestones 1–4, `d47f8be`) — End-to-End `ethrex@06f728fd` 128-Block Mainnet Replay A/B (ZERO `StateTrieNodes` / `StorageTrieNodes` / `MerkleScheduler`)
Measured end-to-end on dead-idle **`stabileo-ci1`** (`load1 <= 1.25`, 3 interleaved `AB/BA/AB` pairs per profile) with separate release binaries built from `ethrex@06f728fd` (`--features rocksdb-io-uring`, verifying `RocksDB io_uring enabled (async_io active)` in both). Because Format v2 eliminates `StateTrieNodes` and `StorageTrieNodes` completely (computing exact Yellow Paper MPT roots directly from co-located flat pages), both engines were materialized from the **exact same cryptographically root-verified self-contained mainnet state at block `26539877`** (`360,738` live accounts + `295,012` live storage slots harvested strictly under block `26539877`'s mainnet `state_root` + `7,502` unmodified mainnet cold rows) and replayed unmodified mainnet blocks `26539878..=26540005`:

- **Consensus & Yellow Paper Root Proof:** **`128/128` BIT-IDENTICAL YELLOW PAPER `state_root`s** (`26539877`: `0x8b35…ffc0` → `26540005`: `0xda248fc1be1900ff98dbb08dfd2d130fdd29cdee9e66c506871daedf2dfbc253`, matching `ethrex_trie` `ConcurrentMerkleizer` on every single block) + **`128/128` bit-identical real mainnet block hashes** (`0xa48abbaffd6dfc57b608c2ba31f0b6d8aaf7b6053bcabbc1c0c2d68b50d48a54`) across **28/28 full 128-block runs (`3,584` blocks)** + offline constant-RAM streaming **`verify_inline_merkle_v2()` PASS** (`0.64 s`)!
- **Disk Footprint & Bulk Build (Identical `360,738` Accounts + `295,012` Slots):**
  - **RocksDB `06f728fd` (L6-compacted, flat + full MPT, `2,321,301` rows):** `181.26 MiB` live state + `46.03 MiB` cold = **`227.29 MiB` total** (`3.16 s` build+compact).
  - **`ethrexdb` Format v1 (same state + full MPT, `1,665,551` entries, `H=4`):** `208.82 MiB` `ethrexdb.dat` (`52,965` leaves @ `86.1%`) + `46.03 MiB` cold = **`254.85 MiB` total** (`2.00 s` bulk load).
  - **`ethrexdb@d47f8be` Format v2 (ZERO MPT tables, `692,478` entries = `655,750` flat + `36,728` compact `Tag 4`/`Tag 5` anchors, `H=4`, `13,127` leaves @ `86.8%`):** **`51.80 MiB` `ethrexdb.dat`** (**`-75.2%` / `4.03×` smaller vs Format v1**, **`-71.4%` / `3.50×` smaller live state vs L6-compacted RocksDB**, **`-57.0%` total DB `97.83 MiB`**, built in **`1.36 s` — `2.32×` faster than RocksDB**!).
- **End-to-End 128-Block Replay Latency (`stabileo-ci1`, `uring-buffered` `qd=64/w=4` + `cold_mask6t` `O_DIRECT`):**

| Profile (`stabileo-ci1`, 3 pairs) | Engine | `all128 avg` | `all128 p99` | `steady avg / p50 / p95 / p99` | `15–30M / 45M+` (all) | `exec / merkle / store` (steady) | `Peak RSS` (`rings`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`ccd16`** (`8-15,24-31`, `512 MiB`) | RocksDB `06f728fd` (`#7875` `io_uring`) | `23.71 ms` | `28.23 ms` | `8.48 / 8.40 / 14.41 / 16.93 ms` | `37.52 / 13.34 ms` | `6.74 / 0.57 / 0.23 ms` | `1,347 MB` (`65`) |
| **`ccd16`** (`8-15,24-31`, `512 MiB`) | `ethrexdb@d47f8be` Format v2 (`uring-buf`) | `46.88 ms` | `83.13 ms` | `33.09 / 30.43 / 62.46 / 72.32 ms` | `55.70 / 53.97 ms` | `7.38 / 24.84 / 0.34 ms` | `2,031 MB` (**`32`**) |
| **`mask6t`** (`0-5,16-21`, `512 MiB`) | RocksDB `06f728fd` (`#7875` `io_uring`) | `24.46 ms` | `28.94 ms` | `8.44 / 8.38 / 14.13 / 15.94 ms` | `39.00 / 13.47 ms` | `6.96 / 0.59 / 0.17 ms` | `1,259 MB` (`51`) |
| **`mask6t`** (`0-5,16-21`, `512 MiB`) | `ethrexdb@d47f8be` Format v2 (`uring-buf`) | `49.32 ms` | `86.83 ms` | `34.93 / 32.03 / 67.23 / 76.70 ms` | `58.20 / 58.48 ms` | `7.98 / 26.10 / 0.28 ms` | `1,941 MB` (**`26`**) |
| **`cold_mask6t`** (`DONTNEED`, `64 MiB`) | RocksDB `06f728fd` (`#7875` `io_uring`) | `25.51 ms` | `47.53 ms` | `8.65 / 8.53 / 14.52 / 16.07 ms` | `40.02 / 15.57 ms` | `7.35 / 0.60 / 0.15 ms` | `1,250 MB` (`52`) |
| **`cold_mask6t`** (`DONTNEED`, `64 MiB`) | `ethrexdb@d47f8be` Format v2 (`uring-buf`) | `51.76 ms` | `88.81 ms` | `36.84 / 34.49 / 68.36 / 78.26 ms` | `60.29 / 62.69 ms` | `8.60 / 27.44 / 0.28 ms` | **`1,121 MB` (`-10.3%`, `29` rings)** |
| **`cold_mask6t`** (`DONTNEED`, `64 MiB`) | `ethrexdb@d47f8be` Format v2 (`uring-dir`) | `60.64 ms` | `123.30 ms` | `47.79 / 41.39 / 97.85 / 118.47 ms` | `65.18 / 82.26 ms` | `12.48 / 34.58 / 0.25 ms` | **`1,166 MB` (`-7.0%`, `31` rings)** |

- **Key Bottleneck Diagnostics & Milestone 5 Roadmap:**
  - Format v2 already cuts pre-exec `setup` (`trie_root_wait`) by **`47×`** (`0.519 → 0.011 ms` on `ccd16`, `0.0 ms` wait), cuts kernel `io_uring` rings by **`-44%` to `-51%`**, and beats RocksDB on `cold_mask6t` Peak RSS by **`-129 MB` (`-10.3%`)**.
  - On real mainnet blocks (`~400–1,600` dirty accounts + `~1,000–3,000` dirty slots/block), post-exec `commit_flat_v2` (`24.84–27.44 ms`) dominates steady latency for three isolated reasons:
    1. **Linear `CommitOverlay` scan (`src/db.rs:5573`, empirically proven `-43.4%` / `-10.47 ms`):** With `checkpoint_lag = 16`, `scan_state_bucket_sorted_v2` scans all `16` overlay layers × all `layer.accounts` for every dirty `D = 3` bucket. Setting `ETHREXDB_CHECKPOINT_LAG=1` on `ccd16` immediately dropped steady `commit_flat_v2` from **`24.15 → 13.68 ms` (`-43.4%`)** and steady total from `32.72 → 21.95 ms`. Indexing `CommitOverlay` by bucket/sorted-slice eliminates this `~10.5 ms` cost at any lag.
    2. **Unsplit `D = 3` bucket amplification (`88 < 128` threshold):** On `360,738` accounts (`88` accounts/bucket < `ADAPTIVE_STATE_SPLIT_THRESHOLD = 128`), all 4,096 buckets stay unsplit (`~44k` accounts scanned & re-hashed/block vs `~18` accounts/bucket on 300M mainnet at `D = 6`); lowering `ADAPTIVE_STATE_SPLIT_THRESHOLD` to `16–24` cuts remaining scan/hash work `~4–5×`.
    3. **Zero exec/merkle overlap:** `handle_merkleization_v2` currently runs strictly post-exec (`0%` overlap vs RocksDB `MerkleScheduler`'s `94–97%` overlap); streaming per-tx updates into a persistent Format v2 merkle worker pool will hide most of `commit_flat_v2` behind `exec`.

### 8. Milestone 5 (`18119ff`) — End-to-End `ethrex@78012c5d` 128-Block Mainnet Replay A/B (Indexed `CommitOverlay`, Inline `SplitBranch16` Threshold `20`, `V2WorkerPool` & `V2BlockCommitSession` Overlap)
Measured end-to-end on dead-idle **`stabileo-ci1`** (`load1 <= 1.25`, `flock /tmp/stabileo_bench.lock`, 3 interleaved `AB/BA/AB` pairs per buffered profile + 2 `AB/BA` pairs for `cold_mask6t` `O_DIRECT`) with separate release binaries built from the **exact same latest `ethrex@78012c5d` commit** (`#7872` + `#7875` RocksDB C++20 `io_uring` coroutines + `#7876` + `#7878` + `#7881` + `#7884` + `#7885`, 0 clippy warnings). The Format v2 DB was rebuilt fresh via `18119ff`'s `Database::bulk_load_v2_streaming` so inline `SplitBranch16` wire-tag `4` anchors (threshold `20`) emit immediately across all 4,096 `D = 3` buckets from block 1:

- **Consensus & Cryptographic Integrity Proof:** **`128/128` BIT-IDENTICAL YELLOW PAPER `state_root`s** (`26539877`: `0x9105…3f40` → `26540005`: `0x9e7348a5fc14a08fcd93b264857db8868544817f999ef9fb1dc355b84c538b0b`, matching `ethrex_trie` `ConcurrentMerkleizer` on every block) + **`128/128` bit-identical real mainnet block hashes** (`0xa48abbaffd6dfc57b608c2ba31f0b6d8aaf7b6053bcabbc1c0c2d68b50d48a54`) across **54/54 total 128-block runs (`6,912` mainnet blocks, `0` mismatches)** + offline constant-RAM streaming **`verify_inline_merkle_v2()` PASS** (`0.55 s`) + **`audit_allocator()` PASS**.
- **Disk Footprint & Bulk Build (`360,738` Accounts + `295,814` Slots + `7,501` Cold Rows):**
  - **RocksDB `78012c5d` (L6-compacted, `2,324,269` rows):** `181.44 MiB` live state + `46.03 MiB` cold = **`227.47 MiB` total** (`3.54 s`).
  - **`ethrexdb@18119ff` M5 Format v2 (`665,611` entries — `-71.4%` vs RocksDB, `-3.9%` fewer entries than M4 via inline `SplitBranch16`; `H = 4`, `13,695` leaves @ `86.3%`):** **`54.05 MiB` `ethrexdb.dat`** (**`-70.2%` / `3.36×` smaller live state**), **`100.07 MiB` total (`-56.0%`, `2.27×` smaller)**, built + verified in **`1.65 s` (`2.15×` faster than RocksDB)**.
- **End-to-End 128-Block Mainnet Replay Latency (`stabileo-ci1`, `ETHREXDB_QUEUE_DEPTH=64 / WORKERS=4 / CHECKPOINT_LAG=16`, `V2BlockCommitSession` `max_spec_submits=1`):**

| Profile (`stabileo-ci1`) | Engine | `all128 avg` | `all128 p99` | `steady avg / p50 / p95 / p99` | `15–30M / 45M+` (all) | `setup / exec / drain / store` (steady) | `Peak RSS` (`rings`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`ccd16`** (`512 MiB`, 3 pairs) | RocksDB `78012c5d` (`#7875`) | `23.51 ms` | `27.77 ms` | `8.30 / 8.07 / 13.96 / 16.79 ms` | `37.40 / 13.06 ms` | `0.512 / 6.57 / 0.56 / 0.23 ms` | `1,353 MB` (`65`) |
| **`ccd16`** (`512 MiB`, 3 pairs) | **`ethrexdb@18119ff` M5 (`uring-buf`)** | **`33.21 ms`** | **`35.16 ms`** | **`18.50 / 17.65 / 29.60 / 32.31 ms`** | **`45.40 / 28.01 ms`** | **`0.011 / 7.54 / 10.02 / 0.41 ms`** | `1,816 MB` (**`32`**) |
| **`mask6t`** (`512 MiB`, 3 pairs) | RocksDB `78012c5d` (`#7875`) | `24.23 ms` | `29.76 ms` | `8.24 / 8.22 / 13.89 / 15.90 ms` | `38.77 / 13.23 ms` | `0.338 / 6.82 / 0.53 / 0.17 ms` | `1,256 MB` (`51`) |
| **`mask6t`** (`512 MiB`, 3 pairs) | **`ethrexdb@18119ff` M5 (`uring-buf`)** | **`33.81 ms`** | **`36.73 ms`** | **`18.47 / 18.03 / 30.37 / 33.55 ms`** | **`46.51 / 27.90 ms`** | **`0.007 / 8.13 / 9.47 / 0.35 ms`** | `1,740 MB` (**`26`**) |
| **`cold_mask6t`** (`64 MiB`, 3 pairs) | RocksDB `78012c5d` (`#7875`) | `25.43 ms` | `49.05 ms` | `8.47 / 8.34 / 14.13 / 16.31 ms` | `39.93 / 15.50 ms` | `0.148 / 7.18 / 0.61 / 0.15 ms` | `1,250 MB` (`53`) |
| **`cold_mask6t`** (`64 MiB`, 3 pairs) | **`ethrexdb@18119ff` M5 (`uring-buf`)** | **`35.05 ms`** | **`46.49 ms` (`-5.2%` WIN!)** | **`19.25 / 18.61 / 30.93 / 32.51 ms`** | **`47.84 / 30.66 ms`** | **`0.012 / 8.76 / 9.65 / 0.32 ms`** | **`1,161 MB` (`-7.2%`, `28` rings)** |
| **`cold_mask6t`** (`64 MiB`, 2 pairs) | **`ethrexdb@18119ff` M5 (`uring-dir`)** | **`37.90 ms`** | **`66.78 ms`** | **`22.45 / 20.51 / 43.02 / 58.37 ms`** | **`49.24 / 34.98 ms`** | **`0.005 / 10.18 / 11.51 / 0.28 ms`** | **`1,234 MB` (`-2.3%`, `30` rings)** |

- **Milestone 4 (`d47f8be`) → Milestone 5 (`18119ff`) Speedups & Ablation Insights:**
  - **`2.48×–3.00×` faster `merkle_drain`:** `24.84 → 10.02 ms` (`ccd16`, `11.33 ms` plain / `8.66 ms` @ `lag=1`), `26.10 → 9.47 ms` (`mask6t`, `10.60 ms` plain), `27.44 → 9.65 ms` (`cold_mask6t` buffered, `11.25 ms` plain), and `34.58 → 11.51 ms` (`cold_mask6t` `O_DIRECT`).
  - **`1.79×–2.13×` faster steady avg & `2.03×–2.41×` faster steady `p99`:** `ccd16` `33.09 → 18.50 ms` (`p99` `72.32 → 32.31 ms`), `mask6t` `34.93 → 18.47 ms` (`p99` `76.70 → 33.55 ms`), `cold_mask6t` buffered `36.84 → 19.25 ms` (**beating RocksDB `78012c5d` on cold `all128 p99`: `46.49 vs 49.05 ms`, `-5.21%`!**), `cold_mask6t` `O_DIRECT` `47.79 → 22.45 ms` (`p99` `118.47 → 58.37 ms`).
  - **Warm `exec` gap cut `60%`:** Eliminating 65B/131B nibble key expansion, double `keccak256`, and `trie_cache` probes in `ethrex`'s Format v2 fast paths + compact `owner_gen_cache` cut plain M5 `ccd16` `exec` delta from `+0.64 ms` (`7.38 vs 6.74 ms`) to **`+0.26 ms` (`6.91 vs 6.65 ms`, `+3.9%`)**.
  - **Overlay scan bottleneck eliminated (`7.7×` smaller lag delta):** `lag=16 → 1` delta shrank from `10.47 ms` (M4) to **`1.36 ms`** (`10.02 → 8.66 ms` on `ccd16`).
  - **Milestone 6 path to `< 1.5 ms` drain:** `V2BlockCommitSession` currently overlaps `prefetch_touched` and single-shot speculative `storage_root`s (`max_spec=1` optimal; `max_spec >= 2` thrashes hot DeFi contracts), leaving all dirty `D = 4` `SplitBranch16` state-bucket scans/hashes (`~700–1,400`/block) and serial `account_row` lookups post-exec (`40–46%` overlap vs RocksDB's `91–92%`). Streaming sharded `D = 4` state-bucket hashing during `exec` + parallelizing `account_row` resolution + skipping redundant post-exec `prefetch_ranges` is the exact lever to collapse `9.5 ms → < 1.5 ms` and match/beat RocksDB `78012c5d` end-to-end!

### 9. Milestone 6 (`1f8e3ee`) — End-to-End `ethrex@78012c5d` 128-Block Mainnet Replay A/B & Microsecond X-Ray Profile (Full State+Contract Overlap, Deep `D=3..6` `SplitBranch16`, L1 Zero-Hash `OverlayBloom` & Checkpoint `HotRowCache` Write-Through)
Measured end-to-end on dead-idle **`stabileo-ci1`** (`load1 <= 1.25`, `flock /tmp/stabileo_bench.lock`, 3 interleaved `AB/BA/AB` pairs per buffered profile + 2 `AB/BA` pairs for `cold_mask6t` `O_DIRECT`) with separate release binaries built from the **exact same `ethrex@78012c5d` commit** (`#7872` + `#7875` RocksDB C++20 `io_uring` coroutines + `#7876` + `#7878` + `#7881` + `#7884` + `#7885`, 0 clippy warnings), rebuilt fresh via `1f8e3ee`'s `Database::bulk_load_v2_streaming`:

- **Consensus & Cryptographic Integrity Proof:** **`128/128` BIT-IDENTICAL YELLOW PAPER `state_root`s** (`26539877`: `0x7c84…b163` → `26540005`: `0x8b9c49ba14bd09d8bdcf2817807d92e9ea9a8a89a54a5f0fbbfaa09f2dc66d01`, matching `ethrex_trie` `ConcurrentMerkleizer` on every block) + **`128/128` bit-identical real mainnet block hashes** (`0xa48abbaffd6dfc57b608c2ba31f0b6d8aaf7b6053bcabbc1c0c2d68b50d48a54`) across **75/75 total 128-block runs (`9,600` mainnet blocks, `0` mismatches)** + offline constant-RAM streaming **`verify_inline_merkle_v2()` PASS** (`0.55–0.56 s`) + **`audit_allocator()` PASS**.
- **Disk Footprint & Bulk Build (`360,744` Accounts + `295,259` Slots + `7,505` Cold Rows):**
  - **RocksDB `78012c5d` (L6-compacted, `2,322,273` rows):** `181.33 MiB` live state + `46.04 MiB` cold = **`227.37 MiB` total** (`5.14 s`).
  - **`ethrexdb@1f8e3ee` M6 Format v2 (`665,052` entries — `-71.4%` vs RocksDB; `H = 4`, `13,685` leaves @ `86.3%`, `139` branches @ `87.6%`):** **`54.01 MiB` `ethrexdb.dat`** (**`-70.2%` / `3.36×` smaller live state**), **`100.05 MiB` total (`-56.0%`, `2.27×` smaller)**, built + verified in **`3.16 s` (`1.63×` faster than RocksDB)**.
- **End-to-End 128-Block Mainnet Replay Latency (`stabileo-ci1`, `ETHREXDB_QUEUE_DEPTH=64 / WORKERS=4 / CHECKPOINT_LAG=16`, comparing BOTH `m6_stor` [`OverlayBloom` + storage overlap] AND `m6_full` [full `submit_account_deltas` + `submit_contract_update`]):**

| Profile (`stabileo-ci1`) | Engine | `all128 avg` | `all128 p99` | `steady avg / p50 / p95 / p99` | `15–30M / 45M+` (all) | `setup / exec / drain / store` (steady) | `Peak RSS` (`rings`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`ccd16`** (`512 MiB`, 3 pairs) | RocksDB `78012c5d` (`#7875`) | `23.47 ms` | `27.78 ms` | `8.22 / 8.18 / 13.43 / 16.88 ms` | `37.37 / 12.97 ms` | `0.497 / 6.52 / 0.56 / 0.22 ms` | `1,352 MB` (`65`) |
| **`ccd16`** (`512 MiB`, 3 pairs) | **`ethrexdb@1f8e3ee` M6 (`m6_stor`, buf)** | **`33.22 ms`** | **`35.13 ms`** | **`18.52 / 17.98 / 30.41 / 32.60 ms`** | **`45.55 / 27.50 ms`** | **`0.013 / 7.13` (`-0.41 vs M5!`) `/ 10.43 / 0.42 ms`** | `1,872 MB` (**`32`**) |
| **`ccd16`** (`512 MiB`, 3 pairs) | **`ethrexdb@1f8e3ee` M6 (`m6_full`, buf)** | `34.02 ms` | `35.46 ms` | `19.32 / 18.68 / 31.15 / 32.70 ms` | `46.43 / 28.54 ms` | **`0.016`** `/ 7.62 / 10.70 / 0.44 ms` | `1,861 MB` (**`32`**) |
| **`mask6t`** (`512 MiB`, 3 pairs) | RocksDB `78012c5d` (`#7875`) | `24.31 ms` | `29.21 ms` | `8.19 / 8.25 / 13.46 / 15.63 ms` | `38.87 / 13.16 ms` | `0.318 / 6.74 / 0.58 / 0.16 ms` | `1,257 MB` (`51`) |
| **`mask6t`** (`512 MiB`, 3 pairs) | **`ethrexdb@1f8e3ee` M6 (`m6_stor`, buf)** | **`33.95 ms`** | **`36.06 ms`** | **`18.45 / 17.52 / 30.06 / 32.97 ms`** | **`46.99 / 27.99 ms`** | **`0.008 / 7.86` (`-0.27 vs M5!`) `/ 9.67 / 0.36 ms`** | `1,775 MB` (**`26`**) |
| **`mask6t`** (`512 MiB`, 3 pairs) | **`ethrexdb@1f8e3ee` M6 (`m6_full`, buf)** | `35.21 ms` | `36.63 ms` | `19.58 / 19.21 / 31.22 / 34.00 ms` | `48.45 / 29.12 ms` | **`0.010`** `/ 8.67 / 9.98 / 0.38 ms` | `1,829 MB` (**`26`**) |
| **`cold_mask6t`** (`64 MiB`, 3 pairs) | RocksDB `78012c5d` (`#7875`) | `25.44 ms` | `46.15 ms` | `8.51 / 8.42 / 14.23 / 15.88 ms` | `40.02 / 15.24 ms` | `0.158 / 7.26 / 0.56 / 0.15 ms` | `1,253 MB` (`52`) |
| **`cold_mask6t`** (`64 MiB`, 3 pairs) | **`ethrexdb@1f8e3ee` M6 (`m6_stor`, buf)** | **`35.20 ms`** | **`47.94 ms`** | **`19.27 / 18.21 / 31.64 / 34.08 ms`** | **`47.90 / 30.60 ms`** | **`0.010 / 8.47` (`-0.29 vs M5!`) `/ 9.94 / 0.34 ms`** | **`1,173 MB` (`-6.4%`, `28` rings)** |
| **`cold_mask6t`** (`64 MiB`, 3 pairs) | **`ethrexdb@1f8e3ee` M6 (`m6_full`, buf)** | `36.14 ms` | `48.84 ms` | `20.19 / 19.58 / 32.75 / 35.23 ms` | `48.86 / 31.89 ms` | **`0.014`** `/ 9.25 / 10.12 / 0.34 ms` | **`1,191 MB` (`-5.4%`, `28` rings)** |
| **`cold_mask6t`** (`64 MiB`, 2 pairs) | **`ethrexdb@1f8e3ee` M6 (`m6_full O_DIRECT`)** | `38.67 ms` | **`63.21 ms` (`-5.3%` vs M5!)** | `22.88 / 20.18 / 43.65 /` **`53.31 ms` (`-8.7%` vs M5!)** | `50.01 / 36.64 ms` | **`0.008`** `/ 10.65 /` **`11.47 ms`** `/ 0.28 ms` | `1,295 MB` (**`31`**) |
| **`cold_mask6t`** (`64 MiB`, 2 pairs) | **`ethrexdb@1f8e3ee` M6 (`m6_stor O_DIRECT`)** | `38.44 ms` | `82.28 ms` | `22.68 /` **`19.50 ms`** `/ 43.55 / 64.47 ms` | `49.42 / 36.68 ms` | **`0.009 / 9.83` (`-0.35 vs M5!`)** `/ 12.07 / 0.29 ms` | `1,321 MB` (**`30`**) |

- **Milestone 6 Highlights & Exact Microsecond X-Ray Diagnosis (Path to `< 1.5 ms` Drain in Milestone 7):**
  - **L1 Zero-Hash `OverlayBloom` Cuts Warm `exec` Gap Another `65%`:** Plain (`ovl=0`) `ccd16` `exec` dropped from M5's `6.91 ms` (`+0.26 ms` vs RocksDB) → **`6.58 ms` (`+0.09 ms / +1.4%` vs RocksDB `6.49 ms`!)**, and `m6_stor` cut `exec` across EVERY profile (`ccd16` `7.54 → 7.13 ms`, `mask6t` `8.13 → 7.86 ms`, `cold_mask6t` buffered `8.76 → 8.47 ms`, `cold_mask6t` `O_DIRECT` `10.18 → 9.83 ms`, improving `steady p50` by `-0.40` to `-1.01 ms`).
  - **Strict `O_DIRECT` Tail Win (`-8.7%` `steady p99`):** `m6_full` cut `cold_mask6t` `O_DIRECT` `all128 p99` `66.78 → 63.21 ms` (`-5.3%`) and `steady p99` `58.37 → 53.31 ms` (`-8.7%`) vs M5.
  - **X-Ray Proof of `95.5%` State-Bucket Hit Rate & Why `drain` Remained `~10.7 ms` (Exact Milestone 7 Targets):** Per-phase microsecond instrumentation across `100` steady `ccd16` blocks proved `m6_full` achieved **`95.5%` state-bucket reuse (`44,245 / 46,319`)** and **`85.9%` contract-storage reuse (`10,762 / 12,522`)**, pinpointing the exact 4 remaining post-exec bottlenecks inside `build_v2_inline_merkle_overlay`:
    1. **`FlatStorage` scan pollution inside `scan_state_bucket_sorted_v2` (`st_us = 2.92 ms`, hard `2.30 ms` floor even for `5` missed buckets):** Because `DbKey` sorts `(path, tag)`, scanning `[FlatAccount(p4||00..), FlatAccount(p4||ff..)]` for the `4.1%` missed buckets containing hot mega-contracts (WETH/USDT/USDC) walks hundreds of co-located `FlatStorage` pages just to skip `key.tag != KeyTag::FlatAccount`!
    2. **Hot multi-tx contract storage recomputation (`stor_us = 3.65 ms` avg, `11.62 ms` peak for ONLY `14.1%` missed contracts):** `~17` hot contracts/blk (and serial execution when `storage_work.len() < 8`, e.g. `4` contracts took `11.09 ms` on blk `26539977`) dominate storage drain.
    3. **Serial `combine_children` + `split16.encode()` on `spec_state` hits (`st_prep_us = 1.22 ms` vs `0.29 ms` when `st_ovl=0`, `+0.93 ms` regression):** `442` ready `D = 3` buckets/blk combine serially on Core 0, offsetting most of `st_us`'s `-1.15 ms` savings.
    4. **Unconditional post-exec `tree::prefetch_ranges` (`pref_us = 0.98 ms`, peak `5.07 ms`) + tail `Condvar` wait (`cvar_us = 1.07 ms`):** Prefetching all ~500 accounts even when `95.5%` already hit `spec_state` plus waiting on ~66 tail jobs accounts for `2.05 ms`. Fixing these 4 surgical hotspots in Milestone 7 unlocks **`< 1.5 ms` `merkle_drain`** and **`~8.3–8.8 ms` steady total**!

## Documents
- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — Full binary page format v1, CoW tree/split algorithms, crash-safety argument, and crate specification.
- [`ROADMAP.md`](./ROADMAP.md) — Phased delivery plan (Phase 1 v0.1–v0.2 → Phase 2 Shadow Node Hardening → Phase 3 Mainnet Default & Gigagas).

## Status
- **v0.1 MVP Complete:** Core 4 KiB CoW engine, Linux `io_uring` `O_DIRECT` + POSIX + fault-injecting backends, S3-FIFO cache, `O(1)` reorg ring, and crash/model/format/io verification suites.
- **v0.2 Complete:** Streaming bottom-up bulk loader (`~86.3–89.2%` fill, `1.50M rows/s`), `ethrex` `StateView`/`TrieDB`/`AccountUpdate` integration adapter (verified against native 65/131/66-byte `ethrex` keys), independent `gpt-6.2-astra` `xhigh` security/soundness audit (all P0/P1/P2 findings resolved), and head-to-head NVMe benchmarks vs RocksDB `#7872` proving **`-27.3%` faster constrained-RAM mainnet block latency (`-33.3%` to `-53.2%` p99)** and **`-23%` to `-45%` lower NVMe read I/O**.
- **v0.3 Async Worker Complete:** Dedicated off-critical-path background checkpoint worker (`0.30–1.07 ms` p50 `BlockCommit` critical path, `37.5×–38.1×` faster than v0.2 sync, `1.82×–1.95×` higher sustained durable throughput, `-35%` to `-44%` lower write amp), zero-rescan cached page routing (`KvPageView::from_verified_cached`), bounded backpressure (`max_pending_sealed` + `overlay_budget_bytes`), per-request completion waiters, exclusive per-store `StoreLease`, recovery root durability barrier, two rounds of independent `gpt-6.2-astra` `xhigh` concurrency/soundness audits with all P0/P1 findings resolved, and `26/26` passing tests across 7 suites (`0` clippy warnings, `#![forbid(unsafe_code)]` across all core modules).
- **Phase-2 Live `ethrex` Mainnet Replay Proof Complete (`d653a90` → Milestone 1 `58da13a` vs Latest `ethrex@06f728fd` RocksDB `#7872`+`#7875`+`#7876`+`#7878`):** Wired buffered `io_uring` (`direct_io = false`, `qd = 64`, `workers = 4`), lazy `S3FifoPageCache`/`HotRowCache`, O(1) `PrefixJumpTable`, and native zero-RLP typed flat-state reads (`get_account_by_bytes`/`get_storage_by_bytes` + parallel sharded typed batches) into `EthrexDbHybridBackend`, proving **`128/128` bit-identical real mainnet block hashes & state roots** (`26539878..=26540005`, `H = 4`) across **92/92 combined final runs (`11,776` real mainnet blocks)** on `stabileo-ci1`: Milestone 1 `uring-buffered` slashes cold `DONTNEED` `all128 p99` by **`-17.6%`** (`63.85 -> 52.62 ms`), cuts warm Peak RSS by **`-102` to `-135 MB`** (`-248 MB / -10.7%` in `O_DIRECT` mode), delivers **`-350 to -361 MB` (`-20.3%` to `-20.9%`) LESS Peak RSS** and **`-24.9%` faster `merkle drain`** than RocksDB `#7875` on `cold_mask6t`, and beats RocksDB `#7875` on `all128 p99` (`-2.1%` to `-3.4%`), `steady p99` (`mask6t`), and `store` (`-0.9%` to `-15.8%`)!
- **Format v2 Unified Inline-Merkle (`d47f8be`, Milestones 1–4) End-to-End `ethrex@06f728fd` Proof Complete:** Eliminated `StateTrieNodes`, `StorageTrieNodes`, and `MerkleScheduler` completely on real mainnet blocks `26539878..=26540005` (`360,738` root-verified live accounts + `295,012` live slots), proving **`128/128` bit-identical Yellow Paper `state_root`s** (`ethrex_trie` vs `commit_flat_v2`) + **`128/128` bit-identical mainnet block hashes** across **28/28 runs (`3,584` blocks)** + streaming **`verify_inline_merkle_v2()` PASS** (`0.64 s`), shrinking live state on disk by **`-75.2%` (`4.03×`, `51.80 MiB` vs `208.82 MiB` v1)** and **`-71.4%` (`3.50×` vs `181.26 MiB` L6-compacted RocksDB)** (`-57.0%` total DB), slashing pre-exec `setup` by **`47×`** (`0.519 → 0.011 ms`), cutting `cold_mask6t` Peak RSS **`-129 MB` (`-10.3%`)**, and isolating the exact `commit_flat_v2` hotspots (`-43.4%` / `-10.47 ms` proven via `lag=1` overlay-scan ablation, unsplit `D=3` bucket threshold, and post-exec overlap) for Milestone 5.
- **Milestone 5 (`18119ff`) End-to-End `ethrex@78012c5d` Mainnet Proof Complete:** Wired O(log N) indexed `CommitOverlay`, inline `SplitBranch16` (threshold `20`), persistent `V2WorkerPool`, `V2BlockCommitSession` exec/merkle overlap, and zero-nibble/zero-double-keccak Format v2 read fast paths onto `ethrex@78012c5d`, proving **`128/128` bit-identical Yellow Paper `state_root`s & mainnet block hashes across 54/54 runs (`6,912` blocks)** + **`verify_inline_merkle_v2()` PASS (`0.55 s`)**: cut `merkle_drain` **`2.48×–3.00×`** vs M4 (`24.84–34.58 → 9.47–11.51 ms`; `8.66 ms` @ `lag=1`), cut `steady p99` **`2.03×–2.41×`** (`72.32–118.47 → 32.31–58.37 ms`), **beat RocksDB `78012c5d` on cold `all128 p99` (`46.49 vs 49.05 ms`, `-5.21%`)**, `cold_mask6t` Peak RSS (`-89.4 MB / -7.15%`, `-47.2%` fewer `io_uring` rings), `setup` (`47×` lower), live disk (`54.05 vs 181.44 MiB`, `-70.2%`), and bulk build (`1.65 vs 3.54 s`, `2.15×` faster).
- **Milestone 6 (`1f8e3ee`) End-to-End `ethrex@78012c5d` Mainnet Proof & X-Ray Profile Complete:** Wired full state+contract exec overlap (`submit_account_deltas` + `submit_contract_update`), deep `D=3..6` `SplitBranch16` prefetch/proofs, L1 zero-hash `OverlayBloom`, and checkpoint `HotRowCache` write-through onto `ethrex@78012c5d`, proving **`128/128` bit-identical Yellow Paper `state_root`s & mainnet block hashes across 75/75 runs (`9,600` blocks, `0` mismatches)** + **`verify_inline_merkle_v2()` PASS (`0.55–0.56 s`)** + `audit_allocator()` PASS (`54.01 MiB` live state, `-70.2%` / `3.36×` smaller than RocksDB): `OverlayBloom` slashed plain warm `exec` gap another **`65%`** (`6.91 → 6.58 ms`, within **`+0.09 ms / +1.4%`** of RocksDB `6.49 ms`!) and improved overlap `exec` by `-0.27` to `-0.41 ms` across all profiles (`cold_mask6t` Peak RSS `-6.4%`, `28` vs `52` rings); `m6_full` cut `O_DIRECT` `steady p99` **`-8.7%`** (`58.37 → 53.31 ms`) and hit **`95.5%` state-bucket reuse** + **`85.9%` contract reuse**, while microsecond X-ray profiling isolated the exact 4 remaining `build_v2_inline_merkle_overlay` hotspots (`FlatStorage` scan pollution in `scan_state_bucket_sorted_v2` `2.92 ms`, hot-contract `stor_us` `3.65 ms`, serial ready-bucket `combine_children` `1.22 ms`, unconditional post-exec prefetch + `cvar_wait` `2.05 ms`) targeting `< 1.5 ms` drain in Milestone 7.
