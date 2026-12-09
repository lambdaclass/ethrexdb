# `ethrexdb`

An Ethereum-native, **4 KiB copy-on-write (CoW) + Linux `io_uring` `O_DIRECT`** live-state database written in Rust for [`ethrex`](https://github.com/lambdaclass/ethrex).

## Design Philosophy (The Smart Shortcut)
Rather than replacing an entire general-purpose archival database, `ethrexdb` exclusively owns **live Ethereum state**:
- **Accounts:** packed 32-byte `keccak256(address)` keys + `SlimAccount` disk encoding (omitting default `EMPTY_TRIE_HASH` and `EMPTY_KECCAK_HASH`, while returning canonical full `AccountState` RLP at the `TrieDB` boundary).
- **Storage Slots:** packed 64-byte `keccak256(address) || keccak256(slot)` keys + wipe-safe `storage_generation` incarnation tokens (`SELFDESTRUCT` / recreate safe).
- **Path-Addressed Merkle Trie:** co-located inside 4 KiB CoW pages with flat state in `(nibble_path, tag)` order (`0=state node, 1=flat account, 2=storage node, 3=flat storage`) to eliminate LSM read/write amplification and background compaction storms.

Cold/archival data (`HEADERS`, `BODIES`, `RECEIPTS`, `TRANSACTION_LOCATIONS`, `CODE`) remains cleanly on RocksDB.

## Architecture & Module Map (v0.1 MVP)
- **4 KiB CoW Page Format (`src/page.rs`, `src/key.rs`, `src/codec.rs`):** CRC32C-checksummed alternating `RootPage` superblocks (`Page 0` / `Page 1`, `g % 2` parity, zero WAL), prefix-compressed `BranchPage` / `DataPage`, and `FreeListPage` (up to `168 × 24 B` extents).
- **Unified CoW B+ Tree (`src/tree.rs`):** Writer-private scratch reuse, byte-balanced splits & merges, shortest-fence generation, range deletion for storage wipes, and **level-by-level batched `MultiGet` frontier traversal** scheduling owner-account and storage-slot reads in the same traversal.
- **Epoch Allocator (`src/alloc.rs`):** `safe_floor = min(valid disk slots, live MVCC DiskVersions)` reclamation with non-recursive metadata reservation (`ceil(E/168)`) and full `[2, next_id)` partition auditing.
- **Pluggable `PageStore` Backends (`src/io/`):**
  - `IoUringDirectStore` (`src/io/uring.rs`, Linux): real `O_DIRECT` + 4 KiB aligned fixed buffer pool submitting `N` independent `READ`/`WRITE` SQEs in **1 `io_uring_enter`** syscall per cold tree level.
  - `PosixFileStore` (`src/io/posix.rs`): portable positional `pread`/`pwrite`, exclusive `flock`, and `fdatasync`.
  - `FaultInjectingMemoryStore` (`src/io/fault.rs`): deterministic 512-byte sector-tear power-loss simulator and `ENOSPC`/`EIO`/short-write fault injector.
- **Fixed-Budget `S3FifoPageCache` (`src/cache.rs`):** Preallocated sharded S3-FIFO (10% small FIFO, 90% main FIFO, ghost FIFO, 2-bit hit counters) keyed by `(file_instance, page_id, birth_generation)`.
- **Lock-Free MVCC & `O(1)` Reorg Ring (`src/ring.rs`, `src/diff.rs`, `src/db.rs`):** `ArcSwap<Published>` snapshots, immutable `CommitOverlay` window (`K=64`), `O(1)` rollback, wipe barriers (checking same-layer post-wipe writes before barriers), authenticated MPT changed-path cleanup, and strict 4-step double-buffered durable checkpoints.
- **Safety Posture:** `#![deny(unsafe_code)]` at crate root, `#![forbid(unsafe_code)]` across all core modules (`key`, `codec`, `page`, `tree`, `alloc`, `cache`, `ring`, `diff`, `db`, `io/posix`, `io/fault`, `ethrexdb-bench`), with minimal documented `unsafe` confined strictly to `src/io/uring.rs` for kernel-visible SQE/buffer lifetimes.

## Quickstart

```bash
# Run all test suites (format/proptest, differential model/wipes/MVCC, power-loss crash fuzzer, POSIX + Linux io_uring O_DIRECT)
cargo test --release

# Lint with zero warnings
cargo clippy --all-targets -- -D warnings

# Run built-in benchmark CLI (POSIX vs Linux io_uring O_DIRECT)
cargo run --release --bin ethrexdb-bench -- \
  --backend uring-direct --workload multiget \
  --num-accounts 100000 --num-slots 400000 \
  --batch-size 256 --batches 200 --cold --cache-bytes 0 --queue-depth 512
```

## v0.1 NVMe Benchmark Results (`fede`)
Measured on Linux `6.8.0` (`ext4` on Samsung PM9A3 RAID1 NVMe, `100,000` accounts + `400,000` storage slots = `500,000` live rows, identical `75 MiB` database image, tree height `H = 4`, `18,589` leaf pages, `51.3%` fill factor, `queue-depth = 512`). Cold POSIX runs explicitly evict OS page cache via `posix_fadvise(POSIX_FADV_DONTNEED)`.

### 1. Batched `MultiGet-64` & `MultiGet-256` (Owner + Storage Slot Joined in Same Traversal)

| Workload | Backend | Cache / Mode | Dependent Rounds | `SQEs / enter` | p50 | p95 | p99 | Throughput | Peak RSS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`MultiGet-64`** (`140.5` pages/batch) | `posix` | Cold (`0 B` + `DONTNEED`) | `4.00 [4,4]` | — | `10.48 ms` | `11.59 ms` | `28.38 ms` | `5,325 keys/s` | `4.1 MiB` |
| **`MultiGet-64`** (`140.5` pages/batch) | **`uring-direct`** | Cold (`0 B`, `O_DIRECT`) | **`4.00 [4,4]`** | **`35.1`** | **`1.58 ms`** | **`1.93 ms`** | **`2.94 ms`** | **`39,562 keys/s` (`7.43×`)** | `7.1 MiB` |
| **`MultiGet-256`** (`482.4` pages/batch) | `posix` | Cold (`0 B` + `DONTNEED`) | `4.00 [4,4]` | — | `37.39 ms` | `60.05 ms` | `106.61 ms` | `5,835 keys/s` | `8.3 MiB` |
| **`MultiGet-256`** (`482.4` pages/batch) | **`uring-direct`** | Cold (`0 B`, `O_DIRECT`) | **`4.00 [4,4]`** | **`120.6`** | **`4.02 ms`** | **`5.33 ms`** | **`6.63 ms`** | **`61,907 keys/s` (`10.61×`)** | `10.2 MiB` |
| **`MultiGet-64`** (`80.3` pages/batch) | `posix` | Warm-upper (`2 MiB` S3-FIFO, cold leaves) | `2.02 [2,4]` | — | `6.33 ms` | `8.19 ms` | `9.61 ms` | `9,097 keys/s` | `7.5 MiB` |
| **`MultiGet-64`** (`80.3` pages/batch) | **`uring-direct`** | Warm-upper (`2 MiB` S3-FIFO, cold leaves) | **`2.02 [2,4]`** | **`39.8`** | **`1.13 ms`** | **`1.29 ms`** | **`1.47 ms`** | **`57,032 keys/s` (`6.27×`)** | `9.4 MiB` |
| **`MultiGet-256`** (`302.8` pages/batch) | `posix` | Warm-upper (`2 MiB` S3-FIFO, cold leaves) | `2.02 [2,4]` | — | `29.04 ms` | `47.08 ms` | `88.13 ms` | `7,505 keys/s` | `10.3 MiB` |
| **`MultiGet-256`** (`302.8` pages/batch) | **`uring-direct`** | Warm-upper (`2 MiB` S3-FIFO, cold leaves) | **`2.02 [2,4]`** | **`150.3`** | **`4.38 ms`** | **`9.10 ms`** | **`9.42 ms`** | **`51,099 keys/s` (`6.81×`)** | `12.5 MiB` |

> **Single-Enter Proof:** `tests/io.rs` (`linux_io_uring_direct_256_pages_in_single_enter_and_cross_backend_reopen`) verifies `256` independent `O_DIRECT` 4 KiB `READ` SQEs submitted and reaped in **1 `io_uring_enter`** (`0` extra enters). Across `200` cold `MultiGet-256` batches (`H=4`), `uring-direct` issued exactly `800` enters (`4.00` enters/batch, `120.6 SQEs/enter`), achieving **10.61× throughput** and **16.08× lower p99 latency** vs POSIX.

### 2. `BlockCommit` & `RandomWrite` (30 Checkpointed Blocks, `64 MiB` S3-FIFO Cache)

| Workload | Backend | Overlay Publish p50 / p99 | Durable Checkpoint p50 / p99 | Throughput | `fdatasync` Avg | Write Amp | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| **`BlockCommit` `500` slots/blk** | `posix` | `2.00 ms` / `2.65 ms` | `12.52 ms` / `238.17 ms` | `44.5 blk/s` | `5,570 µs` | `23.49×` | `72.3 MiB` |
| **`BlockCommit` `500` slots/blk** | **`uring-direct`** | `2.87 ms` / `5.19 ms` | **`10.76 ms` / `14.34 ms`** | **`73.4 blk/s`** | **`99.1 µs`** | `23.49×` | `74.2 MiB` |
| **`BlockCommit` `1,000` slots/blk** | `posix` | `2.99 ms` / `4.90 ms` | `17.33 ms` / `228.97 ms` | `46.3 blk/s` | `2,472 µs` | `21.75×` | `75.8 MiB` |
| **`BlockCommit` `1,000` slots/blk** | **`uring-direct`** | `4.37 ms` / `5.97 ms` | `18.50 ms` / **`25.03 ms`** | `43.0 blk/s` | **`52.9 µs`** | `21.75×` | `77.6 MiB` |
| **`BlockCommit` `2,000` slots/blk** | `posix` | `5.22 ms` / `6.61 ms` | `33.11 ms` / `39.23 ms` | `25.8 blk/s` | `4,575 µs` | `19.45×` | `84.7 MiB` |
| **`BlockCommit` `2,000` slots/blk** | **`uring-direct`** | `8.21 ms` / `9.56 ms` | `37.26 ms` / `43.01 ms` | `21.9 blk/s` | **`82.5 µs`** | `19.45×` | `86.6 MiB` |
| **`RandomWrite` `1,000` ops/batch** | `posix` | — | `48.70 ms` / `138.62 ms` | `16,520 ops/s` | — | `64.43×` | `97.4 MiB` |
| **`RandomWrite` `1,000` ops/batch** | **`uring-direct`** | — | **`41.50 ms` / `138.28 ms`** | **`17,295 ops/s`** | — | `64.43×` | `98.5 MiB` |

> **Zero Page-Cache Fsync Tail Spikes:** Because `uring-direct` writes bypass the OS dirty page cache, `fdatasync` latency drops by **47×–56×** (`53–99 µs` vs `2.5–5.6 ms`), eliminating POSIX's `229–238 ms` checkpoint p99 flush stalls while keeping RSS strictly bounded by the userspace S3-FIFO budget.

## Documents
- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — Full binary page format v1, CoW tree/split algorithms, crash-safety argument, and crate specification.
- [`ROADMAP.md`](./ROADMAP.md) — Phased delivery plan (Phase 1 v0.1 MVP → Phase 2 Shadow Node Hardening → Phase 3 Mainnet Default & Gigagas).

## Status
- **v0.1 MVP Complete:** Core 4 KiB CoW engine, Linux `io_uring` `O_DIRECT` + POSIX + fault-injecting backends, S3-FIFO cache, `O(1)` reorg ring, full crash/model/format/io verification suites, and NVMe benchmarks shipped.
- **Next (v0.2):** `RocksDB -> ethrexdb` mainnet snapshot importer and live `ethrex` `Store` / `StateView` / `TrieDB` adapter wiring.
