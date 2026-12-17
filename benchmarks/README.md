# EthrexDB Comparison Benchmark Suite

Standalone, reproducible storage comparison harness evaluating **EthrexDB v6** against **RocksDB**, **MDBX** (`signet-libmdbx`, a fork of `reth-libmdbx`), and **redb** on identical Ethereum-shaped key/value workloads.

> **Zero Root Leakage:** `benchmarks/Cargo.toml` defines its own `[workspace]` and `benchmarks/Cargo.lock`, so none of the comparison crates (`rocksdb`, `signet-libmdbx`, `redb`) enter the root `ethrexdb` crate or its `Cargo.lock`.

## Semantic Separation (Read This First!)

Every engine's semantic tier is explicitly tagged in both the raw JSON output and the GitHub Pages charts so unauthenticated KV operations are never conflated with Ethereum state-root authentication:

| Engine | Tier | Computes Yellow Paper MPT `state_root` & `storage_root`? | Storage Engine |
| --- | --- | --- | --- |
| **EthrexDB v6 (`io_uring O_DIRECT`)** | `authenticated_mpt` | **Yes** (bulk load + every block commit; self-verified via `verify_inline_merkle_v2`) | Pure-Rust CoW 4 KiB pages + inline MPT + `.lidx` + `.sflt` Ribbon |
| **EthrexDB v6 (`POSIX buffered`)** | `authenticated_mpt` | **Yes** (bulk load + every block commit; self-verified via `verify_inline_merkle_v2`) | Pure-Rust CoW 4 KiB pages over buffered POSIX I/O |
| **RocksDB 0.24** | `raw_kv` | No (unauthenticated flat KV) | C++ LSM-tree, LZ4, 10-bit/key Bloom filter & index kept resident outside data block cache, `batched_multi_get_cf` |
| **MDBX (`signet-libmdbx 0.8.3`)** | `raw_kv` | No (unauthenticated flat KV) | C memory-mapped B+ tree (`signet-libmdbx`, fork of `reth-libmdbx`), sorted `WriteFlags::APPEND` load |
| **redb 5.0.1** | `raw_kv` | No (unauthenticated flat KV) | Pure-Rust ACID CoW B-tree |

## Methodology & Fairness Guarantees

1. **Pre-Generated Shared Sorted Input Fixture:**
   - Before any engine's bulk-load timer starts, the harness writes a single pre-sorted binary fixture (`400,000` accounts + `8,000,000` storage slots, `~784 MiB` logical KV, `> 6×` larger than the 7950X3D's 128 MiB L3 cache) and pre-warms it into the OS page cache.
   - Zero synthetic Keccak-256 generation or sorting runs inside any engine's timed bulk-load phase, and both EthrexDB I/O configurations (`io_uring O_DIRECT` and `POSIX buffered`) run independent bulk loads.
2. **Process-Isolated Phases & Exclusive Run Directories:**
   - Every invocation creates an exclusively owned temporary run directory (`ethrexdb-bench-run-<pid>-<ns>-<n>`) inside `--data-dir` and cleans up only that directory on exit (never touching pre-existing files).
   - Every engine and phase executes in a fresh subprocess so Peak RSS (`/proc/self/status` `VmHWM`) and Linux kernel write amplification (`/proc/self/io` `write_bytes / logical_bytes`) have zero cross-engine contamination.
   - Disk utilization records both apparent (`st_size`) and physically allocated (`st_blocks * 512`) bytes.
3. **Fair Resident Filter/Index Accounting & Fail-Closed Cold Eviction:**
   - Before every cold NVMe pass, `evict_tree_page_cache` evicts all engine files via `posix_fadvise(POSIX_FADV_DONTNEED)` and verifies residual residency via `mincore(2)`, failing closed if any syscall fails or if residual residency exceeds `1.0%`.
   - RocksDB keeps SST index and 10-bit Bloom filter blocks resident outside its 16 MiB cold data block cache (`set_cache_index_and_filter_blocks(false)`), matching EthrexDB's resident `.lidx` and `.sflt` sidecars so cold data caches do not thrash RocksDB's filters.
4. **Exact Zipf(1.05) Distribution & Honest Batch Latency:**
   - Warm Zipfian reads use an exact Hörmann-Derflinger discrete Zipf(1.05) rejection sampler over the full `0..N` universe (zero truncated tail) with a bijective coprime permutation spreading hot keys across contracts.
   - Batched cold reads report whole-batch latency (`mean / p50 / p95 / p99` in ms per 64-key batch) separately from amortized `µs/key`.
5. **Full-Byte Keccak-256 Read Parity & Post-Write Reopen Verification:**
   - Every engine runs identical deterministic query vectors (with separate untimed Zipf warmup draws). Full-byte streaming Keccak-256 checksums over all 32 storage value bytes and all 72 comparable account bytes (`nonce || balance || code_hash`) are computed strictly *after* the timed read loop finishes, asserting exact checksum and hit/miss parity across `>= 2` distinct engines.
   - After durable (`fsync`'d) Ethereum-shaped block commits (with exact deduplicated put/delete counts and zero phantom value bytes charged to deletes), every engine is closed, reopened, and verified against the final expected values of all touched accounts and storage slots (plus `verify_inline_merkle_v2` on EthrexDB; independent Yellow Paper trie differential checks live in `soundness/`).

## Reproduce

```sh
# Build the standalone comparison binary (requires Rust edition 2024 + C/C++ toolchain)
cargo build --release --locked --manifest-path benchmarks/Cargo.toml

# Run the default 8M-slot / 400k-account suite
./benchmarks/target/release/ethrexdb-compare-bench \
  --accounts 400000 \
  --slots 8000000 \
  --seed 0xe74edb0620260001 \
  --output suite_a_results.json
```
