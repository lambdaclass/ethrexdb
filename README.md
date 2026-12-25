# EthrexDB

[![Verification and CI](https://github.com/lambdaclass/ethrexdb/actions/workflows/formal-verify.yml/badge.svg)](https://github.com/lambdaclass/ethrexdb/actions/workflows/formal-verify.yml)
[![Kani Rust MIR Proofs](https://github.com/lambdaclass/ethrexdb/actions/workflows/kani.yml/badge.svg)](https://github.com/lambdaclass/ethrexdb/actions/workflows/kani.yml)
[![Benchmarks](https://img.shields.io/badge/benchmarks-live%20report-2ea44f)](https://lambdaclass.github.io/ethrexdb/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](./LICENSE-MIT)
[![Rust 2024](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org/)
[![Safe Rust](https://img.shields.io/badge/unsafe-denied%20at%20crate%20root-brightgreen.svg)](./src/lib.rs)

**EthrexDB** is a pure-Rust, Ethereum-native storage engine built for [Ethrex](https://github.com/lambdaclass/ethrex). Instead of layering Ethereum's Merkle Patricia Trie (MPT) on top of a generic key-value store, EthrexDB stores accounts, contract storage, bytecode, and Merkle trie summaries together in compact, copy-on-write 4 KiB pages — serving state reads during execution and computing the consensus state root directly.

[At a Glance](#at-a-glance) · [Mainnet Performance](#mainnet-performance) · [Engine Benchmarks](https://lambdaclass.github.io/ethrexdb/) · [Key Features](#key-features) · [Try It Locally](#try-it-locally) · [Architecture](./ARCHITECTURE.md) · [Verification](./soundness/verification.md) · [Roadmap](./ROADMAP.md)

---

## At a Glance

| Metric | Result | Context |
| --- | --- | --- |
| **Live Mainnet State Size** | **148.29 GiB** (**−68.5%** vs RocksDB's 470.11 GiB) | 435.64M accounts + 1.703B storage slots (`~172 GiB` full Mainnet node incl. sidecars, bytecode & chain history) |
| **128-Block Mainnet Replay** | **10.72 ms** (16c warm) / **16.10 ms** (6c warm) | Paired `AB/BA` on Mainnet blocks (`4 GiB` cache) — **42% faster** than RocksDB on 6c (`27.72 ms`), **100%** matching state roots |
| **Live Mainnet Production** | **21.21 ms** avg / **18 ms** p50 / **42 ms** p95 | Eth PandaOps Labs EIP-7870 Reference Xatu cohort (599 matched slots, `c7f93e8b`, SIGMA + UTILITY combined) |
| **Memory Footprint** | **4–8 GiB** RAM (`SIGMA`) / **−25%** page-cache RSS | Exact-4 KiB contiguous slab frames eliminate allocator rounding (`−3.79 GiB` on 16 GiB cache, `−0.95 GiB` on 4 GiB) |
| **Cold NVMe Batch Reads** | **166,121 keys/s** (`12.3×` RocksDB, `14.9×` MDBX) | 8.4M-key authenticated benchmark (`io_uring O_DIRECT`, `mincore(2)`-verified cold eviction) |
| **Snap Sync Finalization** | **14.7–56.2 ms** (down from `130.4 s`, **2,300–8,870×** faster) | Streaming per-shard v6 bulk build (`V6ShardedBulkSession`) at `<= 4.88 GiB` peak RSS |
| **Post-Restart Warmup** | **143–167 ms** (**48–56×** faster cold-cache recovery) | Atomic hot-page hint persistence + cooperative yielding rehydration (`SIGKILL`-safe) |
| **Correctness & Safety** | **Lean 4 + TLA+ + 39/39 Kani + 340-run VOPR + 16/16 kills** | `#![deny(unsafe_code)]` at crate root, 134 CrashMonkey power-cut images, 924 1-bit bit-rot flips (`0` silent corruptions) |

---

## Why Build a Database Specifically for Ethereum?

Generic key-value engines (RocksDB, MDBX, redb) do not know what an Ethereum account, storage slot, or Merkle Patricia Trie is. A client running on top of them has to serialize keys redundantly, maintain separate flat-state and trie tables, and pay repeated read/write amplification on every block.

EthrexDB is designed around Ethereum's actual access patterns:

- **Compact Ethereum-native 4 KiB pages.** When a 4 KiB page holds dozens of slots from the same contract, storing the 32-byte account hash once (via an owner dictionary and shared slot prefixes) cuts live Mainnet state from **470.11 GiB to 148.29 GiB** ([page format](./src/page.rs)).
- **Skip disk reads altogether.** An optional Ribbon [storage filter (`.sflt`)](./src/storage_filter.rs) answers empty-slot lookups in RAM at **2.7M–9.0M ops/s** without touching disk. A compact [leaf directory (`.lidx`)](./src/leaf_dir.rs) points directly to the target 4 KiB leaf page in a single I/O, falling back cleanly to the B-tree if needed.
- **Compute the Merkle root inline while executing.** EthrexDB stores authenticated trie summaries directly inside the tree, reuses unchanged subtrees across blocks, batches Keccak-256 hashes (8-way SIMD / AVX-512), and overlaps Merkle work with EVM execution — without needing Block-Level Access Lists (and ready to scale even further when EIP-7928 arrives).
- **Zero-copy snapshots and local forks.** Copy-on-write [private state branches (`StateBranch`)](./docs/state-branches.md) and native read-only shared-lock opens let Ethrex simulate competing payloads or fork a synced Mainnet node locally in milliseconds without copying or mutating canonical state.

### How It Compares Architecturally

| Engine | Storage Model | What the Ethereum Client Still Has to Build |
| --- | --- | --- |
| **[RocksDB](https://rocksdb.org/)** | LSM-tree over arbitrary byte keys/values | Account/storage schema, flat-vs-trie sync, compaction tuning, full MPT hashing & state proofs |
| **[libmdbx](https://github.com/erthink/libmdbx)** | Memory-mapped B+ tree over arbitrary KV tables | Ethereum schema, separate trie tables, MPT hashing, OS page-fault / RAM management |
| **EthrexDB** | Copy-on-write 4 KiB Ethereum pages + inline MPT summaries + bytecode slab + `.lidx`/`.sflt` sidecars | Transaction execution only — EthrexDB serves flat state, maintains the MPT, computes the state root, and serves proofs |

---

## Mainnet Performance

### 1. Live Ethereum Mainnet Production (Eth PandaOps Labs)

Ethrex runs EthrexDB v6 continuously on Mainnet in [Eth PandaOps Labs](https://lab.ethpandaops.io/) across both EIP-7870 reference hardware tiers (`SIGMA`: 6 cores / 32 GiB RAM; `UTILITY`: 16 cores / 64 GiB RAM).

Representative steady-state 1-hour Mainnet window (599 matched slots, `ethrex 33.0.0-c7f93e8b`, zero restarts, `engine_newPayload` end-to-end latency):

| Cohort (Matched Mainnet Slots) | Ethrex (EthrexDB) | Nethermind | Reth | Erigon | Besu | Geth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Combined (599 slots) — Avg** | **21.21 ms** | 23.31 ms | 31.55 ms | 39.33 ms | 53.78 ms | 64.41 ms |
| **Combined — P50 / P95 / Max** | **18 / 42 / 85 ms** | 19 / 55 / 96 ms | 23 / 75 / 205 ms | 38 / 77 / 128 ms | 46 / 109 / 248 ms | 51 / 165 / 387 ms |
| **SIGMA (6c / 32 GiB, 300 slots)** | **23.50 ms** (`p95 50`) | 27.92 ms (`p95 61`) | 33.90 ms (`p95 75`) | — | 60.77 ms (`p95 119`) | 67.22 ms (`p95 153`) |
| **UTILITY (16c / 64 GiB, 299 slots)** | **18.92 ms** (**`p95 37`**, **`max 49`**) | 18.69 ms (`p95 43`, `max 71`) | 29.17 ms (`p95 76`) | 39.33 ms (`p95 77`) | 46.77 ms (`p95 104`) | 61.58 ms (`p95 177`) |

- **Heaviest Mainnet blocks (`> 40 ms`):** On high-gas / state-heavy blocks, Ethrex with EthrexDB leads Nethermind by **−6.6 ms** on `UTILITY` (`89.8%` win+tie) and **−14.0 ms** on `SIGMA` (`84.1%` win+tie).
- **Honest gap we are actively closing:** On very light `UTILITY` blocks (`<= 12 ms`), Nethermind still edges Ethrex by ~`1 ms` at the median (`9` vs `11 ms`), which keeps Nethermind ahead on single-slot `UTILITY` winrate while Ethrex leads on `SIGMA` winrate (`42.7%` vs `35.7%`) and overall average/p50/p95/max.

### 2. Reproducible 128-Block Mainnet Replay Evolution

Controlled 4-round paired `AB/BA` Mainnet replay (`io_uring` + `.lidx` + `.sflt`, 4 GiB EthrexDB cache budget, **128/128 bit-identical Mainnet state roots** and zero leaked snapshot pins on every run):

| Profile | RocksDB Baseline | EthrexDB `0.5.0` | **EthrexDB `main` (`49dcc57c`)** | Total Speedup vs RocksDB |
| --- | ---: | ---: | ---: | ---: |
| **6 threads warm (`SIGMA`)** | 27.72 ms (`4 GiB` cache) | 20.55 ms | **16.10 ms** (`drain 2.78 ms`) | **−41.9%** |
| **16 threads warm (`UTILITY`)** | 12.49 ms (`12 GiB` cache) | 12.21 ms | **10.72–10.83 ms** (`drain 1.82 ms`) | **−13.3% to −14.2%** |
| **6 threads cold (`SIGMA`)** | — | — | **28.27 ms** (`p99 59.99 ms`) | — |
| **16 threads cold (`UTILITY`)** | — | — | **18.57–18.72 ms** (`p99 49.17 ms`) | — |

Recent `main` milestones driving these gains (100% generic — zero contract-specific logic):
- **2.1–2.4× faster fail-closed `KvPageView::decode`** + zero-copy `.lidx` probes (`#17`).
- **`O(1)` async `OverlayTipIndex`** + zero-copy `Arc` `SplitBranch16` (`#18`).
- **Exact-4 KiB contiguous 128 KiB slab page frames (`#22`)** + `Copy`-backed `SplitChildren16` (`#24`): eliminates jemalloc's `4,112 B → 5,120 B` (`+24.6%`) size-class overhead, cutting **−397 to −415 MiB** on 4 GiB replays (**−3.79 GiB** on 64 GiB `UTILITY` / **−0.95 GiB** on 32 GiB `SIGMA`).
- **Fast `.lidx`/branch search + 8-way AVX-512 Keccak batching (`#24`)**: cuts warm `16c` to `10.72 ms`, warm `6c` to `16.10 ms`, and cold `6c` p99 by `−4.91 ms`.

---

## Engine-to-Engine Benchmarks (EthrexDB vs RocksDB vs MDBX vs redb)

For an apples-to-apples, reproducible single-machine comparison — keeping **authenticated Ethereum MPT** strictly separate from **raw unauthenticated KV** — see the live interactive report at **[lambdaclass.github.io/ethrexdb](https://lambdaclass.github.io/ethrexdb/)** and the standalone harness in [`benchmarks/`](./benchmarks/README.md).

**Dataset & methodology:** 8.4 million Ethereum-shaped keys (400k accounts + 8M storage slots, 100 mega-contracts / 2k medium / 100k small, 822 MiB logical payload) on an AMD Ryzen 9 7950X3D + NVMe SSD, fresh subprocess per phase for exact `VmHWM` RSS, `mincore(2)`-verified cold eviction (`<= 0.06%` page residency), and full-byte Keccak-256 output parity across engines:

| Engine | Tier | Disk | Bulk Load (Peak RSS) | Cold Single Read (p99) | Cold 64-Key Batch | Cold Missing Key | Warm Missing Key | Warm Zipf Read (Peak RSS) | 100-Block Commit (`fsync`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EthrexDB v6 (`io_uring O_DIRECT`)** | **Authenticated MPT** | 583.2 MiB | **1.02 s** (`224 MiB`) | **13,246/s** (`90.1 µs`) | **166,121/s** | **2.71M/s** | 2.85M/s | 58k/s (`288 MiB`) | 31.35 ms (full MPT) |
| **EthrexDB v6 (POSIX buffered)** | **Authenticated MPT** | 583.2 MiB | 1.40 s (**`194 MiB`**) | 10,942/s (`181 µs`) | 109,912/s | 2.18M/s | **9.01M/s** | 899k/s (`284 MiB`) | 31.36 ms (full MPT) |
| **RocksDB 0.24** (LZ4 + 10-bit Bloom) | Raw KV (no MPT) | **515.4 MiB** | 1.81 s (`267 MiB`) | 12,963/s (`91.9 µs`) | 13,493/s | 931k/s | 3.01M/s | 552k/s (`334 MiB`) | **0.50 ms** (raw WAL) |
| **MDBX** (`signet-libmdbx 0.8.3`) | Raw KV (no MPT) | 960.0 MiB | 2.79 s (`921 MiB`) | 9,967/s (`174 µs`) | 11,113/s | 11.7k/s | 1.66M/s | **2.16M/s** (`954 MiB`) | 11.68 ms (raw B+ tree) |
| **redb 5.0.1** | Raw KV (no MPT) | 882.3 MiB | 11.11 s (`311 MiB`) | 8,818/s (`227 µs`) | 9,874/s | 10.9k/s | 983k/s | 843k/s (`324 MiB`) | 20.52 ms (raw B-tree) |

**Honest takeaways:**
- **Where EthrexDB dominates:** Cold NVMe 64-key batch reads (**12.3×** RocksDB, **14.9×** MDBX, **16.8×** redb), empty-slot misses via `.sflt` (**2.9×** RocksDB, **231×** MDBX), authenticated bulk load (**1.02 s** at **194–224 MiB** RSS while computing the full MPT root), and cold single reads (**#1** at `13,246 ops/s`, `90.1 µs` p99) — at **39% less disk than MDBX** and **34% less disk than redb**.
- **Where generic KV engines lead:** MDBX (`mmap`) leads unauthenticated warm-in-RAM Zipfian reads (`2.16M/s` at `954 MiB` RSS vs EthrexDB buffered's `899k/s` at `284 MiB` RSS, because MDBX skips page-cache indirection and checksums when the entire dataset fits in RAM); RocksDB leads unauthenticated raw-WAL `fsync` (`0.50 ms`) because it appends unhashed bytes without maintaining an Ethereum Merkle Patricia Trie.
- **Why production Ethrex uses `uring-buffered` over `O_DIRECT`:** On true cold NVMe misses `O_DIRECT` is slightly faster (`−0.72 ms` on 6c), but forfeiting Linux's elastic L2 OS page cache hurts real-world warm working-set spills by `+7 to +11 ms`. Ethrex pairs `uring-buffered` with large slab-backed `S3FifoPageCache` + hot-page rehydration to get the best of both worlds.

---

## Key Features

- **Streaming Sharded Bulk Ingestion (`V6ShardedBulkSession`, `#16`):** Builds and verifies authenticated v6 shards on-disk in parallel during Snap Sync with `O(1)`-RAM Keccak anchor digests, cutting Snap Sync finalization from **130.4 s down to 14.7–56.2 ms** at `<= 4.88 GiB` peak RSS.
- **Instant Warm-Start & `SIGKILL`-Safe Hot-Page Hints (`#20`, `#25`):** Saves hot `S3FifoPageCache` page IDs atomically (`openat`/`fsync`/`renameat`, UUID-bound) via `save_hot_page_hints` and `save_hot_page_hints_cancellable`, then cooperatively rehydrates them on boot (`warm_cache_from_hints_with_yield`) — recovering warm performance in **143–167 ms** (`48–56×` faster than cold boot).
- **Exact-4 KiB Contiguous Slab Cache (`#22`):** Pure safe-Rust 128 KiB slab pool eliminates allocator size-class padding on 4 KiB cached pages, fitting **~25% more hot pages** inside the same RAM budget.
- **Zero-Copy `StateBranch` & Native Read-Only Open (`#19`):** Opens synced databases with shared read-only locks (`Database::open_read_only`, `CodeSlab::open_read_only`) and supports copy-on-write state branches for payload building, RPC simulation, and `< 50 ms` local Mainnet forks.
- **Bytecode Slab (`CodeSlab`):** Stores contract bytecode in a dedicated append-only slab with `~30 ns` RAM-only `EXTCODESIZE` (`CodeSlab::get_len`).

---

## Try It Locally

With a Rust toolchain supporting edition 2024 on Unix, run these self-contained examples from the repository root (no Ethereum node or snapshot required):

```sh
# Compare direct reads vs. preparing a shared set of accounts and slots.
cargo run --release --locked --example prepared_reads

# Compare evenly distributed writes, concentrated writes, and late changes.
cargo run --release --locked --example merkle_skew
```

To reproduce the multi-engine comparison suite against RocksDB, MDBX, and redb:

```sh
cd benchmarks && cargo run --release --locked -- --help
```

### Command-Line Tools

Build all bundled CLI tools with `cargo build --release --locked --bins` (binaries appear in `target/release/`):

| Tool | Purpose |
| --- | --- |
| [`ethrexdb-bench`](./src/bin/ethrexdb-bench.rs) | Measure disk I/O, cache behavior, and block commits |
| [`ethrexdb-verify`](./src/bin/ethrexdb-verify.rs) | Verify page integrity, free-list allocation, and state roots offline |
| [`ethrexdb-snapshot`](./src/bin/ethrexdb-snapshot.rs) | Copy a consistent durable snapshot to a new file |
| [`ethrexdb-migrate`](./src/bin/ethrexdb-migrate.rs) | Convert between EthrexDB format versions |
| [`ethrexdb-lidx`](./src/bin/ethrexdb-lidx.rs) | Build or verify a leaf directory (`.lidx`) |
| [`ethrexdb-filter`](./src/bin/ethrexdb-filter.rs) | Build or verify a Ribbon storage filter (`.sflt`) |
| [`ethrexdb-sim`](./src/bin/ethrexdb-sim.rs) | Deterministic fault-injection & crash-recovery simulation (VOPR) |

---

## Correctness, Crash Recovery & Formal Verification

EthrexDB uses copy-on-write pages and alternating checksummed root slots:
1. Readers pin a snapshot while new block writes land in fresh page locations.
2. At checkpoint time, EthrexDB `fsync`s all new data pages, writes the next checksummed root record into the inactive root slot, and `fsync`s again.
3. If power is lost or the process is killed with `SIGKILL` at any point, the previous durable root slot remains intact and recovery rolls back cleanly.

Every PR is gated by an automated soundness pipeline ([`soundness/verification.md`](./soundness/verification.md)):
- **Memory-safe core:** `#![deny(unsafe_code)]` at the crate root (with isolated low-level wrappers only for Linux `io_uring` / POSIX syscalls and AVX-512 intrinsics).
- **Lean 4 proofs** ([`soundness/proofs/`](./soundness/proofs/)) and **TLA+ specifications** ([`specs/`](./specs/) & [`soundness/tla/`](./soundness/tla/)) covering core invariants, checkpoints, and state transitions (`23,297,201` TLC states, `4,496,889` distinct states, `0` violations).
- **Kani Rust MIR bounded proofs (`39/39` harnesses · `13,403` CBMC checks · `2/2` planted kills):** CI-enforced via [`.github/workflows/kani.yml`](./.github/workflows/kani.yml) and [`scripts/verify_kani.sh`](./scripts/verify_kani.sh) (`kani-verifier 0.68.0` / CBMC `6.11.0`) directly over compiled Rust MIR for `RootPage` & 4 KiB page framing, Castagnoli CRC32C single-bit flips, RLP/`SlimAccount`/HP codecs, `.lidx` gallop search, `CodeSlab`, prepared proofs, overlay accounting, and the epoch allocator — caught and fixed 2 real production overflow/underflow bugs.
- **CrashMonkey `fsync`-barrier power-cut & 1-bit bit-rot chaos (`134` crash images · `924` live-page flips · `0` silent corruptions):** Deterministic ALICE/CrashMonkey power-cut simulator (dropped, reordered, and 512 B torn-sector writes across every `sync_data` barrier) and systematic 1-bit disk flips across `ethrexdb.dat`, `CodeSlab`, `.lidx`, `.sflt`, and `.hotpages` ([`tests/power_cut_and_bitrot_chaos.rs`](./tests/power_cut_and_bitrot_chaos.rs)), including hardened `CodeSlab` interior-corruption recovery.
- **340-run deterministic Async Swarm VOPR soak:** Fault injection, torn writes, reorgs, and crash recovery across all formats (`340/340` pass).
- **Planted-bug mutation kills:** Intentional invariant-breaking mutations verified to be caught `16/16` (`9` Java TLC + `5` Rust + `2` Kani CBMC) to prove invariants are never vacuous.

Run the core checks locally:

```sh
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo test --release --locked --test power_cut_and_bitrot_chaos
cargo run --release --locked --bin ethrexdb-sim -- \
  --format all --seeds 40 --steps 80 --async-ckpt --quiet
./scripts/verify_kani.sh
```

---

## Further Reading

- **[Interactive Benchmark Report](https://lambdaclass.github.io/ethrexdb/)** — Full charts, hardware specs, and raw JSON ([`docs/benchmarks/`](./docs/benchmarks/)).
- **[Architecture](./ARCHITECTURE.md)** — File format, S3-FIFO slab cache, snapshots, checkpoints, and recovery.
- **[L2 Sequencer Mode](./docs/l2-mode.md)** — Opt-in zero-L1-overhead logical `BlockJournal` WAL and `Config::recommended_l2`.
- **[Private State Branches](./docs/state-branches.md)** — Speculative execution and local forks without mutating canonical state.
- **[Prepared Reads Guide](./docs/prepared-reads.md)** — When read preparation helps and Mainnet replay protocol.
- **[Live Reads & Filters](./docs/live-reads.md)** — POSIX / `io_uring` batch reads and cancellable filter rebuilds.
- **[Experiment Log](./docs/logs/EXPERIMENT_LOG.md)** — Every benchmarked win and every reverted experiment.
- **[Roadmap](./ROADMAP.md)** — Upcoming work (full RocksDB removal in Ethrex, EIP-7928 BAL integration, further light-block wins).
- **[Changelog](./CHANGELOG.md)** — Releases and API history.

## License

Dual-licensed under the [MIT License](./LICENSE-MIT) or the [Apache License, Version 2.0](./LICENSE-APACHE), at your option.
